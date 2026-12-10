"""
Preprocess a subset of AirfRANS into compact .npz files for training.

What it does:
  1. Picks N train and M test simulations from an AirfRANS split (default: 'scarce').
  2. For each simulation, reads the CFD field and keeps:
       - ALL points on the airfoil surface (needed for the no-slip BC, Cp, lift/drag)
       - a random subset of volume points (the full mesh has ~180k points; too many for a PINN)
  3. Drops NaN/inf rows, computes Reynolds number and the reference Cd / Cl.
  4. Saves:
       data/processed/train.npz, test.npz  (point data)
       data/processed/meta_train.csv, meta_test.csv  (one row per simulation)
       data/processed/stats.json  (mean/std from TRAIN only, for normalisation in Week 2)

Columns in the point data (in this order):
    x, y            position [m]  (chord = 1 m, leading edge at 0)
    uinf_x, uinf_y  inlet (free-stream) velocity [m/s]
    sdf             distance to the airfoil [m]
    nx, ny          surface normal (0 inside the volume)
    u, v            velocity [m/s]                     <- target
    p               pressure / density [m^2/s^2]       <- target
    nut             turbulent viscosity [m^2/s]        <- target
    surface         1 if the point is on the airfoil, else 0

Run:
    python src/preprocess.py                            # 20 train + 5 test sims
    python src/preprocess.py --n-train 50 --n-points 30000
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from airfrans.simulation import Simulation
from tqdm import tqdm

from utils import DATA_PROCESSED, DATA_RAW, ensure_dir, set_seed

COLUMNS = ["x", "y", "uinf_x", "uinf_y", "sdf", "nx", "ny", "u", "v", "p", "nut", "surface"]
INPUT_COLS = ["x", "y", "uinf_x", "uinf_y", "sdf", "nx", "ny"]
TARGET_COLS = ["u", "v", "p", "nut"]


def find_dataset_root(root: Path) -> Path:
    """Locate the folder that contains manifest.json (works whether you pass data/raw or data/raw/Dataset)."""
    root = Path(root)
    if (root / "manifest.json").exists():
        return root
    hits = list(root.rglob("manifest.json"))
    if not hits:
        raise FileNotFoundError(f"manifest.json not found under {root}. Run src/download_data.py first.")
    return hits[0].parent


def parse_name(name: str):
    """
    AirfRANS names look like: airFoil2D_SST_<Uinf>_<AoA_deg>_<NACA params...>
    e.g. airFoil2D_SST_31.677_-0.742_2.926_5.236_0.0_15.392
    3 NACA params -> 4-digit series, 4 params -> 5-digit series.
    """
    parts = name.split("_")
    u_inf, aoa = float(parts[2]), float(parts[3])
    naca = [float(v) for v in parts[4:]]
    return u_inf, aoa, naca


def load_simulation(root: Path, name: str, n_points: int, rng: np.random.Generator):
    sim = Simulation(root=str(root), name=name)

    uinf_vec = (np.array([np.cos(sim.angle_of_attack), np.sin(sim.angle_of_attack)])
                * sim.inlet_velocity).reshape(1, 2) * np.ones_like(sim.sdf)
    data = np.concatenate([
        sim.position, uinf_vec, sim.sdf, sim.normals,
        sim.velocity, sim.pressure, sim.nu_t, sim.surface.reshape(-1, 1).astype(np.float64),
    ], axis=1)

    # Remove broken rows
    finite = np.isfinite(data).all(axis=1)
    n_bad = int((~finite).sum())
    data = data[finite]

    # Keep all surface points + random volume points
    surf = data[:, -1] == 1
    vol_idx = np.flatnonzero(~surf)
    if n_points and n_points < len(vol_idx):
        vol_idx = rng.choice(vol_idx, size=n_points, replace=False)
    keep = np.concatenate([np.flatnonzero(surf), vol_idx])
    data = data[keep]

    # Reference lift and drag coefficients from the full CFD field
    try:
        (cd, _, _), (cl, _, _) = sim.force_coefficient(reference=True)
        cd, cl = float(cd), float(cl)
    except Exception as e:  # keep going if a single sim fails
        print(f"  ! force coefficients failed for {name}: {e}")
        cd = cl = np.nan

    u_inf, aoa, naca = parse_name(name)
    meta = {
        "name": name,
        "u_inf": u_inf,
        "aoa_deg": aoa,
        "reynolds": u_inf * 1.0 / float(sim.NU),  # chord = 1 m
        "naca_series": "4-digit" if len(naca) == 3 else "5-digit",  # 3 params vs 4 params
        "naca_params": " ".join(f"{v:g}" for v in naca),
        "n_points_full_mesh": int(len(sim.position)),
        "n_points_kept": int(len(data)),
        "n_surface_points": int(surf.sum()),
        "n_nan_rows_dropped": n_bad,
        "cd": cd,
        "cl": cl,
    }
    return data.astype(np.float32), meta


def build_split(root, names, n_points, rng, split):
    arrays, sim_ids, metas = [], [], []
    for i, name in enumerate(tqdm(names, desc=f"Processing {split}")):
        data, meta = load_simulation(root, name, n_points, rng)
        meta["sim_id"] = i
        arrays.append(data)
        sim_ids.append(np.full(len(data), i, dtype=np.int32))
        metas.append(meta)
    return np.concatenate(arrays), np.concatenate(sim_ids), pd.DataFrame(metas)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(DATA_RAW), help="folder with the AirfRANS dataset")
    p.add_argument("--task", default="scarce", choices=["full", "scarce", "reynolds", "aoa"])
    p.add_argument("--n-train", type=int, default=20, help="number of training simulations")
    p.add_argument("--n-test", type=int, default=5, help="number of test simulations")
    p.add_argument("--n-points", type=int, default=20000, help="volume points kept per simulation")
    p.add_argument("--out", default=str(DATA_PROCESSED))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    root = find_dataset_root(Path(args.root))
    out = ensure_dir(args.out)

    with open(root / "manifest.json") as f:
        manifest = json.load(f)
    train_key = f"{args.task}_train"
    test_key = f"{'full' if args.task == 'scarce' else args.task}_test"
    train_names = list(rng.choice(manifest[train_key], size=min(args.n_train, len(manifest[train_key])), replace=False))
    test_names = list(rng.choice(manifest[test_key], size=min(args.n_test, len(manifest[test_key])), replace=False))
    print(f"Dataset: {root}\nTask: {args.task} | train sims: {len(train_names)} | test sims: {len(test_names)}")

    stats = None
    for split, names in [("train", train_names), ("test", test_names)]:
        data, sim_id, meta = build_split(root, names, args.n_points, rng, split)
        np.savez_compressed(out / f"{split}.npz", data=data, sim_id=sim_id, columns=np.array(COLUMNS))
        meta.to_csv(out / f"meta_{split}.csv", index=False)
        print(f"  {split}: {data.shape[0]:,} points from {len(names)} simulations -> {out / f'{split}.npz'}")

        if split == "train":  # normalisation stats from TRAIN only (avoid test leakage)
            vol = data[data[:, -1] == 0]
            stats = {c: {"mean": float(vol[:, j].mean()), "std": float(vol[:, j].std() + 1e-8),
                         "min": float(vol[:, j].min()), "max": float(vol[:, j].max())}
                     for j, c in enumerate(COLUMNS[:-1])}

    with open(out / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved normalisation stats -> {out / 'stats.json'}")


def load_processed(split: str, folder=DATA_PROCESSED):
    """Helper for later weeks: returns (DataFrame of points, DataFrame of per-simulation metadata)."""
    folder = Path(folder)
    z = np.load(folder / f"{split}.npz")
    df = pd.DataFrame(z["data"], columns=[str(c) for c in z["columns"]])
    df["sim_id"] = z["sim_id"]
    meta = pd.read_csv(folder / f"meta_{split}.csv")
    return df, meta


if __name__ == "__main__":
    main()
