"""
Exploratory Data Analysis (EDA) on the preprocessed AirfRANS subset.

Produces (in results/week1_eda/):
    01_dataset_coverage.png    angle of attack vs Reynolds number (train/test)
    02_target_distributions.png histograms of u, v, p, nut
    03_fields_full.png         velocity magnitude, pressure, turbulent viscosity (full domain)
    04_fields_zoom.png         same, zoomed near the airfoil (boundary layer + wake)
    05_cp_surface.png          pressure coefficient along the airfoil surface
    06_lift_drag.png           Cl vs AoA and Cd vs Reynolds
    07_correlation.png         correlation matrix between features and targets
    summary_stats.csv          describe() of every column
    findings.txt               key numbers to put in the report

Run (after preprocess.py):
    python src/eda.py
    python src/eda.py --sim 3       # choose which simulation to plot fields for
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preprocess import load_processed
from utils import DATA_PROCESSED, RESULTS, ensure_dir

plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  saved {path.name}")


def plot_coverage(meta_tr, meta_te, out):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(meta_tr["reynolds"] / 1e6, meta_tr["aoa_deg"], s=40, label=f"train ({len(meta_tr)})")
    ax.scatter(meta_te["reynolds"] / 1e6, meta_te["aoa_deg"], s=60, marker="x", c="crimson", label=f"test ({len(meta_te)})")
    ax.set_xlabel("Reynolds number (millions)"); ax.set_ylabel("Angle of attack (deg)")
    ax.set_title("Flow conditions covered by the dataset"); ax.legend()
    savefig(fig, out / "01_dataset_coverage.png")


def plot_distributions(df, out):
    vol = df[df["surface"] == 0]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, col, label in zip(axes, ["u", "v", "p", "nut"],
                              ["u [m/s]", "v [m/s]", "p/ρ [m²/s²]", "ν_t [m²/s]"]):
        ax.hist(vol[col], bins=100, color="steelblue", alpha=0.8)
        ax.set_title(f"{col}  (mean {vol[col].mean():.3g}, std {vol[col].std():.3g})")
        ax.set_xlabel(label)
        if col == "nut":
            ax.set_yscale("log")
    axes[0].set_ylabel("count")
    savefig(fig, out / "02_target_distributions.png")


def _field_panels(sim, title, path, xlim=None, ylim=None, s=1.0):
    vol = sim[sim["surface"] == 0]
    surf = sim[sim["surface"] == 1]
    if xlim:
        m = vol["x"].between(*xlim) & vol["y"].between(*ylim)
        vol = vol[m]
    speed = np.hypot(vol["u"], vol["v"])

    fig, axes = plt.subplots(3, 1, figsize=(11, 12))
    for ax, data, name, cmap in zip(axes, [speed, vol["p"], vol["nut"]],
                                    ["|U| velocity magnitude [m/s]", "p/ρ pressure [m²/s²]", "ν_t turbulent viscosity [m²/s]"],
                                    ["viridis", "RdBu_r", "magma"]):
        sc = ax.scatter(vol["x"], vol["y"], c=data, s=s, cmap=cmap, rasterized=True)
        ax.scatter(surf["x"], surf["y"], s=0.5, c="k")
        ax.set_aspect("equal"); ax.set_title(name); ax.grid(False)
        if xlim:
            ax.set_xlim(xlim); ax.set_ylim(ylim)
        fig.colorbar(sc, ax=ax, shrink=0.8)
    fig.suptitle(title)
    savefig(fig, path)


def plot_fields(df, meta, sim_id, out):
    sim = df[df["sim_id"] == sim_id]
    row = meta[meta["sim_id"] == sim_id].iloc[0]
    title = f"Simulation {sim_id}: U∞ = {row.u_inf:.1f} m/s, AoA = {row.aoa_deg:.2f}°, Re = {row.reynolds:.2e}"
    _field_panels(sim, title, out / "03_fields_full.png", s=0.6)
    _field_panels(sim, title + " (zoom)", out / "04_fields_zoom.png", xlim=(-0.2, 1.5), ylim=(-0.4, 0.4), s=2)


def plot_cp(df, meta, out, n_sims=4):
    fig, ax = plt.subplots(figsize=(8, 5))
    for _, row in meta.head(n_sims).iterrows():
        surf = df[(df["sim_id"] == row.sim_id) & (df["surface"] == 1)]
        cp = surf["p"] / (0.5 * row.u_inf ** 2)  # p is already divided by density; p_inf ≈ 0
        ax.scatter(surf["x"], cp, s=4, label=f"AoA {row.aoa_deg:.1f}°, Re {row.reynolds:.1e}")
    ax.invert_yaxis()  # aerodynamics convention: suction (negative Cp) on top
    ax.set_xlabel("x / chord"); ax.set_ylabel("Cp")
    ax.set_title("Pressure coefficient on the airfoil surface"); ax.legend(fontsize=8)
    savefig(fig, out / "05_cp_surface.png")


def plot_lift_drag(meta, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sc = axes[0].scatter(meta["aoa_deg"], meta["cl"], c=meta["reynolds"] / 1e6, cmap="viridis")
    axes[0].set_xlabel("Angle of attack (deg)"); axes[0].set_ylabel("Cl"); axes[0].set_title("Lift coefficient vs AoA")
    fig.colorbar(sc, ax=axes[0], label="Re (millions)")
    sc = axes[1].scatter(meta["reynolds"] / 1e6, meta["cd"], c=meta["aoa_deg"], cmap="coolwarm")
    axes[1].set_xlabel("Reynolds number (millions)"); axes[1].set_ylabel("Cd"); axes[1].set_title("Drag coefficient vs Re")
    fig.colorbar(sc, ax=axes[1], label="AoA (deg)")
    savefig(fig, out / "06_lift_drag.png")


def plot_correlation(df, out):
    cols = ["x", "y", "uinf_x", "uinf_y", "sdf", "u", "v", "p", "nut"]
    corr = df[df["surface"] == 0][cols].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45); ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.grid(False); ax.set_title("Correlation matrix (volume points)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    savefig(fig, out / "07_correlation.png")


def write_findings(df, meta_tr, meta_te, out):
    vol = df[df["surface"] == 0]
    surf = df[df["surface"] == 1]
    speed_ratio = np.hypot(vol["u"], vol["v"]) / np.hypot(vol["uinf_x"], vol["uinf_y"])
    surf_speed = np.hypot(surf["u"], surf["v"]).abs().max()
    lines = [
        "AeroTwin - Week 1 EDA findings (auto-generated, verify and add your own interpretation)",
        "=" * 80,
        f"Train simulations: {len(meta_tr)} | Test simulations: {len(meta_te)}",
        f"Points (train): {len(df):,}  (volume {len(vol):,}, surface {len(surf):,})",
        f"Inlet velocity range: {meta_tr.u_inf.min():.1f} - {meta_tr.u_inf.max():.1f} m/s",
        f"Angle of attack range: {meta_tr.aoa_deg.min():.2f} - {meta_tr.aoa_deg.max():.2f} deg",
        f"Reynolds number range: {meta_tr.reynolds.min():.2e} - {meta_tr.reynolds.max():.2e}",
        f"Domain: x in [{df.x.min():.2f}, {df.x.max():.2f}], y in [{df.y.min():.2f}, {df.y.max():.2f}] (chord = 1 m)",
        f"Max local speed / free-stream speed: {speed_ratio.max():.2f} (flow accelerates over the suction side)",
        f"Max speed on the airfoil surface: {surf_speed:.2e} m/s (≈0 confirms the no-slip condition)",
        f"Pressure p/ρ range: {vol.p.min():.1f} to {vol.p.max():.1f} m²/s²",
        f"Turbulent viscosity: median {vol.nut.median():.2e}, max {vol.nut.max():.2e} (concentrated in boundary layer and wake)",
        f"Cl range: {meta_tr.cl.min():.3f} to {meta_tr.cl.max():.3f} | Cd range: {meta_tr.cd.min():.4f} to {meta_tr.cd.max():.4f}",
        f"Correlation(Cl, AoA) across sims: {meta_tr[['cl', 'aoa_deg']].corr().iloc[0, 1]:.3f}",
        "",
        "Implications for the PINN (Week 2):",
        "- Targets have very different scales (u ~ tens of m/s, p ~ hundreds-thousands, nut ~ 1e-4) -> normalise with stats.json.",
        "- Steep gradients near the surface and in the wake -> sample more collocation points there.",
        "- No-slip (u = v = 0) on the surface is a hard physical constraint -> boundary loss.",
    ]
    (out / "findings.txt").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim", type=int, default=0, help="train simulation id to plot fields for")
    p.add_argument("--data", default=str(DATA_PROCESSED), help="folder with processed .npz files")
    p.add_argument("--out", default=str(RESULTS / "week1_eda"))
    args = p.parse_args()

    out = ensure_dir(args.out)
    df, meta_tr = load_processed("train", args.data)
    _, meta_te = load_processed("test", args.data)

    print("Columns:", list(df.columns))
    df.describe().T.to_csv(out / "summary_stats.csv")
    meta_tr.to_csv(out / "simulations_train.csv", index=False)

    plot_coverage(meta_tr, meta_te, out)
    plot_distributions(df, out)
    plot_fields(df, meta_tr, args.sim, out)
    plot_cp(df, meta_tr, out)
    plot_lift_drag(meta_tr, out)
    plot_correlation(df, out)
    write_findings(df, meta_tr, meta_te, out)
    print(f"\nAll EDA outputs in {out}")


if __name__ == "__main__":
    main()
