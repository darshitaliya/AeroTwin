# AeroTwin: Physics-Informed Neural Networks for Airfoil Flow

A digital twin of 2D airflow around NACA airfoils, built with Physics-Informed Neural Networks (PINNs).
The goal is a model that predicts velocity and pressure fields in seconds instead of hours of CFD,
while respecting the Navier–Stokes equations.

## Project structure

```
AeroTwin/
├── src/
│   ├── utils.py            # paths, seeding, device, timer
│   ├── burgers_pinn.py     # Week 1 warm-up: PINN for 1D Burgers' equation
│   ├── download_data.py    # downloads the AirfRANS CFD dataset
│   ├── preprocess.py       # subset + clean + subsample -> data/processed/*.npz
│   └── eda.py              # exploratory data analysis plots + findings
├── data/
│   ├── raw/                # AirfRANS dataset (not in git)
│   └── processed/          # train.npz, test.npz, meta_*.csv, stats.json (not in git)
├── results/                # plots, metrics, model weights (not in git)
├── notebooks/              # optional exploration notebooks
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is optional. Everything in Week 1 runs on a laptop CPU.

## Week 1: how to run

### 1. Warm-up PINN (Burgers' equation)

```bash
python src/burgers_pinn.py                                   # full run, ~10-20 min on CPU
python src/burgers_pinn.py --adam-iters 2000 --lbfgs-iters 500   # quick test, ~2 min
```

The PINN learns `u_t + u·u_x − (0.01/π)·u_xx = 0` using **only** the equation, the initial
condition and the boundary conditions, with no solution data. It is then compared with the exact
solution (Cole–Hopf transform).

Outputs in `results/week1_burgers/`: heatmaps (exact / predicted / error), time slices,
loss curves, `metrics.json` and the trained model.

Reference result (3000 Adam + 3000 L-BFGS iterations, 5000 collocation points): **relative L2 error ≈ 1.3e-2**.
The full default run should reach a lower error.

### 2. Download the CFD data (AirfRANS)

```bash
python src/download_data.py
```

About **9 GB**. AirfRANS has 1000 RANS simulations of incompressible flow around NACA 4- and 5-digit
airfoils, with Reynolds numbers of 2–6 million and angles of attack from −5° to 15°.
Paper: Bonnet et al., *AirfRANS*, NeurIPS 2022 Datasets & Benchmarks.

### 3. Preprocess

```bash
python src/preprocess.py                   # 20 train + 5 test simulations, 20k volume points each
```

This keeps every airfoil-surface point plus a random sample of volume points, drops NaN rows,
computes the Reynolds number and the reference Cl/Cd, and saves normalisation statistics
calculated from the **training set only**.

Point columns: `x, y, uinf_x, uinf_y, sdf, nx, ny | u, v, p, nut | surface`

### 4. EDA

```bash
python src/eda.py            # add --sim 3 to plot a different simulation
```

Outputs in `results/week1_eda/`: dataset coverage, target distributions, flow fields
(full domain and zoomed in), Cp along the surface, Cl vs AoA, Cd vs Re, correlation matrix,
`summary_stats.csv` and `findings.txt`.

## Roadmap

| Week | Focus |
|------|-------|
| 1 | PINN basics (Burgers), setup, data, preprocessing, EDA |
| 2 | Data-only MLP baseline, then the AeroTwin PINN with Navier–Stokes and boundary losses |
| 3 | Tuning, then evaluation of PINN vs MLP vs CFD (field errors, Cp, Cl/Cd, generalisation, speed) |
| 4 | Streamlit digital-twin demo, report, presentation |

## References

- Raissi, Perdikaris, Karniadakis (2019). *Physics-informed neural networks*. J. Comput. Phys. 378.
- Bonnet et al. (2022). *AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions*. NeurIPS.
