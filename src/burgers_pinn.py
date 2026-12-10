"""
Week 1 warm-up: Physics-Informed Neural Network (PINN) for the 1D viscous Burgers' equation.

    PDE:   u_t + u * u_x - nu * u_xx = 0,      x in [-1, 1], t in [0, 1]
    IC:    u(0, x)  = -sin(pi * x)
    BC:    u(t, -1) = u(t, 1) = 0
    nu  =  0.01 / pi

The network u_theta(t, x) is trained with NO solution data, only:
    1. Physics loss  : PDE residual at random "collocation" points
    2. IC loss       : match the initial condition
    3. BC loss       : match the boundary conditions

The result is checked against the exact solution (Cole-Hopf transform),
so we can measure how accurate the PINN is.

Run:
    python src/burgers_pinn.py                      # full run (~10-20 min on CPU)
    python src/burgers_pinn.py --adam-iters 2000 --lbfgs-iters 500   # quick test
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from utils import RESULTS, Timer, ensure_dir, get_device, set_seed

NU = 0.01 / np.pi


# --------------------------------------------------------------------------
# 1. Exact solution (used ONLY for evaluation, never for training)
# --------------------------------------------------------------------------
def burgers_exact(x: np.ndarray, t: np.ndarray, nu: float = NU, n_quad: int = 200) -> np.ndarray:
    """
    Exact solution via the Cole-Hopf transform, integrated with Gauss-Hermite quadrature:

        u(x,t) = - ∫ sin(pi(x-η)) f(x-η) e^{-η²/4νt} dη / ∫ f(x-η) e^{-η²/4νt} dη
        f(y)   = exp(-cos(pi y) / (2 pi nu))

    x, t: arrays of the same shape.
    """
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    u = np.empty_like(x)

    z, w = np.polynomial.hermite.hermgauss(n_quad)  # nodes/weights for ∫ e^{-z²} g(z) dz

    t0 = t <= 0
    u[t0] = -np.sin(np.pi * x[t0])

    xt, tt = x[~t0].reshape(-1, 1), t[~t0].reshape(-1, 1)
    y = xt - np.sqrt(4 * nu * tt) * z.reshape(1, -1)          # y = x - η
    log_f = -np.cos(np.pi * y) / (2 * np.pi * nu)
    log_f -= log_f.max(axis=1, keepdims=True)                 # numerical stability
    weights = w.reshape(1, -1) * np.exp(log_f)
    u[~t0] = -(weights * np.sin(np.pi * y)).sum(1) / weights.sum(1)
    return u


# --------------------------------------------------------------------------
# 2. The neural network
# --------------------------------------------------------------------------
class MLP(nn.Module):
    """Fully connected net: (t, x) -> u.  tanh is smooth, so second derivatives exist."""

    def __init__(self, in_dim=2, out_dim=1, width=20, depth=8,
                 lb=(0.0, -1.0), ub=(1.0, 1.0)):
        super().__init__()
        # Inputs are scaled to [-1, 1] inside the model
        self.register_buffer("lb", torch.tensor(lb, dtype=torch.float32))
        self.register_buffer("ub", torch.tensor(ub, dtype=torch.float32))

        layers, d = [], in_dim
        for _ in range(depth):
            lin = nn.Linear(d, width)
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers += [lin, nn.Tanh()]
            d = width
        out = nn.Linear(d, out_dim)
        nn.init.xavier_normal_(out.weight)
        nn.init.zeros_(out.bias)
        layers.append(out)
        self.net = nn.Sequential(*layers)

    def forward(self, tx):
        tx = 2.0 * (tx - self.lb) / (self.ub - self.lb) - 1.0
        return self.net(tx)


# --------------------------------------------------------------------------
# 3. Physics: PDE residual using automatic differentiation
# --------------------------------------------------------------------------
def grad(out, inp):
    return torch.autograd.grad(out, inp, grad_outputs=torch.ones_like(out), create_graph=True)[0]


def pde_residual(model, t, x, nu=NU):
    """r = u_t + u u_x - nu u_xx  (should be 0 everywhere)."""
    u = model(torch.cat([t, x], dim=1))
    u_t = grad(u, t)
    u_x = grad(u, x)
    u_xx = grad(u_x, x)
    return u_t + u * u_x - nu * u_xx


# --------------------------------------------------------------------------
# 4. Training points
# --------------------------------------------------------------------------
def make_training_points(n_f: int, n_ic: int, n_bc: int, device):
    rng = np.random.default_rng(0)

    # Collocation points inside the domain (Latin-hypercube-like uniform sampling)
    t_f = rng.uniform(0, 1, (n_f, 1))
    x_f = rng.uniform(-1, 1, (n_f, 1))

    # Initial condition t = 0
    x_ic = rng.uniform(-1, 1, (n_ic, 1))
    t_ic = np.zeros_like(x_ic)
    u_ic = -np.sin(np.pi * x_ic)

    # Boundary conditions x = ±1
    t_bc = rng.uniform(0, 1, (n_bc, 1))
    x_bc = np.where(rng.random((n_bc, 1)) < 0.5, -1.0, 1.0)
    u_bc = np.zeros_like(t_bc)

    to_t = lambda a, req=False: torch.tensor(a, dtype=torch.float32, device=device, requires_grad=req)
    return {
        "t_f": to_t(t_f, True), "x_f": to_t(x_f, True),
        "tx_ic": to_t(np.hstack([t_ic, x_ic])), "u_ic": to_t(u_ic),
        "tx_bc": to_t(np.hstack([t_bc, x_bc])), "u_bc": to_t(u_bc),
    }


def compute_losses(model, pts, w_pde=1.0, w_ic=1.0, w_bc=1.0):
    loss_pde = pde_residual(model, pts["t_f"], pts["x_f"]).pow(2).mean()
    loss_ic = (model(pts["tx_ic"]) - pts["u_ic"]).pow(2).mean()
    loss_bc = (model(pts["tx_bc"]) - pts["u_bc"]).pow(2).mean()
    total = w_pde * loss_pde + w_ic * loss_ic + w_bc * loss_bc
    return total, {"pde": loss_pde.item(), "ic": loss_ic.item(), "bc": loss_bc.item(), "total": total.item()}


# --------------------------------------------------------------------------
# 5. Evaluation
# --------------------------------------------------------------------------
def evaluate(model, device, nt=101, nx=256):
    t = np.linspace(0, 1, nt)
    x = np.linspace(-1, 1, nx)
    T, X = np.meshgrid(t, x, indexing="ij")
    u_exact = burgers_exact(X, T)
    with torch.no_grad():
        tx = torch.tensor(np.stack([T.ravel(), X.ravel()], 1), dtype=torch.float32, device=device)
        u_pred = model(tx).cpu().numpy().reshape(T.shape)
    rel_l2 = np.linalg.norm(u_pred - u_exact) / np.linalg.norm(u_exact)
    mse = np.mean((u_pred - u_exact) ** 2)
    max_err = np.abs(u_pred - u_exact).max()
    return T, X, u_exact, u_pred, {"rel_l2": float(rel_l2), "mse": float(mse), "max_abs_err": float(max_err)}


def plot_results(T, X, u_exact, u_pred, history, out_dir):
    # (a) Exact vs predicted vs error heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, data, title, cmap in zip(
        axes,
        [u_exact, u_pred, np.abs(u_pred - u_exact)],
        ["Exact u(t, x)", "PINN prediction", "|Error|"],
        ["RdBu_r", "RdBu_r", "magma"],
    ):
        im = ax.pcolormesh(T, X, data, cmap=cmap, shading="auto")
        ax.set_xlabel("t"); ax.set_ylabel("x"); ax.set_title(title)
        fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(out_dir / "burgers_heatmaps.png", dpi=150); plt.close(fig)

    # (b) Time slices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, ts in zip(axes, [0.25, 0.5, 0.75]):
        i = np.argmin(np.abs(T[:, 0] - ts))
        ax.plot(X[i], u_exact[i], "b-", lw=2, label="Exact")
        ax.plot(X[i], u_pred[i], "r--", lw=2, label="PINN")
        ax.set_title(f"t = {T[i, 0]:.2f}"); ax.set_xlabel("x"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("u"); axes[0].legend()
    fig.tight_layout(); fig.savefig(out_dir / "burgers_slices.png", dpi=150); plt.close(fig)

    # (c) Loss curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for key in ["total", "pde", "ic", "bc"]:
        ax.semilogy([h[key] for h in history], label=key)
    ax.set_xlabel("iteration"); ax.set_ylabel("loss"); ax.set_title("Training loss")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(out_dir / "burgers_loss.png", dpi=150); plt.close(fig)


# --------------------------------------------------------------------------
# 6. Main training loop: Adam first (robust), then L-BFGS (precise)
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-f", type=int, default=10000, help="collocation points")
    p.add_argument("--n-ic", type=int, default=200)
    p.add_argument("--n-bc", type=int, default=200)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--adam-iters", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lbfgs-iters", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    out_dir = ensure_dir(RESULTS / "week1_burgers")
    print(f"Device: {device}")

    model = MLP(width=args.width, depth=args.depth).to(device)
    pts = make_training_points(args.n_f, args.n_ic, args.n_bc, device)
    history = []

    with Timer("Adam"):
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2000, gamma=0.5)
        for it in range(1, args.adam_iters + 1):
            opt.zero_grad()
            loss, parts = compute_losses(model, pts)
            loss.backward()
            opt.step(); sched.step()
            history.append(parts)
            if it % 500 == 0 or it == 1:
                print(f"Adam {it:6d} | total {parts['total']:.3e} | pde {parts['pde']:.3e} "
                      f"| ic {parts['ic']:.3e} | bc {parts['bc']:.3e}")

    if args.lbfgs_iters > 0:
        with Timer("L-BFGS"):
            lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=args.lbfgs_iters,
                                      tolerance_grad=1e-9, tolerance_change=1e-12,
                                      history_size=50, line_search_fn="strong_wolfe")

            def closure():
                lbfgs.zero_grad()
                loss, parts = compute_losses(model, pts)
                loss.backward()
                history.append(parts)
                if len(history) % 500 == 0:
                    print(f"L-BFGS step {len(history) - args.adam_iters:6d} | total {parts['total']:.3e}")
                return loss

            lbfgs.step(closure)

    T, X, u_exact, u_pred, metrics = evaluate(model, device)
    metrics["final_loss"] = history[-1]
    print("\nEvaluation vs exact solution:")
    print(f"  Relative L2 error : {metrics['rel_l2']:.3e}")
    print(f"  MSE               : {metrics['mse']:.3e}")
    print(f"  Max abs error     : {metrics['max_abs_err']:.3e}")

    plot_results(T, X, u_exact, u_pred, history, out_dir)
    torch.save(model.state_dict(), out_dir / "burgers_pinn.pt")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"args": vars(args), "metrics": metrics}, f, indent=2)
    print(f"\nSaved plots, model and metrics to {out_dir}")


if __name__ == "__main__":
    main()
