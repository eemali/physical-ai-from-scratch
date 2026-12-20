"""Gradient descent, momentum and Adam from scratch, compared on an ill-conditioned quadratic.

The test problem is f(w) = 0.5 * w^T A w with A = diag(1, 25): a long, narrow valley whose
curvature differs 25x between the two directions (condition number 25).

Run the demo:   uv run python 00-math/code/optimizers.py
Save the figures: add --save (writes 00-math/assets/optimizers-quadratic.png and lr-schedules.png)
Run the tests:  uv run pytest 00-math
"""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

FIGURE = Path(__file__).resolve().parent.parent / "assets" / "optimizers-quadratic.png"
SCHEDULE_FIGURE = Path(__file__).resolve().parent.parent / "assets" / "lr-schedules.png"

Grad = Callable[[np.ndarray], np.ndarray]

# ---------------------------------------------------------------------------
# Optimizers: each returns the path of iterates, shape (n_steps + 1, d)
# ---------------------------------------------------------------------------


def gradient_descent(grad: Grad, w0: np.ndarray, lr: float, n_steps: int) -> np.ndarray:
    """Plain gradient descent: w <- w - lr * g."""
    w = w0.astype(float).copy()
    path = [w.copy()]
    for _ in range(n_steps):
        w = w - lr * grad(w)
        path.append(w.copy())
    return np.array(path)


def momentum(grad: Grad, w0: np.ndarray, lr: float, beta: float, n_steps: int) -> np.ndarray:
    """Heavy-ball momentum: v <- beta * v + g, then w <- w - lr * v.

    The velocity v is a running sum of past gradients. Components that keep the same sign
    (along the valley floor) build up; components that flip sign (across the valley) cancel.
    """
    w = w0.astype(float).copy()
    v = np.zeros_like(w)
    path = [w.copy()]
    for _ in range(n_steps):
        v = beta * v + grad(w)
        w = w - lr * v
        path.append(w.copy())
    return np.array(path)


def adam(
    grad: Grad,
    w0: np.ndarray,
    lr: float,
    n_steps: int,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> np.ndarray:
    """Adam: momentum on the gradient (m) plus a per-parameter scale from its square (s).

    Both averages start at zero, so they are biased towards zero early on. Dividing by
    (1 - beta^t) corrects that, which makes the very first step about lr in each coordinate.
    """
    w = w0.astype(float).copy()
    m = np.zeros_like(w)
    s = np.zeros_like(w)
    path = [w.copy()]
    for t in range(1, n_steps + 1):
        g = grad(w)
        m = beta1 * m + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**t)
        s_hat = s / (1 - beta2**t)
        w = w - lr * m_hat / (np.sqrt(s_hat) + eps)
        path.append(w.copy())
    return np.array(path)


def warmup_cosine_lr(
    step: int, total_steps: int, warmup_steps: int, lr_max: float, lr_min: float = 0.0
) -> float:
    """Learning rate with linear warmup to lr_max, then cosine decay to lr_min."""
    if step < warmup_steps:
        return lr_max * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + np.cos(np.pi * min(progress, 1.0)))


def step_decay_lr(step: int, total_steps: int, lr_max: float) -> float:
    """Learning rate divided by 10 at 50% and again at 75% of training."""
    n_drops = int(step >= total_steps // 2) + int(step >= 3 * total_steps // 4)
    return lr_max * 0.1**n_drops


def plot_schedules(out: Path | None = None, total_steps: int = 1000, lr_max: float = 1e-3) -> None:
    """Learning rate per step for the schedules in the note. Saves to `out` if given."""
    import matplotlib.pyplot as plt

    steps = np.arange(total_steps)
    schedules = {
        "Constant": [lr_max] * total_steps,
        "Step decay (divide by 10 at 50% and 75%)": [
            step_decay_lr(s, total_steps, lr_max) for s in steps
        ],
        "Cosine decay": [warmup_cosine_lr(s, total_steps, 0, lr_max) for s in steps],
        "Linear warmup (10%), then cosine decay": [
            warmup_cosine_lr(s, total_steps, total_steps // 10, lr_max) for s in steps
        ],
    }
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (name, lrs), style in zip(schedules.items(), ["--", "-", "-", "-"], strict=True):
        ax.plot(steps, lrs, style, lw=1.6, label=name)
    ax.set(title="Learning-rate schedules", xlabel="training step", ylabel="learning rate")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=110)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Test problem and helpers
# ---------------------------------------------------------------------------

A = np.diag([1.0, 25.0])
W0 = np.array([-4.0, 2.0])


def quadratic_loss(w: np.ndarray) -> float:
    """f(w) = 0.5 * w^T A w. Works on a single point or a path of points (last axis = 2)."""
    return 0.5 * np.einsum("...i,ij,...j->...", w, A, w)


def quadratic_grad(w: np.ndarray) -> np.ndarray:
    return A @ w


def steps_to_reach(path: np.ndarray, tol: float) -> int | None:
    """First iteration whose loss is below tol, or None if it never gets there."""
    losses = quadratic_loss(path)
    hits = np.flatnonzero(losses < tol)
    return int(hits[0]) if hits.size else None


def run_comparison(n_steps: int = 200) -> dict[str, np.ndarray]:
    """The three runs shown in the note, with the settings used there."""
    return {
        "Gradient descent (lr 0.07)": gradient_descent(quadratic_grad, W0, 0.07, n_steps),
        "Momentum (lr 0.07, beta 0.5)": momentum(quadratic_grad, W0, 0.07, 0.5, n_steps),
        "Adam (lr 0.1)": adam(quadratic_grad, W0, 0.1, n_steps),
    }


def plot_comparison(paths: dict[str, np.ndarray], out: Path | None = None) -> None:
    """Left: paths on the loss contours. Right: loss per iteration. Saves to `out` if given."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    xs, ys = np.meshgrid(np.linspace(-4.5, 1.0, 300), np.linspace(-2.5, 2.5, 300))
    zs = quadratic_loss(np.stack([xs, ys], axis=-1))
    ax1.contour(xs, ys, zs, levels=np.logspace(-2, 2, 14), colors="lightgray", linewidths=0.8)
    for name, path in paths.items():
        ax1.plot(path[:60, 0], path[:60, 1], marker="o", markersize=2.5, lw=1.2, label=name)
        ax2.plot(quadratic_loss(path), label=name)
    ax1.plot(0, 0, "k*", markersize=10)
    ax1.set(
        title="First 60 steps on the loss contours",
        xlabel="w1 (flat direction)",
        ylabel="w2 (steep direction)",
    )
    ax1.legend(fontsize=8, loc="lower right")
    ax2.set(
        title="Loss per iteration",
        xlabel="iteration",
        ylabel="loss (log scale)",
        yscale="log",
        ylim=(1e-12, 1e3),
    )
    ax2.axhline(1e-6, ls=":", c="gray")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=110)
    else:
        plt.show()


if __name__ == "__main__":
    paths = run_comparison()
    for name, path in paths.items():
        print(f"{name:30s} steps to loss < 1e-6: {steps_to_reach(path, 1e-6)}")
    for lr in (0.079, 0.081):
        final = quadratic_loss(gradient_descent(quadratic_grad, W0, lr, 500)[-1])
        print(f"Gradient descent lr {lr}: loss after 500 steps = {final:.2e}")
    plot_comparison(paths, out=FIGURE if "--save" in sys.argv else None)
    plot_schedules(out=SCHEDULE_FIGURE if "--save" in sys.argv else None)
