"""Gradient descent, momentum and Adam from scratch in PyTorch, compared on an ill-conditioned
quadratic.

The test problem is f(w) = 0.5 * w^T A w with A = diag(1, 25): a long, narrow valley whose
curvature differs 25x between the two directions (condition number 25). Gradients come from
autograd; the update rules are written out by hand.

Run the demo:     uv run python 00-math/code/optimizers.py
Save the figures: add --save (writes 00-math/assets/optimizers-quadratic.png and lr-schedules.png)
Run the tests:    uv run pytest 00-math
"""

import math
import sys
from collections.abc import Callable
from pathlib import Path

import torch

DTYPE = torch.float64  # double precision, so the step counts match the note

ASSETS = Path(__file__).resolve().parent.parent / "assets"
FIGURE = ASSETS / "optimizers-quadratic.png"
SCHEDULE_FIGURE = ASSETS / "lr-schedules.png"

Loss = Callable[[torch.Tensor], torch.Tensor]


def gradient(loss_fn: Loss, w: torch.Tensor) -> torch.Tensor:
    """Gradient of a scalar loss at w, computed by autograd."""
    w = w.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(loss_fn(w), w)
    return g


# ---------------------------------------------------------------------------
# Optimizers: each returns the path of iterates, shape (n_steps + 1, d)
# ---------------------------------------------------------------------------


def gradient_descent(loss_fn: Loss, w0: torch.Tensor, lr: float, n_steps: int) -> torch.Tensor:
    """Plain gradient descent: w <- w - lr * g."""
    w = w0.clone()
    path = [w]
    for _ in range(n_steps):
        w = w - lr * gradient(loss_fn, w)
        path.append(w)
    return torch.stack(path)


def momentum(loss_fn: Loss, w0: torch.Tensor, lr: float, beta: float, n_steps: int) -> torch.Tensor:
    """Heavy-ball momentum: v <- beta * v + g, then w <- w - lr * v.

    The velocity v is a running sum of past gradients. Components that keep the same sign
    (along the valley floor) build up; components that flip sign (across the valley) cancel.
    """
    w, v = w0.clone(), torch.zeros_like(w0)
    path = [w]
    for _ in range(n_steps):
        v = beta * v + gradient(loss_fn, w)
        w = w - lr * v
        path.append(w)
    return torch.stack(path)


def adam(
    loss_fn: Loss,
    w0: torch.Tensor,
    lr: float,
    n_steps: int,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Adam: a running average of the gradient (m), scaled by the root of a running average of
    its square (s), with both averages corrected for starting at zero."""
    w, m, s = w0.clone(), torch.zeros_like(w0), torch.zeros_like(w0)
    path = [w]
    for t in range(1, n_steps + 1):
        g = gradient(loss_fn, w)
        m = beta1 * m + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * g**2
        m_hat, s_hat = m / (1 - beta1**t), s / (1 - beta2**t)
        w = w - lr * m_hat / (s_hat.sqrt() + eps)
        path.append(w)
    return torch.stack(path)


# ---------------------------------------------------------------------------
# Learning-rate schedules
# ---------------------------------------------------------------------------


def warmup_cosine_lr(
    step: int, total_steps: int, warmup_steps: int, lr_max: float, lr_min: float = 0.0
) -> float:
    """Learning rate with linear warmup to lr_max, then cosine decay to lr_min."""
    if step < warmup_steps:
        return lr_max * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * min(progress, 1.0)))


def step_decay_lr(step: int, total_steps: int, lr_max: float) -> float:
    """Learning rate divided by 10 at 50% and again at 75% of training."""
    n_drops = int(step >= total_steps // 2) + int(step >= 3 * total_steps // 4)
    return lr_max * 0.1**n_drops


# ---------------------------------------------------------------------------
# Test problem and helpers
# ---------------------------------------------------------------------------

A = torch.diag(torch.tensor([1.0, 25.0], dtype=DTYPE))
W0 = torch.tensor([-4.0, 2.0], dtype=DTYPE)


def quadratic_loss(w: torch.Tensor) -> torch.Tensor:
    """f(w) = 0.5 * w^T A w, for one point or a batch of points (last dimension = 2)."""
    return 0.5 * torch.einsum("...i,ij,...j->...", w, A, w)


def steps_to_reach(path: torch.Tensor, tol: float) -> int | None:
    """First iteration whose loss is below tol, or None if it never gets there."""
    hits = torch.nonzero(quadratic_loss(path) < tol)
    return int(hits[0]) if len(hits) else None


def run_comparison(n_steps: int = 200) -> dict[str, torch.Tensor]:
    """The three runs shown in the note, with the settings used there."""
    return {
        "Gradient descent (lr 0.07)": gradient_descent(quadratic_loss, W0, 0.07, n_steps),
        "Momentum (lr 0.07, beta 0.5)": momentum(quadratic_loss, W0, 0.07, 0.5, n_steps),
        "Adam (lr 0.1)": adam(quadratic_loss, W0, 0.1, n_steps),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_comparison(paths: dict[str, torch.Tensor], out: Path | None = None) -> None:
    """Left: paths on the loss contours. Right: loss per iteration. Saves to `out` if given."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    xs, ys = torch.meshgrid(
        torch.linspace(-4.5, 1.0, 300, dtype=DTYPE),
        torch.linspace(-2.5, 2.5, 300, dtype=DTYPE),
        indexing="xy",
    )
    zs = quadratic_loss(torch.stack([xs, ys], dim=-1))
    ax1.contour(xs, ys, zs, levels=torch.logspace(-2, 2, 14), colors="lightgray", linewidths=0.8)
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


def plot_schedules(out: Path | None = None, total_steps: int = 1000, lr_max: float = 1e-3) -> None:
    """Learning rate per step for the schedules in the note. Saves to `out` if given."""
    import matplotlib.pyplot as plt

    steps = range(total_steps)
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
# Tests (collected by pytest)
# ---------------------------------------------------------------------------


def test_autograd_gradient_matches_the_formula():
    assert torch.allclose(gradient(quadratic_loss, W0), A @ W0)


def test_paths_have_one_row_per_step():
    for path in run_comparison(n_steps=10).values():
        assert path.shape == (11, 2)
        assert torch.equal(path[0], W0)


def test_update_rules_match_torch_optim():
    """Each hand-written optimizer takes the same steps as its torch.optim counterpart."""
    cases = [
        (lambda: gradient_descent(quadratic_loss, W0, 0.07, 20), torch.optim.SGD, {"lr": 0.07}),
        (
            lambda: momentum(quadratic_loss, W0, 0.07, 0.5, 20),
            torch.optim.SGD,
            {"lr": 0.07, "momentum": 0.5},
        ),
        (lambda: adam(quadratic_loss, W0, 0.1, 20), torch.optim.Adam, {"lr": 0.1}),
    ]
    for run, optimizer_class, settings in cases:
        w = W0.clone().requires_grad_(True)
        optimizer = optimizer_class([w], **settings)
        for _ in range(20):
            optimizer.zero_grad()
            quadratic_loss(w).backward()
            optimizer.step()
        assert torch.allclose(run()[-1], w.detach())


def test_gradient_descent_is_stable_only_below_two_over_lambda_max():
    lambda_max = 25.0
    stable = gradient_descent(quadratic_loss, W0, 0.99 * 2 / lambda_max, 2000)
    unstable = gradient_descent(quadratic_loss, W0, 1.01 * 2 / lambda_max, 2000)
    assert quadratic_loss(stable[-1]) < 1e-6
    assert quadratic_loss(unstable[-1]) > quadratic_loss(W0)


def test_momentum_beats_gradient_descent_on_an_ill_conditioned_valley():
    paths = run_comparison(n_steps=300)
    gd_steps = steps_to_reach(paths["Gradient descent (lr 0.07)"], 1e-6)
    mom_steps = steps_to_reach(paths["Momentum (lr 0.07, beta 0.5)"], 1e-6)
    assert mom_steps is not None and gd_steps is not None
    assert mom_steps < gd_steps / 2


def test_adam_first_step_is_lr_in_every_coordinate():
    # Bias correction makes m_hat = g and s_hat = g^2 at t = 1, so the step is lr * sign(g).
    path = adam(quadratic_loss, W0, lr=0.1, n_steps=1)
    assert torch.allclose((path[1] - path[0]).abs(), torch.full((2,), 0.1, dtype=DTYPE), atol=1e-6)


def test_adam_converges():
    assert quadratic_loss(adam(quadratic_loss, W0, lr=0.1, n_steps=300)[-1]) < 1e-6


def test_warmup_cosine_schedule():
    lrs = [warmup_cosine_lr(s, 100, 10, lr_max=1e-3) for s in range(100)]
    assert math.isclose(lrs[0], 1e-4)
    assert math.isclose(lrs[9], 1e-3)
    assert all(a <= b for a, b in zip(lrs[:9], lrs[1:10], strict=True))  # warmup rises
    assert all(a >= b for a, b in zip(lrs[9:-1], lrs[10:], strict=True))  # cosine falls
    assert math.isclose(warmup_cosine_lr(100, 100, 10, lr_max=1e-3), 0.0, abs_tol=1e-12)


def test_step_decay_schedule():
    assert math.isclose(step_decay_lr(0, 100, 1.0), 1.0)
    assert math.isclose(step_decay_lr(50, 100, 1.0), 0.1)
    assert math.isclose(step_decay_lr(75, 100, 1.0), 0.01)


if __name__ == "__main__":
    paths = run_comparison()
    for name, path in paths.items():
        print(f"{name:30s} steps to loss < 1e-6: {steps_to_reach(path, 1e-6)}")
    for lr in (0.079, 0.081):
        final = quadratic_loss(gradient_descent(quadratic_loss, W0, lr, 500)[-1])
        print(f"Gradient descent lr {lr}: loss after 500 steps = {final:.2e}")
    plot_comparison(paths, out=FIGURE if "--save" in sys.argv else None)
    plot_schedules(out=SCHEDULE_FIGURE if "--save" in sys.argv else None)
