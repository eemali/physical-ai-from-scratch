"""Linear regression from scratch in PyTorch.

Two ways to fit the same model:
  1. Closed form (the normal equations), solved with torch.linalg.lstsq
  2. Batch gradient descent on the mean squared error, with the gradient written by hand

The tests check the closed form against scikit-learn and the hand-written gradient against
autograd.

Run the demo:    uv run python 01-classical-ml/code/linear_regression.py
Save the figure: add --save (writes 01-classical-ml/assets/linear-regression-fit.png)
Run the tests:   uv run pytest 01-classical-ml
"""

import sys
from pathlib import Path

import torch

DTYPE = torch.float64
FIGURE = Path(__file__).resolve().parent.parent / "assets" / "linear-regression-fit.png"

# ---------------------------------------------------------------------------
# Model, loss and gradient
# ---------------------------------------------------------------------------


def add_bias(X: torch.Tensor) -> torch.Tensor:
    """Prepend a column of ones to X so that the bias becomes w[0].

    X: (n_samples, n_features) -> returns (n_samples, n_features + 1)
    """
    return torch.cat([torch.ones(len(X), 1, dtype=X.dtype), X], dim=1)


def predict(X: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Predictions y_hat = Xb @ w. X: (n_samples, n_features), w: (n_features + 1,)."""
    return add_bias(X) @ w


def mse_loss(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Mean squared error: (1/n) * ||Xb w - y||^2."""
    return ((predict(X, w) - y) ** 2).mean()


def mse_gradient(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Gradient of mse_loss with respect to w, by hand: (2/n) * Xb^T (Xb w - y)."""
    Xb = add_bias(X)
    residual = Xb @ w - y  # prediction error
    return (2.0 / len(y)) * Xb.T @ residual  # features transposed, times the residuals


# ---------------------------------------------------------------------------
# Two ways to fit
# ---------------------------------------------------------------------------


def fit_closed_form(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Solve the least-squares problem from Xb itself, without forming (Xb^T Xb)^-1.

    torch.linalg.lstsq uses a QR-based solver, which is more accurate than inverting
    Xb^T Xb when features are nearly collinear, and still returns an answer when that
    matrix is singular.
    """
    return torch.linalg.lstsq(add_bias(X), y.unsqueeze(1)).solution.squeeze(1)


def fit_gradient_descent(
    X: torch.Tensor, y: torch.Tensor, lr: float = 0.1, n_iters: int = 1000
) -> tuple[torch.Tensor, list[float]]:
    """Fit w by batch gradient descent, starting from zeros.

    Returns the final weights and the loss history: losses[i] is the loss after i steps,
    so it has n_iters + 1 entries. The loss is convex, so with a small enough learning rate
    this reaches the same answer as the closed form.
    """
    w = torch.zeros(X.shape[1] + 1, dtype=X.dtype)
    losses = [mse_loss(X, y, w).item()]
    for _ in range(n_iters):
        w = w - lr * mse_gradient(X, y, w)
        losses.append(mse_loss(X, y, w).item())
    return w, losses


# ---------------------------------------------------------------------------
# Data and figure
# ---------------------------------------------------------------------------


def make_data(
    n_samples: int = 200, n_features: int = 1, noise: float = 0.5, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthetic data y = Xb @ w_true + Gaussian noise. Returns X, y and w_true."""
    gen = torch.Generator().manual_seed(seed)
    X = 6 * torch.rand(n_samples, n_features, generator=gen, dtype=DTYPE) - 3
    w_true = 2 * torch.randn(n_features + 1, generator=gen, dtype=DTYPE)
    y = predict(X, w_true) + noise * torch.randn(n_samples, generator=gen, dtype=DTYPE)
    return X, y, w_true


def plot_results(X, y, w_closed, w_gd, losses, out: Path | None = None) -> None:
    """Left: data and both fitted lines (one feature only). Right: the first 60 losses."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    order = torch.argsort(X[:, 0])
    ax1.scatter(X[:, 0], y, s=12, alpha=0.6, label="data")
    ax1.plot(X[order, 0], predict(X[order], w_closed), label="closed form", lw=2)
    ax1.plot(X[order, 0], predict(X[order], w_gd), "--", label="gradient descent", lw=2)
    ax1.set(xlabel="x", ylabel="y", title="Both methods find the same line")
    ax1.legend()
    ax2.plot(losses[:60])
    ax2.axhline(mse_loss(X, y, w_closed).item(), ls=":", c="gray", label="closed-form MSE")
    ax2.set(
        xlabel="iteration",
        ylabel="MSE (log scale)",
        title="Gradient descent converges in about 20 steps",
        yscale="log",
    )
    ax2.legend()
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=100)
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Tests (collected by pytest)
# ---------------------------------------------------------------------------


def _test_data():
    X, y, _ = make_data(n_samples=300, n_features=3, seed=42)
    return X, y


def _sklearn_weights(X, y):
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit(X.numpy(), y.numpy())
    return torch.tensor([model.intercept_, *model.coef_], dtype=DTYPE)


def test_add_bias_shape_and_ones():
    X, _ = _test_data()
    Xb = add_bias(X)
    assert Xb.shape == (X.shape[0], X.shape[1] + 1)
    assert torch.all(Xb[:, 0] == 1)


def test_mse_loss_is_zero_for_a_perfect_fit():
    X = torch.tensor([[1.0], [2.0], [3.0]], dtype=DTYPE)
    y = 2.0 + 3.0 * X[:, 0]
    assert mse_loss(X, y, torch.tensor([2.0, 3.0], dtype=DTYPE)).item() == 0.0


def test_hand_written_gradient_matches_autograd():
    X, y = _test_data()
    w = torch.randn(X.shape[1] + 1, generator=torch.Generator().manual_seed(0), dtype=DTYPE)
    w.requires_grad_(True)
    mse_loss(X, y, w).backward()
    assert torch.allclose(mse_gradient(X, y, w.detach()), w.grad)


def test_closed_form_matches_sklearn():
    X, y = _test_data()
    assert torch.allclose(fit_closed_form(X, y), _sklearn_weights(X, y), atol=1e-6)


def test_gradient_descent_converges_to_the_closed_form():
    X, y = _test_data()
    w, losses = fit_gradient_descent(X, y, lr=0.05, n_iters=3000)
    assert torch.allclose(w, fit_closed_form(X, y), atol=1e-3)
    assert len(losses) == 3001
    assert losses[-1] < losses[0]


if __name__ == "__main__":
    X, y, w_true = make_data()
    w_closed = fit_closed_form(X, y)
    w_gd, losses = fit_gradient_descent(X, y)
    best = mse_loss(X, y, w_closed).item()
    print("true weights:     ", [round(v, 3) for v in w_true.tolist()])
    print("closed form:      ", [round(v, 3) for v in w_closed.tolist()])
    print("gradient descent: ", [round(v, 3) for v in w_gd.tolist()])
    print("closed-form MSE:  ", round(best, 3))
    print("steps to within 0.1% of it:", next(i for i, v in enumerate(losses) if v <= 1.001 * best))
    plot_results(X, y, w_closed, w_gd, losses, out=FIGURE if "--save" in sys.argv else None)
