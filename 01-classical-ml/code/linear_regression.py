"""Linear regression from scratch with NumPy.

Two ways to fit the same model:
  1. Closed form (the normal equation)
  2. Batch gradient descent on the mean squared error

Run the demo:   uv run python 01-classical-ml/code/linear_regression.py
Run the tests:  uv run pytest 01-classical-ml
"""

import numpy as np

# ---------------------------------------------------------------------------
# Model, loss and gradient
# ---------------------------------------------------------------------------


def add_bias(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones to X so the bias becomes w[0].

    X: (n_samples, n_features) -> returns (n_samples, n_features + 1)
    """
    return np.c_[np.ones(X.shape[0]), X]


def predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Predictions y_hat = Xb @ w.

    X: (n_samples, n_features), w: (n_features + 1,) -> returns (n_samples,)
    """
    return add_bias(X) @ w


def mse_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Mean squared error: (1/n) * ||Xb w - y||^2."""
    residual = predict(X, w) - y
    return float(np.mean(residual**2))


def mse_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Gradient of mse_loss with respect to w: (2/n) * Xb^T (Xb w - y).

    Returns shape (n_features + 1,). One matrix expression, no loops.
    """
    Xb = add_bias(X)
    residual = Xb @ w - y
    return (2.0 / len(y)) * Xb.T @ residual


# ---------------------------------------------------------------------------
# Two ways to fit
# ---------------------------------------------------------------------------


def fit_closed_form(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve the normal equation (Xb^T Xb) w = Xb^T y.

    np.linalg.lstsq solves the least-squares problem through an SVD instead of
    forming an explicit inverse. That is more accurate when Xb^T Xb is
    ill-conditioned (nearly collinear features), and it still returns a
    sensible minimum-norm answer when the matrix is singular.
    """
    Xb = add_bias(X)
    w, *_ = np.linalg.lstsq(Xb, y, rcond=None)
    return w


def fit_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    n_iters: int = 1000,
) -> tuple[np.ndarray, list[float]]:
    """Fit w by batch gradient descent, starting from zeros.

    Returns the final weights and the loss history: losses[i] is the loss after
    i steps, so it has n_iters + 1 entries and losses[-1] is the final loss.
    The loss is convex, so with a small enough learning rate this reaches the
    same answer as the closed form.
    """
    w = np.zeros(X.shape[1] + 1)
    losses = [mse_loss(X, y, w)]
    for _ in range(n_iters):
        w = w - lr * mse_gradient(X, y, w)
        losses.append(mse_loss(X, y, w))
    return w, losses


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_data(
    n_samples: int = 200,
    n_features: int = 1,
    noise: float = 0.5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic data y = Xb @ w_true + Gaussian noise. Returns X, y and w_true."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, size=(n_samples, n_features))
    w_true = rng.normal(0, 2, size=n_features + 1)
    y = w_true[0] + X @ w_true[1:] + rng.normal(0, noise, size=n_samples)
    return X, y, w_true


def plot_results(X, y, w_closed, w_gd, losses) -> None:
    """Left: data and both fitted lines (1 feature only). Right: loss curve."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    order = np.argsort(X[:, 0])
    ax1.scatter(X[:, 0], y, s=12, alpha=0.6, label="data")
    ax1.plot(X[order, 0], predict(X[order], w_closed), label="closed form", lw=2)
    ax1.plot(X[order, 0], predict(X[order], w_gd), "--", label="gradient descent", lw=2)
    ax1.set(xlabel="x", ylabel="y", title="Fitted lines")
    ax1.legend()
    ax2.plot(losses)
    ax2.set(xlabel="iteration", ylabel="MSE", title="Gradient descent loss", yscale="log")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    X, y, w_true = make_data()
    w_closed = fit_closed_form(X, y)
    w_gd, losses = fit_gradient_descent(X, y)
    print("true weights:      ", np.round(w_true, 3))
    print("closed form:       ", np.round(w_closed, 3))
    print("gradient descent:  ", np.round(w_gd, 3))
    print("final MSE:         ", round(mse_loss(X, y, w_gd), 4))
    plot_results(X, y, w_closed, w_gd, losses)
