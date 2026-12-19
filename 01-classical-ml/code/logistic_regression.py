"""Logistic regression with L2 regularization, from scratch with NumPy.

Binary classifier: p(y = 1 | x) = sigmoid(Xb @ w), trained by batch gradient descent on
the mean binary cross-entropy plus an L2 penalty on the weights (not on the bias).

Run the demo:    uv run python 01-classical-ml/code/logistic_regression.py
Save the figure: add --save (writes 01-classical-ml/assets/logistic-regression.png)
Run the tests:   uv run pytest 01-classical-ml
"""

import sys
from pathlib import Path

import numpy as np

FIGURE = Path(__file__).resolve().parent.parent / "assets" / "logistic-regression.png"

# ---------------------------------------------------------------------------
# Model, loss and gradient
# ---------------------------------------------------------------------------


def add_bias(X: np.ndarray) -> np.ndarray:
    """Prepend a column of ones so the bias becomes w[0]. (n, d) -> (n, d + 1)."""
    return np.c_[np.ones(X.shape[0]), X]


def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-z)), computed without overflow for large |z|.

    For z >= 0 use 1 / (1 + exp(-z)); for z < 0 use exp(z) / (1 + exp(z)). Either way the
    exponent is never positive, so exp() can't overflow.
    """
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def predict_proba(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """p(y = 1 | x) for every row of X. Returns shape (n,)."""
    return sigmoid(add_bias(X) @ w)


def predict(X: np.ndarray, w: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Hard 0/1 labels. With threshold 0.5 this is the sign of the logit Xb @ w."""
    return (predict_proba(X, w) >= threshold).astype(int)


def bce_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 0.0) -> float:
    """Mean binary cross-entropy plus (l2 / 2) * ||w[1:]||^2.

    Written with logaddexp on the logit z, because log(sigmoid(z)) = -log(1 + exp(-z)):
    this stays finite even when the predicted probability rounds to exactly 0 or 1.
    """
    z = add_bias(X) @ w
    nll = np.mean(np.logaddexp(0.0, z) - y * z)
    return float(nll + 0.5 * l2 * w[1:] @ w[1:])


def bce_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 0.0) -> np.ndarray:
    """Gradient of bce_loss: (1/n) * Xb^T (p - y) + l2 * w, with no penalty on the bias.

    Same shape as the linear regression gradient: features transposed, times the errors.
    """
    Xb = add_bias(X)
    grad = Xb.T @ (sigmoid(Xb @ w) - y) / len(y)
    grad[1:] += l2 * w[1:]
    return grad


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def fit_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 0.0,
    lr: float = 0.5,
    n_iters: int = 2000,
) -> tuple[np.ndarray, list[float], list[float]]:
    """Batch gradient descent from w = 0.

    Returns the final weights, the loss after each step (n_iters + 1 entries, starting
    with the initial loss) and the norm of the non-bias weights after each step.
    """
    w = np.zeros(X.shape[1] + 1)
    losses = [bce_loss(X, y, w, l2)]
    norms = [0.0]
    for _ in range(n_iters):
        w = w - lr * bce_gradient(X, y, w, l2)
        losses.append(bce_loss(X, y, w, l2))
        norms.append(float(np.linalg.norm(w[1:])))
    return w, losses, norms


def accuracy(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    return float(np.mean(predict(X, w) == y))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def make_blobs(
    n_per_class: int = 100, gap: float = 2.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Two 2-D Gaussian classes whose centres are `gap` apart. Large gaps are separable."""
    rng = np.random.default_rng(seed)
    X0 = rng.normal(size=(n_per_class, 2)) + [-gap / 2, 0.0]
    X1 = rng.normal(size=(n_per_class, 2)) + [gap / 2, 0.0]
    X = np.vstack([X0, X1]) @ np.array([[1.0, 0.6], [0.0, 1.0]])  # tilt the boundary
    y = np.r_[np.zeros(n_per_class), np.ones(n_per_class)]
    return X, y


def standardize(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale both sets with the training mean and standard deviation only."""
    mu, sd = X_train.mean(axis=0), X_train.std(axis=0)
    return (X_train - mu) / sd, (X_test - mu) / sd


def load_breast_cancer_split(seed: int = 0):
    """scikit-learn's breast cancer dataset (569 samples, 30 features), 75/25 split,
    standardized with training statistics. Label 1 = benign, 0 = malignant."""
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    X_tr, X_te = standardize(X_tr, X_te)
    return X_tr, X_te, y_tr.astype(float), y_te.astype(float)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def plot_results(out: Path | None = None) -> None:
    """Left: decision boundary and probability contours on overlapping blobs.
    Right: on separable blobs, the weight norm grows without bound unless L2 is used."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    X, y = make_blobs(gap=2.0)
    w, _, _ = fit_gradient_descent(X, y, l2=0.01)
    xs, ys = np.meshgrid(np.linspace(-5, 5, 300), np.linspace(-4, 4, 300))
    probs = predict_proba(np.c_[xs.ravel(), ys.ravel()], w).reshape(xs.shape)
    cs = ax1.contourf(xs, ys, probs, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.35)
    ax1.contour(xs, ys, probs, levels=[0.5], colors="k", linewidths=1.5)
    ax1.scatter(*X[y == 0].T, s=12, c="tab:blue", label="class 0")
    ax1.scatter(*X[y == 1].T, s=12, c="tab:red", label="class 1")
    fig.colorbar(cs, ax=ax1, label="p(y = 1 | x)")
    ax1.set(title="Linear boundary where p = 0.5", xlabel="x1", ylabel="x2")
    ax1.legend(fontsize=8, loc="lower right")

    X, y = make_blobs(gap=6.0)
    for l2, style in [(0.0, "-"), (0.01, "--")]:
        _, _, norms = fit_gradient_descent(X, y, l2=l2, n_iters=5000)
        ax2.plot(norms, style, label=f"L2 = {l2}")
    ax2.set(
        title="Separable data: weights grow forever without L2",
        xlabel="iteration",
        ylabel="weight norm (bias excluded)",
        xscale="log",
    )
    ax2.legend()
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=100)
    else:
        plt.show()


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = load_breast_cancer_split()
    for l2 in (0.0, 0.01, 0.1):
        w, losses, _ = fit_gradient_descent(X_tr, y_tr, l2=l2)
        print(
            f"breast cancer, L2 {l2:<5}: train acc {accuracy(X_tr, y_tr, w):.3f}, "
            f"test acc {accuracy(X_te, y_te, w):.3f}, weight norm {np.linalg.norm(w[1:]):.2f}"
        )
    plot_results(out=FIGURE if "--save" in sys.argv else None)
