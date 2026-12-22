"""Logistic regression with L2 regularization, from scratch in PyTorch.

Binary classifier: p(y = 1 | x) = sigmoid(Xb @ w), trained by batch gradient descent on the
mean binary cross-entropy plus an L2 penalty on the weights (not on the bias). The sigmoid,
the loss and the gradient are written by hand; the tests check them against PyTorch's own
functions, autograd and scikit-learn.

Run the demo:    uv run python 01-classical-ml/code/logistic_regression.py
Save the figure: add --save (writes 01-classical-ml/assets/logistic-regression.png)
Run the tests:   uv run pytest 01-classical-ml
"""

import sys
from pathlib import Path

import torch

DTYPE = torch.float64
FIGURE = Path(__file__).resolve().parent.parent / "assets" / "logistic-regression.png"

# ---------------------------------------------------------------------------
# Model, loss and gradient
# ---------------------------------------------------------------------------


def add_bias(X: torch.Tensor) -> torch.Tensor:
    """Prepend a column of ones so that the bias becomes w[0]. (n, d) -> (n, d + 1)."""
    return torch.cat([torch.ones(len(X), 1, dtype=X.dtype), X], dim=1)


def sigmoid(z: torch.Tensor) -> torch.Tensor:
    """1 / (1 + exp(-z)), computed without overflow for large |z|.

    For z >= 0 use 1 / (1 + exp(-z)); for z < 0 use exp(z) / (1 + exp(z)). Either way the
    exponent is never positive, so exp() cannot overflow.
    """
    e = torch.exp(-z.abs())
    return torch.where(z >= 0, 1 / (1 + e), e / (1 + e))


def predict_proba(X: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """p(y = 1 | x) for every row of X. Returns shape (n,)."""
    return sigmoid(add_bias(X) @ w)


def predict(X: torch.Tensor, w: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Hard 0/1 labels. With threshold 0.5 this is the sign of the score Xb @ w."""
    return (predict_proba(X, w) >= threshold).to(X.dtype)


def bce_loss(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, l2: float = 0.0) -> torch.Tensor:
    """Mean binary cross-entropy plus (l2 / 2) * ||w[1:]||^2.

    Written in terms of the score z as log(1 + exp(z)) - y * z, with logaddexp, so it stays
    finite even when the predicted probability rounds to exactly 0 or 1.
    """
    z = add_bias(X) @ w
    nll = (torch.logaddexp(torch.zeros_like(z), z) - y * z).mean()
    return nll + 0.5 * l2 * (w[1:] @ w[1:])


def bce_gradient(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, l2: float = 0.0):
    """Gradient of bce_loss, by hand: (1/n) * Xb^T (p - y) + l2 * w, with no penalty on the
    bias. The same shape as the linear regression gradient: features transposed, times the
    errors."""
    Xb = add_bias(X)
    grad = Xb.T @ (sigmoid(Xb @ w) - y) / len(y)
    grad[1:] += l2 * w[1:]
    return grad


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def fit_gradient_descent(
    X: torch.Tensor, y: torch.Tensor, l2: float = 0.0, lr: float = 0.5, n_iters: int = 2000
) -> tuple[torch.Tensor, list[float], list[float]]:
    """Batch gradient descent from w = 0.

    Returns the final weights, the loss after each step (n_iters + 1 entries, starting with
    the initial loss) and the norm of the non-bias weights after each step.
    """
    w = torch.zeros(X.shape[1] + 1, dtype=X.dtype)
    losses, norms = [bce_loss(X, y, w, l2).item()], [0.0]
    for _ in range(n_iters):
        w = w - lr * bce_gradient(X, y, w, l2)
        losses.append(bce_loss(X, y, w, l2).item())
        norms.append(w[1:].norm().item())
    return w, losses, norms


def accuracy(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> float:
    return (predict(X, w) == y).to(DTYPE).mean().item()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def make_blobs(n_per_class: int = 100, gap: float = 2.0, seed: int = 0):
    """Two 2-D Gaussian classes whose centres are `gap` apart. Large gaps are separable."""
    gen = torch.Generator().manual_seed(seed)
    shift = torch.tensor([gap / 2, 0.0], dtype=DTYPE)
    X0 = torch.randn(n_per_class, 2, generator=gen, dtype=DTYPE) - shift
    X1 = torch.randn(n_per_class, 2, generator=gen, dtype=DTYPE) + shift
    tilt = torch.tensor([[1.0, 0.6], [0.0, 1.0]], dtype=DTYPE)  # tilt the boundary
    X = torch.cat([X0, X1]) @ tilt
    y = torch.cat([torch.zeros(n_per_class, dtype=DTYPE), torch.ones(n_per_class, dtype=DTYPE)])
    return X, y


def standardize(X_train: torch.Tensor, X_test: torch.Tensor):
    """Scale both sets with the training mean and standard deviation only."""
    mu, sd = X_train.mean(dim=0), X_train.std(dim=0, correction=0)
    return (X_train - mu) / sd, (X_test - mu) / sd


def load_breast_cancer_split(seed: int = 0):
    """scikit-learn's breast cancer dataset (569 samples, 30 features), 75/25 split,
    standardized with training statistics. Label 1 = benign, 0 = malignant."""
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    X_tr, X_te, y_tr, y_te = (torch.tensor(a, dtype=DTYPE) for a in (X_tr, X_te, y_tr, y_te))
    X_tr, X_te = standardize(X_tr, X_te)
    return X_tr, X_te, y_tr, y_te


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
    xs, ys = torch.meshgrid(
        torch.linspace(-5, 5, 300, dtype=DTYPE),
        torch.linspace(-4, 4, 300, dtype=DTYPE),
        indexing="xy",
    )
    probs = predict_proba(torch.stack([xs.ravel(), ys.ravel()], dim=1), w).reshape(xs.shape)
    levels = torch.linspace(0, 1, 11)
    cs = ax1.contourf(xs, ys, probs, levels=levels, cmap="RdBu_r", alpha=0.35)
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


# ---------------------------------------------------------------------------
# Tests (collected by pytest)
# ---------------------------------------------------------------------------


def _blobs():
    return make_blobs(n_per_class=150, gap=2.0, seed=1)


def test_sigmoid_is_stable_and_matches_torch():
    z = torch.tensor([-1000.0, -5.0, 0.0, 5.0, 1000.0], dtype=DTYPE)
    s = sigmoid(z)
    assert torch.all(torch.isfinite(s))
    assert s[0] == 0.0 and s[2] == 0.5 and s[4] == 1.0
    assert torch.allclose(s, torch.sigmoid(z))


def test_loss_matches_torch_and_is_finite_for_confident_predictions():
    X, y = _blobs()
    w = torch.randn(3, generator=torch.Generator().manual_seed(0), dtype=DTYPE)
    reference = torch.nn.functional.binary_cross_entropy_with_logits(add_bias(X) @ w, y)
    assert torch.allclose(bce_loss(X, y, w), reference)
    X = torch.tensor([[1.0], [-1.0]], dtype=DTYPE)
    y = torch.tensor([0.0, 1.0], dtype=DTYPE)
    w = torch.tensor([0.0, 1000.0], dtype=DTYPE)  # very confident and wrong on both samples
    assert torch.isclose(bce_loss(X, y, w), torch.tensor(1000.0, dtype=DTYPE))


def test_hand_written_gradient_matches_autograd():
    X, y = _blobs()
    w = torch.randn(3, generator=torch.Generator().manual_seed(0), dtype=DTYPE)
    w.requires_grad_(True)
    bce_loss(X, y, w, l2=0.1).backward()
    assert torch.allclose(bce_gradient(X, y, w.detach(), l2=0.1), w.grad)


def test_matches_sklearn_with_the_same_penalty():
    # scikit-learn minimizes sum(losses) + (alpha / 2) * ||w||^2, without penalizing the bias.
    # Dividing by n gives mean loss + (alpha / (2 n)) * ||w||^2, so alpha = l2 * n.
    from sklearn.linear_model import LogisticRegression

    X, y = _blobs()
    l2 = 0.05
    w, _, _ = fit_gradient_descent(X, y, l2=l2, n_iters=5000)
    model = LogisticRegression(alpha=l2 * len(y), tol=1e-10, max_iter=10000)
    model.fit(X.numpy(), y.numpy())
    reference = torch.tensor([model.intercept_[0], *model.coef_[0]], dtype=DTYPE)
    assert torch.allclose(w, reference, atol=1e-5)


def test_learns_a_good_boundary():
    X, y = _blobs()
    w, losses, _ = fit_gradient_descent(X, y, l2=0.01)
    assert accuracy(X, y, w) > 0.8
    assert len(losses) == 2001 and losses[-1] < losses[0]


def test_l2_keeps_weights_bounded_on_separable_data():
    X, y = make_blobs(gap=6.0)
    _, _, free = fit_gradient_descent(X, y, l2=0.0, n_iters=5000)
    _, _, ridge = fit_gradient_descent(X, y, l2=0.01, n_iters=5000)
    assert free[-1] > free[1000] + 1.0  # still growing late in training
    assert abs(ridge[-1] - ridge[1000]) < 0.05  # settled


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = load_breast_cancer_split()
    for l2 in (0.0, 0.01, 0.1):
        w, losses, _ = fit_gradient_descent(X_tr, y_tr, l2=l2)
        print(
            f"breast cancer, L2 {l2:<5}: train acc {accuracy(X_tr, y_tr, w):.3f}, "
            f"test acc {accuracy(X_te, y_te, w):.3f}, weight norm {w[1:].norm():.2f}"
        )
    w, _, norms = fit_gradient_descent(X_tr, y_tr, n_iters=20000)
    print(f"weight norm without L2 after 20,000 steps: {norms[-1]:.1f}")
    plot_results(out=FIGURE if "--save" in sys.argv else None)
