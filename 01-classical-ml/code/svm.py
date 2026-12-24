"""Support vector machines, from scratch in PyTorch.

A linear soft-margin SVM trained by subgradient descent on the hinge loss, with the
subgradient written by hand, and a kernel SVM trained in its kernelized form
f(x) = sum_j beta_j k(x_j, x) + b. Labels are -1 and +1. The tests compare both with
scikit-learn.

Run the demo:    uv run python 01-classical-ml/code/svm.py
Save figures:    add --save (writes svm-losses.png, svm-max-margin.png, svm-margin.png and
                 svm-rbf.png to 01-classical-ml/assets/)
Run the tests:   uv run pytest 01-classical-ml
"""

import math
import sys
from pathlib import Path

import torch

DTYPE = torch.float64
ASSETS = Path(__file__).resolve().parent.parent / "assets"

# ---------------------------------------------------------------------------
# Linear SVM
# ---------------------------------------------------------------------------


def svm_objective(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor, C: float):
    """Soft-margin objective: (1/2) ||w||^2 + C * sum_i max(0, 1 - y_i (w^T x_i + b))."""
    margins = y * (X @ w + b)
    return 0.5 * (w @ w) + C * torch.clamp(1 - margins, min=0).sum()


def svm_subgradient(X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor, C: float):
    """Subgradient of svm_objective, by hand. Only samples inside the margin (y f < 1)
    contribute: d/dw = w - C * sum y_i x_i and d/db = -C * sum y_i, over those samples."""
    inside = (y * (X @ w + b) < 1).to(X.dtype)
    grad_w = w - C * (inside * y) @ X
    grad_b = -C * (inside * y).sum()
    return grad_w, grad_b


def fit_linear_svm(X: torch.Tensor, y: torch.Tensor, C: float = 1.0, n_iters: int = 20000):
    """Subgradient descent with a step size 1 / (C n sqrt(t)), returning the average of the
    iterates, which converges for this non-smooth objective."""
    n, d = X.shape
    w, b = torch.zeros(d, dtype=X.dtype), torch.zeros((), dtype=X.dtype)
    w_avg, b_avg = torch.zeros_like(w), torch.zeros_like(b)
    for t in range(1, n_iters + 1):
        grad_w, grad_b = svm_subgradient(X, y, w, b, C)
        lr = 1.0 / (C * n * math.sqrt(t))
        w, b = w - lr * grad_w, b - lr * grad_b
        if t > n_iters // 2:  # average the second half of the iterates
            w_avg, b_avg = w_avg + w, b_avg + b
    k = n_iters - n_iters // 2
    return w_avg / k, b_avg / k


def support_vectors(
    X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor, tol: float = 1e-2
):
    """Samples on or inside the margin, y (w^T x + b) <= 1. Only they define the solution."""
    return y * (X @ w + b) <= 1 + tol


# ---------------------------------------------------------------------------
# Kernel SVM
# ---------------------------------------------------------------------------


def rbf_kernel(A: torch.Tensor, B: torch.Tensor, gamma: float) -> torch.Tensor:
    """k(a, b) = exp(-gamma ||a - b||^2) for every pair of rows."""
    return torch.exp(-gamma * torch.cdist(A, B) ** 2)


def fit_kernel_svm(
    X: torch.Tensor, y: torch.Tensor, gamma: float, C: float = 1.0, n_iters: int = 3000
):
    """Kernelized soft-margin SVM: f(x) = sum_j beta_j k(x_j, x) + b, minimizing
    (1/2) beta^T K beta + C * sum_i max(0, 1 - y_i f(x_i)) with autograd and Adam.
    The term beta^T K beta is ||w||^2 in the kernel's feature space."""
    K = rbf_kernel(X, X, gamma)
    beta = torch.zeros(len(X), dtype=X.dtype, requires_grad=True)
    b = torch.zeros((), dtype=X.dtype, requires_grad=True)
    optimizer = torch.optim.Adam([beta, b], lr=0.01)
    for _ in range(n_iters):
        optimizer.zero_grad()
        f = K @ beta + b
        loss = 0.5 * beta @ K @ beta + C * torch.clamp(1 - y * f, min=0).sum()
        loss.backward()
        optimizer.step()
    beta, b = beta.detach(), b.detach()
    return lambda X_new: rbf_kernel(X_new, X, gamma) @ beta + b


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def make_blobs(n: int = 100, seed: int = 0):
    """Two Gaussian blobs that are almost linearly separable. Labels -1 and +1."""
    gen = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[-1.5, -1.0], [1.5, 1.0]], dtype=DTYPE)
    X = torch.cat([torch.randn(n, 2, generator=gen, dtype=DTYPE) + c for c in centers])
    y = torch.cat([-torch.ones(n, dtype=DTYPE), torch.ones(n, dtype=DTYPE)])
    return X, y


def make_moons_split(seed: int = 0):
    """Two interleaved moons, 200 training and 1,000 test samples. Labels -1 and +1."""
    from sklearn.datasets import make_moons

    X, y = make_moons(n_samples=1200, noise=0.25, random_state=seed)
    X, y = torch.tensor(X, dtype=DTYPE), torch.tensor(2 * y - 1, dtype=DTYPE)
    return X[:200], X[200:], y[:200], y[200:]


def accuracy(f_values: torch.Tensor, y: torch.Tensor) -> float:
    return (torch.sign(f_values) == y).to(DTYPE).mean().item()


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _show_or_save(fig, out: Path | None) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=100)
        plt.close(fig)
    else:
        plt.show()


def plot_losses(out: Path | None = None) -> None:
    """Hinge, logistic and 0-1 losses as functions of the margin m = y f(x)."""
    import matplotlib.pyplot as plt

    m = torch.linspace(-2, 3, 501, dtype=DTYPE)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(m, (m <= 0).to(DTYPE), c="gray", label="0-1 loss (misclassified)")
    ax.plot(m, torch.clamp(1 - m, min=0), lw=2, label="hinge: max(0, 1 - m)")
    ax.plot(m, torch.log2(1 + torch.exp(-m)), lw=2, label="logistic: log2(1 + exp(-m))")
    ax.axvline(1, ls=":", c="k", lw=1)
    ax.text(1.05, 2.6, "m = 1: hinge loss\nreaches zero", fontsize=8)
    ax.set(
        title="Losses as functions of the margin",
        xlabel="margin m = y f(x)",
        ylabel="loss",
        ylim=(-0.1, 3.1),
    )
    ax.legend(fontsize=8)
    _show_or_save(fig, out)


def plot_max_margin(out: Path | None = None) -> None:
    """Hard-margin picture on a small separable dataset: the hyperplane, the two margin
    hyperplanes, the normal vector w, the width 2/||w|| and the support vectors."""
    import matplotlib.pyplot as plt

    X = torch.tensor(
        [[1.0, 1.0], [1.5, 2.4], [0.4, 2.0], [2.0, 0.3], [0.3, 0.5], [1.2, 0.0],
         [3.6, 3.2], [4.4, 2.2], [3.4, 4.5], [4.8, 4.0], [5.2, 2.9], [3.9, 1.5]],
        dtype=DTYPE,
    )  # fmt: skip
    y = torch.cat([-torch.ones(6, dtype=DTYPE), torch.ones(6, dtype=DTYPE)])
    w, b = fit_linear_svm(X, y, C=10.0)  # a large C gives the hard margin on separable data
    sv = support_vectors(X, y, w, b)
    unit = w / w.norm()

    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    xs = torch.linspace(-1, 7, 2, dtype=DTYPE)

    def line(level):
        return (level - b - w[0] * xs) / w[1]

    ax.fill_between(xs, line(-1), line(1), color="gold", alpha=0.25, lw=0)
    for level, style in [(0, "-"), (1, "--"), (-1, "--")]:
        ax.plot(xs, line(level), style, c="k", lw=1.2)
    ax.scatter(*X[y < 0].T, s=45, c="tab:blue", label="$y = -1$", zorder=3)
    ax.scatter(*X[y > 0].T, s=45, c="tab:red", label="$y = +1$", zorder=3)
    ax.scatter(
        *X[sv].T,
        s=180,
        facecolors="none",
        edgecolors="k",
        lw=1.3,
        label="support vectors",
        zorder=3,
    )

    # Margin width: from a point on the line -1, move 2/||w|| along the unit normal.
    p0 = torch.tensor([1.0, 0.0], dtype=DTYPE)
    start = p0 + (-1 - b - w @ p0) / (w @ w) * w
    end = start + 2 / w.norm() * unit
    ax.annotate(
        "",
        xy=end.tolist(),
        xytext=start.tolist(),
        arrowprops=dict(arrowstyle="<->", lw=1.5, color="darkgreen"),
    )
    mid = (start + end) / 2
    ax.text(
        mid[0] + 0.15,
        mid[1] - 0.35,
        r"$\frac{2}{\Vert \mathbf{w} \Vert}$",
        fontsize=14,
        color="darkgreen",
    )

    # Normal vector w, drawn from a point on the boundary.
    q = torch.tensor([2.2, 3.6], dtype=DTYPE)
    q = q - (w @ q + b) / (w @ w) * w
    ax.annotate(
        "",
        xy=(q + 0.9 * unit).tolist(),
        xytext=q.tolist(),
        arrowprops=dict(arrowstyle="->", lw=1.8, color="purple"),
    )
    ax.text(*(q + 0.95 * unit + 0.05).tolist(), r"$\mathbf{w}$", fontsize=13, color="purple")

    labels = [
        (0, r"$\mathbf{w}^\top \mathbf{x} + b = 0$", 5.35, "left", 0.12),
        (1, r"$\mathbf{w}^\top \mathbf{x} + b = +1$", 4.75, "left", 0.12),
        (-1, r"$\mathbf{w}^\top \mathbf{x} + b = -1$", 4.75, "right", -0.12),
    ]
    for level, text, y_pos, align, dx in labels:
        x_pos = (level - b - w[1] * y_pos) / w[0]
        ax.text(
            float(x_pos) + dx,
            y_pos,
            text,
            fontsize=9,
            ha=align,
            va="center",
            bbox=dict(fc="white", ec="none", pad=1),
        )
    ax.set_aspect("equal")
    ax.set(
        xlim=(-0.5, 7),
        ylim=(-1, 5.8),
        xlabel="$x_1$",
        ylabel="$x_2$",
        title="Maximum-margin hyperplane",
    )
    ax.legend(loc="lower right", fontsize=9)
    _show_or_save(fig, out)


def plot_margin(out: Path | None = None) -> None:
    """Linear SVM on two blobs: boundary, margins and support vectors."""
    import matplotlib.pyplot as plt

    X, y = make_blobs()
    w, b = fit_linear_svm(X, y, C=1.0)
    sv = support_vectors(X, y, w, b)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(*X[y < 0].T, s=14, c="tab:blue", label="y = -1")
    ax.scatter(*X[y > 0].T, s=14, c="tab:red", label="y = +1")
    ax.scatter(
        *X[sv].T,
        s=80,
        facecolors="none",
        edgecolors="k",
        label=f"support vectors ({int(sv.sum())})",
    )
    xs = torch.linspace(-5, 5, 2, dtype=DTYPE)
    for level, style in [(0, "-"), (1, "--"), (-1, "--")]:
        ax.plot(xs, (level - b - w[0] * xs) / w[1], style, c="k", lw=1)
    ax.set(
        title=f"Linear SVM, C = 1: margin width 2/||w|| = {2 / w.norm():.2f}",
        xlabel="x1",
        ylabel="x2",
        xlim=(-5, 5),
        ylim=(-4.5, 4.5),
    )
    ax.legend(fontsize=8, loc="lower right")
    _show_or_save(fig, out)


def plot_rbf(out: Path | None = None) -> None:
    """RBF kernel SVM on the moons with three values of gamma: too smooth, good, overfit."""
    import matplotlib.pyplot as plt

    X_tr, X_te, y_tr, y_te = make_moons_split()
    gx, gy = torch.meshgrid(
        torch.linspace(-1.6, 2.6, 200, dtype=DTYPE),
        torch.linspace(-1.3, 1.8, 200, dtype=DTYPE),
        indexing="xy",
    )
    grid = torch.stack([gx.ravel(), gy.ravel()], dim=1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, gamma in zip(axes, [0.1, 2.0, 100.0], strict=True):
        f = fit_kernel_svm(X_tr, y_tr, gamma=gamma, C=1.0)
        ax.contourf(
            gx, gy, f(grid).reshape(gx.shape), levels=[-1e9, 0, 1e9], colors=["#c6dbef", "#fcbba1"]
        )
        ax.contour(gx, gy, f(grid).reshape(gx.shape), levels=[0], colors="k", linewidths=1)
        ax.scatter(*X_tr[y_tr < 0].T, s=10, c="tab:blue")
        ax.scatter(*X_tr[y_tr > 0].T, s=10, c="tab:red")
        train, test = accuracy(f(X_tr), y_tr), accuracy(f(X_te), y_te)
        ax.set(
            title=f"gamma = {gamma}: train {train:.0%}, test {test:.0%}", xlabel="x1", ylabel="x2"
        )
    _show_or_save(fig, out)


# ---------------------------------------------------------------------------
# Tests (collected by pytest)
# ---------------------------------------------------------------------------


def test_hand_written_subgradient_matches_autograd():
    X, y = make_blobs(n=30)
    w = torch.tensor([0.3, -0.2], dtype=DTYPE, requires_grad=True)
    b = torch.tensor(0.1, dtype=DTYPE, requires_grad=True)
    svm_objective(X, y, w, b, C=0.5).backward()
    grad_w, grad_b = svm_subgradient(X, y, w.detach(), b.detach(), C=0.5)
    assert torch.allclose(grad_w, w.grad) and torch.allclose(grad_b, b.grad)


def test_linear_svm_matches_sklearn():
    from sklearn.svm import SVC

    X, y = make_blobs()
    w, b = fit_linear_svm(X, y, C=1.0)
    model = SVC(kernel="linear", C=1.0).fit(X.numpy(), y.numpy())
    reference = torch.tensor([*model.coef_[0], model.intercept_[0]], dtype=DTYPE)
    assert torch.allclose(torch.cat([w, b.reshape(1)]), reference, atol=0.03)
    # The same samples are support vectors.
    ours = set(torch.nonzero(support_vectors(X, y, w, b)).flatten().tolist())
    assert len(ours ^ set(model.support_.tolist())) <= 2


def test_kernel_svm_agrees_with_sklearn():
    from sklearn.svm import SVC

    X_tr, X_te, y_tr, y_te = make_moons_split()
    f = fit_kernel_svm(X_tr, y_tr, gamma=2.0, C=1.0)
    model = SVC(kernel="rbf", gamma=2.0, C=1.0).fit(X_tr.numpy(), y_tr.numpy())
    reference = torch.tensor(model.predict(X_te.numpy()), dtype=DTYPE)
    assert (torch.sign(f(X_te)) == reference).to(DTYPE).mean() > 0.97


def test_large_gamma_overfits():
    X_tr, X_te, y_tr, y_te = make_moons_split()
    f = fit_kernel_svm(X_tr, y_tr, gamma=100.0, C=1.0)
    assert accuracy(f(X_tr), y_tr) > accuracy(f(X_te), y_te) + 0.05


if __name__ == "__main__":
    X, y = make_blobs()
    w, b = fit_linear_svm(X, y, C=1.0)
    sv = support_vectors(X, y, w, b)
    print(f"linear SVM: w = {w.tolist()}, b = {b.item():.3f}, margin width = {2 / w.norm():.3f}")
    acc = accuracy(X @ w + b, y)
    print(f"support vectors: {int(sv.sum())} of {len(X)}, training accuracy {acc:.3f}")
    X_tr, X_te, y_tr, y_te = make_moons_split()
    for gamma in (0.1, 2.0, 100.0):
        f = fit_kernel_svm(X_tr, y_tr, gamma=gamma, C=1.0)
        train, test = accuracy(f(X_tr), y_tr), accuracy(f(X_te), y_te)
        print(f"RBF gamma {gamma}: train {train:.3f}, test {test:.3f}")
    save = "--save" in sys.argv
    plot_losses(out=ASSETS / "svm-losses.png" if save else None)
    plot_max_margin(out=ASSETS / "svm-max-margin.png" if save else None)
    plot_margin(out=ASSETS / "svm-margin.png" if save else None)
    plot_rbf(out=ASSETS / "svm-rbf.png" if save else None)
