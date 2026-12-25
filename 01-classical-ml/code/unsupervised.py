"""PCA, k-means and Gaussian mixtures, from scratch in PyTorch.

PCA centers the data and keeps the top right singular vectors of the centered data matrix.
k-means alternates between assigning each point to its nearest center and moving each center
to the mean of its points, starting from k-means++ centers. A Gaussian mixture is fitted with
EM: the E-step computes each point's responsibilities, and the M-step refits the weights,
means and covariances from them. The tests compare the results with scikit-learn.

Run the demo:    uv run python 01-classical-ml/code/unsupervised.py
Save figures:    add --save (writes pca-directions.png, pca-digits.png, kmeans-steps.png,
                 kmeans-failures.png, gmm-1d.png and gmm-vs-kmeans.png to
                 01-classical-ml/assets/)
Run the tests:   uv run pytest 01-classical-ml
"""

import itertools
import math
import sys
from pathlib import Path

import torch

DTYPE = torch.float64
ASSETS = Path(__file__).resolve().parent.parent / "assets"

# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


def pca(X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the mean, the principal directions (rows, largest variance first) and the
    variance along each direction, from the SVD of the centered data."""
    mean = X.mean(0)
    _, S, Vt = torch.linalg.svd(X - mean, full_matrices=False)
    variances = S**2 / (len(X) - 1)
    return mean, Vt, variances


def pca_project(X, mean, components, k):
    """Coordinates of each sample along the top k principal directions."""
    return (X - mean) @ components[:k].T


def pca_reconstruct(Z, mean, components):
    """Map coordinates along the first Z.shape[1] directions back to the original space."""
    return Z @ components[: Z.shape[1]] + mean


# ---------------------------------------------------------------------------
# k-means
# ---------------------------------------------------------------------------


def kmeans_plus_plus(X: torch.Tensor, k: int, gen: torch.Generator) -> torch.Tensor:
    """Pick the first center at random, then each next center with probability proportional
    to the squared distance from the nearest center chosen so far."""
    centers = [X[torch.randint(len(X), (1,), generator=gen)].squeeze(0)]
    for _ in range(k - 1):
        d2 = torch.cdist(X, torch.stack(centers)).min(1).values ** 2
        centers.append(X[torch.multinomial(d2 / d2.sum(), 1, generator=gen)].squeeze(0))
    return torch.stack(centers)


def kmeans(X, k, centers=None, n_iter=100, seed=0):
    """Lloyd's algorithm. Returns the centers, the labels and the objective (sum of squared
    distances to the assigned centers) after every assignment and every update step."""
    if centers is None:
        centers = kmeans_plus_plus(X, k, torch.Generator().manual_seed(seed))
    centers = centers.clone().to(DTYPE)
    history = []
    for _ in range(n_iter):
        labels = torch.cdist(X, centers).argmin(1)  # assignment step
        history.append(((X - centers[labels]) ** 2).sum().item())
        new = torch.stack(
            [X[labels == j].mean(0) if (labels == j).any() else centers[j] for j in range(k)]
        )  # update step
        history.append(((X - new[labels]) ** 2).sum().item())
        if torch.allclose(new, centers):
            break
        centers = new
    return centers, labels, history


def kmeans_best_of(X, k, n_init=5):
    """Run k-means from several k-means++ starts and keep the lowest objective."""
    runs = [kmeans(X, k, seed=s) for s in range(n_init)]
    return min(runs, key=lambda r: r[2][-1])


# ---------------------------------------------------------------------------
# Gaussian mixtures and EM
# ---------------------------------------------------------------------------


def gmm_log_joint(X, weights, means, covs):
    """log(pi_k N(x_i | mu_k, Sigma_k)) for every sample i and component k."""
    dist = torch.distributions.MultivariateNormal(means, covariance_matrix=covs)
    return dist.log_prob(X.unsqueeze(1)) + weights.log()


def e_step(X, weights, means, covs):
    """Responsibilities r_ik = P(component k | x_i) and the average log-likelihood."""
    log_joint = gmm_log_joint(X, weights, means, covs)
    log_px = torch.logsumexp(log_joint, 1, keepdim=True)
    return (log_joint - log_px).exp(), log_px.mean().item()


def m_step(X, resp, reg=1e-6):
    """Weighted weights, means and covariances; reg on the diagonal prevents collapse."""
    nk = resp.sum(0)
    weights = nk / len(X)
    means = resp.T @ X / nk[:, None]
    covs = []
    for j in range(resp.shape[1]):
        D = X - means[j]
        covs.append((resp[:, j, None] * D).T @ D / nk[j] + reg * torch.eye(X.shape[1], dtype=DTYPE))
    return weights, means, torch.stack(covs)


def fit_gmm(X, k, n_iter=200, tol=1e-8, seed=0):
    """EM for a Gaussian mixture with full covariances, started from k-means. Returns the
    weights, means, covariances, responsibilities and the average log-likelihood history."""
    centers, labels, _ = kmeans(X, k, seed=seed)
    resp = torch.nn.functional.one_hot(labels, k).to(DTYPE)
    weights, means, covs = m_step(X, resp)
    history = []
    for _ in range(n_iter):
        resp, ll = e_step(X, weights, means, covs)
        history.append(ll)
        weights, means, covs = m_step(X, resp)
        if len(history) > 1 and history[-1] - history[-2] < tol:
            break
    return weights, means, covs, resp, history


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def make_blobs(centers, n_per=100, scale=1.0, seed=0):
    """Isotropic Gaussian blobs around the given centers."""
    gen = torch.Generator().manual_seed(seed)
    c = torch.tensor(centers, dtype=DTYPE)
    X = torch.cat([ci + scale * torch.randn(n_per, 2, generator=gen, dtype=DTYPE) for ci in c])
    return X, torch.arange(len(c)).repeat_interleave(n_per)


def make_elongated(seed=0):
    """Three long, thin, parallel clusters, which k-means splits the wrong way."""
    gen = torch.Generator().manual_seed(seed)
    A = torch.tensor([[3.0, 0.0], [0.0, 0.3]], dtype=DTYPE)
    R = torch.tensor([[math.cos(0.6), -math.sin(0.6)], [math.sin(0.6), math.cos(0.6)]], dtype=DTYPE)
    parts = [
        torch.randn(150, 2, generator=gen, dtype=DTYPE) @ (R @ A).T + torch.tensor(o, dtype=DTYPE)
        for o in ([0.0, 0.0], [-1.5, 2.5], [-3.0, 5.0])
    ]
    return torch.cat(parts), torch.arange(3).repeat_interleave(150)


def load_digits_tensor():
    from sklearn.datasets import load_digits

    d = load_digits()
    return torch.tensor(d.data, dtype=DTYPE), torch.tensor(d.target)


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


def _ellipse(ax, mean, cov, color):
    """Draw the 2-standard-deviation ellipse of a 2D Gaussian."""
    vals, vecs = torch.linalg.eigh(cov)
    t = torch.linspace(0, 2 * math.pi, 100, dtype=DTYPE)
    circle = torch.stack([t.cos(), t.sin()], 1)
    pts = mean + 2 * circle @ (vecs * vals.sqrt()).T
    ax.plot(pts[:, 0], pts[:, 1], c=color, lw=2)


def plot_pca_directions(out: Path | None = None) -> None:
    """A correlated 2D cloud with its two principal directions, and the projection onto
    the first direction."""
    import matplotlib.pyplot as plt

    gen = torch.Generator().manual_seed(0)
    L = torch.tensor([[2.0, 0.0], [1.2, 0.6]], dtype=DTYPE)
    X = torch.randn(200, 2, generator=gen, dtype=DTYPE) @ L.T + torch.tensor([3.0, 2.0])
    mean, V, var = pca(X)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    ax.scatter(X[:, 0], X[:, 1], s=10, c="gray")
    for j, c in enumerate(["tab:red", "tab:blue"]):
        tip = mean + 2 * var[j].sqrt() * V[j]
        ax.annotate(
            "",
            xy=tip.tolist(),
            xytext=mean.tolist(),
            arrowprops={"arrowstyle": "->", "color": c, "lw": 2.5},
        )
        share = (var[j] / var.sum()).item()
        ha = "right" if j == 0 else "left"
        ax.text(
            *tip.tolist(), f" PC{j + 1}: {share:.0%} of the variance ", color=c, ha=ha, va="bottom"
        )
    ax.set(title="Principal directions of a 2D cloud", xlabel="x1", ylabel="x2", aspect="equal")
    ax = axes[1]
    Z = pca_project(X, mean, V, 1)
    Xr = pca_reconstruct(Z, mean, V)
    ax.scatter(X[:, 0], X[:, 1], s=10, c="gray", label="data")
    ax.scatter(Xr[:, 0], Xr[:, 1], s=10, c="tab:red", label="projection onto PC1")
    for a, b in zip(X[::8], Xr[::8], strict=True):
        ax.plot([a[0], b[0]], [a[1], b[1]], c="tab:red", lw=0.5, alpha=0.6)
    ax.set(
        title="Keeping only PC1: each point moves onto the line",
        xlabel="x1",
        ylabel="x2",
        aspect="equal",
    )
    ax.legend(fontsize=8, loc="upper left")
    _show_or_save(fig, out)


def plot_pca_digits(out: Path | None = None) -> None:
    """Explained variance of the 64-pixel digits, and one digit rebuilt from k components."""
    import matplotlib.pyplot as plt

    X, _ = load_digits_tensor()
    mean, V, var = pca(X)
    ratio = (var / var.sum()).cumsum(0)
    fig = plt.figure(figsize=(14, 4))
    ax = fig.add_subplot(1, 6, (1, 2))
    ax.plot(range(1, 65), ratio, marker=".", c="tab:blue")
    for k in (10, 21):
        ax.axvline(k, c="gray", ls=":", lw=1)
        ax.text(k + 1, 0.3, f"{k}: {ratio[k - 1]:.0%}", fontsize=8)
    ax.set(
        title="Cumulative explained variance, digits",
        xlabel="number of components k",
        ylabel="fraction of variance kept",
        ylim=(0, 1.02),
    )
    x = X[0:1]
    for i, k in enumerate([2, 10, 21, 64]):
        ax = fig.add_subplot(1, 6, i + 3)
        img = pca_reconstruct(pca_project(x, mean, V, k), mean, V)
        ax.imshow(img.reshape(8, 8), cmap="gray_r")
        ax.set(title=f"k = {k}", xticks=[], yticks=[])
    _show_or_save(fig, out)


def plot_kmeans_steps(out: Path | None = None) -> None:
    """k-means on three blobs from a poor start: the start, iterations 1 and 2, and the end."""
    import matplotlib.pyplot as plt

    X, _ = make_blobs([[0, 0], [5, 0], [2.5, 4]], n_per=60, seed=1)
    centers = torch.tensor([[0.5, -1.0], [1.0, 0.5], [0.0, 1.0]], dtype=DTYPE)
    snaps = [("start", centers, None)]
    for it in range(1, 30):
        labels = torch.cdist(X, centers).argmin(1)
        new = torch.stack([X[labels == j].mean(0) for j in range(3)])
        if it in (1, 2):
            snaps.append((f"after iteration {it}", new, labels))
        if torch.allclose(new, centers):
            snaps.append((f"converged after {it} iterations", new, labels))
            break
        centers = new
    colors = torch.tensor([[0.12, 0.47, 0.71], [1.0, 0.5, 0.05], [0.17, 0.63, 0.17]])
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))
    for ax, (title, c, labels) in zip(axes, snaps, strict=True):
        col = "gray" if labels is None else colors[torch.cdist(X, c).argmin(1)]
        ax.scatter(X[:, 0], X[:, 1], s=10, c=col)
        ax.scatter(c[:, 0], c[:, 1], s=250, marker="X", c=colors, edgecolor="k")
        obj = (torch.cdist(X, c).min(1).values ** 2).sum()
        ax.set(title=f"{title}\nobjective {obj:.0f}", aspect="equal", xticks=[], yticks=[])
    _show_or_save(fig, out)


def plot_kmeans_failures(out: Path | None = None) -> None:
    """Two failure modes of k-means: elongated clusters and clusters of different spread."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    X, _ = make_elongated()
    _, labels, _ = kmeans_best_of(X, 3)
    axes[0].scatter(X[:, 0], X[:, 1], s=8, c=labels, cmap="tab10", vmax=9)
    axes[0].set(title="Elongated clusters: k-means cuts across them", aspect="equal")
    gen = torch.Generator().manual_seed(2)
    X = torch.cat(
        [
            torch.randn(300, 2, generator=gen, dtype=DTYPE) * 2.0,
            torch.randn(40, 2, generator=gen, dtype=DTYPE) * 0.3 + torch.tensor([4.5, 0.0]),
        ]
    )
    _, labels, _ = kmeans_best_of(X, 2)
    axes[1].scatter(X[:, 0], X[:, 1], s=8, c=labels, cmap="tab10", vmax=9)
    axes[1].set(
        title="Different spreads: the boundary lies halfway between centers", aspect="equal"
    )
    _show_or_save(fig, out)


def plot_gmm_1d(out: Path | None = None) -> None:
    """The worked EM example after one iteration: the weighted components and their sum,
    and the responsibilities of the two components along x."""
    import matplotlib.pyplot as plt

    X = torch.tensor([[1.0], [2.0], [3.0], [6.0], [10.0], [11.0], [12.0]], dtype=DTYPE)
    resp, _ = e_step(
        X,
        torch.tensor([0.5, 0.5], dtype=DTYPE),
        torch.tensor([[2.0], [11.0]], dtype=DTYPE),
        torch.full((2, 1, 1), 4.0, dtype=DTYPE),
    )
    weights, means, covs = m_step(X, resp, reg=0.0)
    g = torch.linspace(-3, 16, 600, dtype=DTYPE).unsqueeze(1)
    parts = gmm_log_joint(g, weights, means, covs).exp()
    x = g.squeeze(1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    for j, c in enumerate(["tab:blue", "tab:orange"]):
        ax.fill_between(x, parts[:, j], color=c, alpha=0.3, label=f"component {j + 1}, weighted")
    ax.plot(x, parts.sum(1), c="k", lw=2, label="mixture p(x), the sum")
    ax.plot(X[:, 0], torch.zeros(7), "k|", ms=18, mew=2)
    ax.set(title="The mixture density is a sum of weighted Gaussians", xlabel="x", ylabel="density")
    ax.legend(fontsize=8)
    ax = axes[1]
    r1 = parts[:, 0] / parts.sum(1)
    ax.plot(x, r1, c="tab:blue", lw=2, label="responsibility of component 1")
    ax.plot(x, 1 - r1, c="tab:orange", lw=2, label="responsibility of component 2")
    ax.plot(X[:, 0], torch.full((7,), -0.03), "k|", ms=18, mew=2)
    ax.set(title="Responsibility: each component's share of p(x)", xlabel="x", ylim=(-0.08, 1.05))
    ax.legend(fontsize=8, loc="center right")
    _show_or_save(fig, out)


def plot_gmm_vs_kmeans(out: Path | None = None) -> None:
    """k-means and a Gaussian mixture on the same elongated clusters."""
    import matplotlib.pyplot as plt

    X, _ = make_elongated()
    _, km_labels, _ = kmeans_best_of(X, 3)
    weights, means, covs, resp, _ = fit_gmm(X, 3)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].scatter(X[:, 0], X[:, 1], s=8, c=km_labels, cmap="tab10", vmax=9)
    axes[0].set(title="k-means, k = 3", aspect="equal")
    axes[1].scatter(X[:, 0], X[:, 1], s=8, c=resp.argmax(1), cmap="tab10", vmax=9)
    for j in range(3):
        _ellipse(axes[1], means[j], covs[j], "k")
    axes[1].set(title="Gaussian mixture, k = 3, with 2-standard-deviation ellipses", aspect="equal")
    _show_or_save(fig, out)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

WORKED_PCA = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 4.0], [4.0, 3.0]], dtype=DTYPE)
WORKED_1D = torch.tensor([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]], dtype=DTYPE)


def test_pca_worked_example():
    mean, V, var = pca(WORKED_PCA)
    assert torch.allclose(mean, torch.tensor([2.5, 2.5], dtype=DTYPE))
    assert torch.allclose(var, torch.tensor([3.0, 1 / 3], dtype=DTYPE))
    assert abs(abs(V[0] @ torch.tensor([1.0, 1.0], dtype=DTYPE)) - math.sqrt(2)) < 1e-12
    z = pca_project(WORKED_PCA, mean, V, 1).squeeze(1) * torch.sign(V[0, 0])
    expected = torch.tensor([-3, -1, 2, 2], dtype=DTYPE) / math.sqrt(2)
    assert torch.allclose(z, expected)


def test_pca_matches_sklearn_on_digits():
    from sklearn.decomposition import PCA

    X, _ = load_digits_tensor()
    _, V, var = pca(X)
    ref = PCA(n_components=10).fit(X.numpy())
    dots = (V[:10] * torch.tensor(ref.components_)).sum(1).abs()
    assert torch.allclose(dots, torch.ones(10, dtype=DTYPE), atol=1e-8)
    ratio = (var / var.sum())[:10]
    assert torch.allclose(ratio, torch.tensor(ref.explained_variance_ratio_), atol=1e-10)


def test_kmeans_worked_example():
    centers, labels, history = kmeans(WORKED_1D, 2, centers=torch.tensor([[1.0], [2.0]]))
    assert torch.allclose(centers.squeeze(1), torch.tensor([2.0, 11.0], dtype=DTYPE))
    assert labels.tolist() == [0, 0, 0, 1, 1, 1]
    assert [round(h, 2) for h in history[:4]] == [246.0, 89.2, 41.68, 4.0]


def test_kmeans_objective_never_increases_and_matches_sklearn():
    from sklearn.cluster import KMeans

    X, _ = make_blobs([[0, 0], [5, 0], [2.5, 4], [6, 5]], n_per=80, scale=1.2, seed=3)
    _, _, history = kmeans_best_of(X, 4)
    assert all(b <= a + 1e-9 for a, b in zip(history, history[1:], strict=False))
    ref = KMeans(n_clusters=4, n_init=10, random_state=0).fit(X.numpy())
    assert history[-1] <= ref.inertia_ * 1.001


def test_gmm_likelihood_never_decreases_and_matches_sklearn():
    from sklearn.mixture import GaussianMixture

    X, y = make_elongated()
    _, _, _, resp, history = fit_gmm(X, 3)
    assert all(b >= a - 1e-9 for a, b in zip(history, history[1:], strict=False))
    ref = GaussianMixture(3, n_init=5, random_state=0, tol=1e-10, max_iter=5000).fit(X.numpy())
    assert abs(history[-1] - ref.score(X.numpy())) < 1e-6
    perms = itertools.permutations(range(3))
    agree = max((resp.argmax(1) == torch.tensor(p)[y]).float().mean().item() for p in perms)
    assert agree > 0.98


def test_gmm_worked_e_and_m_step():
    X = torch.tensor([[1.0], [2.0], [3.0], [6.0], [10.0], [11.0], [12.0]], dtype=DTYPE)
    weights = torch.tensor([0.5, 0.5], dtype=DTYPE)
    means = torch.tensor([[2.0], [11.0]], dtype=DTYPE)
    covs = torch.full((2, 1, 1), 4.0, dtype=DTYPE)
    resp, _ = e_step(X, weights, means, covs)
    # x = 6 lies 4 from mean 2 and 5 from mean 11: r = e^-2 / (e^-2 + e^-3.125) = 0.755.
    assert abs(resp[3, 0].item() - 0.755) < 1e-3
    w, mu, _ = m_step(X, resp, reg=0.0)
    assert abs(w[0].item() - resp[:, 0].sum().item() / 7) < 1e-12
    assert abs(mu[0, 0].item() - 2.805) < 1e-3


def test_small_shared_variance_makes_gmm_assignments_hard_like_kmeans():
    X, _ = make_blobs([[0, 0], [5, 0], [2.5, 4]], n_per=50, seed=4)
    centers, labels, _ = kmeans_best_of(X, 3)
    covs = torch.eye(2, dtype=DTYPE).expand(3, 2, 2) * 1e-3
    resp, _ = e_step(X, torch.full((3,), 1 / 3, dtype=DTYPE), centers, covs)
    assert (resp.max(1).values > 0.999).all()
    assert (resp.argmax(1) == labels).all()


if __name__ == "__main__":
    _, V, var = pca(WORKED_PCA)
    print("worked PCA: variances", [round(v, 3) for v in var.tolist()])
    X, _ = load_digits_tensor()
    _, _, var = pca(X)
    ratio = (var / var.sum()).cumsum(0)
    for k in (2, 10, 21, 30):
        print(f"digits: {k} components keep {ratio[k - 1]:.3f} of the variance")
    print("k for 90%:", int((ratio < 0.9).sum()) + 1, " k for 95%:", int((ratio < 0.95).sum()) + 1)
    c, lab, h = kmeans(WORKED_1D, 2, centers=torch.tensor([[1.0], [2.0]]))
    print("worked k-means:", c.squeeze(1).tolist(), [round(v, 2) for v in h])
    X, y = make_elongated()
    _, _, km_hist = kmeans_best_of(X, 3)
    _, _, _, resp, ll = fit_gmm(X, 3)
    print(
        f"elongated: k-means objective {km_hist[-1]:.1f}; GMM log-lik {ll[-1]:.3f} "
        f"after {len(ll)} EM iterations"
    )
    save = "--save" in sys.argv
    plot_pca_directions(out=ASSETS / "pca-directions.png" if save else None)
    plot_pca_digits(out=ASSETS / "pca-digits.png" if save else None)
    plot_kmeans_steps(out=ASSETS / "kmeans-steps.png" if save else None)
    plot_kmeans_failures(out=ASSETS / "kmeans-failures.png" if save else None)
    plot_gmm_1d(out=ASSETS / "gmm-1d.png" if save else None)
    plot_gmm_vs_kmeans(out=ASSETS / "gmm-vs-kmeans.png" if save else None)
