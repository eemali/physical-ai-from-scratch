"""Decision trees, random forests and gradient boosting, from scratch in PyTorch.

A tree is grown greedily: at each node, try every feature and threshold, and keep the split
with the largest drop in impurity (Gini for classification, variance for regression). A
random forest averages trees grown on bootstrap samples with a random subset of features at
each split. Gradient boosting adds small regression trees one by one, each fitted to the
negative gradient of the loss. The tests compare the trees with scikit-learn.

Run the demo:    uv run python 01-classical-ml/code/trees_ensembles.py
Save figures:    add --save (writes trees-impurity.png, trees-depth.png, trees-boundaries.png,
                 forest-curve.png, boosting-worked-example.png, boosting-steps.png and
                 boosting-curve.png to
                 01-classical-ml/assets/)
Run the tests:   uv run pytest 01-classical-ml
"""

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

DTYPE = torch.float64
ASSETS = Path(__file__).resolve().parent.parent / "assets"

# ---------------------------------------------------------------------------
# Impurity and the best split
# ---------------------------------------------------------------------------


def gini(counts: torch.Tensor) -> torch.Tensor:
    """Gini impurity 1 - sum_k p_k^2 from class counts (last dimension = classes)."""
    p = counts / counts.sum(-1, keepdim=True).clamp(min=1)
    return 1 - (p**2).sum(-1)


def entropy(counts: torch.Tensor) -> torch.Tensor:
    """Entropy -sum_k p_k log2 p_k from class counts, with 0 log 0 = 0."""
    p = counts / counts.sum(-1, keepdim=True).clamp(min=1)
    return -(torch.where(p > 0, p * torch.log2(p), torch.zeros_like(p))).sum(-1)


def best_split(
    X: torch.Tensor, y: torch.Tensor, n_classes: int | None, features, min_leaf: int = 1
):
    """Best (feature, threshold, impurity drop) over the given features.

    For classification (n_classes given), the impurity is Gini; for regression it is the
    variance. Each feature is sorted once, and cumulative sums give the impurity of every
    left/right split at once. Thresholds are midpoints between distinct sorted values.
    """
    n = len(y)
    if n_classes is not None:
        onehot = torch.nn.functional.one_hot(y, n_classes).to(DTYPE)
        parent = gini(onehot.sum(0))
    else:
        parent = y.var(correction=0)
    best = (None, None, 0.0)
    for j in features:
        order = torch.argsort(X[:, j])
        xs = X[order, j]
        n_left = torch.arange(1, n, dtype=DTYPE)
        if n_classes is not None:
            left = torch.cumsum(onehot[order], 0)[:-1]
            right = onehot.sum(0) - left
            child = (n_left * gini(left) + (n - n_left) * gini(right)) / n
        else:
            ys = y[order]
            s, s2 = torch.cumsum(ys, 0)[:-1], torch.cumsum(ys**2, 0)[:-1]
            var_left = s2 / n_left - (s / n_left) ** 2
            n_right = n - n_left
            var_right = ((ys**2).sum() - s2) / n_right - ((ys.sum() - s) / n_right) ** 2
            child = (n_left * var_left + n_right * var_right) / n
        valid = (xs[1:] > xs[:-1]) & (n_left >= min_leaf) & (n - n_left >= min_leaf)
        if not valid.any():
            continue
        gain = torch.where(valid, parent - child, torch.full_like(child, -1.0))
        i = int(torch.argmax(gain))
        if gain[i] > best[2] + 1e-12:
            best = (j, ((xs[i] + xs[i + 1]) / 2).item(), gain[i].item())
    return best


# ---------------------------------------------------------------------------
# Decision tree
# ---------------------------------------------------------------------------


@dataclass
class Node:
    value: torch.Tensor  # class probabilities (classification) or the mean (regression)
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None


def fit_tree(
    X: torch.Tensor,
    y: torch.Tensor,
    n_classes: int | None = None,
    max_depth: int = 1_000,
    min_leaf: int = 1,
    max_features: int | None = None,
    gen: torch.Generator | None = None,
    depth: int = 0,
) -> Node:
    """Grow a tree greedily. max_features < number of features picks a random subset of
    features at each split, as in a random forest."""
    if n_classes is not None:
        value = torch.bincount(y, minlength=n_classes).to(DTYPE) / len(y)
        pure = (value == 1).any()
    else:
        value = y.mean()
        pure = bool((y == y[0]).all())
    node = Node(value)
    if depth >= max_depth or pure or len(y) < 2 * min_leaf:
        return node
    d = X.shape[1]
    k = d if max_features is None else max_features
    features = torch.randperm(d, generator=gen)[:k].tolist() if k < d else range(d)
    j, threshold, gain = best_split(X, y, n_classes, features, min_leaf)
    if j is None:
        return node
    mask = X[:, j] <= threshold
    args = (n_classes, max_depth, min_leaf, max_features, gen, depth + 1)
    node.feature, node.threshold = j, threshold
    node.left, node.right = fit_tree(X[mask], y[mask], *args), fit_tree(X[~mask], y[~mask], *args)
    return node


def predict_tree(node: Node, X: torch.Tensor) -> torch.Tensor:
    """Leaf values for every row of X, sending the rows down the tree together."""
    shape = (len(X), *node.value.shape)
    out = torch.empty(shape, dtype=DTYPE)
    stack = [(node, torch.arange(len(X)))]
    while stack:
        nd, idx = stack.pop()
        if nd.feature is None:
            out[idx] = nd.value
            continue
        go_left = X[idx, nd.feature] <= nd.threshold
        stack += [(nd.left, idx[go_left]), (nd.right, idx[~go_left])]
    return out


def tree_depth(node: Node) -> int:
    return 0 if node.feature is None else 1 + max(tree_depth(node.left), tree_depth(node.right))


# ---------------------------------------------------------------------------
# Random forest and gradient boosting
# ---------------------------------------------------------------------------


def fit_forest(X, y, n_classes, n_trees: int = 100, seed: int = 0, **tree_args):
    """Trees on bootstrap samples, each split choosing among sqrt(d) random features.
    Returns the trees and the out-of-bag accuracy."""
    gen = torch.Generator().manual_seed(seed)
    n, d = X.shape
    max_features = max(1, int(math.sqrt(d)))
    trees, oob_votes = [], torch.zeros(n, n_classes, dtype=DTYPE)
    for _ in range(n_trees):
        idx = torch.randint(0, n, (n,), generator=gen)
        tree = fit_tree(X[idx], y[idx], n_classes, max_features=max_features, gen=gen, **tree_args)
        trees.append(tree)
        out_of_bag = torch.ones(n, dtype=torch.bool)
        out_of_bag[idx] = False
        oob_votes[out_of_bag] += predict_tree(tree, X[out_of_bag])
    seen = oob_votes.sum(1) > 0
    oob_accuracy = (oob_votes[seen].argmax(1) == y[seen]).to(DTYPE).mean().item()
    return trees, oob_accuracy


def set_newton_leaves(node: Node, X: torch.Tensor, grad: torch.Tensor, hess: torch.Tensor) -> None:
    """Replace each leaf value by the Newton step -sum(g) / sum(h) over the samples in it,
    as XGBoost and scikit-learn do for the logistic loss."""
    stack = [(node, torch.arange(len(X)))]
    while stack:
        nd, idx = stack.pop()
        if nd.feature is None:
            nd.value = -grad[idx].sum() / hess[idx].sum().clamp(min=1e-12)
            continue
        go_left = X[idx, nd.feature] <= nd.threshold
        stack += [(nd.left, idx[go_left]), (nd.right, idx[~go_left])]


def predict_forest(trees, X: torch.Tensor) -> torch.Tensor:
    """Average of the trees' class probabilities."""
    return torch.stack([predict_tree(t, X) for t in trees]).mean(0)


def fit_boosting(
    X,
    y,
    n_trees: int = 300,
    learning_rate: float = 0.1,
    max_depth: int = 3,
    X_test=None,
    y_test=None,
):
    """Gradient boosting for binary labels 0/1 with the logistic loss.

    The model is a logit F(x) = F0 + lr * sum_m tree_m(x). Each tree's splits are chosen by
    fitting a regression tree to the negative gradient of the loss with respect to F, which
    is y - sigmoid(F), the residual in probability. Its leaf values are then Newton steps,
    using the second derivative p (1 - p). Returns F0, the trees, and the training and test
    logistic losses and test errors after each tree.
    """
    p0 = y.to(DTYPE).mean()
    f0 = torch.log(p0 / (1 - p0))
    F = torch.full((len(y),), f0.item(), dtype=DTYPE)
    F_test = None if X_test is None else torch.full((len(X_test),), f0.item(), dtype=DTYPE)
    trees, history = [], {"train_loss": [], "test_loss": [], "test_error": []}
    for _ in range(n_trees):
        p = torch.sigmoid(F)
        residual = y.to(DTYPE) - p  # negative gradient of the logistic loss
        tree = fit_tree(X, residual, None, max_depth=max_depth)
        set_newton_leaves(tree, X, grad=-residual, hess=p * (1 - p))
        trees.append(tree)
        F = F + learning_rate * predict_tree(tree, X)
        history["train_loss"].append(logistic_loss(F, y))
        if F_test is not None:
            F_test = F_test + learning_rate * predict_tree(tree, X_test)
            history["test_loss"].append(logistic_loss(F_test, y_test))
            history["test_error"].append(((F_test > 0).long() != y_test).to(DTYPE).mean().item())
    return f0, trees, history


def fit_boosting_regression(
    X, y, n_trees: int = 100, learning_rate: float = 0.3, max_depth: int = 1
):
    """Gradient boosting with the squared error: each tree is fitted to the residuals
    y - F of the current model. Returns F0 and the trees."""
    f0 = y.mean()
    F = torch.full_like(y, f0.item())
    trees = []
    for _ in range(n_trees):
        tree = fit_tree(X, y - F, None, max_depth=max_depth)  # residuals = negative gradient
        trees.append(tree)
        F = F + learning_rate * predict_tree(tree, X)
    return f0, trees


def predict_boosting(f0, trees, X, learning_rate: float = 0.1) -> torch.Tensor:
    """The boosted logit F(x)."""
    return f0 + learning_rate * sum(predict_tree(t, X) for t in trees)


def logistic_loss(F: torch.Tensor, y: torch.Tensor) -> float:
    return torch.nn.functional.binary_cross_entropy_with_logits(F, y.to(DTYPE)).item()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def make_moons_split(seed: int = 0):
    """Two interleaved moons with label noise, 300 training and 1,000 test samples."""
    from sklearn.datasets import make_moons

    X, y = make_moons(n_samples=1300, noise=0.3, random_state=seed)
    X, y = torch.tensor(X, dtype=DTYPE), torch.tensor(y)
    return X[:300], X[300:], y[:300], y[300:]


def accuracy(pred: torch.Tensor, y: torch.Tensor) -> float:
    return (pred == y).to(DTYPE).mean().item()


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


def plot_boundaries(out: Path | None = None) -> None:
    """Decision boundaries of a fully grown tree, a random forest and gradient boosting on
    the moons, with test accuracy in each title."""
    import matplotlib.pyplot as plt

    X_tr, X_te, y_tr, y_te = make_moons_split()
    gx, gy, grid = _moons_grid()
    deep = fit_tree(X_tr, y_tr, 2)
    trees, _ = fit_forest(X_tr, y_tr, 2, n_trees=100)
    f0, boosted, _ = fit_boosting(X_tr, y_tr, n_trees=100)
    models = [
        (f"Tree, fully grown (depth {tree_depth(deep)})", lambda Z: predict_tree(deep, Z)[:, 1]),
        ("Random forest, 100 trees", lambda Z: predict_forest(trees, Z)[:, 1]),
        ("Gradient boosting, 100 trees", lambda Z: torch.sigmoid(predict_boosting(f0, boosted, Z))),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (title, prob) in zip(axes, models, strict=True):
        p = prob(grid).reshape(gx.shape)
        ax.contourf(gx, gy, p, levels=[0, 0.5, 1], colors=["#c6dbef", "#fcbba1"])
        ax.contour(gx, gy, p, levels=[0.5], colors="k", linewidths=1)
        ax.scatter(*X_tr[y_tr == 0].T, s=8, c="tab:blue")
        ax.scatter(*X_tr[y_tr == 1].T, s=8, c="tab:red")
        test = accuracy((prob(X_te) >= 0.5).long(), y_te)
        ax.set(title=f"{title}\ntest accuracy {test:.1%}", xlabel="x1", ylabel="x2")
    _show_or_save(fig, out)


def plot_boosting_curve(out: Path | None = None) -> None:
    """Training and test logistic loss of gradient boosting against the number of trees,
    for depth-3 trees with a large and a small learning rate."""
    import matplotlib.pyplot as plt

    X_tr, X_te, y_tr, y_te = make_moons_split()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lr, color in [(0.5, "tab:red"), (0.1, "tab:blue")]:
        _, _, h = fit_boosting(X_tr, y_tr, n_trees=300, learning_rate=lr, X_test=X_te, y_test=y_te)
        ax.plot(
            range(1, 301), h["train_loss"], "--", c=color, label=f"training, learning rate {lr}"
        )
        ax.plot(range(1, 301), h["test_loss"], c=color, label=f"test, learning rate {lr}")
    ax.set(
        title="Gradient boosting on the moons",
        xlabel="number of trees",
        ylabel="logistic loss",
        ylim=(0, 1.0),
    )
    ax.legend(fontsize=8)
    _show_or_save(fig, out)


def _moons_grid():
    gx, gy = torch.meshgrid(
        torch.linspace(-2.0, 3.0, 250, dtype=DTYPE),
        torch.linspace(-1.6, 2.1, 250, dtype=DTYPE),
        indexing="xy",
    )
    return gx, gy, torch.stack([gx.ravel(), gy.ravel()], dim=1)


def plot_impurity(out: Path | None = None) -> None:
    """Gini impurity and entropy of a two-class node against the share of class 1."""
    import matplotlib.pyplot as plt

    p = torch.linspace(0, 1, 201, dtype=DTYPE)
    counts = torch.stack([1 - p, p], dim=1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(p, entropy(counts), lw=2, label="entropy (bits), maximum 1")
    ax.plot(p, gini(counts), lw=2, label="Gini impurity, maximum 0.5")
    ax.plot(p, 2 * gini(counts), ":", c="tab:orange", label="Gini impurity x 2, to compare shapes")
    ax.set(
        title="Impurity of a node with two classes",
        xlabel="share of class 1 in the node",
        ylabel="impurity",
        xlim=(0, 1),
        ylim=(0, 1.05),
    )
    ax.legend(fontsize=8, loc="lower center")
    _show_or_save(fig, out)


def plot_tree_depth(out: Path | None = None) -> None:
    """Regions of a tree on the moons as its depth grows: 1, 2, 3 and fully grown."""
    import matplotlib.pyplot as plt

    X_tr, X_te, y_tr, y_te = make_moons_split()
    gx, gy, grid = _moons_grid()
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for ax, depth in zip(axes, [1, 2, 3, None], strict=True):
        tree = fit_tree(X_tr, y_tr, 2, **({} if depth is None else {"max_depth": depth}))
        p = predict_tree(tree, grid)[:, 1].reshape(gx.shape)
        ax.contourf(gx, gy, p, levels=[0, 0.5, 1], colors=["#c6dbef", "#fcbba1"])
        ax.contour(gx, gy, p, levels=[0.5], colors="k", linewidths=1)
        ax.scatter(*X_tr[y_tr == 0].T, s=8, c="tab:blue")
        ax.scatter(*X_tr[y_tr == 1].T, s=8, c="tab:red")
        train = accuracy(predict_tree(tree, X_tr).argmax(1), y_tr)
        test = accuracy(predict_tree(tree, X_te).argmax(1), y_te)
        name = f"depth {depth}" if depth else f"fully grown, depth {tree_depth(tree)}"
        ax.set(title=f"Tree, {name}\ntrain {train:.1%}, test {test:.1%}", xlabel="x1", ylabel="x2")
    _show_or_save(fig, out)


def plot_forest_curve(out: Path | None = None) -> None:
    """Test accuracy of a random forest as trees are added, against one fully grown tree."""
    import matplotlib.pyplot as plt

    X_tr, X_te, y_tr, y_te = make_moons_split()
    trees, _ = fit_forest(X_tr, y_tr, 2, n_trees=200)
    probs = torch.cumsum(torch.stack([predict_tree(t, X_te)[:, 1] for t in trees]), 0)
    counts = torch.arange(1, len(trees) + 1, dtype=DTYPE).unsqueeze(1)
    acc = ((probs / counts >= 0.5).long() == y_te).to(DTYPE).mean(1)
    single = accuracy(predict_tree(fit_tree(X_tr, y_tr, 2), X_te).argmax(1), y_te)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(range(1, len(trees) + 1), acc, label="random forest")
    ax.axhline(single, ls="--", c="gray", label=f"one fully grown tree ({single:.1%})")
    ax.set(
        title="Random forest: adding trees does not overfit",
        xlabel="number of trees",
        ylabel="test accuracy",
    )
    ax.legend(fontsize=8, loc="lower right")
    _show_or_save(fig, out)


def plot_boosting_example(out: Path | None = None) -> None:
    """The worked boosting example: targets 1, 3, 8, two single-split trees, learning rate 0.5."""
    import matplotlib.pyplot as plt

    y = [1.0, 3.0, 8.0]
    # Leaf value each tree gives to samples 1, 2, 3: tree 1 separates sample 3, tree 2 sample 1.
    trees = [[-2.0, -2.0, 4.0], [-2.0, 1.0, 1.0]]
    preds = [[sum(y) / 3] * 3]
    for h in trees:
        preds.append([f + 0.5 * v for f, v in zip(preds[-1], h, strict=True)])
    titles = ["Start: predict the mean", "After tree 1 (half step)", "After tree 2 (half step)"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, title, F in zip(axes, titles, preds, strict=True):
        sse = sum((a - b) ** 2 for a, b in zip(y, F, strict=True))
        for i, (yi, fi) in enumerate(zip(y, F, strict=True)):
            x = i + 1
            ax.plot(
                [x - 0.25, x + 0.25],
                [fi, fi],
                c="tab:blue",
                lw=3,
                label="prediction F" if i == 0 else None,
            )
            ax.scatter([x], [yi], c="k", zorder=3, s=40, label="target y" if i == 0 else None)
            if yi != fi:
                ax.annotate(
                    "",
                    xy=(x, yi),
                    xytext=(x, fi),
                    arrowprops={"arrowstyle": "->", "color": "tab:red", "lw": 1.5},
                )
                ax.text(x + 0.08, (yi + fi) / 2, f"{yi - fi:+g}", color="tab:red", va="center")
            else:
                ax.text(x + 0.3, yi, "0", color="tab:red", va="center")
        ax.set(
            title=f"{title}\nsum of squared errors {sse:g}",
            xticks=[1, 2, 3],
            xticklabels=["sample 1", "sample 2", "sample 3"],
            xlim=(0.4, 3.6),
            ylim=(0, 9),
        )
    axes[0].set_ylabel("value")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].set_xlabel(
        "red arrows: residuals y − F, which the next tree is trained to predict", color="tab:red"
    )
    _show_or_save(fig, out)


def plot_boosting_steps(out: Path | None = None) -> None:
    """Boosting with depth-1 trees fitting a noisy sine curve after 1, 3, 10 and 100 trees."""
    import matplotlib.pyplot as plt

    gen = torch.Generator().manual_seed(0)
    x = torch.sort(6 * torch.rand(80, generator=gen, dtype=DTYPE)).values
    y = torch.sin(x) + 0.2 * torch.randn(80, generator=gen, dtype=DTYPE)
    X = x.unsqueeze(1)
    grid = torch.linspace(0, 6, 400, dtype=DTYPE).unsqueeze(1)
    f0, trees = fit_boosting_regression(X, y, n_trees=100, learning_rate=0.3)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for ax, m in zip(axes, [1, 3, 10, 100], strict=True):
        fit = f0 + 0.3 * sum(predict_tree(t, grid) for t in trees[:m])
        mse = ((f0 + 0.3 * sum(predict_tree(t, X) for t in trees[:m]) - y) ** 2).mean()
        ax.scatter(x, y, s=10, c="gray")
        ax.plot(grid, fit, c="tab:red", lw=2)
        label = "tree" if m == 1 else "trees"
        ax.set(title=f"after {m} {label}: training MSE {mse:.3f}", xlabel="x", ylabel="y")
    _show_or_save(fig, out)


# ---------------------------------------------------------------------------
# Tests (collected by pytest)
# ---------------------------------------------------------------------------


def test_impurities_on_a_known_node():
    counts = torch.tensor([6.0, 4.0], dtype=DTYPE)
    assert abs(gini(counts).item() - 0.48) < 1e-12
    assert abs(entropy(counts).item() - 0.971) < 1e-3
    assert (
        gini(torch.tensor([10.0, 0.0])).item() == 0
        and entropy(torch.tensor([10.0, 0.0])).item() == 0
    )


def test_first_split_matches_sklearn():
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    X_tr, _, y_tr, _ = make_moons_split()
    j, threshold, _ = best_split(X_tr, y_tr, 2, range(2))
    ref = DecisionTreeClassifier(max_depth=1).fit(X_tr.numpy(), y_tr.numpy()).tree_
    assert j == ref.feature[0] and abs(threshold - ref.threshold[0]) < 1e-6
    target = X_tr[:, 0] ** 2 + 0.1 * X_tr[:, 1]
    j, threshold, _ = best_split(X_tr, target, None, range(2))
    ref = DecisionTreeRegressor(max_depth=1).fit(X_tr.numpy(), target.numpy()).tree_
    assert j == ref.feature[0] and abs(threshold - ref.threshold[0]) < 1e-6


def test_full_tree_fits_training_data_and_matches_sklearn_depth_3():
    from sklearn.tree import DecisionTreeClassifier

    X_tr, X_te, y_tr, y_te = make_moons_split()
    deep = fit_tree(X_tr, y_tr, 2)
    assert accuracy(predict_tree(deep, X_tr).argmax(1), y_tr) == 1.0
    ours = predict_tree(fit_tree(X_tr, y_tr, 2, max_depth=3), X_te).argmax(1)
    ref = DecisionTreeClassifier(max_depth=3).fit(X_tr.numpy(), y_tr.numpy()).predict(X_te.numpy())
    assert (ours.numpy() == ref).mean() > 0.99


def test_forest_beats_a_single_deep_tree():
    X_tr, X_te, y_tr, y_te = make_moons_split()
    deep = fit_tree(X_tr, y_tr, 2)
    trees, oob = fit_forest(X_tr, y_tr, 2, n_trees=50)
    tree_acc = accuracy(predict_tree(deep, X_te).argmax(1), y_te)
    forest_acc = accuracy(predict_forest(trees, X_te).argmax(1), y_te)
    assert forest_acc > tree_acc and abs(oob - forest_acc) < 0.05


def test_boosting_training_loss_decreases():
    X_tr, _, y_tr, _ = make_moons_split()
    _, _, h = fit_boosting(X_tr, y_tr, n_trees=50)
    losses = torch.tensor(h["train_loss"])
    assert (losses[1:] <= losses[:-1] + 1e-12).all() and losses[-1] < 0.5 * losses[0]


def test_regression_boosting_matches_the_worked_example():
    # Targets 1, 3, 8 with stumps and learning rate 0.5: the residuals shrink from
    # (-3, -1, 4) to (-2, 0, 2), a squared error of 26 then 8.
    X = torch.tensor([[1.0], [2.0], [3.0]], dtype=DTYPE)
    y = torch.tensor([1.0, 3.0, 8.0], dtype=DTYPE)
    f0, trees = fit_boosting_regression(X, y, n_trees=1, learning_rate=0.5)
    F = f0 + 0.5 * predict_tree(trees[0], X)
    assert torch.allclose(y - F, torch.tensor([-2.0, 0.0, 2.0], dtype=DTYPE))


def test_averaging_variance_formula():
    # B correlated variables with variance s2 and pairwise correlation rho: the variance of
    # their mean is rho * s2 + (1 - rho) * s2 / B.
    gen = torch.Generator().manual_seed(0)
    B, rho, s2 = 10, 0.3, 4.0
    shared = torch.randn(200_000, 1, generator=gen, dtype=DTYPE)
    own = torch.randn(200_000, B, generator=gen, dtype=DTYPE)
    Z = math.sqrt(s2) * (math.sqrt(rho) * shared + math.sqrt(1 - rho) * own)
    expected = rho * s2 + (1 - rho) * s2 / B
    assert abs(Z.mean(1).var().item() - expected) < 0.02


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = make_moons_split()
    for depth in (1, 3, None):
        tree = fit_tree(X_tr, y_tr, 2, **({} if depth is None else {"max_depth": depth}))
        train = accuracy(predict_tree(tree, X_tr).argmax(1), y_tr)
        test = accuracy(predict_tree(tree, X_te).argmax(1), y_te)
        print(f"tree depth {tree_depth(tree)}: train {train:.3f}, test {test:.3f}")
    trees, oob = fit_forest(X_tr, y_tr, 2, n_trees=100)
    test = accuracy((predict_forest(trees, X_te)[:, 1] >= 0.5).long(), y_te)
    print(f"random forest, 100 trees: test {test:.3f}, out-of-bag {oob:.3f}")
    for lr in (0.5, 0.1):
        _, _, h = fit_boosting(X_tr, y_tr, n_trees=300, learning_rate=lr, X_test=X_te, y_test=y_te)
        best = int(torch.tensor(h["test_loss"]).argmin()) + 1
        print(f"boosting lr {lr}: best test loss {min(h['test_loss']):.3f} at {best} trees")
        last, err = h["test_loss"][-1], h["test_error"][99]
        print(f"  test loss at 300 trees {last:.3f}, test error at 100 trees {err:.3f}")
    save = "--save" in sys.argv
    plot_impurity(out=ASSETS / "trees-impurity.png" if save else None)
    plot_tree_depth(out=ASSETS / "trees-depth.png" if save else None)
    plot_boundaries(out=ASSETS / "trees-boundaries.png" if save else None)
    plot_forest_curve(out=ASSETS / "forest-curve.png" if save else None)
    plot_boosting_example(out=ASSETS / "boosting-worked-example.png" if save else None)
    plot_boosting_steps(out=ASSETS / "boosting-steps.png" if save else None)
    plot_boosting_curve(out=ASSETS / "boosting-curve.png" if save else None)
