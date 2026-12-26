"""Training mechanics: initialization, normalization, dropout and the checks that catch bugs.

Batch normalization, layer normalization and dropout are written by hand and compared with
their PyTorch modules. The experiments train small MLPs on the 8 x 8 digits from
scikit-learn: activation spread for different initializations, a deep network with and
without batch normalization, overfitting with and without dropout, and loss curves for
three learning rates.

Run the demo:    uv run python 02-mlps-cnns/code/training.py
Save figures:    add --save (writes init-activations.png, normalization-regions.png,
                 batchnorm-training.png,
                 dropout-overfitting.png and learning-rate-curves.png to 02-mlps-cnns/assets/)
Run the tests:   uv run pytest 02-mlps-cnns
"""

import math
import sys
from pathlib import Path

import torch
from torch import nn

DTYPE = torch.float64
ASSETS = Path(__file__).resolve().parent.parent / "assets"

# ---------------------------------------------------------------------------
# Hand-written layers
# ---------------------------------------------------------------------------


def batch_norm(x, gamma, beta, running_mean, running_var, training, momentum=0.1, eps=1e-5):
    """Batch normalization over the batch dimension. In training it normalizes with the
    batch statistics and updates the running averages in place (unbiased variance, as
    PyTorch does); in evaluation it uses the running averages."""
    if training:
        mean = x.mean(0)
        var = x.var(0, unbiased=False)
        running_mean.mul_(1 - momentum).add_(momentum * mean)
        running_var.mul_(1 - momentum).add_(momentum * x.var(0, unbiased=True))
    else:
        mean, var = running_mean, running_var
    return gamma * (x - mean) / torch.sqrt(var + eps) + beta


def layer_norm(x, gamma, beta, eps=1e-5):
    """Layer normalization: the same steps over the features of each sample."""
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    return gamma * (x - mean) / torch.sqrt(var + eps) + beta


def dropout(x, p, training, gen=None):
    """Inverted dropout: zero each value with probability p and scale the rest by 1 / (1 - p),
    so the expected value is unchanged and evaluation needs no rescaling."""
    if not training or p == 0:
        return x
    keep = (torch.rand(x.shape, generator=gen, dtype=x.dtype) >= p).to(x.dtype)
    return x * keep / (1 - p)


def clip_grad_norm(grads, max_norm):
    """Rescale a list of gradients so that their combined norm is at most max_norm."""
    total = torch.sqrt(sum((g**2).sum() for g in grads))
    scale = min(1.0, max_norm / (total.item() + 1e-12))
    return [g * scale for g in grads], total.item()


def smoothed_targets(y, n_classes, eps):
    """Label smoothing: (1 - eps) on the true class plus eps / K spread over all classes."""
    return (1 - eps) * nn.functional.one_hot(y, n_classes).to(DTYPE) + eps / n_classes


# ---------------------------------------------------------------------------
# Data and models
# ---------------------------------------------------------------------------


def load_digits_split(seed=0, n_train=None):
    """The 8 x 8 digits scaled to [0, 1]; 75% training and 25% test, or n_train training."""
    from sklearn.datasets import load_digits

    d = load_digits()
    X = torch.tensor(d.data, dtype=torch.float32) / 16
    y = torch.tensor(d.target)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    cut = int(0.75 * len(X))
    tr, te = perm[:cut], perm[cut:]
    if n_train is not None:
        tr = tr[:n_train]
    return X[tr], y[tr], X[te], y[te]


def mlp(sizes, batchnorm=False, p_drop=0.0):
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2:
            if batchnorm:
                layers.append(nn.BatchNorm1d(b))
            layers.append(nn.ReLU())
            if p_drop:
                layers.append(nn.Dropout(p_drop))
    return nn.Sequential(*layers)


def fit(model, X, y, X_test, y_test, epochs, lr, opt="sgd", batch=64, momentum=0.0, seed=0):
    """Train with cross-entropy; return per-epoch training loss, test loss and test accuracy."""
    torch.manual_seed(seed)
    if opt == "sgd":
        optim = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    else:
        optim = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    hist = {"train_loss": [], "test_loss": [], "test_acc": []}
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=gen)
        for s in range(0, len(X), batch):
            idx = perm[s : s + batch]
            optim.zero_grad()
            nn.functional.cross_entropy(model(X[idx]), y[idx]).backward()
            optim.step()
        model.eval()
        with torch.no_grad():
            train_loss = nn.functional.cross_entropy(model(X), y).item()
            out = model(X_test)
            hist["train_loss"].append(train_loss)
            hist["test_loss"].append(nn.functional.cross_entropy(out, y_test).item())
            hist["test_acc"].append((out.argmax(1) == y_test).float().mean().item())
    return hist


def activation_spread(gain, depth=20, width=256, seed=0):
    """Standard deviation of each hidden layer's ReLU outputs at initialization, for weights
    drawn with variance gain / fan_in, on 512 digit images."""
    X, _, _, _ = load_digits_split()
    gen = torch.Generator().manual_seed(seed)
    a = X[:512].double()
    stds = []
    n_in = a.shape[1]
    for _ in range(depth):
        W = torch.randn(width, n_in, generator=gen, dtype=DTYPE) * math.sqrt(gain / n_in)
        a = torch.relu(a @ W.T)
        stds.append(a.std().item())
        n_in = width
    return stds


# ---------------------------------------------------------------------------
# Experiments behind the figures
# ---------------------------------------------------------------------------


def run_batchnorm_experiment(epochs=25):
    """A 10-hidden-layer MLP with PyTorch's default initialization, with and without batch norm,
    trained with SGD and momentum."""
    X, y, Xt, yt = load_digits_split()
    sizes = [64] + [128] * 10 + [10]
    out = {}
    for bn in (False, True):
        torch.manual_seed(0)
        model = mlp(sizes, batchnorm=bn)
        out[bn] = fit(model, X, y, Xt, yt, epochs=epochs, lr=0.01, batch=32, momentum=0.9)
    return out


def run_dropout_experiment(epochs=400):
    """A wide MLP trained on only 200 images, with and without dropout."""
    X, y, Xt, yt = load_digits_split(n_train=200)
    out = {}
    for p in (0.0, 0.5):
        torch.manual_seed(0)
        model = mlp([64, 1024, 1024, 10], p_drop=p)
        out[p] = fit(model, X, y, Xt, yt, epochs=epochs, lr=1e-3, opt="adam", batch=200)
    return out


def run_learning_rate_experiment(epochs=40):
    X, y, Xt, yt = load_digits_split()
    out = {}
    for lr in (0.002, 0.1, 3.0):
        torch.manual_seed(0)
        out[lr] = fit(mlp([64, 128, 10]), X, y, Xt, yt, epochs=epochs, lr=lr)
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _show_or_save(fig, out: Path | None) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=100)
        plt.close(fig)
    else:
        plt.show()


def plot_norm_regions(out: Path | None = None) -> None:
    """Four activation tensors (samples N x channels C x positions H, W) drawn as boxes, with the
    values that share one mean and variance shaded, for batch, layer, instance and group norm."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    n_samples, n_channels, cell_h = 4, 6, 0.5
    depth = (1.4, 1.0)  # direction of the H, W axis on the page

    def pt(n, c, d):
        return (n + d * depth[0], c * cell_h + d * depth[1])

    def cuboid(ax, ox, n0, n1, c0, c1, face, edge, lw, alpha):
        corners = {
            "front": [(n0, c0, 0), (n1, c0, 0), (n1, c1, 0), (n0, c1, 0)],
            "top": [(n0, c1, 0), (n1, c1, 0), (n1, c1, 1), (n0, c1, 1)],
            "side": [(n1, c0, 0), (n1, c0, 1), (n1, c1, 1), (n1, c1, 0)],
        }
        for name in ("side", "top", "front"):
            xy = [(pt(*q)[0] + ox, pt(*q)[1]) for q in corners[name]]
            ax.add_patch(
                Polygon(xy, closed=True, facecolor=face, edgecolor=edge, lw=lw, alpha=alpha)
            )

    panels = [
        ("Batch norm", (0, n_samples, 2, 3), "one channel,\nall samples"),
        ("Layer norm", (1, 2, 0, n_channels), "one sample,\nall channels"),
        ("Instance norm", (1, 2, 2, 3), "one sample,\none channel"),
        ("Group norm", (1, 2, 3, n_channels), "one sample,\na group of channels"),
    ]
    fig, ax = plt.subplots(figsize=(15, 3.9))
    for k, (title, (n0, n1, c0, c1), caption) in enumerate(panels):
        ox = k * 7.2
        cuboid(ax, ox, 0, n_samples, 0, n_channels, "#f2f2f2", "#888888", 0.8, 1.0)
        for n in range(1, n_samples):  # grid lines on the front face
            ax.plot([ox + n, ox + n], [0, n_channels * cell_h], c="#bbbbbb", lw=0.6)
        for c in range(1, n_channels):
            ax.plot([ox, ox + n_samples], [c * cell_h, c * cell_h], c="#bbbbbb", lw=0.6)
        if title == "Group norm":  # boundary between the two groups of channels
            ax.plot([ox, ox + n_samples], [3 * cell_h, 3 * cell_h], c="#444444", lw=1.6)
        cuboid(ax, ox, n0, n1, c0, c1, "#7F77DD", "#3C3489", 1.0, 0.85)
        top = n_channels * cell_h + depth[1]
        ax.text(ox + 2.6, top + 0.55, title, ha="center", fontsize=13, weight="bold")
        ax.text(ox + n_samples / 2, -0.35, "N (samples)", ha="center", va="top", fontsize=9)
        ax.text(ox - 0.25, cell_h, "C", ha="right", va="center", fontsize=10)
        hx, hy = pt(n_samples, n_channels, 0.5)
        ax.text(ox + hx + 0.2, hy, "H, W", ha="left", va="center", fontsize=9)
        ax.text(ox + 2.6, -1.0, caption, ha="center", va="top", fontsize=11)
    ax.set_xlim(-1, 4 * 7.2 - 0.6)
    ax.set_ylim(-1.9, n_channels * cell_h + depth[1] + 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    _show_or_save(fig, out)


def plot_init(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for gain, label in [
        (1.0, "variance 1 / n (too small for ReLU)"),
        (2.0, "variance 2 / n (He)"),
        (3.0, "variance 3 / n (too large)"),
    ]:
        s = activation_spread(gain)
        ax.semilogy(range(1, len(s) + 1), s, marker="o", ms=4, label=label)
    ax.set(
        title="Spread of ReLU activations through 20 layers at initialization",
        xlabel="layer",
        ylabel="standard deviation (log scale)",
    )
    ax.legend(fontsize=9)
    _show_or_save(fig, out)


def plot_batchnorm(res, out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for bn, c, label in [
        (False, "tab:blue", "without batch norm"),
        (True, "tab:red", "with batch norm"),
    ]:
        h = res[bn]
        e = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(e, h["train_loss"], c=c, label=label)
        axes[1].plot(e, h["test_acc"], c=c, label=label)
    axes[0].set(
        title="Training loss, 10 hidden layers, SGD with momentum",
        xlabel="epoch",
        ylabel="cross-entropy (log scale)",
        yscale="log",
    )
    axes[1].set(title="Test accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0, 1))
    axes[0].legend()
    _show_or_save(fig, out)


def plot_dropout(res, out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for p, c, label in [(0.0, "tab:blue", "no dropout"), (0.5, "tab:red", "dropout 0.5")]:
        h = res[p]
        e = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(e, h["train_loss"], c=c, ls="--", label=f"{label}, training")
        axes[0].plot(e, h["test_loss"], c=c, label=f"{label}, test")
        axes[1].plot(e, h["test_acc"], c=c, label=label)
    axes[0].set(
        title="Loss, 200 training images", xlabel="epoch", ylabel="cross-entropy", yscale="log"
    )
    axes[1].set(title="Test accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0.7, 1))
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    _show_or_save(fig, out)


def plot_learning_rates(res, out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lr, c, label in [
        (0.002, "tab:blue", "0.002: too low, slow"),
        (0.1, "tab:green", "0.1: good"),
        (3.0, "tab:red", "3.0: too high, unstable"),
    ]:
        h = res[lr]
        ax.plot(
            range(1, len(h["train_loss"]) + 1), h["train_loss"], c=c, label=f"learning rate {label}"
        )
    ax.axhline(math.log(10), c="gray", ls=":", lw=1)
    ax.text(
        12,
        math.log(10) * 0.86,
        "log 10 = 2.30, the loss of a uniform guess",
        fontsize=8,
        color="gray",
    )
    ax.set(
        title="Training loss for three learning rates (SGD)",
        xlabel="epoch",
        ylabel="cross-entropy (log scale)",
        yscale="log",
    )
    ax.legend(fontsize=9)
    _show_or_save(fig, out)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_batch_norm_matches_pytorch_in_train_and_eval_mode():
    gen = torch.Generator().manual_seed(0)
    ref = nn.BatchNorm1d(5).double()
    with torch.no_grad():
        ref.weight.copy_(torch.rand(5, generator=gen, dtype=DTYPE) + 0.5)
        ref.bias.copy_(torch.randn(5, generator=gen, dtype=DTYPE))
    rm, rv = torch.zeros(5, dtype=DTYPE), torch.ones(5, dtype=DTYPE)
    for _ in range(3):
        x = torch.randn(16, 5, generator=gen, dtype=DTYPE) * 3 + 1
        ours = batch_norm(x, ref.weight.detach(), ref.bias.detach(), rm, rv, training=True)
        assert torch.allclose(ours, ref.train()(x))
    assert torch.allclose(rm, ref.running_mean) and torch.allclose(rv, ref.running_var)
    x = torch.randn(4, 5, generator=gen, dtype=DTYPE)
    ours = batch_norm(x, ref.weight.detach(), ref.bias.detach(), rm, rv, training=False)
    assert torch.allclose(ours, ref.eval()(x))


def test_layer_norm_matches_pytorch():
    x = torch.randn(4, 6, generator=torch.Generator().manual_seed(1), dtype=DTYPE)
    ref = nn.LayerNorm(6).double()
    assert torch.allclose(layer_norm(x, ref.weight.detach(), ref.bias.detach()), ref(x))


def test_dropout_keeps_the_mean_and_is_off_in_eval():
    gen = torch.Generator().manual_seed(2)
    x = torch.ones(200_000, dtype=DTYPE)
    out = dropout(x, 0.3, training=True, gen=gen)
    assert abs((out == 0).double().mean().item() - 0.3) < 0.01
    assert abs(out.mean().item() - 1.0) < 0.01
    assert torch.equal(dropout(x, 0.3, training=False), x)


def test_he_initialization_keeps_the_spread_steady():
    he, small, large = activation_spread(2.0), activation_spread(1.0), activation_spread(3.0)
    assert 0.5 < he[-1] / he[0] < 2
    assert small[-1] / small[0] < 0.01 and large[-1] / large[0] > 20


def test_initial_loss_is_close_to_log_k():
    X, y, _, _ = load_digits_split()
    torch.manual_seed(0)
    with torch.no_grad():
        loss = nn.functional.cross_entropy(mlp([64, 128, 10])(X), y).item()
    assert abs(loss - math.log(10)) < 0.1


def test_network_can_overfit_one_batch():
    X, y, _, _ = load_digits_split()
    torch.manual_seed(0)
    model = mlp([64, 128, 10])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(200):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(X[:32]), y[:32])
        loss.backward()
        opt.step()
    assert loss.item() < 1e-3


def test_clip_grad_norm_matches_pytorch():
    gen = torch.Generator().manual_seed(3)
    params = [nn.Parameter(torch.randn(3, 4, generator=gen, dtype=DTYPE)) for _ in range(2)]
    for p in params:
        p.grad = torch.randn(p.shape, generator=gen, dtype=DTYPE) * 10
    ours, total = clip_grad_norm([p.grad.clone() for p in params], max_norm=1.0)
    ref_total = nn.utils.clip_grad_norm_(params, max_norm=1.0)
    assert abs(total - ref_total.item()) < 1e-9
    assert all(torch.allclose(o, p.grad) for o, p in zip(ours, params, strict=True))


def test_label_smoothing_matches_pytorch():
    gen = torch.Generator().manual_seed(4)
    logits = torch.randn(8, 5, generator=gen, dtype=DTYPE)
    y = torch.randint(0, 5, (8,), generator=gen)
    t = smoothed_targets(y, 5, 0.1)
    ours = -(t * torch.log_softmax(logits, 1)).sum(1).mean()
    assert torch.allclose(ours, nn.functional.cross_entropy(logits, y, label_smoothing=0.1))


def test_fp16_underflow_and_loss_scaling():
    grad = 1e-8
    assert torch.tensor(grad, dtype=torch.float16).item() == 0.0
    assert torch.tensor(grad * 1024, dtype=torch.float16).item() > 0
    assert torch.tensor(grad, dtype=torch.bfloat16).item() > 0


if __name__ == "__main__":
    for g in (1.0, 2.0, 3.0):
        s = activation_spread(g)
        print(f"gain {g}: std layer 1 {s[0]:.3f}, layer 10 {s[9]:.3g}, layer 20 {s[-1]:.3g}")
    X, y, _, _ = load_digits_split()
    torch.manual_seed(0)
    with torch.no_grad():
        print("initial loss:", nn.functional.cross_entropy(mlp([64, 128, 10])(X), y).item())
    bn = run_batchnorm_experiment()
    for k, h in bn.items():
        print(
            f"batchnorm={k}: loss {h['train_loss'][0]:.3f} -> {h['train_loss'][-1]:.3f}, "
            f"acc after 5 {h['test_acc'][4]:.3f}, final {h['test_acc'][-1]:.3f}"
        )
    dr = run_dropout_experiment()
    for k, h in dr.items():
        best = min(h["test_loss"])
        print(
            f"dropout={k}: final train {h['train_loss'][-1]:.4f}, test loss min {best:.3f} "
            f"at {h['test_loss'].index(best) + 1}, final {h['test_loss'][-1]:.3f}, "
            f"final acc {h['test_acc'][-1]:.3f}"
        )
    lr = run_learning_rate_experiment()
    for k, h in lr.items():
        print(
            f"lr={k}: losses {[round(v, 3) for v in h['train_loss'][::8]]}, "
            f"final acc {h['test_acc'][-1]:.3f}"
        )
    save = "--save" in sys.argv
    plot_init(out=ASSETS / "init-activations.png" if save else None)
    plot_norm_regions(out=ASSETS / "normalization-regions.png" if save else None)
    plot_batchnorm(bn, out=ASSETS / "batchnorm-training.png" if save else None)
    plot_dropout(dr, out=ASSETS / "dropout-overfitting.png" if save else None)
    plot_learning_rates(lr, out=ASSETS / "learning-rate-curves.png" if save else None)
