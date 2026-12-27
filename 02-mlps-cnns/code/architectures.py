"""CNN architectures: residual blocks, ResNet-18 and ResNet-50, and MobileNetV2's inverted
residual block, written in PyTorch, plus an experiment showing why residual connections are
needed to train deep networks.

The experiment trains plain and residual CNNs with 10 and 50 layers on the 8 x 8 digits from
scikit-learn. The deep plain network trains worse than the shallow one (the degradation
problem); the deep residual network does not.

Run the demo:    uv run python 02-mlps-cnns/code/architectures.py
Save figures:    add --save (writes residual-blocks.png, resnet-layout.png,
                 inverted-residual.png, plain-vs-residual.png, inception.png, dense-block.png,
                 squeeze-excitation.png and resnext-block.png to 02-mlps-cnns/assets/)
Run the tests:   uv run pytest 02-mlps-cnns
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conv import load_digits_images  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / "assets"

# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def conv_bn(c_in, c_out, k, stride=1):
    """Convolution without bias (batch norm has its own shift) followed by batch norm."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False),
        nn.BatchNorm2d(c_out),
    )


def shortcut(c_in, c_out, stride):
    """Identity when the shape is unchanged, otherwise a 1 x 1 projection with the stride."""
    if stride == 1 and c_in == c_out:
        return nn.Identity()
    return conv_bn(c_in, c_out, 1, stride)


class BasicBlock(nn.Module):
    """Two 3 x 3 convolutions plus a shortcut: y = ReLU(F(x) + x). Used in ResNet-18 and -34."""

    expansion = 1

    def __init__(self, c_in, c_mid, stride=1):
        super().__init__()
        c_out = c_mid * self.expansion
        self.f = nn.Sequential(conv_bn(c_in, c_mid, 3, stride), nn.ReLU(), conv_bn(c_mid, c_out, 3))
        self.shortcut = shortcut(c_in, c_out, stride)

    def forward(self, x):
        return F.relu(self.f(x) + self.shortcut(x))


class Bottleneck(nn.Module):
    """1 x 1 reduce, 3 x 3, 1 x 1 expand by 4, plus a shortcut. Used in ResNet-50 and deeper."""

    expansion = 4

    def __init__(self, c_in, c_mid, stride=1):
        super().__init__()
        c_out = c_mid * self.expansion
        self.f = nn.Sequential(
            conv_bn(c_in, c_mid, 1),
            nn.ReLU(),
            conv_bn(c_mid, c_mid, 3, stride),
            nn.ReLU(),
            conv_bn(c_mid, c_out, 1),
        )
        self.shortcut = shortcut(c_in, c_out, stride)

    def forward(self, x):
        return F.relu(self.f(x) + self.shortcut(x))


class InvertedResidual(nn.Module):
    """MobileNetV2 block: 1 x 1 expand by t, depthwise 3 x 3, 1 x 1 project with no ReLU after
    it (a linear bottleneck). The shortcut is used only when the shape is unchanged."""

    def __init__(self, c_in, c_out, stride=1, t=6):
        super().__init__()
        c_mid = c_in * t
        self.f = nn.Sequential(
            conv_bn(c_in, c_mid, 1),
            nn.ReLU6(),
            nn.Conv2d(c_mid, c_mid, 3, stride, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.ReLU6(),
            conv_bn(c_mid, c_out, 1),
        )
        self.use_shortcut = stride == 1 and c_in == c_out

    def forward(self, x):
        return x + self.f(x) if self.use_shortcut else self.f(x)


# ---------------------------------------------------------------------------
# ResNet
# ---------------------------------------------------------------------------


class ResNet(nn.Module):
    """Stem, four stages that halve the resolution and double the width, then global average
    pooling and a linear classifier."""

    def __init__(self, block, blocks_per_stage, n_classes=1000):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(3, 64, 7, stride=2), nn.ReLU(), nn.MaxPool2d(3, stride=2, padding=1)
        )
        stages, c_in = [], 64
        for i, n in enumerate(blocks_per_stage):
            c_mid = 64 * 2**i
            layers = []
            for j in range(n):
                stride = 2 if (i > 0 and j == 0) else 1  # stage 1 is already downsampled
                layers.append(block(c_in, c_mid, stride))
                c_in = c_mid * block.expansion
            stages.append(nn.Sequential(*layers))
        self.stages = nn.ModuleList(stages)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, n_classes))

    def forward(self, x, return_shapes=False):
        shapes = []
        x = self.stem(x)
        shapes.append(tuple(x.shape[1:]))
        for stage in self.stages:
            x = stage(x)
            shapes.append(tuple(x.shape[1:]))
        out = self.head(x)
        return (out, shapes) if return_shapes else out


def resnet18():
    return ResNet(BasicBlock, [2, 2, 2, 2])


def resnet50():
    return ResNet(Bottleneck, [3, 4, 6, 3])


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Experiment: plain versus residual networks on the digits
# ---------------------------------------------------------------------------


class SmallBlock(nn.Module):
    """Two 3 x 3 convolutions with batch norm, with or without the shortcut."""

    def __init__(self, c, residual):
        super().__init__()
        self.f = nn.Sequential(conv_bn(c, c, 3), nn.ReLU(), conv_bn(c, c, 3))
        self.residual = residual

    def forward(self, x):
        return F.relu(self.f(x) + x) if self.residual else F.relu(self.f(x))


def small_net(blocks, residual, c=16):
    """A stem convolution, `blocks` blocks of two convolutions and a linear layer: 2 * blocks + 2
    weight layers, so 4 blocks give 10 layers and 24 blocks give 50."""
    return nn.Sequential(
        conv_bn(1, c, 3),
        nn.ReLU(),
        *[SmallBlock(c, residual) for _ in range(blocks)],
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(c, 10),
    )


def train(model, X, y, epochs=30, lr=0.05, batch=64, seed=0):
    """SGD with momentum and a cosine schedule; returns the training loss of each epoch."""
    optim = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, epochs)
    gen = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(epochs):
        model.train()
        perm, total = torch.randperm(len(X), generator=gen), 0.0
        for s in range(0, len(X), batch):
            idx = perm[s : s + batch]
            optim.zero_grad()
            loss = F.cross_entropy(model(X[idx]), y[idx])
            loss.backward()
            optim.step()
            total += loss.item() * len(idx)
        losses.append(total / len(X))
        sched.step()
    return losses


def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def grad_norms_at_init(blocks, residual, X, y, seed=0):
    """Gradient norm of every convolution's weights on one batch, before any training."""
    torch.manual_seed(seed)
    model = small_net(blocks, residual)
    F.cross_entropy(model(X[:256]), y[:256]).backward()
    return [m.weight.grad.norm().item() for m in model.modules() if isinstance(m, nn.Conv2d)]


def run_experiment(depths=(4, 24), epochs=30, seed=0):
    X, y, X_test, y_test = load_digits_images(seed)
    res = {}
    for blocks in depths:
        for residual in (False, True):
            torch.manual_seed(seed)
            model = small_net(blocks, residual)
            losses = train(model, X, y, epochs=epochs, seed=seed)
            res[(2 * blocks + 2, residual)] = {
                "losses": losses,
                "test_acc": accuracy(model, X_test, y_test),
            }
    grads = {r: grad_norms_at_init(max(depths), r, X, y, seed) for r in (False, True)}
    return res, grads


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


def _box(ax, x, y, w, h, text, fc="lavender", ec="slateblue", fontsize=11):
    import matplotlib.patches as patches

    ax.add_patch(
        patches.FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1
        )
    )
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)


def _arrow(ax, x0, y0, x1, y1, **kw):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "->", "lw": 1.2, **kw})


def _block_column(ax, x, title, x_label, layers, out_label, shortcut_label):
    """Draw one residual block top to bottom: input, layers, addition, ReLU, output."""
    from matplotlib.patches import Circle

    ax.text(x, 9.6, title, ha="center", va="center", fontsize=13, weight="bold")
    ax.text(x, 8.9, x_label, ha="center", va="center", fontsize=11)
    ys = [7.8 - 1.3 * i for i in range(len(layers))]
    _arrow(ax, x, 8.65, x, ys[0] + 0.4)
    for i, (text, y) in enumerate(zip(layers, ys, strict=True)):
        _box(ax, x, y, 2.6, 0.8, text)
        if i + 1 < len(layers):
            _arrow(ax, x, y - 0.4, x, ys[i + 1] + 0.4)
    y_add = ys[-1] - 1.2
    _arrow(ax, x, ys[-1] - 0.4, x, y_add + 0.25)
    ax.add_patch(Circle((x, y_add), 0.25, fc="white", ec="black"))
    ax.text(x, y_add, "+", ha="center", va="center", fontsize=14)
    ax.text(x, y_add - 0.75, "ReLU", ha="center", va="center", fontsize=11)
    _arrow(ax, x, y_add - 0.25, x, y_add - 0.55)
    _arrow(ax, x, y_add - 0.95, x, y_add - 1.3)
    ax.text(x, y_add - 1.55, out_label, ha="center", va="center", fontsize=11)
    # shortcut: from the input, down the right side, into the addition
    xs = x + 1.75
    ax.plot([x, xs, xs], [8.55, 8.55, y_add], color="tab:orange", lw=2)
    _arrow(ax, xs, y_add, x + 0.27, y_add, color="tab:orange", lw=2)
    ax.text(
        xs + 0.12,
        (8.55 + y_add) / 2,
        shortcut_label,
        rotation=90,
        ha="left",
        va="center",
        fontsize=10,
        color="tab:orange",
    )


def plot_residual_blocks(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.4))
    _block_column(
        ax,
        2.2,
        "Basic block",
        "x: 64 × 56 × 56",
        ["3×3 conv, 64\nBN, ReLU", "3×3 conv, 64\nBN"],
        "64 × 56 × 56",
        "identity",
    )
    _block_column(
        ax,
        7.4,
        "Bottleneck block",
        "x: 256 × 56 × 56",
        ["1×1 conv, 64\nBN, ReLU", "3×3 conv, 64\nBN, ReLU", "1×1 conv, 256\nBN"],
        "256 × 56 × 56",
        "identity",
    )
    ax.text(
        5.0,
        1.25,
        "When the block changes the shape, the shortcut becomes a 1×1 convolution "
        "with the same stride.",
        ha="center",
        va="center",
        fontsize=10,
        color="dimgray",
    )
    ax.set_xlim(0, 10)
    ax.set_ylim(0.9, 10)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_resnet_layout(out: Path | None = None) -> None:
    """ResNet-50's stages, with box height following the resolution and the shape below."""
    import matplotlib.pyplot as plt

    parts = [
        ("Input", "", 3, 224),
        ("Stem", "7×7 conv, s2\nmax pool, s2", 64, 56),
        ("Stage 1", "3 blocks", 256, 56),
        ("Stage 2", "4 blocks", 512, 28),
        ("Stage 3", "6 blocks", 1024, 14),
        ("Stage 4", "3 blocks", 2048, 7),
        ("Head", "avg pool\nlinear", 1000, None),
    ]
    fig, ax = plt.subplots(figsize=(12, 4))
    xs = [0.8 + 1.75 * i for i in range(len(parts))]
    for x, (name, detail, c, n) in zip(xs, parts, strict=True):
        h = 0.5 + 2.6 * (n / 224) ** 0.6 if n else 0.5
        color = ("whitesmoke", "gray") if name in ("Input", "Head") else ("lavender", "slateblue")
        _box(ax, x, 2.2, 1.2, h, "", fc=color[0], ec=color[1])
        ax.text(x, 4.0, name, ha="center", va="center", fontsize=12, weight="bold")
        ax.text(x, 3.6, detail, ha="center", va="top", fontsize=9.5) if detail else None
        shape = f"{c} × {n} × {n}" if n else f"{c} classes"
        ax.text(x, 0.45, shape, ha="center", va="center", fontsize=10.5)
    for x0, x1 in zip(xs, xs[1:], strict=False):
        _arrow(ax, x0 + 0.65, 2.2, x1 - 0.65, 2.2)
    ax.set_xlim(0, xs[-1] + 0.9)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_inverted_residual(out: Path | None = None) -> None:
    """Box widths follow the number of channels: wide-narrow-wide versus narrow-wide-narrow."""
    import matplotlib.pyplot as plt

    columns = [
        (
            2.5,
            "ResNet bottleneck",
            "x: 256 channels",
            [
                ("1×1 conv: 256 → 64", 64 / 256),
                ("3×3 conv: 64", 64 / 256),
                ("1×1 conv: 64 → 256", 1.0),
            ],
            "256 channels",
            256,
        ),
        (
            7.5,
            "MobileNetV2 inverted residual",
            "x: 24 channels",
            [
                ("1×1 conv: 24 → 144", 1.0),
                ("3×3 depthwise: 144", 1.0),
                ("1×1 conv: 144 → 24\nno ReLU", 24 / 144),
            ],
            "24 channels",
            24,
        ),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for x, title, top, layers, bottom, _ in columns:
        ax.text(x, 9.5, title, ha="center", va="center", fontsize=13, weight="bold")
        ax.text(x, 8.8, top, ha="center", va="center", fontsize=11)
        ys = [7.6 - 1.7 * i for i in range(3)]
        for (text, frac), y in zip(layers, ys, strict=True):
            w = 1.6 + 2.4 * frac
            _box(ax, x, y, w, 0.95, text, fontsize=10)
        ax.text(
            x,
            ys[-1] - 1.3,
            f"+ shortcut → {bottom}",
            ha="center",
            va="center",
            fontsize=11,
            color="tab:orange",
        )
    ax.text(
        5.0,
        2.2,
        "Box width follows the number of channels.",
        ha="center",
        va="center",
        fontsize=10,
        color="dimgray",
    )
    ax.set_xlim(0, 10)
    ax.set_ylim(1.7, 10)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_inception(out: Path | None = None) -> None:
    """GoogLeNet's Inception module 3a: four parallel branches, concatenated."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    _box(ax, 5.5, 8.6, 4.2, 0.8, "Previous layer: 192 × 28 × 28", fc="whitesmoke", ec="gray")
    branches = [
        (1.6, ["1×1 conv, 64", None]),
        (4.2, ["1×1 conv, 96", "3×3 conv, 128"]),
        (6.8, ["1×1 conv, 16", "5×5 conv, 32"]),
        (9.4, ["3×3 max pool", "1×1 conv, 32"]),
    ]
    for x, (first, second) in branches:
        _arrow(ax, 5.5, 8.2, x, 7.0)
        _box(ax, x, 6.6, 2.2, 0.8, first)
        if second:
            _arrow(ax, x, 6.2, x, 5.0)
            _box(ax, x, 4.6, 2.2, 0.8, second)
        else:
            ax.plot([x, x], [6.2, 4.2], color="black", lw=1.2)
        _arrow(ax, x, 4.2, 5.5, 2.8)
    _box(
        ax,
        5.5,
        2.4,
        6.4,
        0.8,
        "Concatenate: 64 + 128 + 32 + 32 = 256 × 28 × 28",
        fc="whitesmoke",
        ec="gray",
    )
    ax.text(
        5.5,
        1.3,
        "The first 1×1 convolutions in the middle branches reduce the channels "
        "before the expensive 3×3 and 5×5 kernels.",
        ha="center",
        fontsize=10,
        color="dimgray",
    )
    ax.set_xlim(0, 11)
    ax.set_ylim(0.9, 9.3)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_dense_block(out: Path | None = None) -> None:
    """A dense block with growth rate 32: every layer receives all earlier feature maps."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4.6))
    texts = ["input\n64 channels"] + [f"layer {i}\nadds 32" for i in range(1, 5)]
    texts.append("concatenate\n192 channels")
    xs = [1.0 + 2.2 * i for i in range(6)]
    for i, (x, text) in enumerate(zip(xs, texts, strict=True)):
        grey = i in (0, 5)
        fc, ec = ("whitesmoke", "gray") if grey else ("lavender", "slateblue")
        _box(ax, x, 2.0, 1.7, 0.9, text, fc=fc, ec=ec)
        if i:
            ax.text(x, 0.9, f"receives {64 + 32 * (i - 1)}", ha="center", fontsize=10)
    for j in range(6):
        for i in range(j + 1, 6):
            ax.annotate(
                "",
                xy=(xs[i] - 0.15, 2.45),
                xytext=(xs[j] + 0.15, 2.45),
                arrowprops={
                    "arrowstyle": "->",
                    "lw": 1.1,
                    "color": "tab:orange",
                    "connectionstyle": f"arc3,rad=-{0.2 + 0.04 * (i - j)}",
                },
            )
    ax.text(
        6.5,
        5.3,
        "Each orange arrow carries one output to every later layer; "
        "the inputs are concatenated (growth rate 32)",
        ha="center",
        fontsize=10,
        color="dimgray",
    )
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0.5, 5.6)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_squeeze_excitation(out: Path | None = None) -> None:
    """Squeeze-and-excitation on 256 channels with reduction 16."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(12, 3.6))
    steps = [
        (1.0, "feature maps\n256 × H × W", ("whitesmoke", "gray")),
        (3.1, "squeeze:\nglobal avg pool\n256", ("lavender", "slateblue")),
        (5.2, "linear 256 → 16\nReLU", ("lavender", "slateblue")),
        (7.3, "linear 16 → 256\nsigmoid", ("lavender", "slateblue")),
    ]
    for x, text, (fc, ec) in steps:
        _box(ax, x, 1.8, 1.7, 1.1, text, fc=fc, ec=ec, fontsize=10)
    for (x0, *_), (x1, *_) in zip(steps, steps[1:], strict=False):
        _arrow(ax, x0 + 0.85, 1.8, x1 - 0.85, 1.8)
    ax.add_patch(Circle((9.2, 1.8), 0.25, fc="white", ec="black"))
    ax.text(9.2, 1.8, "×", ha="center", va="center", fontsize=14)
    _arrow(ax, 8.15, 1.8, 8.95, 1.8)
    ax.plot([1.0, 1.0, 9.2], [2.35, 3.1, 3.1], color="tab:orange", lw=2)
    _arrow(ax, 9.2, 3.1, 9.2, 2.05, color="tab:orange", lw=2)
    ax.text(
        5.2,
        3.3,
        "every channel is multiplied by its weight between 0 and 1",
        ha="center",
        fontsize=10,
        color="tab:orange",
    )
    _arrow(ax, 9.45, 1.8, 10.0, 1.8)
    _box(
        ax, 10.9, 1.8, 1.6, 1.1, "reweighted\n256 × H × W", fc="whitesmoke", ec="gray", fontsize=10
    )
    ax.text(
        6.25, 0.85, "excitation: one weight per channel", ha="center", fontsize=10, color="dimgray"
    )
    ax.set_xlim(0, 11.9)
    ax.set_ylim(0.5, 3.7)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_resnext_block(out: Path | None = None) -> None:
    """ResNeXt-50 (32 × 4d) block: the 3 × 3 convolution split into 32 groups of 4 channels."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = 4.0
    ax.text(x, 9.4, "x: 256 channels", ha="center", fontsize=11)
    _arrow(ax, x, 9.15, x, 8.6)
    _box(ax, x, 8.2, 3.0, 0.8, "1×1 conv, 256 → 128")
    for gx in [2.9, 3.5, 4.1]:
        _arrow(ax, x, 7.8, gx, 6.9)
        _box(ax, gx, 6.5, 0.5, 0.8, "4", fontsize=10)
        _arrow(ax, gx, 6.1, x, 5.0)
    ax.text(4.75, 6.5, "…", ha="center", va="center", fontsize=16)
    _arrow(ax, x, 7.8, 5.3, 6.9)
    _box(ax, 5.3, 6.5, 0.5, 0.8, "4", fontsize=10)
    _arrow(ax, 5.3, 6.1, x, 5.0)
    ax.text(
        6.0,
        6.5,
        "32 groups: each a 3×3 conv\non its own 4 channels",
        va="center",
        fontsize=10,
        color="dimgray",
    )
    _box(ax, x, 4.6, 3.0, 0.8, "1×1 conv, 128 → 256")
    _arrow(ax, x, 4.2, x, 3.45)
    ax.add_patch(Circle((x, 3.2), 0.25, fc="white", ec="black"))
    ax.text(x, 3.2, "+", ha="center", va="center", fontsize=14)
    _arrow(ax, x, 2.95, x, 2.45)
    ax.text(x, 2.2, "ReLU → 256 channels", ha="center", fontsize=11)
    xs = 1.4
    ax.plot([x, xs, xs], [9.0, 9.0, 3.2], color="tab:orange", lw=2)
    _arrow(ax, xs, 3.2, x - 0.27, 3.2, color="tab:orange", lw=2)
    ax.text(
        xs - 0.15,
        6.1,
        "identity",
        rotation=90,
        ha="right",
        va="center",
        fontsize=10,
        color="tab:orange",
    )
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(1.8, 9.8)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_plain_vs_residual(res, grads, out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    styles = {False: "--", True: "-"}
    colors = {10: "tab:blue", 50: "tab:red"}
    for (layers, residual), r in sorted(res.items()):
        name = f"{layers} layers, {'residual' if residual else 'plain'}"
        axes[0].plot(r["losses"], styles[residual], color=colors[layers], lw=2, label=name)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("training loss")
    axes[0].set_title("Training loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    for residual, g in grads.items():
        axes[1].plot(
            range(1, len(g) + 1),
            g,
            styles[residual],
            color="tab:red",
            lw=2,
            label="residual" if residual else "plain",
        )
    axes[1].set_yscale("log")
    axes[1].set_xlabel("convolution layer (1 = closest to the input)")
    axes[1].set_ylabel("gradient norm of the weights")
    axes[1].set_title("Gradient sizes at initialization, 50 layers")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    _show_or_save(fig, out)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_resnet_parameter_counts_match_the_published_models():
    # torchvision's resnet18 and resnet50 have exactly these numbers of parameters
    assert n_params(resnet18()) == 11_689_512
    assert n_params(resnet50()) == 25_557_032


def test_resnet50_stage_shapes():
    _, shapes = resnet50().eval()(torch.zeros(1, 3, 224, 224), return_shapes=True)
    assert shapes == [(64, 56, 56), (256, 56, 56), (512, 28, 28), (1024, 14, 14), (2048, 7, 7)]


def test_bottleneck_is_cheaper_than_two_3x3_convolutions():
    bottleneck = Bottleneck(256, 64)
    convs = [m for m in bottleneck.f.modules() if isinstance(m, nn.Conv2d)]
    assert sum(m.weight.numel() for m in convs) == 256 * 64 + 9 * 64 * 64 + 64 * 256 == 69_632
    assert 2 * 9 * 256 * 256 == 1_179_648


def test_shortcut_is_identity_or_projection():
    assert isinstance(BasicBlock(64, 64).shortcut, nn.Identity)
    projection = BasicBlock(64, 128, stride=2)
    assert not isinstance(projection.shortcut, nn.Identity)
    assert projection(torch.randn(2, 64, 16, 16)).shape == (2, 128, 8, 8)


def test_residual_block_with_zero_branch_is_the_identity_on_nonnegative_inputs():
    """If F(x) = 0, a residual block passes its (post-ReLU, so nonnegative) input unchanged."""
    block = BasicBlock(8, 8).eval()
    nn.init.zeros_(block.f[2][1].weight)  # last batch norm's scale: the branch outputs 0
    x = torch.rand(2, 8, 6, 6)
    assert torch.allclose(block(x), x)


def test_inverted_residual_shapes_and_parameters():
    block = InvertedResidual(24, 24)
    assert block.use_shortcut and not InvertedResidual(24, 32).use_shortcut
    convs = [m for m in block.f.modules() if isinstance(m, nn.Conv2d)]
    assert sum(m.weight.numel() for m in convs) == 24 * 144 + 9 * 144 + 144 * 24 == 8_208
    assert block(torch.randn(2, 24, 10, 10)).shape == (2, 24, 10, 10)


def test_shortcuts_keep_gradients_the_same_size_at_every_depth():
    """With batch norm, a deep plain network's gradients do not vanish: they grow by orders of
    magnitude toward the input. With shortcuts they stay within a much smaller range."""
    X, y, _, _ = load_digits_images()
    plain, residual = grad_norms_at_init(24, False, X, y), grad_norms_at_init(24, True, X, y)
    assert max(plain) / min(plain) > 100
    assert max(residual) / min(residual) < 20


def test_deep_plain_network_trains_worse_than_deep_residual():
    res, _ = run_experiment(depths=(24,), epochs=10)
    assert res[(50, True)]["losses"][-1] < 0.5 * res[(50, False)]["losses"][-1]


if __name__ == "__main__":
    print(f"ResNet-18: {n_params(resnet18()):,} parameters, ResNet-50: {n_params(resnet50()):,}")
    res, grads = run_experiment()
    for (layers, residual), r in sorted(res.items()):
        kind = "residual" if residual else "plain"
        print(
            f"{layers} layers, {kind}: final training loss {r['losses'][-1]:.4f}, "
            f"test accuracy {100 * r['test_acc']:.1f}%"
        )
    for residual, g in grads.items():
        kind = "residual" if residual else "plain"
        print(f"gradient norm at init, {kind}: first conv {g[0]:.2e}, last conv {g[-1]:.2e}")
    if "--save" in sys.argv:
        plot_residual_blocks(ASSETS / "residual-blocks.png")
        plot_resnet_layout(ASSETS / "resnet-layout.png")
        plot_inverted_residual(ASSETS / "inverted-residual.png")
        plot_plain_vs_residual(res, grads, ASSETS / "plain-vs-residual.png")
        plot_inception(ASSETS / "inception.png")
        plot_dense_block(ASSETS / "dense-block.png")
        plot_squeeze_excitation(ASSETS / "squeeze-excitation.png")
        plot_resnext_block(ASSETS / "resnext-block.png")
