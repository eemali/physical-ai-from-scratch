"""Convolutions: the convolution and pooling layers written by hand, the size, parameter and
receptive-field formulas, and a small experiment comparing an MLP with a CNN on shifted images.

The hand-written conv2d, max pooling and the formulas are checked against PyTorch. The
experiment trains an MLP and a small CNN on the 8 x 8 digits from scikit-learn and tests them
on images shifted by 0 to 2 pixels.

Run the demo:    uv run python 02-mlps-cnns/code/conv.py
Save figures:    add --save (writes conv-example.png, receptive-field.png, conv-shift.png
                 and conv-gradient.png to 02-mlps-cnns/assets/)
Run the tests:   uv run pytest 02-mlps-cnns
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ASSETS = Path(__file__).resolve().parent.parent / "assets"

# ---------------------------------------------------------------------------
# Hand-written layers
# ---------------------------------------------------------------------------


def conv2d(x, w, b=None, stride=1, padding=0, dilation=1):
    """2D convolution as deep learning defines it (cross-correlation, no kernel flip).

    x: (N, C_in, H, W), w: (C_out, C_in, k, k), b: (C_out,). Each kernel offset (i, j)
    contributes its weights times a shifted, strided view of the padded input."""
    k = w.shape[-1]
    x = F.pad(x, (padding,) * 4)
    h_out = output_size(x.shape[2], k, 0, stride, dilation)
    w_out = output_size(x.shape[3], k, 0, stride, dilation)
    out = x.new_zeros(x.shape[0], w.shape[0], h_out, w_out)
    for i in range(k):
        for j in range(k):
            r, c = i * dilation, j * dilation
            patch = x[:, :, r : r + stride * h_out : stride, c : c + stride * w_out : stride]
            out += torch.einsum("nchw,oc->nohw", patch, w[:, :, i, j])
    if b is not None:
        out += b.view(1, -1, 1, 1)
    return out


def max_pool2d(x, k=2, stride=None):
    """Max pooling: the largest value in each k x k window, separately for every channel."""
    stride = stride or k
    windows = x.unfold(2, k, stride).unfold(3, k, stride)  # (N, C, H_out, W_out, k, k)
    return windows.amax(dim=(-2, -1))


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def output_size(n, k, padding=0, stride=1, dilation=1):
    """Output length along one dimension: floor((n + 2p - d(k - 1) - 1) / s) + 1."""
    return (n + 2 * padding - dilation * (k - 1) - 1) // stride + 1


def transposed_output_size(n, k, padding=0, stride=1, dilation=1, output_padding=0):
    """Output length of a transposed convolution, the inverse of output_size."""
    return (n - 1) * stride - 2 * padding + dilation * (k - 1) + output_padding + 1


def conv_params(c_in, c_out, k, bias=True):
    """Weights of a k x k convolution: k^2 C_in C_out, plus C_out biases."""
    return k * k * c_in * c_out + (c_out if bias else 0)


def conv_macs(h_out, w_out, c_in, c_out, k):
    """Multiply-adds: every output value is a dot product of length k^2 C_in."""
    return h_out * w_out * c_out * k * k * c_in


def depthwise_separable_params(c_in, c_out, k):
    """Depthwise k x k convolution (one kernel per channel) followed by a 1 x 1 convolution."""
    return k * k * c_in + c_in * c_out


def receptive_field(layers):
    """Receptive field of the last layer's outputs, for layers given as (k, stride, dilation):
    r grows by d (k - 1) times the product of the strides of the layers before it."""
    r, jump = 1, 1
    for k, s, d in layers:
        r += d * (k - 1) * jump
        jump *= s
    return r


# ---------------------------------------------------------------------------
# Worked example
# ---------------------------------------------------------------------------

EXAMPLE_X = torch.tensor([[0.0, 0, 1, 1, 1]] * 5)  # dark left, bright right: a vertical edge
EXAMPLE_K = torch.tensor([[-1.0, 0, 1]] * 3)  # responds to dark-to-bright, left to right


def example_output():
    return conv2d(EXAMPLE_X[None, None], EXAMPLE_K[None, None])[0, 0]


# ---------------------------------------------------------------------------
# Experiment: MLP and CNN on shifted digits
# ---------------------------------------------------------------------------


def load_digits_images(seed=0):
    """The 8 x 8 digits as (N, 1, 8, 8) images in [0, 1]; 75% training and 25% test."""
    from sklearn.datasets import load_digits

    d = load_digits()
    X = torch.tensor(d.images, dtype=torch.float32)[:, None] / 16
    y = torch.tensor(d.target)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    cut = int(0.75 * len(X))
    return X[perm[:cut]], y[perm[:cut]], X[perm[cut:]], y[perm[cut:]]


def shift(x, dx, dy):
    """Shift images right by dx and down by dy pixels, filling with zeros."""
    out = torch.zeros_like(x)
    h, w = x.shape[-2:]
    out[..., max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = x[
        ..., max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)
    ]
    return out


def make_mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))


def make_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveMaxPool2d(1),  # global max pooling: where a feature appears no longer matters
        nn.Flatten(),
        nn.Linear(32, 10),
    )


def train(model, X, y, epochs=60, lr=1e-2, batch=64, seed=0):
    torch.manual_seed(seed)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        for s in range(0, len(X), batch):
            idx = perm[s : s + batch]
            optim.zero_grad()
            F.cross_entropy(model(X[idx]), y[idx]).backward()
            optim.step()
    return model


def accuracy_under_shift(model, X, y, max_shift=2):
    """Test accuracy averaged over all shifts with |dx| + |dy| equal to each distance."""
    model.eval()
    res = {}
    with torch.no_grad():
        for dist in range(max_shift + 1):
            shifts = [(dx, dy) for dx in range(-dist, dist + 1) for dy in range(-dist, dist + 1)]
            shifts = [(dx, dy) for dx, dy in shifts if abs(dx) + abs(dy) == dist]
            accs = [
                (model(shift(X, dx, dy)).argmax(1) == y).float().mean().item() for dx, dy in shifts
            ]
            res[dist] = sum(accs) / len(accs)
    return res


def run_shift_experiment(seed=0):
    X, y, X_test, y_test = load_digits_images(seed)
    out = {}
    for name, make in (("MLP", make_mlp), ("CNN", make_cnn)):
        torch.manual_seed(seed)
        model = train(make(), X, y, seed=seed)
        n_params = sum(p.numel() for p in model.parameters())
        out[name] = {"params": n_params, "acc": accuracy_under_shift(model, X_test, y_test)}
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


def _grid(ax, values, title, highlight=None, cmap="gray", vmin=None, vmax=None, fmt="{:g}"):
    import matplotlib.patches as patches

    h, w = values.shape
    ax.imshow(values, cmap=cmap, vmin=vmin or 0, vmax=vmax or 1)
    for r in range(h):
        for c in range(w):
            v = values[r, c].item()
            ax.text(
                c,
                r,
                fmt.format(v),
                ha="center",
                va="center",
                fontsize=12,
                color="white" if cmap == "gray" and v < 0.5 else "black",
            )
    if highlight:
        r0, c0, size = highlight
        ax.add_patch(
            patches.Rectangle(
                (c0 - 0.45, r0 - 0.45), size - 0.1, size - 0.1, fill=False, ec="tab:red", lw=3
            )
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)


def plot_example(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    y = example_output()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), gridspec_kw={"width_ratios": [5, 3, 3]})
    _grid(axes[0], EXAMPLE_X, "Input, 5 x 5", highlight=(0, 0, 3))
    _grid(axes[1], EXAMPLE_K, "Kernel, 3 x 3", cmap="coolwarm", vmin=-2.5, vmax=2.5)
    _grid(axes[2], y, "Output, 3 x 3", highlight=(0, 0, 1), cmap="Oranges", vmax=6)
    _show_or_save(fig, out)


def plot_receptive_field(out: Path | None = None) -> None:
    """1D view of three stacked convolutions with kernel 3 and stride 1."""
    import matplotlib.pyplot as plt

    n, layers = 9, 3
    fig, ax = plt.subplots(figsize=(8, 3.6))
    centre = n // 2
    for lev in range(layers + 1):
        reach = layers - lev  # input positions on each side that the top output depends on
        for i in range(n):
            active = abs(i - centre) <= reach
            ax.scatter(i, lev, s=260, color="tab:orange" if active else "lightgray", zorder=3)
            if lev < layers and abs(i - centre) <= reach - 1:
                for di in (-1, 0, 1):
                    ax.plot([i + di, i], [lev, lev + 1], color="tab:orange", lw=1.2, zorder=1)
        label = "input: 7 pixels in the receptive field" if lev == 0 else f"layer {lev}"
        ax.text(n - 0.2, lev, label, va="center", fontsize=11)
    ax.set_xlim(-0.6, n + 4.2)
    ax.set_ylim(-0.5, layers + 0.5)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_gradient(out: Path | None = None) -> None:
    """The 1D example of section 6 as a graph: every edge is one use of a shared weight."""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    x, w, g = [1, 2, 3, 4], [1, -1], [1, 0, 2]
    y = [w[0] * x[i] + w[1] * x[i + 1] for i in range(3)]
    colors = {0: ("tab:purple", "-"), 1: ("tab:green", "--")}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    top, bottom = 3.0, 0.0
    for i in range(3):
        for u in (0, 1):
            c, ls = colors[u]
            ax.plot([i + 0.12 * u, i + u], [top - 0.38, bottom + 0.3], color=c, ls=ls, lw=2.2)
    for i in range(3):
        ax.add_patch(
            patches.FancyBboxPatch(
                (i - 0.4, top - 0.38),
                0.8,
                0.76,
                boxstyle="round,pad=0.02",
                fc="whitesmoke",
                ec="gray",
            )
        )
        ax.text(i, top + 0.13, f"$y_{i} = {y[i]}$", ha="center", va="center", fontsize=13)
        ax.text(
            i,
            top - 0.17,
            f"$g_{i} = {g[i]}$",
            ha="center",
            va="center",
            fontsize=11,
            color="dimgray",
        )
    for j in range(4):
        ax.add_patch(
            patches.FancyBboxPatch(
                (j - 0.4, bottom - 0.3),
                0.8,
                0.6,
                boxstyle="round,pad=0.02",
                fc="lavender",
                ec="slateblue",
            )
        )
        ax.text(j, bottom, f"$x_{j} = {x[j]}$", ha="center", va="center", fontsize=13)
    ax.plot([], [], color="tab:purple", lw=2.2, label="$w_0 = 1$")
    ax.plot([], [], color="tab:green", ls="--", lw=2.2, label="$w_1 = -1$")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.98), fontsize=12, frameon=False)
    ax.set_xlim(-0.6, 3.9)
    ax.set_ylim(-0.5, 3.6)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_shift(res, out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, color in (("MLP", "tab:blue"), ("CNN", "tab:red")):
        accs = res[name]["acc"]
        ax.plot(
            list(accs),
            [100 * a for a in accs.values()],
            "o-",
            color=color,
            label=f"{name}, {res[name]['params']:,} parameters",
        )
    ax.set_xticks(list(res["MLP"]["acc"]))
    ax.set_xlabel("shift of the test images (pixels, |dx| + |dy|)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()
    _show_or_save(fig, out)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_conv2d_matches_pytorch():
    torch.manual_seed(0)
    for stride, padding, dilation in [(1, 0, 1), (2, 1, 1), (1, 2, 2), (3, 1, 1)]:
        x = torch.randn(2, 3, 11, 9)
        w, b = torch.randn(4, 3, 3, 3), torch.randn(4)
        ours = conv2d(x, w, b, stride, padding, dilation)
        ref = F.conv2d(x, w, b, stride=stride, padding=padding, dilation=dilation)
        assert torch.allclose(ours, ref, atol=1e-5)


def test_worked_example():
    assert torch.equal(example_output(), torch.tensor([[3.0, 3, 0]] * 3))


def test_max_pool_matches_pytorch():
    x = torch.randn(2, 3, 8, 6)
    assert torch.equal(max_pool2d(x, 2), F.max_pool2d(x, 2))
    assert torch.equal(max_pool2d(x, 3, 2), F.max_pool2d(x, 3, 2))


def test_output_sizes_match_pytorch():
    for n, k, p, s, d in [(32, 3, 1, 1, 1), (32, 3, 1, 2, 1), (224, 7, 3, 2, 1), (15, 3, 2, 1, 2)]:
        conv = nn.Conv2d(1, 1, k, stride=s, padding=p, dilation=d)
        assert conv(torch.zeros(1, 1, n, n)).shape[-1] == output_size(n, k, p, s, d)
        up = nn.ConvTranspose2d(1, 1, k, stride=s, padding=p, dilation=d)
        assert up(torch.zeros(1, 1, n, n)).shape[-1] == transposed_output_size(n, k, p, s, d)
    assert output_size(224, 7, 3, 2) == 112


def test_parameter_counts_match_pytorch():
    def count(m):
        return sum(p.numel() for p in m.parameters())

    assert count(nn.Conv2d(64, 128, 3)) == conv_params(64, 128, 3) == 73_856
    separable = nn.Sequential(
        nn.Conv2d(128, 128, 3, groups=128, bias=False), nn.Conv2d(128, 128, 1, bias=False)
    )
    assert count(separable) == depthwise_separable_params(128, 128, 3) == 17_536
    assert conv_params(128, 128, 3, bias=False) == 147_456
    assert conv_macs(56, 56, 64, 64, 3) == 115_605_504


def test_receptive_field_matches_gradient():
    """The input pixels that one output depends on are those with a nonzero gradient."""
    for layers in [[(3, 1, 1)] * 3, [(3, 2, 1), (3, 2, 1), (3, 1, 1)], [(3, 1, 1), (3, 1, 2)]]:
        x = torch.ones(1, 1, 41, 41, requires_grad=True)
        h = x
        for k, s, d in layers:
            h = F.conv2d(h, torch.ones(1, 1, k, k), stride=s, dilation=d)
        h[0, 0, h.shape[2] // 2, h.shape[3] // 2].backward()
        rows = (x.grad[0, 0].abs().sum(1) > 0).nonzero()
        assert rows.max() - rows.min() + 1 == receptive_field(layers)
    assert receptive_field([(3, 1, 1)] * 3) == 7


def test_conv_gradient_is_a_transposed_convolution():
    """Backpropagating through a convolution to its input is a transposed convolution with the
    same weights; the weight gradient correlates the input with the output gradient."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 10, 10, requires_grad=True)
    w = torch.randn(4, 3, 3, 3, requires_grad=True)
    g = torch.randn(2, 4, 5, 5)
    F.conv2d(x, w, stride=2, padding=1).backward(g)
    dx = F.conv_transpose2d(g, w, stride=2, padding=1, output_padding=1)
    assert torch.allclose(x.grad, dx, atol=1e-5)

    w.grad = None
    g = torch.randn(2, 4, 10, 10)
    F.conv2d(x, w, padding=1).backward(g)
    # dW[o, c, i, j] = sum over samples and positions of g[n, o] times x[n, c] shifted by (i, j)
    dw = F.conv2d(x.detach().transpose(0, 1), g.transpose(0, 1), padding=1).transpose(0, 1)
    assert torch.allclose(w.grad, dw, atol=1e-4)


def test_convolution_is_shift_equivariant():
    torch.manual_seed(0)
    x, w = torch.randn(1, 1, 12, 12), torch.randn(1, 1, 3, 3)
    y_of_shifted = conv2d(shift(x, 2, 1), w, padding=1)
    shifted_y = shift(conv2d(x, w, padding=1), 2, 1)
    assert torch.allclose(y_of_shifted[..., 2:-2, 3:-2], shifted_y[..., 2:-2, 3:-2], atol=1e-5)


def test_cnn_is_more_robust_to_shifts_than_mlp():
    res = run_shift_experiment()
    assert res["CNN"]["params"] < res["MLP"]["params"]
    assert res["CNN"]["acc"][0] > 0.95 and res["MLP"]["acc"][0] > 0.95
    assert res["CNN"]["acc"][2] > res["MLP"]["acc"][2] + 0.2


if __name__ == "__main__":
    print("worked example output:\n", example_output())
    print("output size 224, k 7, p 3, s 2:", output_size(224, 7, 3, 2))
    print("receptive field of three 3 x 3 layers:", receptive_field([(3, 1, 1)] * 3))
    res = run_shift_experiment()
    for name, r in res.items():
        accs = ", ".join(f"shift {d}: {100 * a:.1f}%" for d, a in r["acc"].items())
        print(f"{name} ({r['params']:,} parameters): {accs}")
    if "--save" in sys.argv:
        plot_example(ASSETS / "conv-example.png")
        plot_receptive_field(ASSETS / "receptive-field.png")
        plot_shift(res, ASSETS / "conv-shift.png")
        plot_gradient(ASSETS / "conv-gradient.png")
