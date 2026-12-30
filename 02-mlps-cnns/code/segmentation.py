"""Segmentation: the confusion matrix and mIoU, the Dice loss, a small U-Net, pasting a Mask R-CNN
mask into its box and panoptic quality, written by hand in PyTorch, plus the figures of the note.

Run the demo:    uv run python 02-mlps-cnns/code/segmentation.py
Save figures:    add --save (writes seg-tasks.png, unet-paper.png, segnet.png, deeplab.png, fcn.png,
                 aspp.png, ce-vs-dice.png, mask-rcnn.png, yolact.png, mask2former.png,
                 sam.png, grounded-sam.png and miou.png to 02-mlps-cnns/assets/)
Run the tests:   uv run pytest 02-mlps-cnns
"""

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from architectures import _arrow, _box, _show_or_save  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / "assets"
IGNORE = 255  # label of pixels that count for neither the loss nor the metric

# ---------------------------------------------------------------------------
# Metrics and losses
# ---------------------------------------------------------------------------


def confusion_matrix(pred, target, n_classes, ignore_index=IGNORE):
    """cm[i, j] = number of pixels of true class i predicted as class j. Add the matrices of
    all images first, then compute IoU once: that is the dataset mIoU."""
    keep = target != ignore_index
    idx = target[keep] * n_classes + pred[keep]
    return torch.bincount(idx, minlength=n_classes**2).reshape(n_classes, n_classes)


def iou_per_class(cm):
    tp = cm.diag().float()
    fp = cm.sum(0) - tp  # predicted as c, but not c
    fn = cm.sum(1) - tp  # c, but predicted as something else
    return tp / (tp + fp + fn)  # nan for a class that never appears


def mean_iou(cm):
    return iou_per_class(cm).nanmean().item()


def dice_loss(logits, target, eps=1.0):
    """Soft Dice loss averaged over classes. logits: (N, K, H, W); target: (N, H, W) class ids."""
    p = logits.softmax(1)
    g = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    inter = (p * g).sum((0, 2, 3))
    dice = (2 * inter + eps) / (p.sum((0, 2, 3)) + g.sum((0, 2, 3)) + eps)
    return 1 - dice.mean()


def ce_and_dice_example():
    """A 32x32 image with one 4x4 object. Prediction "miss" gives the object pixels an object
    probability of 0.01, prediction "found" gives them 0.9; background pixels get 0.01 in both.
    Returns {name: (mean pixel cross-entropy, Dice loss of the object class)}."""
    g = torch.zeros(32, 32)
    g[14:18, 14:18] = 1
    out = {}
    for name, p_obj in (("miss", 0.01), ("found", 0.9)):
        p = torch.full((32, 32), 0.01)
        p[g == 1] = p_obj
        ce = -(g * p.log() + (1 - g) * (1 - p).log()).mean().item()
        dice = 1 - (2 * (p * g).sum() / (p.sum() + g.sum())).item()
        out[name] = (ce, dice)
    return out


# ---------------------------------------------------------------------------
# A small U-Net
# ---------------------------------------------------------------------------


def double_conv(c_in, c_out, bn=True):
    layers = []
    for c in (c_in, c_out):
        layers += [nn.Conv2d(c, c_out, 3, padding=1, bias=not bn)]
        layers += [nn.BatchNorm2d(c_out)] if bn else []
        layers += [nn.ReLU()]
    return nn.Sequential(*layers)


class UNet(nn.Module):
    """Encoder halves the size and doubles the channels `depth` times; the decoder upsamples
    and concatenates the encoder map of the same size (the skip connection)."""

    def __init__(self, in_ch=3, n_classes=2, base=16, depth=3, bn=True, skips=True):
        super().__init__()
        ch = [base * 2**i for i in range(depth + 1)]
        self.skips = skips
        self.down = nn.ModuleList([double_conv(in_ch, ch[0], bn)])
        self.down.extend(double_conv(ch[i], ch[i + 1], bn) for i in range(depth))
        self.up = nn.ModuleList(nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2) for i in range(depth))
        self.dec = nn.ModuleList(
            double_conv(ch[i] * (2 if skips else 1), ch[i], bn) for i in range(depth)
        )
        self.head = nn.Conv2d(ch[0], n_classes, 1)  # a 1x1 convolution classifies every pixel

    def forward(self, x):
        feats = [self.down[0](x)]
        for block in self.down[1:]:
            feats.append(block(F.max_pool2d(feats[-1], 2)))
        x = feats.pop()
        for i in reversed(range(len(self.up))):
            x = self.up[i](x)
            if self.skips:
                x = torch.cat([feats.pop(), x], 1)  # concatenate, not add
            x = self.dec[i](x)
        return self.head(x)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Instance and panoptic segmentation
# ---------------------------------------------------------------------------


def paste_mask(mask, box, height, width, threshold=0.5):
    """Mask R-CNN's last step: resize a small mask of probabilities (e.g. 28x28) to its box
    (x1, y1, x2, y2) in pixels, threshold it and place it in an empty image."""
    x1, y1, x2, y2 = (round(v) for v in box)
    m = F.interpolate(mask[None, None], (y2 - y1, x2 - x1), mode="bilinear", align_corners=False)
    out = torch.zeros(height, width, dtype=torch.bool)
    out[y1:y2, x1:x2] = m[0, 0] > threshold
    return out


def panoptic_quality(pred, gt):
    """pred, gt: lists of (class, boolean mask) segments of one image. A predicted and a true
    segment of the same class match when their IoU exceeds 0.5, which makes the match unique.
    PQ = SQ * RQ = (mean IoU of the matches) * TP / (TP + FP/2 + FN/2)."""
    ious = []
    for c, m in gt:
        for c2, m2 in pred:
            iou = (m & m2).sum() / (m | m2).sum()
            if c == c2 and iou > 0.5:
                ious.append(iou.item())
    tp = len(ious)
    fp, fn = len(pred) - tp, len(gt) - tp
    if tp == 0:
        return 0.0, 0.0, 0.0
    sq = sum(ious) / tp
    rq = tp / (tp + fp / 2 + fn / 2)
    return sq * rq, sq, rq


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def make_scene(size=96):
    """Sky above grass (stuff), two discs and a square (things). Returns the semantic map
    (0 sky, 1 grass, 2 disc, 3 square) and the instance map (0 none, 1..3 objects)."""
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    sem = torch.where(yy < 40, 0, 1)
    inst = torch.zeros(size, size, dtype=torch.long)
    for k, (cy, cx, r) in enumerate([(52, 22, 13), (60, 50, 11)], start=1):
        disc = (yy - cy - 0.5) ** 2 + (xx - cx - 0.5) ** 2 <= r**2
        sem[disc], inst[disc] = 2, k
    sq = (yy >= 30) & (yy < 58) & (xx >= 66) & (xx < 88)
    sem[sq], inst[sq] = 3, 3
    return sem, inst


def plot_tasks(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    sem, inst = make_scene()
    stuff = ["#cfe8fc", "#cdebc0"]
    image = ListedColormap([*stuff, "#7a7a7a", "#a0522d"])
    semantic = ListedColormap([*stuff, "tab:blue", "tab:orange"])
    instance = ["black", "tab:red", "tab:purple", "tab:green"]
    pan = torch.where(inst > 0, inst + 1, sem)  # stuff by class, things by instance
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    panels = [
        ("image", sem, image),
        ("semantic: a class per pixel", sem, semantic),
        ("instance: a mask per object", inst, ListedColormap(instance)),
        ("panoptic: both", pan, ListedColormap([*stuff, *instance[1:]])),
    ]
    for ax, (title, m, cmap) in zip(axes, panels, strict=True):
        ax.imshow(m, cmap=cmap, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    axes[1].text(48, 92, "both discs: one class", ha="center", fontsize=9)
    axes[2].text(48, 92, "sky and grass: no masks", ha="center", fontsize=9, color="white")
    axes[3].text(48, 92, "sky, grass by class; objects by instance", ha="center", fontsize=9)
    _show_or_save(fig, out)


def plot_unet_paper(out: Path | None = None) -> None:
    """U-Net as in the original paper: unpadded 3x3 convolutions, so every convolution trims 2
    pixels and the skips are cropped; a 572x572 input gives a 388x388 output. Each bar is a
    feature map: its height grows with the spatial size (square root), its width with the
    channels. The dashed box in each encoder map is the centre that the skip copies. Drawn in
    pixel coordinates, y pointing down."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    colors = {
        "conv": "#185FA5",
        "copy": "#888780",
        "pool": "#C0392B",
        "up": "#1D9E75",
        "conv1": "#7F3FBF",
    }
    width_of = {1: 3, 2: 3, 64: 8, 128: 11, 256: 14, 512: 18, 1024: 24}
    centers = [180, 418, 595, 733, 845]
    gap = 50
    fig, ax = plt.subplots(figsize=(15, 10.4))
    ax.set_xlim(0, 1400)
    ax.set_ylim(965, 0)
    ax.axis("off")

    def h(size):
        return 9.2 * size**0.5

    def top(level, size):
        return centers[level] - h(size) / 2

    def bar(x, level, ch, size, fill="#E6F1FB", ec="#185FA5"):
        w = width_of[ch]
        ax.add_patch(Rectangle((x, top(level, size)), w, h(size), fc=fill, ec=ec, lw=1))
        return x + w

    def size_label(x, level, size, w, left=False):  # left: clear of an up-conv arrow
        ax.text(
            x - 3 if left else x + w / 2,
            centers[level] + h(size) / 2 + 4,
            f"{size}×{size}",
            ha="right" if left else "center",
            va="top",
            fontsize=7,
            color="#5F5E5A",
        )

    def ch_label(x, level, size, s, left=False):  # left: clear of an up-conv arrow
        ax.text(
            x - 6 if left else x,
            top(level, size) - 4,
            s,
            ha="right" if left else "center",
            va="bottom",
            fontsize=8.5,
        )

    def arrow(x0, y0, x1, y1, kind):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 2.6,
                "color": colors[kind],
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 16,
            },
        )

    # Encoder: (channels, size); the first map of a lower level is the max-pooled one
    enc = [
        [(1, 572), (64, 570), (64, 568)],
        [(64, 284), (128, 282), (128, 280)],
        [(128, 140), (256, 138), (256, 136)],
        [(256, 68), (512, 66), (512, 64)],
        [(512, 32), (1024, 30), (1024, 28)],
    ]
    x, prev_end = 40, 0
    last = {}  # level -> (x, width, size) of its last encoder map
    for level, maps in enumerate(enc):
        for k, (ch, size) in enumerate(maps):
            fill = "#F1EFE8" if (level, k) == (0, 0) else "#E6F1FB"
            end = bar(x, level, ch, size, fill=fill)
            ch_label((x + end) / 2, level, size, str(ch), left=level == 4 and k == 2)
            size_label(x, level, size, end - x)
            if k:
                arrow(prev_end + 2, centers[level], x - 2, centers[level], "conv")
            prev_end = end
            if k < len(maps) - 1:
                x = end + gap
        last[level] = (x, width_of[maps[-1][0]], maps[-1][1])
        if level < 4:
            cx = x + width_of[maps[-1][0]] / 2
            y0 = centers[level] + h(maps[-1][1]) / 2 + 16
            arrow(cx, y0, cx, top(level + 1, enc[level + 1][0][1]) - 16, "pool")

    # Decoder: (channels, size after the up-conv, the two convolutions)
    dec = {
        3: (512, 56, [(512, 54), (512, 52)]),
        2: (256, 104, [(256, 102), (256, 100)]),
        1: (128, 200, [(128, 198), (128, 196)]),
        0: (64, 392, [(64, 390), (64, 388)]),
    }
    below = last[4]
    for level in (3, 2, 1, 0):
        ch, size, convs = dec[level]
        bx, bw, bsize = below
        x = bx
        cx = bx + bw / 2
        arrow(cx, top(level + 1, bsize) - 2, cx, centers[level] + h(size) / 2 + 2, "up")
        white_end = bar(x, level, ch, size, fill="white", ec="#5F5E5A")
        blue_end = bar(white_end, level, ch, size)
        ch_label((x + blue_end) / 2, level, size, f"{ch} + {ch}")
        size_label(x, level, size, blue_end - x, left=True)
        # the cropped centre of the encoder map, and the copy
        ex, ew, esize = last[level]
        ax.add_patch(
            Rectangle(
                (ex - 2, top(level, size)),
                ew + 4,
                h(size),
                fill=False,
                ec="#5F5E5A",
                lw=1.2,
                ls="--",
            )
        )
        arrow(ex + ew + 4, centers[level], x - 2, centers[level], "copy")
        ax.text(
            (ex + ew + x) / 2,
            centers[level] - 5,
            f"crop {(esize - size) // 2} px per side",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#5F5E5A",
        )
        prev_end = blue_end
        for n, (cch, csize) in enumerate(convs):
            x = prev_end + gap
            end = bar(x, level, cch, csize)
            ch_label((x + end) / 2, level, csize, str(cch), left=n == 1 and level > 0)
            size_label(x, level, csize, end - x)
            arrow(prev_end + 2, centers[level], x - 2, centers[level], "conv")
            prev_end = end
        below = (x, width_of[convs[-1][0]], convs[-1][1])
    x = prev_end + gap
    end = bar(x, 0, 2, 388, fill="#FAECE7", ec="#993C1D")
    ch_label((x + end) / 2, 0, 388, "2")
    size_label(x, 0, 388, end - x)
    arrow(prev_end + 2, centers[0], x - 2, centers[0], "conv1")
    ax.text(end + 8, centers[0], "output\nsegmentation\nmap", va="center", fontsize=9)
    ax.text(40, 50, "input\nimage tile", ha="left", va="bottom", fontsize=9)

    items = [
        ("conv", "conv 3×3, ReLU (no padding: −2 pixels)"),
        ("copy", "copy and crop (dashed: the centre that is copied)"),
        ("pool", "max pool 2×2 (size halves)"),
        ("up", "up-conv 2×2 (size doubles, channels halve)"),
        ("conv1", "conv 1×1 (2 classes)"),
    ]
    for k, (kind, label) in enumerate(items):
        y = 815 + 28 * k
        arrow(1000, y, 1050, y, kind)
        ax.text(1060, y, label, va="center", fontsize=9.5)
    ax.text(
        1000,
        778,
        "bar height grows with the map size, bar width with the channels\n"
        "white bar: the cropped copy of the encoder map",
        fontsize=9,
        va="center",
        color="#5F5E5A",
    )
    _show_or_save(fig, out)


def plot_segnet(out: Path | None = None) -> None:
    """SegNet: the VGG-16 encoder, a mirrored decoder that upsamples with the stored max-pooling
    indices, and a small example of max pooling and unpooling. Each bar is one layer's output:
    its height grows with the map size (square root), its width with the channels. Shapes are
    for a 512x512 image. Drawn in pixel coordinates, y pointing down."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    blue, green, red, yellow = (
        ("#E6F1FB", "#185FA5"),
        ("#E1F5EE", "#0F6E56"),
        ("#FAECE7", "#993C1D"),
        ("#FAEEDA", "#854F0B"),
    )
    width_of = {64: 12, 128: 16, 256: 20, 512: 24, 21: 12}
    cy = 330
    fig, ax = plt.subplots(figsize=(14, 8.2))
    ax.set_xlim(0, 1300)
    ax.set_ylim(830, 80)
    ax.axis("off")

    def h(size):
        return 9.2 * size**0.5

    def bar(x, ch, size, color):
        fc, ec = color
        w = width_of[ch]
        ax.add_patch(Rectangle((x, cy - h(size) / 2), w, h(size), fc=fc, ec=ec, lw=1))
        return x + w

    def label(x, size, s):
        ax.text(x, cy + h(size) / 2 + 8, s, ha="center", va="top", fontsize=8.5)

    from matplotlib.colors import ListedColormap

    sem, _ = make_scene()
    image_cmap = ListedColormap(["#cfe8fc", "#cdebc0", "#7a7a7a", "#a0522d"])
    label_cmap = ListedColormap(["#cfe8fc", "#cdebc0", "tab:blue", "tab:orange"])
    ax.imshow(sem, cmap=image_cmap, extent=(30, 150, cy + 60, cy - 60), interpolation="nearest")
    ax.text(90, cy + 72, "input image", ha="center", va="top", fontsize=9)
    ax.annotate(
        "",
        xy=(176, cy),
        xytext=(154, cy),
        arrowprops={"arrowstyle": "-|>", "color": "#2c2c2a", "lw": 1.4},
    )

    stages = [(2, 64, 512), (2, 128, 256), (3, 256, 128), (3, 512, 64), (3, 512, 32)]
    x = 180
    pools = []
    for n, ch, size in stages:
        x0 = x
        for _ in range(n):
            x = bar(x, ch, size, blue) + 4
        label((x0 + x) / 2, size, f"{ch} × {size}²")
        x += 2
        pools.append((x, width_of[ch], size // 2))
        x = bar(x, ch, size // 2, green) + 20
    enc_end = x - 20
    dec = [  # (size after unpooling, channels of the convolutions)
        (32, [512, 512, 512]),
        (64, [512, 512, 256]),
        (128, [256, 256, 128]),
        (256, [128, 64]),
        (512, [64, 64]),
    ]
    ups = []
    in_ch = 512
    dec_start = x
    for size, chs in dec:
        ups.append((x, width_of[in_ch]))
        x = bar(x, in_ch, size, red) + 6
        x0 = x
        for ch in chs:
            x = bar(x, ch, size, blue) + 4
        label((x0 + x) / 2, size, f"{chs[-1]} × {size}²")
        in_ch = chs[-1]
        x += 16
    end = bar(x, 21, 512, yellow)
    ax.annotate(
        "",
        xy=(end + 34, cy),
        xytext=(end + 8, cy),
        arrowprops={"arrowstyle": "-|>", "color": "#2c2c2a", "lw": 1.4},
    )
    ax.imshow(
        sem,
        cmap=label_cmap,
        extent=(end + 38, end + 158, cy + 60, cy - 60),
        interpolation="nearest",
    )
    ax.text(end + 98, cy + 72, "segmentation", ha="center", va="top", fontsize=9)
    y_names = cy + h(512) / 2 + 46
    ax.text((180 + enc_end) / 2, y_names, "Encoder", ha="center", fontsize=12, weight="bold")
    ax.text((dec_start + end) / 2, y_names, "Decoder", ha="center", fontsize=12, weight="bold")

    # Pooling indices: up from each pooling layer, across, and down into the matching
    # unpooling layer; the outermost pair runs highest
    for k, ((px, pw, psize), (ux, uw)) in enumerate(zip(pools, reversed(ups), strict=True)):
        usize = dec[4 - k][0]
        y = 112 + 24 * k
        x0, x1 = px + pw / 2, ux + uw / 2
        ax.plot([x0, x0, x1], [cy - h(psize) / 2 - 3, y, y], color="#0F6E56", lw=2)
        ax.annotate(
            "",
            xy=(x1, cy - h(usize) / 2 - 3),
            xytext=(x1, y - 1),
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#0F6E56",
                "lw": 2,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 14,
            },
        )
    ax.text(
        (pools[0][0] + ups[-1][0]) / 2,
        102,
        "pooling indices",
        ha="center",
        fontsize=10,
        color="#0F6E56",
        weight="bold",
    )
    ax.set_xlim(0, end + 175)

    # Legend
    items = [
        (blue, "conv 3×3 + batch norm + ReLU"),
        (green, "max pool 2×2: keeps the indices"),
        (red, "max unpool with those indices"),
        (yellow, "classifier"),
    ]
    for k, (color, text) in enumerate(items):
        x0 = 40 + 290 * k
        ax.add_patch(Rectangle((x0, 520), 14, 14, fc=color[0], ec=color[1]))
        ax.text(x0 + 22, 527, text, va="center", fontsize=9.5)

    # Example: max pooling keeps where each maximum was; unpooling puts values back there
    ax.text(
        40, 580, "Example: a 4 × 4 map, max pooling and unpooling", fontsize=10.5, weight="bold"
    )
    grid = [[1, 3, 2, 1], [4, 2, 0, 1], [0, 1, 5, 2], [2, 1, 3, 0]]
    cell = 34

    def draw(x0, y0, values, marks=()):
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                fc = "#E1F5EE" if (i, j) in marks else "white"
                ax.add_patch(
                    Rectangle((x0 + j * cell, y0 + i * cell), cell, cell, fc=fc, ec="#5F5E5A", lw=1)
                )
                ax.text(
                    x0 + (j + 0.5) * cell,
                    y0 + (i + 0.5) * cell,
                    str(v),
                    ha="center",
                    va="center",
                    fontsize=10,
                )
        n = len(values)
        if n == 4:
            ax.plot([x0 + 2 * cell] * 2, [y0, y0 + 4 * cell], color="#2c2c2a", lw=2)
            ax.plot([x0, x0 + 4 * cell], [y0 + 2 * cell] * 2, color="#2c2c2a", lw=2)

    maxima = {(1, 0), (0, 2), (3, 0), (2, 2)}
    draw(40, 610, grid, maxima)
    ax.text(40 + 2 * cell, 760, "encoder map: maxima marked", ha="center", fontsize=9)
    ax.annotate(
        "",
        xy=(260, 678),
        xytext=(190, 678),
        arrowprops={"arrowstyle": "-|>", "color": "#0F6E56", "lw": 1.6},
    )
    ax.text(225, 665, "pool", ha="center", fontsize=9)
    draw(270, 644, [[4, 2], [2, 5]])
    ax.text(270 + cell, 728, "pooled values", ha="center", fontsize=9)
    ax.text(270 + cell, 744, "+ where each max was", ha="center", fontsize=9, color="#0F6E56")
    ax.text(420, 678, "…  decoder  …", ha="center", va="center", fontsize=9, color="#5F5E5A")
    draw(490, 644, [[6, 3], [1, 7]])
    ax.text(490 + cell, 728, "decoder map", ha="center", fontsize=9)
    ax.annotate(
        "",
        xy=(630, 678),
        xytext=(560, 678),
        arrowprops={"arrowstyle": "-|>", "color": "#993C1D", "lw": 1.6},
    )
    ax.text(595, 665, "unpool", ha="center", fontsize=9)
    unpooled = [[0, 0, 3, 0], [6, 0, 0, 0], [0, 0, 7, 0], [1, 0, 0, 0]]
    draw(640, 610, unpooled, maxima)
    ax.text(640 + 2 * cell, 760, "each value back at its max's position", ha="center", fontsize=9)
    ax.text(
        640 + 2 * cell, 776, "zeros elsewhere: convolutions fill them in", ha="center", fontsize=9
    )
    _show_or_save(fig, out)


def plot_deeplab(out: Path | None = None) -> None:
    """DeepLabv3 and DeepLabv3+ in the layout of the DeepLabv3+ paper: an encoder (dilated
    backbone and ASPP) and a light decoder that adds stride-4 features. DeepLabv3 stops after
    the encoder and upsamples by 16. Shapes for a 512x512 image with a ResNet backbone. Drawn in
    pixel coordinates, y pointing down."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import FancyBboxPatch, Rectangle

    colors = {
        "gray": ("#F1EFE8", "#5F5E5A"),
        "blue": ("#E6F1FB", "#185FA5"),
        "teal": ("#E1F5EE", "#0F6E56"),
        "purple": ("#EEEDFE", "#534AB7"),
        "coral": ("#FAECE7", "#993C1D"),
    }
    fig, ax = plt.subplots(figsize=(14, 8.4))
    ax.set_xlim(0, 1160)
    ax.set_ylim(700, 0)
    ax.axis("off")

    def box(cx, cy, w, h, title, shape="", color="blue"):
        fc, ec = colors[color]
        ax.add_patch(
            FancyBboxPatch(
                (cx - w / 2, cy - h / 2),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=5",
                fc=fc,
                ec=ec,
                lw=1,
            )
        )
        if shape:
            ax.text(cx, cy - 8, title, ha="center", va="center", fontsize=9.5, weight="bold")
            ax.text(cx, cy + 10, shape, ha="center", va="center", fontsize=9)
        else:
            ax.text(cx, cy, title, ha="center", va="center", fontsize=9.5)

    def arrow(points, color="#2c2c2a"):
        xs, ys = zip(*points, strict=True)
        if len(points) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, lw=1.4)
        ax.annotate(
            "",
            xy=points[-1],
            xytext=points[-2],
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 1.4,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 12,
            },
        )

    def region(x0, y0, x1, y1, name):
        ax.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#888780", lw=1.2, ls="--")
        )
        ax.text(x0 + 10, y0 + 16, name, fontsize=12, weight="bold")

    sem, _ = make_scene()
    image_cmap = ListedColormap(["#cfe8fc", "#cdebc0", "#7a7a7a", "#a0522d"])
    label_cmap = ListedColormap(["#cfe8fc", "#cdebc0", "tab:blue", "tab:orange"])

    # Encoder
    region(20, 30, 1140, 330, "Encoder (DeepLabv3)")
    ax.imshow(sem, cmap=image_cmap, extent=(40, 140, 220, 120), interpolation="nearest")
    ax.text(90, 228, "3 × 512²", ha="center", va="top", fontsize=9)
    box(255, 170, 170, 110, "", color="purple")
    ax.text(255, 133, "backbone (ResNet)", ha="center", va="center", fontsize=9.5, weight="bold")
    ax.text(255, 168, "last stage dilated:\noutput stride 16", ha="center", va="center", fontsize=9)
    ax.text(255, 205, "2048 × 32²", ha="center", va="center", fontsize=9)
    arrow([(144, 170), (168, 170)])
    branches = [
        "1×1 conv",
        "3×3 conv, rate 6",
        "3×3 conv, rate 12",
        "3×3 conv, rate 18",
        "image pooling",
    ]
    ys = [70, 120, 170, 220, 270]
    for text, y in zip(branches, ys, strict=True):
        box(500, y, 150, 36, text)
        arrow([(342, 170), (380, 170), (380, y), (423, y)])
        arrow([(577, y), (615, y), (615, 170), (643, 170)])
    ax.text(
        500, 300, "ASPP: each branch 256 × 32²", ha="center", va="top", fontsize=9, color="#185FA5"
    )
    box(690, 170, 90, 56, "concat", "1280 × 32²", "teal")
    box(815, 170, 100, 56, "1×1 conv", "256 × 32²")
    arrow([(737, 170), (763, 170)])
    box(1010, 140, 190, 56, "classifier, ×16 up", "K × 512²", "coral")
    arrow([(867, 160), (913, 145)])
    ax.text(
        1010,
        180,
        "DeepLabv3 output",
        ha="center",
        va="top",
        fontsize=10,
        weight="bold",
        color="#993C1D",
    )

    # Decoder
    region(20, 360, 1140, 680, "Decoder (added in DeepLabv3+)")
    arrow([(815, 200), (815, 420), (570, 420)])
    box(510, 420, 120, 56, "upsample ×4", "256 × 128²", "coral")
    arrow([(255, 228), (255, 490)])
    ax.text(
        265, 425, "low-level features\n(stride 4)\n256 × 128²", fontsize=9, va="center", ha="left"
    )
    box(255, 520, 130, 56, "1×1 conv", "48 × 128²")
    box(510, 520, 100, 56, "concat", "304 × 128²", "teal")
    arrow([(322, 520), (458, 520)])
    arrow([(510, 450), (510, 490)])
    box(680, 520, 140, 56, "2 × 3×3 conv", "256 × 128²")
    arrow([(562, 520), (608, 520)])
    box(850, 520, 120, 56, "classifier", "K × 128²")
    arrow([(752, 520), (788, 520)])
    box(850, 620, 120, 56, "upsample ×4", "K × 512²", "coral")
    arrow([(850, 550), (850, 590)])
    ax.imshow(sem, cmap=label_cmap, extent=(990, 1090, 670, 570), interpolation="nearest")
    arrow([(912, 620), (985, 620)])
    ax.text(
        1040,
        560,
        "DeepLabv3+ output",
        ha="center",
        va="bottom",
        fontsize=10,
        weight="bold",
        color="#993C1D",
    )
    _show_or_save(fig, out)


def plot_fcn(version: str = "8s", out: Path | None = None) -> None:
    """FCN-32s, FCN-16s or FCN-8s, or "all" three in one figure, block by block, with the output
    shape of every block for a 512x512 image and 21 classes. The encoder's box heights are
    proportional to the map size. Drawn in pixel coordinates, y pointing down."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyBboxPatch

    colors = {
        "gray": ("#F1EFE8", "#5F5E5A"),
        "blue": ("#E6F1FB", "#185FA5"),
        "teal": ("#E1F5EE", "#0F6E56"),
        "purple": ("#EEEDFE", "#534AB7"),
        "coral": ("#FAECE7", "#993C1D"),
    }
    height = {"32s": 330, "16s": 400, "8s": 470, "all": 485}[version]
    width = 820 if version == "all" else 680
    fig, ax = plt.subplots(figsize=(10 * width / 680, 10 * height / 680))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    def rect(x, y, w, h, color):
        fc, ec = colors[color]
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=4", fc=fc, ec=ec, lw=1)
        )

    def text(x, y, s, bold=False, ha="center", color="#2c2c2a"):
        ax.text(
            x,
            y,
            s,
            ha=ha,
            va="center",
            fontsize=10.5 if bold else 9.5,
            weight="bold" if bold else "normal",
            color=color,
        )

    def arrow(x0, y0, x1, y1):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#2c2c2a"},
        )

    def block(cx, cy, title, shape, color):
        rect(cx - 40, cy - 22, 80, 44, color)
        text(cx, cy - 8, title, bold=True)
        text(cx, cy + 9, shape)

    def plus(cx, cy):
        ax.add_patch(Circle((cx, cy), 14, fill=False, lw=1.1, ec="#2c2c2a"))
        text(cx, cy, "+", bold=True)

    # Encoder
    skips = {"32s": set(), "16s": {4}, "8s": {3, 4}, "all": {3, 4}}[version]
    text(20, 18, "FCN" if version == "all" else f"FCN-{version}", bold=True, ha="left")
    text(80, 18, "Encoder: VGG-16 made fully convolutional (box height ∝ spatial size)", ha="left")
    names = [
        "input",
        "conv1\n+ pool1",
        "conv2\n+ pool2",
        "conv3\n+ pool3",
        "conv4\n+ pool4",
        "conv5\n+ pool5",
        "fc6, fc7\nas conv",
        "score\n1×1 conv",
    ]
    shapes = [
        "3 × 512²",
        "64 × 256²",
        "128 × 128²",
        "256 × 64²",
        "512 × 32²",
        "512 × 16²",
        "4096 × 16²",
        "21 × 16²",
    ]
    heights = [110, 92, 76, 62, 50, 40, 40, 40]
    for i, (name, shape, h) in enumerate(zip(names, shapes, heights, strict=True)):
        cx = 55 + 82 * i
        color = ["gray", "blue", "blue", "blue", "blue", "blue", "purple", "coral"][i]
        rect(cx - 33, 117 - h / 2, 66, h, "teal" if i in skips else color)
        text(cx, 45, name)
        text(cx, 190, shape)
        if i:
            arrow(cx - 82 + 33, 117, cx - 33, 117)
    for i in sorted(skips):
        text(55 + 82 * i, 206, f"stride {8 if i == 3 else 16}")
    if version == "16s":
        text(301, 206, "not used")
    text(629, 206, "stride 32")

    # Decoder
    out_note = ("softmax per pixel:", "a class for every pixel")
    if version == "32s":
        text(20, 238, "Decoder: no skips, one upsampling step", ha="left")
        arrow(629, 212, 629, 256)
        block(629, 280, "×32 up", "21 × 512²", "coral")
        arrow(589, 280, 553, 280)
        text(547, 272, out_note[0], ha="right")
        text(547, 288, out_note[1], ha="right")
    else:
        label = {
            "16s": "one skip, from pool4",
            "8s": "upsample and add scores from finer stages",
            "all": "each version stops at a different point",
        }[version]
        text(20, 238, f"Decoder: {label}", ha="left")
        arrow(629, 212, 629, 256)
        block(629, 280, "×2 up", "21 × 32²", "coral")
        arrow(383, 212, 383, 256)
        block(383, 280, "1×1 conv", "21 × 32²", "teal")
        plus(506, 280)
        arrow(589, 280, 522, 280)
        arrow(423, 280, 490, 280)
        if version == "16s":
            text(506, 310, "21 × 32²")
            arrow(506, 316, 506, 340)
            block(506, 364, "×16 up", "21 × 512²", "coral")
            arrow(466, 364, 430, 364)
            text(424, 356, out_note[0], ha="right")
            text(424, 372, out_note[1], ha="right")
        else:
            arrow(506, 294, 506, 340)
            block(506, 364, "×2 up", "21 × 64²", "coral")
            arrow(301, 212, 301, 340)
            block(301, 364, "1×1 conv", "21 × 64²", "teal")
            plus(404, 364)
            arrow(466, 364, 420, 364)
            arrow(341, 364, 388, 364)
            arrow(404, 378, 404, 414)
            block(404, 438, "×8 up", "21 × 512²", "coral")
            if version == "8s":
                arrow(444, 438, 480, 438)
                text(486, 430, out_note[0], ha="left")
                text(486, 446, out_note[1], ha="left")
            else:  # the exits of FCN-32s and FCN-16s, and the labels of all three
                red = "#993C1D"
                ax.plot([662, 760], [117, 117], color="#2c2c2a", lw=1.1)
                arrow(760, 117, 760, 256)
                block(760, 280, "×32 up", "21 × 512²", "coral")
                text(760, 318, "FCN-32s output", bold=True, color=red)
                arrow(517, 290, 592, 342)
                block(629, 364, "×16 up", "21 × 512²", "coral")
                text(629, 402, "FCN-16s output", bold=True, color=red)
                text(452, 438, "FCN-8s output", bold=True, ha="left", color=red)
                text(
                    20,
                    472,
                    "Each output is 21 × 512² scores; a softmax per pixel gives "
                    "a class for every pixel.",
                    ha="left",
                )
    _show_or_save(fig, out)


def plot_aspp(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    grey = {"fc": "whitesmoke", "ec": "gray", "fontsize": 9.5}
    _box(ax, 1.2, 2.5, 2.0, 1.0, "backbone\noutput stride 16\n2048 × 32²", **grey)
    branches = [
        "1×1 conv\n256 × 32²",
        "3×3 conv, dilation 6\n256 × 32²",
        "3×3 conv, dilation 12\n256 × 32²",
        "3×3 conv, dilation 18\n256 × 32²",
        "image pooling: global average,\n1×1 conv, copy to every position\n256 × 32²",
    ]
    ys = [4.6, 3.55, 2.5, 1.45, 0.3]
    for text, y in zip(branches, ys, strict=True):
        _box(ax, 4.6, y, 3.0, 0.75 if text.count("\n") == 1 else 0.95, text, fontsize=9.5)
        _arrow(ax, 2.2, 2.5, 3.1, y)
        _arrow(ax, 6.1, y, 6.9, 2.5)
    steps = [
        (7.5, "concat\n1280 × 32²\n(5 × 256)", {"fc": "mistyrose", "ec": "tab:red"}),
        (9.05, "1×1 conv\n256 × 32²", {}),
        (10.6, "classifier\n1×1 conv\nK × 32²", {}),
        (12.15, "upsample ×16\nK × 512²", {"fc": "whitesmoke", "ec": "gray"}),
    ]
    for k, (x, text, style) in enumerate(steps):
        _box(ax, x, 2.5, 1.2 if k == 0 else 1.3, 1.1, text, fontsize=9.5, **style)
        if k:  # from the right side of the previous box to the left side of this one
            prev = steps[k - 1][0] + (0.6 if k == 1 else 0.65)
            _arrow(ax, prev + 0.03, 2.5, x - 0.65 - 0.03, 2.5)
    ax.text(
        4.6, 5.35, "the same map seen at several scales", ha="center", fontsize=10.5, weight="bold"
    )
    ax.set_xlim(0, 12.9)
    ax.set_ylim(-0.3, 5.7)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_ce_vs_dice(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    ex = ce_and_dice_example()
    g = torch.zeros(32, 32)
    g[14:18, 14:18] = 1
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1, 1, 1.4]})
    for ax, (name, p_obj) in zip(axes[:2], (("miss", 0.01), ("found", 0.9)), strict=True):
        p = torch.full((32, 32), 0.01)
        p[g == 1] = p_obj
        ax.imshow(p, cmap="Greys", vmin=0, vmax=1)
        ax.contour(g, levels=[0.5], colors="tab:red", linewidths=1.5)
        ax.set_title(f"prediction '{name}': object pixels p = {p_obj}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    names = list(ex)
    x = torch.arange(len(names)).float()
    bars_ce = axes[2].bar(x - 0.2, [ex[n][0] for n in names], 0.4, label="mean pixel CE")
    bars_d = axes[2].bar(x + 0.2, [ex[n][1] for n in names], 0.4, label="Dice loss")
    axes[2].bar_label(bars_ce, fmt="%.3f", fontsize=9)
    axes[2].bar_label(bars_d, fmt="%.2f", fontsize=9)
    axes[2].set_xticks(x, [f"'{n}'" for n in names])
    axes[2].set_ylim(0, 1.15)
    axes[2].legend(fontsize=9)
    axes[2].set_title("4×4 object in a 32×32 image (red outline)", fontsize=10)
    _show_or_save(fig, out)


class _Canvas:
    """A blank figure drawn in pixel coordinates (y pointing down), with rounded boxes,
    arrows along a path, and images, for the paper-style architecture figures."""

    colors = {
        "gray": ("#F1EFE8", "#5F5E5A"),
        "blue": ("#E6F1FB", "#185FA5"),
        "teal": ("#E1F5EE", "#0F6E56"),
        "purple": ("#EEEDFE", "#534AB7"),
        "coral": ("#FAECE7", "#993C1D"),
        "amber": ("#FAEEDA", "#854F0B"),
    }

    def __init__(self, width, height, fig_width=14):
        import matplotlib.pyplot as plt

        self.fig, self.ax = plt.subplots(figsize=(fig_width, fig_width * height / width))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")

    def box(self, cx, cy, w, h, title, sub="", color="blue"):
        from matplotlib.patches import FancyBboxPatch

        fc, ec = self.colors[color]
        self.ax.add_patch(
            FancyBboxPatch(
                (cx - w / 2, cy - h / 2),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=5",
                fc=fc,
                ec=ec,
                lw=1,
            )
        )
        if sub:
            n = sub.count("\n") + 1
            self.ax.text(
                cx, cy - 7 * n, title, ha="center", va="center", fontsize=9.5, weight="bold"
            )
            self.ax.text(cx, cy + 9, sub, ha="center", va="center", fontsize=9)
        else:
            self.ax.text(cx, cy, title, ha="center", va="center", fontsize=9.5)

    def arrow(self, points, color="#2c2c2a", dashed=False):
        xs, ys = zip(*points, strict=True)
        ls = "--" if dashed else "-"
        if len(points) > 2:
            self.ax.plot(xs[:-1], ys[:-1], color=color, lw=1.4, ls=ls)
        self.ax.annotate(
            "",
            xy=points[-1],
            xytext=points[-2],
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 1.4,
                "shrinkA": 0,
                "shrinkB": 0,
                "mutation_scale": 12,
                "linestyle": ls,
            },
        )

    def text(self, x, y, s, size=9, bold=False, ha="center", color="#2c2c2a", va="center"):
        self.ax.text(
            x, y, s, ha=ha, va=va, fontsize=size, weight="bold" if bold else "normal", color=color
        )

    def image(self, data, x0, y0, x1, y1, **kw):
        self.ax.imshow(data, extent=(x0, x1, y1, y0), interpolation="nearest", **kw)

    def save(self, out):
        _show_or_save(self.fig, out)


def _scene_rgb():
    """The synthetic scene of plot_tasks as an RGB image, and its instance map."""
    sem, inst = make_scene()
    palette = torch.tensor(
        [[0.81, 0.91, 0.99], [0.80, 0.92, 0.75], [0.48, 0.48, 0.48], [0.63, 0.32, 0.18]]
    )
    return palette[sem], inst


def _overlay(rgb, masks, colors):
    out = rgb.clone()
    for m, c in zip(masks, colors, strict=True):
        out[m] = 0.35 * out[m] + 0.65 * torch.tensor(c)
    return out


def plot_mask_rcnn(out: Path | None = None) -> None:
    """Mask R-CNN's heads on a ResNet-FPN backbone, in the layout of the paper's figure: the box
    head and the mask head on RoIAlign crops, and the mask pasted into its box."""
    from matplotlib.patches import Rectangle

    c = _Canvas(1150, 400)
    c.box(80, 200, 130, 70, "FPN features", "+ one proposal\n(box from the RPN)", "gray")
    # box head
    c.text(330, 40, "Box head", 11, bold=True)
    c.box(250, 110, 110, 56, "RoIAlign", "256 × 7 × 7", "teal")
    c.box(390, 110, 90, 56, "fc", "1024")
    c.box(510, 110, 90, 56, "fc", "1024")
    c.box(660, 75, 130, 48, "class", "K + 1 scores", "coral")
    c.box(660, 145, 130, 48, "box offsets", "4K", "coral")
    c.arrow([(145, 185), (170, 110), (193, 110)])
    c.arrow([(307, 110), (343, 110)])
    c.arrow([(437, 110), (463, 110)])
    c.arrow([(557, 100), (593, 80)])
    c.arrow([(557, 120), (593, 140)])
    # mask head
    c.text(330, 240, "Mask head", 11, bold=True)
    c.box(250, 310, 110, 56, "RoIAlign", "256 × 14 × 14", "teal")
    c.box(400, 310, 130, 56, "4 × conv 3×3", "256 × 14 × 14")
    c.box(560, 310, 130, 56, "transposed conv", "256 × 28 × 28")
    c.box(720, 310, 130, 56, "conv 1×1", "K × 28 × 28", "coral")
    c.arrow([(145, 215), (170, 310), (193, 310)])
    c.arrow([(307, 310), (333, 310)])
    c.arrow([(467, 310), (493, 310)])
    c.arrow([(627, 310), (653, 310)])
    c.arrow([(725, 100), (800, 100), (800, 250)], dashed=True)
    c.text(808, 175, "predicted\nclass picks\none mask", 8.5, ha="left", color="#5F5E5A")
    c.box(860, 310, 100, 56, "sigmoid,", "resize to box,\nthreshold 0.5", "gray")
    c.arrow([(787, 310), (808, 310)])
    c.arrow([(912, 310), (942, 310)])
    rgb, inst = _scene_rgb()
    yy, xx = torch.meshgrid(torch.arange(28.0), torch.arange(28.0), indexing="ij")
    small = ((yy - 13.5) ** 2 + (xx - 13.5) ** 2 <= 13.4**2).float()
    box = (8, 38, 37, 67)  # around the left disc, in pixels of the 96x96 scene
    mask = paste_mask(small, box, 96, 96)
    c.image(_overlay(rgb, [mask], [(0.12, 0.47, 0.71)]), 950, 220, 1130, 400)
    s = 180 / 96
    c.ax.add_patch(
        Rectangle(
            (950 + box[0] * s, 220 + box[1] * s),
            (box[2] - box[0]) * s,
            (box[3] - box[1]) * s,
            fill=False,
            ec="tab:red",
            lw=1.5,
        )
    )
    c.text(1040, 205, "mask pasted into its box", 9)
    c.save(out)


def plot_yolact(out: Path | None = None) -> None:
    """YOLACT in the layout of the paper's figure: prototype masks for the whole image, and
    mask coefficients for every detection, combined linearly and cropped to the box. The
    prototypes and the two assembled masks are computed from the synthetic scene."""
    c = _Canvas(1250, 620)
    rgb, inst = _scene_rgb()
    sem, _ = make_scene()
    yy, xx = torch.meshgrid(torch.arange(96.0), torch.arange(96.0), indexing="ij")
    protos = [
        (sem == 2).float(),  # both discs
        (sem == 3).float(),  # the square
        (sem == 0).float(),  # the sky
        xx / 95,  # a left-to-right ramp
    ]
    dets = {  # coefficients and box (x1, y1, x2, y2) of two detections
        "left disc": ([1.0, -1.0, -1.0, 0.0], (8, 38, 37, 67), (0.12, 0.47, 0.71)),
        "square": ([-1.0, 1.0, -1.0, 0.0], (65, 29, 89, 59), (1.0, 0.5, 0.05)),
    }

    c.image(rgb, 20, 200, 140, 320)
    c.text(80, 335, "image 550 × 550", 9)
    c.box(215, 260, 110, 110, "backbone", "ResNet-101", "purple")
    c.arrow([(142, 260), (158, 260)])
    levels = ["P3  69²", "P4  35²", "P5  18²", "P6  9²", "P7  5²"]
    for k, name in enumerate(levels):
        c.box(345, 170 + 45 * k, 80, 34, name, color="teal")
    c.text(345, 140, "FPN", 10, bold=True)
    c.arrow([(272, 260), (303, 260)])
    # protonet branch
    c.box(500, 75, 140, 56, "Protonet", "FCN on P3, ×2 up", "blue")
    c.arrow([(387, 170), (415, 170), (415, 75), (428, 75)])
    for k, p in enumerate(protos):
        x0 = 610 + 70 * k
        c.image(p, x0, 45, x0 + 60, 105, cmap="viridis", vmin=0, vmax=1)
        c.text(x0 + 30, 117, f"proto {k + 1}", 8.5)
    c.text(745, 30, "k = 32 prototype masks, 138 × 138 (4 shown)", 9)
    c.arrow([(572, 75), (603, 75)])
    # prediction head: one shared convolution, then three parallel ones; the same weights
    # run on every FPN level
    for k in range(5):
        c.ax.plot([387, 400], [170 + 45 * k] * 2, color="#2c2c2a", lw=1.4)
    c.ax.plot([400, 400], [170, 445], color="#2c2c2a", lw=1.4)
    c.arrow([(400, 445), (418, 445)])
    c.text(600, 352, "prediction head (same weights on every level)", 10, bold=True)
    c.box(480, 445, 120, 50, "3×3 conv", "256, shared")
    branches = [
        (385, "class", "3 × 81"),
        (445, "box", "3 × 4"),
        (505, "coefficients", "3 × 32, tanh"),
    ]
    c.ax.plot([540, 560], [445, 445], color="#2c2c2a", lw=1.4)
    c.ax.plot([560, 560], [385, 505], color="#2c2c2a", lw=1.4)
    c.ax.plot([725, 725], [385, 505], color="#2c2c2a", lw=1.4)
    for y, name, sub in branches:
        c.box(640, y, 120, 46, name, sub, "coral")
        c.arrow([(560, y), (578, y)])
        c.ax.plot([700, 725], [y, y], color="#2c2c2a", lw=1.4)
    c.text(640, 548, "per position: 3 anchors; 19,248 anchors in total", 9, color="#5F5E5A")
    c.box(800, 445, 80, 48, "NMS", color="gray")
    c.arrow([(725, 445), (758, 445)])
    for k, (name, (coef, _, _)) in enumerate(dets.items()):
        vec = " ".join(f"{v:g}".replace("-", "−") for v in coef)
        c.text(870, 515 + 28 * k, f"{name}:  c = [{vec}]ᵀ", 9.5, ha="left")
    c.text(
        870, 490, "coefficients of two detections (first 4 of 32):", 9, ha="left", color="#5F5E5A"
    )
    # assembly
    c.box(
        1000,
        250,
        190,
        90,
        "assembly",
        "M = σ(Σⱼ cⱼ · proto ⱼ)\ncrop to the box\nthreshold 0.5",
        "coral",
    )
    c.arrow([(890, 75), (1000, 75), (1000, 203)])
    c.arrow([(842, 445), (1000, 445), (1000, 297)])
    stack = torch.stack(protos)  # (k, H, W)
    masks, colors = [], []
    for coef, (x1, y1, x2, y2), color in dets.values():
        logit = 8 * torch.einsum("k,khw->hw", torch.tensor(coef), stack) - 4
        m = torch.zeros(96, 96, dtype=torch.bool)
        m[y1:y2, x1:x2] = torch.sigmoid(logit)[y1:y2, x1:x2] > 0.5
        masks.append(m)
        colors.append(color)
    c.image(_overlay(rgb, masks, colors), 1110, 200, 1230, 320)
    c.arrow([(1097, 250), (1108, 250)])
    c.text(1170, 335, "instance masks", 9)
    c.text(
        1000,
        595,
        "proto 1 covers both discs; the crop to the left disc's box keeps only that disc",
        9,
        color="#5F5E5A",
    )
    c.save(out)


def plot_mask2former(out: Path | None = None) -> None:
    """Mask2Former in detail, with the shape after every block for a 512x512 image, a
    ResNet-50 backbone and N = 100 queries: the backbone and pixel decoder, one transformer
    decoder layer, the heads, the attention-mask loop and the outputs per task."""
    from matplotlib.patches import Circle, Rectangle

    c = _Canvas(1250, 1220)
    dark = "#2c2c2a"

    def lines(cx, ys, texts, bold_first=True):
        for k, (y, t) in enumerate(zip(ys, texts, strict=True)):
            c.text(cx, y, t, 10 if k == 0 and bold_first else 9.5, bold=k == 0 and bold_first)

    def path(points, dashed=False, dotted=False):
        xs, ys = zip(*points, strict=True)
        ls = "--" if dashed else (":" if dotted else "-")
        c.ax.plot(xs[:-1], ys[:-1], color=dark, lw=1.4, ls=ls)
        c.arrow(points[-2:], dashed=dashed)

    # 1. Backbone and pixel decoder
    c.text(20, 18, "1. Backbone and pixel decoder (image 3 × 512 × 512)", 11, bold=True, ha="left")
    c.box(330, 140, 240, 200, "", color="purple")
    lines(
        330,
        [62, 102, 132, 162, 192],
        [
            "backbone (ResNet-50)",
            "C2: 256 × 128²  (1/4)",
            "C3: 512 × 64²  (1/8)",
            "C4: 1024 × 32²  (1/16)",
            "C5: 2048 × 16²  (1/32)",
        ],
    )
    rgb, _ = _scene_rgb()
    c.image(rgb, 40, 80, 160, 200)
    c.arrow([(162, 140), (208, 140)])
    c.box(650, 140, 290, 200, "", color="blue")
    lines(
        650,
        [62, 97, 124, 151, 178, 205],
        [
            "pixel decoder",
            "C3–C5: 1×1 conv → 256 channels",
            "flatten: 5,376 tokens × 256",
            "6 × multi-scale deformable attention",
            "(few sampled points per scale)",
            "reshape into 3 maps",
        ],
    )
    c.arrow([(452, 140), (503, 140)])
    for y, text in [
        (70, "1/32: 256 × 16²  (256 tokens)"),
        (130, "1/16: 256 × 32²  (1,024)"),
        (190, "1/8: 256 × 64²  (4,096)"),
    ]:
        c.box(1000, y, 250, 44, text, color="teal")
        c.arrow([(797, y), (873, y)])
    # per-pixel embeddings: up-sampled 1/8 map + lateral C2
    c.box(560, 320, 140, 48, "1×1 conv", "lateral", "gray")
    path([(330, 242), (330, 320), (488, 320)])
    c.text(400, 308, "C2", 9.5)
    c.ax.add_patch(Circle((760, 320), 16, fill=False, lw=1.3, ec=dark))
    c.text(760, 320, "+", 13, bold=True)
    c.arrow([(632, 320), (742, 320)])
    path([(1000, 212), (1000, 262), (760, 262), (760, 302)])
    c.text(880, 250, "×2 up: 64² → 128²", 9.5)
    c.box(880, 320, 150, 48, "3×3 conv,", "then 1×1 conv", "gray")
    c.arrow([(778, 320), (803, 320)])
    c.box(1110, 320, 230, 60, "per-pixel embeddings E", "256 × 128²  (1/4)", "amber")
    c.arrow([(957, 320), (993, 320)])

    # 2. Transformer decoder
    c.text(20, 405, "2. Transformer decoder: 9 layers", 11, bold=True, ha="left")
    c.box(140, 500, 210, 84, "queries", "100 × 256, learned\n+ positional emb.", "gray")
    c.arrow([(247, 500), (318, 500)])
    c.ax.add_patch(Rectangle((300, 430), 460, 330, fill=False, ec="#888780", ls="--", lw=1.2))
    c.text(530, 446, "one decoder layer (repeated 9 times)", 9.5, color="#5F5E5A")
    c.box(
        530,
        505,
        420,
        72,
        "masked cross-attention",
        "queries → tokens of one scale (T tokens);\nscores 100 × T + attention mask (0 or −∞)",
        "coral",
    )
    c.box(530, 605, 420, 56, "self-attention", "among the 100 queries: 100 × 100 scores")
    c.box(530, 695, 420, 56, "feed-forward", "256 → 2048 → 256, each query alone")
    c.arrow([(530, 541), (530, 575)])
    c.arrow([(530, 633), (530, 665)])
    c.text(
        530,
        745,
        "each part: residual connection, then layer norm; output 100 × 256",
        9,
        color="#5F5E5A",
    )
    for y in (70, 130, 190):  # every scale feeds the decoder, one per layer
        c.ax.plot([1125, 1200], [y, y], color=dark, lw=1.4)
    path([(1200, 70), (1200, 485), (742, 485)])
    c.text(970, 470, "tokens of the layer's scale", 9.5)
    # scale schedule
    c.text(800, 560, "layer", 9.5, ha="left", bold=True)
    c.text(800, 588, "scale", 9.5, ha="left", bold=True)
    scales = ["1/32", "1/16", "1/8"] * 3
    for k, s in enumerate(scales):
        x = 862 + 36 * k
        c.text(x, 560, str(k + 1), 9.5)
        c.text(x, 588, s, 9)
    c.text(1000, 616, "T = 256, 1,024 or 4,096 tokens", 9, color="#5F5E5A")

    # 3. Heads
    c.text(
        20,
        800,
        "3. Heads, after every layer (and once on the initial queries)",
        11,
        bold=True,
        ha="left",
    )
    path([(530, 723), (530, 850)])
    path([(530, 820), (250, 820), (250, 850)])
    c.box(250, 880, 230, 60, "class: linear", "100 × (K + 1)", "coral")
    c.box(530, 880, 230, 60, "mask embedding: MLP", "100 × 256")
    c.ax.add_patch(Circle((820, 880), 16, fill=False, lw=1.3, ec=dark))
    c.text(820, 880, "·", 18, bold=True)
    c.arrow([(645, 880), (802, 880)])
    path([(1225, 320), (1240, 320), (1240, 880), (838, 880)], dotted=True)
    c.text(980, 866, "dot product with E", 9.5)
    c.box(820, 980, 220, 60, "masks, sigmoid", "100 × 128²", "coral")
    c.arrow([(820, 898), (820, 948)])
    path([(930, 980), (1180, 980), (1180, 525), (742, 525)], dashed=True)
    c.text(
        1170,
        760,
        "resize to the next\nlayer's scale,\nthreshold 0.5\n→ attention mask",
        9.5,
        ha="right",
        color="#5F5E5A",
    )

    # 4. Outputs
    c.text(
        290,
        1050,
        "4. Output (last layer only), upsampled ×4 to 512 × 512",
        11,
        bold=True,
        ha="left",
    )
    c.ax.plot([250, 250], [910, 1080], color=dark, lw=1.4)
    c.ax.plot([820, 820], [1010, 1080], color=dark, lw=1.4)
    c.ax.plot([250, 1000], [1080, 1080], color=dark, lw=1.4)
    outs = [
        (250, "semantic", "sum over queries: class prob\n× mask prob → K × 128²; argmax"),
        (625, "instance", "top 100 (query, class) pairs;\nmasks thresholded at 0.5"),
        (
            1000,
            "panoptic",
            "confident queries; each pixel to the\nquery with the best score × mask",
        ),
    ]
    for x, title, sub in outs:
        c.arrow([(x, 1080), (x, 1108)])
        c.box(x, 1150, 330, 80, title, sub, "gray")
    c.save(out)


def plot_sam(out: Path | None = None) -> None:
    """SAM in detail, with the shape after every block for a 1024x1024 image and the ViT-H
    encoder: the image encoder, the prompt encoder, the two-way mask decoder and the outputs.
    The three masks for a point on the left disc are drawn from the synthetic scene."""
    from matplotlib.patches import Circle, Rectangle

    c = _Canvas(1250, 1250)
    dark = "#2c2c2a"

    def path(points, dashed=False):
        xs, ys = zip(*points, strict=True)
        c.ax.plot(xs[:-1], ys[:-1], color=dark, lw=1.4, ls="--" if dashed else "-")
        c.arrow(points[-2:], dashed=dashed)

    # 1. Image encoder
    c.text(20, 18, "1. Image encoder: heavy, once per image", 11, bold=True, ha="left")
    rgb, inst = _scene_rgb()
    point = (22, 50)  # (x, y) of the prompt point, on the left disc
    c.image(rgb, 30, 60, 150, 180)
    c.ax.plot(30 + point[0] * 120 / 96, 60 + point[1] * 120 / 96, "*", color="red", ms=12)
    c.text(90, 195, "3 × 1024 × 1024", 9)
    c.box(430, 120, 440, 130, "", color="purple")
    for y, t, b in [
        (68, "image encoder: ViT-H, MAE pretrained", True),
        (94, "16×16 patches → 4,096 tokens × 1,280", False),
        (
            124,
            "32 blocks: windowed (14×14) for local detail;\n"
            "every 8th global for whole-image context",
            False,
        ),
        (162, "neck: 1×1 and 3×3 conv → 256 channels", False),
    ]:
        c.text(430, y, t, 10 if b else 9.5, bold=b)
    c.arrow([(152, 120), (208, 120)])
    c.box(850, 120, 200, 60, "image embedding", "256 × 64 × 64", "teal")
    c.arrow([(652, 120), (748, 120)])
    c.ax.add_patch(Circle((1010, 120), 16, fill=False, lw=1.3, ec=dark))
    c.text(1010, 120, "+", 13, bold=True)
    c.arrow([(952, 120), (992, 120)])

    # 2. Prompt encoder
    c.text(20, 255, "2. Prompt encoder", 11, bold=True, ha="left")
    c.box(180, 310, 300, 50, "point", "PE(x, y) + foreground or background")
    c.box(180, 380, 300, 50, "box", "2 corner points, each PE + corner")
    c.box(
        520,
        345,
        250,
        60,
        "sparse prompt tokens",
        "n × 256 (one click: 2, with\na padding 'not a point' token)",
        "coral",
    )
    path([(332, 310), (370, 310), (370, 345), (403, 345)])
    path([(332, 380), (370, 380), (370, 345), (403, 345)])
    c.box(180, 460, 300, 50, "mask (optional)", "256 × 256, a rough earlier mask", "gray")
    c.box(830, 460, 230, 56, "2 strided convs, 1×1 conv", "256 × 64 × 64")
    c.arrow([(332, 460), (713, 460)])
    path([(947, 460), (1100, 460), (1100, 120), (1028, 120)])
    c.text(
        830,
        510,
        "dense prompt, added to the image embedding;\n"
        "no mask: a learned 'no mask' embedding instead",
        9.5,
        va="top",
    )

    # 3. Mask decoder
    c.text(
        20,
        540,
        "3. Mask decoder: light, once per prompt (~50 ms on a CPU)",
        11,
        bold=True,
        ha="left",
    )
    c.box(180, 610, 300, 50, "output tokens", "4 mask tokens + 1 IoU token: 5 × 256", "gray")
    c.box(520, 610, 230, 50, "all tokens", "(5 + n) × 256")
    c.arrow([(332, 610), (403, 610)])
    path([(520, 373), (520, 583)])
    c.box(1010, 610, 260, 50, "image tokens", "4,096 × 256, + positional enc.", "teal")
    path([(1010, 136), (1010, 583)])
    c.ax.add_patch(Rectangle((50, 670), 1170, 140, fill=False, ec="#888780", ls="--", lw=1.2))
    c.text(
        635,
        688,
        "two-way transformer (attention scores shown; cross-attention inner width 128)",
        9.5,
        color="#5F5E5A",
    )
    c.text(1205, 688, "× 2 layers", 11, bold=True, ha="right")
    steps = [
        (200, "1. self-attention", "tokens ↔ tokens\n(5 + n) × (5 + n)"),
        (480, "2. cross-attention", "tokens → image\n(5 + n) × 4,096"),
        (760, "3. MLP", "each token alone\n256 → 2048 → 256"),
        (1040, "4. cross-attention", "image → tokens, updates image\n4,096 × (5 + n)"),
    ]
    for k, (x, t, sub) in enumerate(steps):
        c.box(x, 750, 250, 66, t, sub, "coral" if "cross" in t else "blue")
        if k:
            c.arrow([(x - 280 + 125, 750), (x - 125, 750)])
    c.arrow([(520, 635), (520, 668)])
    c.arrow([(1010, 635), (1010, 668)])
    # final attention, then the heads
    c.box(340, 870, 330, 56, "5. final cross-attention", "tokens → image, once", "coral")
    c.arrow([(340, 810), (340, 840)])
    path([(1100, 810), (1100, 830), (560, 830), (560, 870), (507, 870)])
    c.text(800, 822, "updated image tokens", 9, color="#5F5E5A")
    c.box(200, 975, 250, 56, "IoU token → MLP", "4 predicted IoUs", "coral")
    c.box(480, 975, 250, 56, "mask tokens → MLP each", "4 templates × 32")
    c.arrow([(260, 898), (200, 945)])
    c.arrow([(420, 898), (480, 945)])
    c.box(
        1040, 975, 300, 66, "2 transposed convs, ×4 up", "256 × 64² → 64 × 128² → 32 × 256²", "teal"
    )
    c.arrow([(1100, 830), (1100, 940)])
    c.ax.add_patch(Circle((760, 975), 16, fill=False, lw=1.3, ec=dark))
    c.text(760, 975, "·", 18, bold=True)
    c.arrow([(607, 975), (742, 975)])
    c.arrow([(888, 975), (778, 975)])
    c.text(760, 945, "dot product at every pixel", 9.5)
    c.box(760, 1065, 220, 56, "4 mask logits", "4 × 256 × 256", "coral")
    c.arrow([(760, 993), (760, 1035)])

    # 4. Output
    c.text(20, 1110, "4. Output", 11, bold=True, ha="left")
    c.text(30, 1145, "one ambiguous prompt: masks 2–4, with their IoUs", 9.5, ha="left")
    c.text(30, 1170, "several prompts: mask 1 alone", 9.5, ha="left")
    c.text(30, 1195, "upsample to 1024², crop the padding, resize, threshold at 0", 9.5, ha="left")
    yy, xx = torch.meshgrid(torch.arange(96), torch.arange(96), indexing="ij")
    disc = inst == 1
    masks = [
        (disc & (yy < 52), "part", 0.71),
        (disc, "object", 0.95),
        ((inst == 1) | (inst == 2), "group", 0.80),
    ]
    for k, (m, name, iou) in enumerate(masks):
        x0 = 860 + 125 * k
        c.image(_overlay(rgb, [m], [(0.12, 0.47, 0.71)]), x0, 1105, x0 + 100, 1205)
        c.text(x0 + 50, 1220, f"{name}: IoU {iou:.2f}", 9)
    c.text(
        1047,
        1240,
        "3 masks for the point on the left disc (IoUs illustrative)",
        8.5,
        color="#5F5E5A",
    )
    path([(870, 1065), (1035, 1065), (1035, 1100)])
    c.save(out)


def plot_grounded_sam(out: Path | None = None) -> None:
    """Open-vocabulary segmentation: Grounding DINO turns a text prompt into labelled boxes, and
    SAM turns each box into a mask."""
    from matplotlib.patches import Rectangle

    c = _Canvas(1200, 330)
    rgb, inst = _scene_rgb()
    c.image(rgb, 20, 60, 140, 180)
    c.text(80, 195, "image", 9)
    c.box(80, 270, 120, 44, 'text: "disc"', color="gray")
    c.box(320, 150, 160, 70, "Grounding DINO", "open-vocabulary\ndetector", "purple")
    c.arrow([(142, 120), (238, 140)])
    c.arrow([(140, 270), (238, 165)])
    boxes = []
    for k in (1, 2):
        ys, xs = torch.nonzero(inst == k, as_tuple=True)
        boxes.append((xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1))
    x0, y0, s = 470, 90, 120 / 96
    c.image(rgb, x0, y0, x0 + 120, y0 + 120)
    for (x1, y1, x2, y2), score in zip(boxes, (0.82, 0.77), strict=True):
        c.ax.add_patch(
            Rectangle(
                (x0 + x1 * s, y0 + y1 * s),
                (x2 - x1) * s,
                (y2 - y1) * s,
                fill=False,
                ec="tab:red",
                lw=1.5,
            )
        )
        y_label = y0 + y1 * s - 7 if score > 0.8 else y0 + y2 * s + 8
        c.text(x0 + x1 * s, y_label, f"disc {score}", 8, ha="left", color="tab:red")
    c.text(530, 225, "boxes with phrase labels", 9)
    c.arrow([(402, 150), (462, 150)])
    c.box(770, 150, 160, 70, "SAM", "the image, with each\nbox as a box prompt", "coral")
    c.arrow([(594, 150), (688, 150)])
    masks = [inst == 1, inst == 2]
    c.image(_overlay(rgb, masks, [(0.12, 0.47, 0.71), (0.58, 0.40, 0.74)]), 900, 90, 1020, 210)
    c.arrow([(852, 150), (893, 150)])
    c.text(960, 225, "a mask for every disc", 9)
    c.text(
        600,
        300,
        "no training on the named class: the text decides what is found",
        9,
        color="#5F5E5A",
    )
    c.save(out)


MIOU_EXAMPLE = torch.tensor([[50, 2, 3], [4, 20, 1], [6, 0, 14]])  # rows: true; columns: predicted


def plot_miou(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    cm = MIOU_EXAMPLE
    iou = iou_per_class(cm)
    names = ["road", "car", "person"]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.imshow(cm, cmap="Blues", vmax=80)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j].item()), ha="center", va="center", fontsize=12)
    ax.add_patch(plt.Rectangle((-0.5, 1.5), 3, 1, fill=False, ec="tab:orange", lw=2.5))
    ax.add_patch(plt.Rectangle((1.5, -0.5), 1, 3, fill=False, ec="tab:green", lw=2.5))
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), [f"{n}  (IoU {v:.2f})" for n, v in zip(names, iou, strict=True)])
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(
        f"person: IoU = 14 / (14 + 4 + 6) = {iou[2]:.2f}     mIoU = {mean_iou(cm):.2f}",
        fontsize=10.5,
    )
    ax.text(
        1.06,
        0.5,
        "person:\norange row: FN = 6\ngreen column: FP = 1 + 3 = 4",
        fontsize=10,
        va="center",
        transform=ax.transAxes,
    )
    _show_or_save(fig, out)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_confusion_matrix_and_miou():
    pred = torch.tensor([[0, 0, 1], [1, 1, 0]])
    target = torch.tensor([[0, 1, 1], [1, IGNORE, 0]])
    cm = confusion_matrix(pred, target, 2)
    assert cm.tolist() == [[2, 0], [1, 2]]  # the ignored pixel is not counted
    assert torch.allclose(iou_per_class(cm), torch.tensor([2 / 3, 2 / 3]))
    iou = iou_per_class(MIOU_EXAMPLE)
    assert torch.allclose(iou, torch.tensor([50 / 65, 20 / 27, 14 / 24]))


def test_dataset_miou_differs_from_mean_of_per_image_miou():
    # Image 1: a large car, half found. Image 2: a tiny car, missed.
    t1, p1 = torch.tensor([0] * 4 + [1] * 96), torch.tensor([0] * 4 + [1] * 48 + [0] * 48)
    t2, p2 = torch.tensor([0] * 98 + [1] * 2), torch.zeros(100, dtype=torch.long)
    per_image = [mean_iou(confusion_matrix(p, t, 2)) for p, t in ((p1, t1), (p2, t2))]
    dataset = mean_iou(confusion_matrix(p1, t1, 2) + confusion_matrix(p2, t2, 2))
    assert not math.isclose(sum(per_image) / 2, dataset, rel_tol=0.05)


def test_dice_loss_and_ce_example():
    target = torch.randint(0, 3, (2, 8, 8))
    perfect = F.one_hot(target, 3).permute(0, 3, 1, 2).float() * 50
    assert dice_loss(perfect, target) < 1e-3
    ex = ce_and_dice_example()
    assert ex["miss"][0] < 0.1 and ex["miss"][1] > 0.95  # CE barely notices the missed object
    assert ex["found"][1] < 0.35


def test_unet_shapes_and_skips():
    x = torch.randn(2, 3, 64, 64)
    assert UNet(n_classes=5)(x).shape == (2, 5, 64, 64)
    assert UNet(n_classes=5, skips=False)(x).shape == (2, 5, 64, 64)
    paper = UNet(3, 2, base=64, depth=4, bn=False)
    assert 30e6 < n_params(paper) < 32e6  # "about 31 million"


def test_paste_mask():
    m = paste_mask(torch.ones(28, 28), (10, 5, 30, 25), 40, 50)
    assert m.shape == (40, 50) and m.sum() == 20 * 20 and m[5, 10] and not m[4, 10]


def test_panoptic_quality():
    sem, inst = make_scene()
    gt = [(int(sem[inst == k][0]), inst == k) for k in (1, 2, 3)]
    assert panoptic_quality(gt, gt) == (1.0, 1.0, 1.0)
    pq, sq, rq = panoptic_quality(gt[:2], gt)  # one object missed
    assert sq == 1.0 and math.isclose(rq, 2 / 2.5) and math.isclose(pq, 0.8)


if __name__ == "__main__":
    for name, (ce, dice) in ce_and_dice_example().items():
        print(f"prediction '{name}': mean pixel CE {ce:.4f}, Dice loss {dice:.3f}")
    print(
        "IoU per class:",
        [round(v, 3) for v in iou_per_class(MIOU_EXAMPLE).tolist()],
        f"mIoU {mean_iou(MIOU_EXAMPLE):.3f}",
    )
    print(
        f"U-Net parameters: small {n_params(UNet()):,}, "
        f"paper size {n_params(UNet(3, 2, base=64, depth=4, bn=False)):,}"
    )
    if "--save" in sys.argv:
        plot_tasks(ASSETS / "seg-tasks.png")
        plot_unet_paper(ASSETS / "unet-paper.png")
        plot_segnet(ASSETS / "segnet.png")
        plot_deeplab(ASSETS / "deeplab.png")
        plot_fcn("all", ASSETS / "fcn.png")
        plot_aspp(ASSETS / "aspp.png")
        plot_ce_vs_dice(ASSETS / "ce-vs-dice.png")
        plot_mask_rcnn(ASSETS / "mask-rcnn.png")
        plot_yolact(ASSETS / "yolact.png")
        plot_mask2former(ASSETS / "mask2former.png")
        plot_sam(ASSETS / "sam.png")
        plot_grounded_sam(ASSETS / "grounded-sam.png")
        plot_miou(ASSETS / "miou.png")
