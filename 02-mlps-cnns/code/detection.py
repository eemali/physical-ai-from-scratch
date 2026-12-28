"""Object detection: IoU, GIoU, non-maximum suppression, anchor box coding, the focal loss and
average precision written by hand in PyTorch, plus a tiny anchor-free detector trained on
synthetic images of squares and discs.

The detector predicts, at every cell of a stride-4 grid, a score for each class and the
distances from the cell center to the four sides of a box (as in FCOS). Its raw predictions
are thinned out with NMS and scored with AP.

Run the demo:    uv run python 02-mlps-cnns/code/detection.py
Save figures:    add --save (writes iou.png, giou.png, anchors.png, nms.png, fpn.png,
                 detector-pipelines.png, faster-rcnn.png, roi-align.png, focal-loss.png,
                 detr.png, pr-curve.png and ap-definition.png
                 to 02-mlps-cnns/assets/)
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

# ---------------------------------------------------------------------------
# Boxes: IoU, GIoU, NMS
# ---------------------------------------------------------------------------
# Boxes are (x1, y1, x2, y2): the top-left and bottom-right corners.


def box_area(b):
    return (b[..., 2] - b[..., 0]).clamp(min=0) * (b[..., 3] - b[..., 1]).clamp(min=0)


def box_iou(a, b):
    """IoU of every box in a (N, 4) with every box in b (M, 4): an (N, M) matrix."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = box_area(a)[:, None] + box_area(b)[None, :] - inter
    return inter / union


def generalized_iou(a, b):
    """GIoU of matching pairs a[i], b[i]: IoU minus the fraction of the smallest enclosing box
    not covered by the union. It is -1 to 1, and still informative when the boxes do not overlap."""
    lt, rb = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = box_area(a) + box_area(b) - inter
    enclose = (torch.maximum(a[:, 2:], b[:, 2:]) - torch.minimum(a[:, :2], b[:, :2])).prod(-1)
    return inter / union - (enclose - union) / enclose


def nms(boxes, scores, iou_threshold=0.5):
    """Greedy non-maximum suppression: keep the highest-scoring box, remove every remaining box
    that overlaps it by more than the threshold, and repeat. Returns the kept indices."""
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0]
        keep.append(i.item())
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i][None], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long)


# ---------------------------------------------------------------------------
# Anchors and box coding
# ---------------------------------------------------------------------------


def make_anchors(grid, stride, sizes=(32, 64, 128), ratios=(0.5, 1.0, 2.0)):
    """One anchor per size and aspect ratio (height / width) at every grid cell center:
    grid * grid * len(sizes) * len(ratios) anchors, each of area size**2."""
    shapes = [(s / math.sqrt(r), s * math.sqrt(r)) for s in sizes for r in ratios]  # (w, h)
    c = (torch.arange(grid) + 0.5) * stride
    cy, cx = torch.meshgrid(c, c, indexing="ij")
    out = [
        torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).reshape(-1, 4)
        for w, h in shapes
    ]
    return torch.stack(out, 1).reshape(-1, 4)


def _cxcywh(b):
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return b[:, 0] + w / 2, b[:, 1] + h / 2, w, h


def encode(boxes, anchors):
    """Faster R-CNN offsets: center shifts in units of the anchor size, log of the size ratios."""
    x, y, w, h = _cxcywh(boxes)
    xa, ya, wa, ha = _cxcywh(anchors)
    return torch.stack([(x - xa) / wa, (y - ya) / ha, torch.log(w / wa), torch.log(h / ha)], 1)


def decode(deltas, anchors):
    xa, ya, wa, ha = _cxcywh(anchors)
    x, y = xa + deltas[:, 0] * wa, ya + deltas[:, 1] * ha
    w, h = wa * torch.exp(deltas[:, 2]), ha * torch.exp(deltas[:, 3])
    return torch.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)


# ---------------------------------------------------------------------------
# Focal loss and average precision
# ---------------------------------------------------------------------------


def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """Sigmoid focal loss, summed: cross-entropy scaled by (1 - p_t)^gamma, so that the many
    easy negatives contribute little. alpha weights positives, 1 - alpha negatives."""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    weight = 1.0 if alpha is None else alpha * targets + (1 - alpha) * (1 - targets)
    return (weight * (1 - p_t) ** gamma * ce).sum()


def precision_recall(scores, is_true_positive, n_ground_truth):
    """Precision and recall after each detection, from the highest score down."""
    order = scores.argsort(descending=True)
    tp = is_true_positive[order].float().cumsum(0)
    ranks = torch.arange(1, len(scores) + 1)
    return tp / ranks, tp / n_ground_truth


def average_precision(precision, recall):
    """Area under the precision-recall curve, after making precision non-increasing
    (each point takes the best precision at that recall or higher), as in VOC and COCO."""
    p = torch.cat([torch.tensor([0.0]), precision, torch.tensor([0.0])])
    r = torch.cat([torch.tensor([0.0]), recall, torch.tensor([1.0])])
    p = p.flip(0).cummax(0).values.flip(0)
    return ((r[1:] - r[:-1]) * p[1:]).sum().item()


def match(detections, ground_truths, cls, iou_threshold=0.5):
    """Mark every detection of one class as true or false positive. Detections are matched
    greedily from the highest score to the best unmatched ground truth with enough overlap."""
    scores, flags, n_gt = [], [], 0
    for (boxes, sc, labels), (gt_boxes, gt_labels) in zip(detections, ground_truths, strict=True):
        b, s, g = boxes[labels == cls], sc[labels == cls], gt_boxes[gt_labels == cls]
        n_gt += len(g)
        used = torch.zeros(len(g), dtype=torch.bool)
        ious = box_iou(b, g) if len(b) and len(g) else torch.zeros(len(b), len(g))
        for i in s.argsort(descending=True):
            hit = False
            if len(g):
                cand = ious[i].clone()
                cand[used] = -1
                j = cand.argmax()
                if cand[j] >= iou_threshold:
                    used[j], hit = True, True
            scores.append(s[i].item())
            flags.append(hit)
    return torch.tensor(scores), torch.tensor(flags), n_gt


def mean_ap(detections, ground_truths, n_classes, iou_threshold=0.5):
    aps = []
    for c in range(n_classes):
        s, tp, n_gt = match(detections, ground_truths, c, iou_threshold)
        aps.append(average_precision(*precision_recall(s, tp, n_gt)) if len(s) else 0.0)
    return sum(aps) / len(aps)


# ---------------------------------------------------------------------------
# A tiny anchor-free detector on synthetic images
# ---------------------------------------------------------------------------

SIZE, STRIDE = 64, 4
GRID = SIZE // STRIDE
CLASSES = ("square", "disc")


def make_image(gen):
    """A 64 x 64 noisy image with 1 to 3 non-overlapping squares (class 0) or discs (class 1)."""
    img = torch.rand(SIZE, SIZE, generator=gen) * 0.2
    yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    boxes, labels = [], []
    n = int(torch.randint(1, 4, (1,), generator=gen))
    for _ in range(50):
        if len(boxes) == n:
            break
        s = int(torch.randint(10, 25, (1,), generator=gen))
        x0, y0 = (int(v) for v in torch.randint(0, SIZE - s, (2,), generator=gen))
        b = torch.tensor([x0, y0, x0 + s, y0 + s], dtype=torch.float)
        if boxes and box_iou(b[None] + torch.tensor([-2, -2, 2, 2]), torch.stack(boxes)).max() > 0:
            continue
        c = int(torch.randint(0, 2, (1,), generator=gen))
        if c == 0:
            m = (xx >= x0) & (xx < x0 + s) & (yy >= y0) & (yy < y0 + s)
        else:
            cx, cy = x0 + s / 2 - 0.5, y0 + s / 2 - 0.5
            m = (xx - cx) ** 2 + (yy - cy) ** 2 <= (s / 2) ** 2
        img[m] = 0.8 + 0.2 * torch.rand(int(m.sum()), generator=gen)
        boxes.append(b)
        labels.append(c)
    return img[None], torch.stack(boxes), torch.tensor(labels)


def make_dataset(n, seed):
    gen = torch.Generator().manual_seed(seed)
    return [make_image(gen) for _ in range(n)]


_c = (torch.arange(GRID) + 0.5) * STRIDE
CELL_Y, CELL_X = torch.meshgrid(_c, _c, indexing="ij")


def make_targets(boxes, labels):
    """A cell is positive for a box if its center lies inside the box and within 1.5 cells of
    the box center; it then learns the class and the distances to the four sides."""
    cls = torch.zeros(len(CLASSES), GRID, GRID)
    dist = torch.zeros(4, GRID, GRID)
    pos = torch.zeros(GRID, GRID, dtype=torch.bool)
    for b, c in zip(boxes, labels, strict=True):
        bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        inside = (CELL_X > b[0]) & (CELL_X < b[2]) & (CELL_Y > b[1]) & (CELL_Y < b[3])
        m = inside & ((CELL_X - bx).abs() <= 1.5 * STRIDE) & ((CELL_Y - by).abs() <= 1.5 * STRIDE)
        cls[c][m] = 1
        pos |= m
        for k, d in enumerate((CELL_X - b[0], CELL_Y - b[1], b[2] - CELL_X, b[3] - CELL_Y)):
            dist[k][m] = d[m] / SIZE
    return cls, dist, pos


class TinyDetector(nn.Module):
    def __init__(self, width=64):
        super().__init__()

        def cbr(c_in, c_out, stride=1):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()
            )

        self.body = nn.Sequential(
            cbr(1, 32), cbr(32, 32, 2), cbr(32, width), cbr(width, width, 2), cbr(width, width)
        )
        self.cls = nn.Conv2d(width, len(CLASSES), 3, padding=1)
        self.box = nn.Conv2d(width, 4, 3, padding=1)
        nn.init.constant_(self.cls.bias, -math.log(99))  # start with p = 0.01 everywhere

    def forward(self, x):
        h = self.body(x)
        return self.cls(h), F.softplus(self.box(h))


def train_detector(n_train=2000, epochs=15, seed=0):
    data = make_dataset(n_train, seed)
    X = torch.stack([d[0] for d in data])
    T = [make_targets(d[1], d[2]) for d in data]
    C, D, P = (torch.stack([t[i] for t in T]) for i in range(3))
    torch.manual_seed(seed)
    model = TinyDetector()
    optim = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(epochs):
        model.train()
        for s in torch.randperm(len(X)).split(32):
            cls, dist = model(X[s])
            pos = P[s]
            n_pos = max(pos.sum().item(), 1)
            loss_cls = focal_loss(cls, C[s]) / n_pos
            pred = dist.permute(0, 2, 3, 1)[pos]
            loss_box = F.l1_loss(pred, D[s].permute(0, 2, 3, 1)[pos], reduction="sum") / n_pos
            optim.zero_grad()
            (loss_cls + 10 * loss_box).backward()
            optim.step()
    return model.eval()


@torch.no_grad()
def detect(model, image, score_threshold=0.05, iou_threshold=0.5, use_nms=True):
    """Every grid cell and class with a score above the threshold gives one box; NMS per class."""
    cls, dist = model(image[None])
    scores, dist = torch.sigmoid(cls[0]), dist[0] * SIZE
    boxes = torch.stack(
        [CELL_X - dist[0], CELL_Y - dist[1], CELL_X + dist[2], CELL_Y + dist[3]], -1
    ).reshape(-1, 4)
    out_b, out_s, out_l = [], [], []
    for c in range(len(CLASSES)):
        s = scores[c].reshape(-1)
        keep = s > score_threshold
        b, s = boxes[keep], s[keep]
        if use_nms and len(s):
            k = nms(b, s, iou_threshold)
            b, s = b[k], s[k]
        out_b.append(b)
        out_s.append(s)
        out_l.append(torch.full((len(s),), c))
    return torch.cat(out_b), torch.cat(out_s), torch.cat(out_l)


def evaluate(model, n_test=300, seed=1):
    test = make_dataset(n_test, seed)
    gts = [(d[1], d[2]) for d in test]
    res = {}
    for use_nms in (False, True):
        dets = [detect(model, d[0], use_nms=use_nms) for d in test]
        res[use_nms] = {
            "boxes_per_image": sum(len(d[0]) for d in dets) / n_test,
            "map50": mean_ap(dets, gts, len(CLASSES), 0.5),
            "map_coco": sum(mean_ap(dets, gts, len(CLASSES), t / 100) for t in range(50, 100, 5))
            / 10,
        }
    res["objects_per_image"] = sum(len(g[0]) for g in gts) / n_test
    return res, test


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_iou(out: Path | None = None) -> None:
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    a, b = torch.tensor([[1.0, 1, 5, 5]]), torch.tensor([[3.0, 3, 7, 7]])
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for box, color, name in ((a[0], "tab:blue", "A"), (b[0], "tab:orange", "B")):
        x1, y1, x2, y2 = box.tolist()
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=2.5))
        ax.text(x1 + 0.15, y2 - 0.45, name, color=color, fontsize=14, weight="bold")
    ax.add_patch(patches.Rectangle((3, 3), 2, 2, fc="tab:green", alpha=0.35))
    ax.text(4, 4, "4", ha="center", va="center", fontsize=13)
    ax.set_title(
        f"IoU = intersection / union = 4 / (16 + 16 − 4) = {box_iou(a, b).item():.3f}", fontsize=11
    )
    ax.set_xlim(0, 8)
    ax.set_ylim(8, 0)
    ax.set_aspect("equal")
    ax.set_xticks(range(9))
    ax.set_yticks(range(9))
    ax.grid(alpha=0.3)
    _show_or_save(fig, out)


def plot_giou(out: Path | None = None) -> None:
    """Three box pairs with their smallest enclosing box C: GIoU ranks pairs that IoU cannot."""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    cases = [
        ("Close: gap of 2", [0.0, 0, 2, 2], [4.0, 0, 6, 2]),
        ("Far: gap of 8", [0.0, 0, 2, 2], [10.0, 0, 12, 2]),
        ("Overlapping", [0.0, 0, 4, 4], [2.0, 2, 6, 6]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [6, 12, 6]})
    for ax, (name, a, b) in zip(axes, cases, strict=True):
        ta, tb = torch.tensor([a]), torch.tensor([b])
        c = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        ax.add_patch(
            patches.Rectangle(
                (c[0], c[1]),
                c[2] - c[0],
                c[3] - c[1],
                fc="gold",
                alpha=0.25,
                ec="black",
                ls="--",
                lw=1.5,
            )
        )
        for box in (a, b):  # cover the boxes, so only the empty part of C stays yellow
            ax.add_patch(
                patches.Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fc="white")
            )
        lo, hi = [max(a[0], b[0]), max(a[1], b[1])], [min(a[2], b[2]), min(a[3], b[3])]
        if hi[0] > lo[0] and hi[1] > lo[1]:
            ax.add_patch(
                patches.Rectangle(
                    (lo[0], lo[1]), hi[0] - lo[0], hi[1] - lo[1], fc="tab:green", alpha=0.35
                )
            )
        for box, color, label in ((a, "tab:blue", "A"), (b, "tab:orange", "B")):
            ax.add_patch(
                patches.Rectangle(
                    (box[0], box[1]),
                    box[2] - box[0],
                    box[3] - box[1],
                    fill=False,
                    ec=color,
                    lw=2.5,
                )
            )
            ax.text(box[0] + 0.15, box[1] + 0.55, label, color=color, fontsize=13, weight="bold")
        iou, giou = box_iou(ta, tb).item(), generalized_iou(ta, tb).item()
        ax.set_title(
            f"{name}\nIoU = {iou:.3f},  GIoU = {giou:.3f}\nloss 1 − GIoU = {1 - giou:.3f}",
            fontsize=10.5,
        )
        ax.set_xlim(-0.5, c[2] + 0.5)
        ax.set_ylim(c[3] + 0.5, -0.5)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(
        0.5,
        0.03,
        "Dashed: the smallest enclosing box C.  Yellow: the part of C that neither box covers, "
        "which GIoU subtracts as a fraction of C.  Green: the intersection.",
        ha="center",
        fontsize=10,
        color="dimgray",
    )
    _show_or_save(fig, out)


def plot_anchors(out: Path | None = None) -> None:
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    grid, stride = 8, 32
    anchors = make_anchors(grid, stride, sizes=(48, 96, 160))
    loc = (3 * grid + 4) * 9  # the 9 anchors of the cell in row 3, column 4
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    for k in range(grid + 1):
        ax.plot([k * stride] * 2, [0, grid * stride], color="lightgray", lw=0.8)
        ax.plot([0, grid * stride], [k * stride] * 2, color="lightgray", lw=0.8)
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for i in range(9):
        x1, y1, x2, y2 = anchors[loc + i].tolist()
        ax.add_patch(
            patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False, ec=colors[i // 3], lw=1.8, zorder=3
            )
        )
    ax.plot(4.5 * stride, 3.5 * stride, "ko")
    for size, color in zip((48, 96, 160), colors, strict=True):
        ax.plot([], [], color=color, lw=1.8, label=f"size {size}")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(
        "9 anchors (3 sizes × 3 aspect ratios) at one cell\nof an 8 × 8 feature map", fontsize=11
    )
    shown = anchors[loc : loc + 9]  # the limits include the whole grid and every anchor
    lo = min(0.0, shown[:, :2].min().item()) - 8
    hi = max(grid * stride, shown[:, 2:].max().item()) + 8
    ax.set_xlim(lo, hi)
    ax.set_ylim(hi, lo)
    ax.set_aspect("equal")
    ax.axis("off")
    _show_or_save(fig, out)


def plot_nms(model, test, out: Path | None = None) -> None:
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    image = test[3][0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 5))
    for ax, use_nms in zip(axes, (False, True), strict=True):
        boxes, scores, labels = detect(model, image, score_threshold=0.5, use_nms=use_nms)
        ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
        for b, s, lab in zip(boxes, scores, labels, strict=True):
            x1, y1, x2, y2 = b.tolist()
            color = ("tab:red", "tab:cyan")[lab]
            ax.add_patch(
                patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1, fill=False, ec=color, lw=1.2 if not use_nms else 2.2
                )
            )
            if use_nms:
                ax.text(x1, y1 - 1, f"{CLASSES[lab]} {s:.2f}", color=color, fontsize=10)
        title = "after NMS" if use_nms else "before NMS"
        ax.set_title(f"{title}: {len(boxes)} boxes with score > 0.5", fontsize=11)
        ax.axis("off")
    _show_or_save(fig, out)


def plot_fpn(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    levels = [("C3", "stride 8", 2.6), ("C4", "stride 16", 1.9), ("C5", "stride 32", 1.3)]
    ys = [1.2, 3.0, 4.8]
    for (name, stride, w), y in zip(levels, ys, strict=True):
        _box(ax, 2.0, y, w, 0.9, f"{name}\n{stride}", fc="whitesmoke", ec="gray", fontsize=10)
        _box(ax, 6.0, y, w, 0.9, f"P{name[1]}\n{stride}", fontsize=10)
        _arrow(ax, 2.0 + w / 2, y, 6.0 - w / 2, y, color="tab:orange", lw=1.8)
        ax.text(4.0, y + 0.18, "1×1 conv", ha="center", fontsize=9, color="tab:orange")
        _box(ax, 8.6, y, 1.4, 0.7, "head", fc="mistyrose", ec="tab:red", fontsize=10)
        _arrow(ax, 6.0 + w / 2, y, 7.9, y)
    for y0, y1 in zip(ys, ys[1:], strict=False):
        _arrow(ax, 2.0, y0 + 0.45, 2.0, y1 - 0.45)
        _arrow(ax, 6.0, y1 - 0.45, 6.0, y0 + 0.45, color="tab:blue", lw=1.8)
        ax.text(6.15, (y0 + y1) / 2, "upsample ×2, add", fontsize=9, color="tab:blue", va="center")
    ax.text(2.0, 5.85, "backbone (bottom-up)", ha="center", fontsize=11, weight="bold")
    ax.text(6.0, 5.85, "pyramid (top-down)", ha="center", fontsize=11, weight="bold")
    ax.text(8.6, 5.85, "one head", ha="center", fontsize=11, weight="bold")
    ax.text(8.6, 5.5, "same weights on every level", ha="center", fontsize=9.5)
    ax.set_xlim(0, 9.6)
    ax.set_ylim(0.4, 6.2)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_pipelines(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4.2))
    two = [
        ("image", "whitesmoke"),
        ("backbone\n+ FPN", "lavender"),
        ("region proposal\nnetwork", "lavender"),
        ("RoIAlign:\ncrop each proposal", "lavender"),
        ("per-region head:\nclass + box", "mistyrose"),
        ("NMS", "whitesmoke"),
    ]
    one = [
        ("image", "whitesmoke"),
        ("backbone\n+ FPN", "lavender"),
        ("dense head:\nclass + box\nat every cell", "mistyrose"),
        ("NMS", "whitesmoke"),
    ]
    for row, (title, stages, y) in enumerate(
        (("Two-stage (Faster R-CNN)", two, 3.0), ("One-stage (RetinaNet, YOLO, FCOS)", one, 1.0))
    ):
        ax.text(0.1, y + 0.75, title, fontsize=12, weight="bold")
        xs = [1.0 + 2.05 * i for i in range(len(stages))]
        for x, (text, fc) in zip(xs, stages, strict=True):
            _box(ax, x, y, 1.75, 0.85, text, fc=fc, ec="gray", fontsize=9.5)
        for x0, x1 in zip(xs, xs[1:], strict=False):
            _arrow(ax, x0 + 0.88, y, x1 - 0.88, y)
        del row
    ax.text(
        6.4,
        0.05,
        "Two-stage: about 1,000 proposals, each classified again; "
        "one-stage: every cell predicts directly",
        ha="center",
        fontsize=10,
        color="dimgray",
    )
    ax.set_xlim(0, 12.6)
    ax.set_ylim(-0.2, 4.0)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_faster_rcnn(out: Path | None = None) -> None:
    """Faster R-CNN on an 800 x 800 image with one stride-16 feature map."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 4.6))
    main = [
        (0.9, "image", "3 × 800 × 800", "whitesmoke"),
        (3.0, "1. backbone", "", "lavender"),
        (5.2, "feature map", "1024 × 50 × 50", "whitesmoke"),
        (7.6, "4. RoIAlign", "1024 × 7 × 7\nper proposal", "lavender"),
        (9.9, "5. box head", "K + 1 scores,\n4K offsets", "mistyrose"),
        (12.1, "6. NMS per class", "final\ndetections", "whitesmoke"),
    ]
    y = 1.6
    for x, title, shape, fc in main:
        _box(ax, x, y, 1.75, 0.8, title, fc=fc, ec="gray", fontsize=10)
        if shape:
            ax.text(x, y - 0.65, shape, ha="center", va="top", fontsize=9, color="dimgray")
    for (x0, *_), (x1, *_) in zip(main, main[1:], strict=False):
        _arrow(ax, x0 + 0.88, y, x1 - 0.88, y)
    top = 3.6
    _box(ax, 5.2, top, 1.75, 0.8, "2. RPN", fc="lavender", ec="gray", fontsize=10)
    ax.text(
        5.2,
        top + 0.6,
        "22,500 anchors: score\n+ 4 offsets each",
        ha="center",
        va="bottom",
        fontsize=9,
        color="dimgray",
    )
    _box(
        ax,
        7.6,
        top,
        1.95,
        0.8,
        "3. select proposals\nNMS at IoU 0.7",
        fc="lavender",
        ec="gray",
        fontsize=9.5,
    )
    ax.text(
        7.6,
        top + 0.6,
        "300 to 2,000\nproposals",
        ha="center",
        va="bottom",
        fontsize=9,
        color="dimgray",
    )
    _arrow(ax, 5.2, y + 0.4, 5.2, top - 0.4)
    _arrow(ax, 6.08, top, 6.62, top)
    _arrow(ax, 7.6, top - 0.4, 7.6, y + 0.4)
    ax.text(
        0.2, 4.9, "Stage 1: where might objects be?", fontsize=11, weight="bold", color="slateblue"
    )
    ax.text(
        8.9,
        0.25,
        "Stage 2: what is each proposal, and where exactly?",
        fontsize=11,
        weight="bold",
        color="tab:red",
        ha="center",
    )
    ax.set_xlim(0, 13.1)
    ax.set_ylim(0, 5.3)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_roi_align(out: Path | None = None) -> None:
    """RoI pooling snaps the proposal and its bins to feature cells; RoIAlign does not.
    Shown with 2 x 2 output bins for clarity (detectors use 7 x 7)."""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    x1, y1, x2, y2 = 6.44, 3.3, 15.31, 9.8  # the proposal in feature-map cells
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.0))
    for ax, align in zip(axes, (False, True), strict=True):
        for k in range(5, 18):
            ax.plot([k, k], [2, 11], color="lightgray", lw=0.8)
        for k in range(2, 12):
            ax.plot([5, 17], [k, k], color="lightgray", lw=0.8)
        ax.add_patch(
            patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="black", ls="--", lw=1.5)
        )
        if align:
            bx, by, bw, bh = x1, y1, (x2 - x1) / 2, (y2 - y1) / 2
            for i in range(2):
                for j in range(2):
                    ax.add_patch(
                        patches.Rectangle(
                            (bx + i * bw, by + j * bh), bw, bh, fill=False, ec="tab:green", lw=2
                        )
                    )
                    for u in (0.25, 0.75):
                        for v in (0.25, 0.75):
                            ax.plot(
                                bx + (i + u) * bw, by + (j + v) * bh, "o", color="tab:green", ms=5
                            )
            ax.set_title(
                "RoIAlign: exact bins, 4 points per bin\nread by bilinear "
                "interpolation and averaged",
                fontsize=11,
            )
        else:
            rx1, ry1, rx2, ry2 = round(x1), round(y1), round(x2), round(y2)
            mx, my = (rx1 + rx2) // 2, (ry1 + ry2) // 2  # bin edges rounded to whole cells
            for a, b in ((rx1, mx), (mx, rx2)):
                for c, d in ((ry1, my), (my, ry2)):
                    ax.add_patch(patches.Rectangle((a, c), b - a, d - c, fc="tab:red", alpha=0.12))
                    ax.add_patch(
                        patches.Rectangle(
                            (a, c), b - a, d - c, fill=False, ec="tab:red", lw=2.5, zorder=3
                        )
                    )
            ax.set_title(
                "RoI pooling: box and bins rounded to whole cells,\nmax over the cells of each bin",
                fontsize=11,
            )
        ax.text(x1, 1.85, f"proposal: x from {x1} to {x2} cells (103 to 245 pixels)", fontsize=9.5)
        for k in range(5, 18):  # cell coordinates, so the proposal's edges can be read off
            ax.text(k, 11.45, str(k), ha="center", va="top", fontsize=8.5, color="dimgray")
        for k in range(2, 12):
            ax.text(4.75, k, str(k), ha="right", va="center", fontsize=8.5, color="dimgray")
        ax.set_xlim(4.2, 17.2)
        ax.set_ylim(12.0, 1.4)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.supxlabel(
        "Gray grid: feature map cells, numbered along the edges (16 pixels each at stride 16). "
        "Dashed: the proposal. Shown with 2 × 2 output bins; detectors use 7 × 7.",
        ha="center",
        fontsize=10,
        color="dimgray",
    )
    _show_or_save(fig, out)


def plot_focal_loss(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    p = torch.linspace(0.001, 1, 400)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for gamma, color in ((0, "black"), (1, "tab:blue"), (2, "tab:red"), (5, "tab:green")):
        loss = -((1 - p) ** gamma) * torch.log(p)
        label = "cross-entropy (γ = 0)" if gamma == 0 else f"focal, γ = {gamma}"
        ax.plot(p, loss, color=color, lw=2, label=label)
    ax.axvspan(0.6, 1.0, color="gray", alpha=0.12)
    ax.text(0.8, 3.2, "well-classified\nexamples", ha="center", fontsize=10, color="dimgray")
    ax.set_xlabel("probability of the true class, $p_t$")
    ax.set_ylabel("loss")
    ax.set_ylim(0, 4)
    ax.legend()
    ax.grid(alpha=0.3)
    _show_or_save(fig, out)


def plot_detr(out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 2.8))
    stages = [
        ("image", "whitesmoke"),
        ("CNN backbone", "lavender"),
        ("transformer\nencoder", "lavender"),
        ("transformer decoder\n+ N object queries", "lavender"),
        ("N predictions:\nclass + box,\nor no object", "mistyrose"),
        ("Hungarian matching\nto ground truth\n(training only)", "honeydew"),
    ]
    xs = [1.0 + 2.1 * i for i in range(len(stages))]
    for x, (text, fc) in zip(xs, stages, strict=True):
        _box(ax, x, 1.6, 1.85, 1.2, text, fc=fc, ec="gray", fontsize=9.5)
    for x0, x1 in zip(xs, xs[1:], strict=False):
        _arrow(ax, x0 + 0.93, 1.6, x1 - 0.93, 1.6)
    ax.text(
        6.3,
        0.35,
        "No anchors and no NMS: each ground-truth object is matched to exactly one prediction",
        ha="center",
        fontsize=10,
        color="dimgray",
    )
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 2.3)
    ax.axis("off")
    _show_or_save(fig, out)


def plot_ap_definition(out: Path | None = None) -> None:
    """Six ranked detections for four objects: the raw precision-recall points, the curve made
    non-increasing, and the area under it, which is the AP."""
    import matplotlib.pyplot as plt

    hits = torch.tensor([1, 1, 0, 1, 0, 1])
    prec, rec = precision_recall(torch.linspace(0.9, 0.4, 6), hits, 4)
    ap = average_precision(prec, rec)
    r = [0.0, *rec.tolist()]
    p_raw = [1.0, *prec.tolist()]
    p_int = [max(prec[k:].tolist()) for k in range(len(prec))]  # best precision from here on
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    steps_r, steps_p = [0.0], [p_int[0]]
    for k in range(len(rec)):
        steps_r += [rec[k].item(), rec[k].item()]
        steps_p += [p_int[k], p_int[k + 1] if k + 1 < len(p_int) else 0.0]
    ax.fill_between(steps_r[:-1], steps_p[:-1], step=None, color="tab:green", alpha=0.18)
    ax.plot(
        steps_r[:-1],
        steps_p[:-1],
        color="tab:green",
        lw=2.5,
        label=f"made non-increasing; area = AP = {ap:.3f}",
    )
    ax.plot(
        r[1:],
        p_raw[1:],
        "o--",
        color="tab:red",
        lw=1.2,
        ms=7,
        label="precision and recall after each detection",
    )
    for k, (rk, pk) in enumerate(zip(rec.tolist(), prec.tolist(), strict=True)):
        mark = "hit" if hits[k] else "miss"
        ax.annotate(
            f"{k + 1}: {mark}",
            (rk, pk),
            textcoords="offset points",
            xytext=(8, -14),
            fontsize=9,
            color="tab:red",
        )
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.1)
    ax.set_title("6 ranked detections for 4 objects", fontsize=11)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    _show_or_save(fig, out)


def plot_pr_curve(model, test, out: Path | None = None) -> None:
    import matplotlib.pyplot as plt

    dets = [detect(model, d[0]) for d in test]
    gts = [(d[1], d[2]) for d in test]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for t, style in ((0.5, "-"), (0.75, "--")):
        for c, color in zip(range(len(CLASSES)), ("tab:red", "tab:cyan"), strict=True):
            s, tp, n_gt = match(dets, gts, c, t)
            prec, rec = precision_recall(s, tp, n_gt)
            ap = average_precision(prec, rec)
            label = f"{CLASSES[c]}, IoU {t}: AP = {ap:.2f}"
            ax.plot(rec, prec, style, color=color, lw=2, label=label)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_title("Precision-recall of the tiny detector", fontsize=11)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    _show_or_save(fig, out)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_iou_worked_example_and_pixel_count():
    a, b = torch.tensor([[1.0, 1, 5, 5]]), torch.tensor([[3.0, 3, 7, 7]])
    assert math.isclose(box_iou(a, b).item(), 4 / 28, rel_tol=1e-6)
    gen = torch.Generator().manual_seed(0)
    for _ in range(20):
        x = torch.randint(0, 20, (2, 4), generator=gen).float()
        boxes = torch.stack(
            [
                torch.minimum(x[:, 0], x[:, 2]),
                torch.minimum(x[:, 1], x[:, 3]),
                torch.maximum(x[:, 0], x[:, 2]) + 1,
                torch.maximum(x[:, 1], x[:, 3]) + 1,
            ],
            1,
        )
        masks = torch.zeros(2, 25, 25, dtype=torch.bool)
        for k, (x1, y1, x2, y2) in enumerate(boxes.long().tolist()):
            masks[k, y1:y2, x1:x2] = True
        expected = (masks[0] & masks[1]).sum() / (masks[0] | masks[1]).sum()
        assert math.isclose(box_iou(boxes[:1], boxes[1:]).item(), expected.item(), rel_tol=1e-6)


def test_giou_is_negative_for_separate_boxes():
    a, b = torch.tensor([[0.0, 0, 1, 1]]), torch.tensor([[2.0, 0, 3, 1]])
    assert box_iou(a, b).item() == 0
    assert math.isclose(generalized_iou(a, b).item(), -1 / 3, rel_tol=1e-6)
    assert math.isclose(generalized_iou(a, a).item(), 1.0, rel_tol=1e-6)


def test_nms_matches_a_slow_reference():
    gen = torch.Generator().manual_seed(0)
    xy = torch.rand(60, 2, generator=gen) * 50
    boxes = torch.cat([xy, xy + 5 + torch.rand(60, 2, generator=gen) * 15], 1)
    scores = torch.rand(60, generator=gen)
    keep = []
    for i in scores.argsort(descending=True).tolist():
        if all(box_iou(boxes[i][None], boxes[j][None]).item() <= 0.5 for j in keep):
            keep.append(i)
    assert nms(boxes, scores, 0.5).tolist() == keep


def test_anchor_coding_round_trip():
    anchors = make_anchors(4, 16)
    assert anchors.shape == (4 * 4 * 9, 4)
    assert torch.allclose(
        box_area(anchors[:9]), torch.tensor([32.0**2] * 3 + [64.0**2] * 3 + [128.0**2] * 3)
    )
    boxes = anchors + torch.randn(anchors.shape, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(decode(encode(boxes, anchors), anchors), boxes, atol=1e-3)


def test_focal_loss():
    logits = torch.tensor([2.0, -1.0, 0.5])
    targets = torch.tensor([1.0, 0.0, 1.0])
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="sum")
    assert torch.allclose(focal_loss(logits, targets, alpha=None, gamma=0), bce)
    easy = torch.tensor([math.log(9.0)])  # p = 0.9 for a positive
    ratio = focal_loss(easy, torch.ones(1), alpha=None) / focal_loss(easy, torch.ones(1), None, 0)
    assert math.isclose(ratio.item(), 0.01, rel_tol=1e-4)


def test_average_precision_worked_example():
    hits = torch.tensor([1, 1, 0, 1, 0, 1])  # 6 ranked detections for 4 objects
    prec, rec = precision_recall(torch.linspace(0.9, 0.4, 6), hits, 4)
    assert torch.allclose(prec, torch.tensor([1, 1, 2 / 3, 3 / 4, 3 / 5, 4 / 6]))
    expected = 0.5 * 1 + 0.25 * 0.75 + 0.25 * (4 / 6)
    assert math.isclose(average_precision(prec, rec), expected, rel_tol=1e-6)


def test_tiny_detector_learns_and_nms_removes_duplicates():
    model = train_detector(n_train=800, epochs=8)
    res, _ = evaluate(model, n_test=100)
    assert res[True]["map50"] > 0.6
    assert res[True]["boxes_per_image"] < res[False]["boxes_per_image"] / 3


if __name__ == "__main__":
    model = train_detector()
    res, test = evaluate(model)
    print(f"objects per test image: {res['objects_per_image']:.2f}")
    for use_nms in (False, True):
        r = res[use_nms]
        print(
            f"{'with' if use_nms else 'without'} NMS: {r['boxes_per_image']:.1f} boxes per image, "
            f"mAP@0.5 {r['map50']:.3f}, COCO mAP@[0.5:0.95] {r['map_coco']:.3f}"
        )
    if "--save" in sys.argv:
        plot_iou(ASSETS / "iou.png")
        plot_giou(ASSETS / "giou.png")
        plot_anchors(ASSETS / "anchors.png")
        plot_nms(model, test, ASSETS / "nms.png")
        plot_fpn(ASSETS / "fpn.png")
        plot_pipelines(ASSETS / "detector-pipelines.png")
        plot_faster_rcnn(ASSETS / "faster-rcnn.png")
        plot_roi_align(ASSETS / "roi-align.png")
        plot_focal_loss(ASSETS / "focal-loss.png")
        plot_detr(ASSETS / "detr.png")
        plot_pr_curve(model, test, ASSETS / "pr-curve.png")
        plot_ap_definition(ASSETS / "ap-definition.png")
