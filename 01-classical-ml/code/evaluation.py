"""Classification metrics and calibration, from scratch in PyTorch.

Confusion-matrix metrics, the ROC and precision-recall curves with their areas, the Brier
score, expected calibration error and Platt scaling. The demo trains an
unregularized logistic regression on a small, imbalanced dataset, which makes it accurate
but overconfident, and shows what each metric reveals. The tests check every metric
against scikit-learn.

Run the demo:    uv run python 01-classical-ml/code/evaluation.py
Save figures:    add --save (writes evaluation.png, roc-example.png, pr-curves.png,
                 ap-steps-vs-trapezoids.png, calibration-shapes.png and kfold.png to
                 01-classical-ml/assets/)
Run the tests:   uv run pytest 01-classical-ml
"""

import sys
from pathlib import Path

import torch
from logistic_regression import add_bias, fit_gradient_descent, sigmoid

DTYPE = torch.float64
ASSETS = Path(__file__).resolve().parent.parent / "assets"

# The 10-sample running example of sections 2 and 3 of the note: 4 positives, 6 negatives.
EXAMPLE_SCORES = torch.tensor(
    [0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10], dtype=DTYPE
)
EXAMPLE_LABELS = torch.tensor([1.0, 1, 0, 1, 0, 0, 1, 0, 0, 0], dtype=DTYPE)

# ---------------------------------------------------------------------------
# Metrics at one threshold
# ---------------------------------------------------------------------------


def confusion_counts(y: torch.Tensor, y_pred: torch.Tensor) -> tuple[int, int, int, int]:
    """True positives, false positives, false negatives and true negatives."""
    y, y_pred = y.bool(), y_pred.bool()
    tp = (y & y_pred).sum().item()
    fp = (~y & y_pred).sum().item()
    fn = (y & ~y_pred).sum().item()
    tn = (~y & ~y_pred).sum().item()
    return tp, fp, fn, tn


def precision_recall_f1(y: torch.Tensor, y_pred: torch.Tensor) -> tuple[float, float, float]:
    """Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = their harmonic mean."""
    tp, fp, fn, _ = confusion_counts(y, y_pred)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


# ---------------------------------------------------------------------------
# Threshold-free metrics
# ---------------------------------------------------------------------------


def _cumulative_counts(y: torch.Tensor, scores: torch.Tensor):
    """Sort by score, highest first, and count the true and false positives when the
    threshold is placed just below each distinct score."""
    order = torch.argsort(scores, descending=True)
    s, yy = scores[order], y[order].to(DTYPE)
    tps, fps = torch.cumsum(yy, 0), torch.cumsum(1 - yy, 0)
    last = torch.cat([torch.nonzero(s[1:] != s[:-1]).flatten(), torch.tensor([len(s) - 1])])
    return tps[last], fps[last]


def roc_curve(y: torch.Tensor, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """False positive rate and true positive rate (recall) at every threshold, from (0, 0)."""
    tps, fps = _cumulative_counts(y, scores)
    zero = torch.zeros(1, dtype=DTYPE)
    return torch.cat([zero, fps / fps[-1]]), torch.cat([zero, tps / tps[-1]])


def roc_auc(y: torch.Tensor, scores: torch.Tensor) -> float:
    """Area under the ROC curve, by the trapezoid rule."""
    fpr, tpr = roc_curve(y, scores)
    return torch.trapezoid(tpr, fpr).item()


def precision_recall_curve(y: torch.Tensor, scores: torch.Tensor):
    """Precision and recall at every threshold, from the highest threshold down."""
    tps, fps = _cumulative_counts(y, scores)
    return tps / (tps + fps), tps / tps[-1]


def average_precision(y: torch.Tensor, scores: torch.Tensor) -> float:
    """Sum of precision times the increase in recall at each threshold: the area under the
    precision-recall curve, drawn as steps."""
    precision, recall = precision_recall_curve(y, scores)
    steps = torch.diff(recall, prepend=torch.zeros(1, dtype=DTYPE))
    return (steps * precision).sum().item()


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def brier_score(y: torch.Tensor, p: torch.Tensor) -> float:
    """Mean squared error between the predicted probability and the 0/1 label."""
    return ((p - y) ** 2).mean().item()


def reliability_bins(y: torch.Tensor, p: torch.Tensor, n_bins: int = 10):
    """Split [0, 1] into equal-width bins. Return the mean predicted probability, the
    observed fraction of positives and the number of samples in each non-empty bin."""
    bins = torch.clamp((p * n_bins).long(), max=n_bins - 1)
    counts = torch.bincount(bins, minlength=n_bins).to(DTYPE)
    mean_p = torch.bincount(bins, weights=p, minlength=n_bins) / counts.clamp(min=1)
    freq = torch.bincount(bins, weights=y.to(DTYPE), minlength=n_bins) / counts.clamp(min=1)
    keep = counts > 0
    return mean_p[keep], freq[keep], counts[keep]


def expected_calibration_error(y: torch.Tensor, p: torch.Tensor, n_bins: int = 10) -> float:
    """Average gap between confidence and observed frequency, weighted by bin size."""
    mean_p, freq, counts = reliability_bins(y, p, n_bins)
    return ((counts / counts.sum()) * (mean_p - freq).abs()).sum().item()


def fit_platt(logits: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """Platt scaling: find a and b that minimize the cross-entropy of sigmoid(a * z + b) on
    held-out data. Temperature scaling is the special case b = 0, with T = 1 / a."""
    ab = torch.tensor([1.0, 0.0], dtype=DTYPE, requires_grad=True)
    optimizer = torch.optim.LBFGS([ab], max_iter=200)

    def closure():
        optimizer.zero_grad()
        z = ab[0] * logits + ab[1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return ab[0].item(), ab[1].item()


# ---------------------------------------------------------------------------
# Demo data and model
# ---------------------------------------------------------------------------


def make_imbalanced_split(seed: int = 0):
    """5% positives, 40 features of which 5 are informative, and 2% flipped labels.
    A small training set (300) makes an unregularized model overconfident; the validation
    set (5,000) is used to fit the calibration, and the test set (20,000) to report."""
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=25300,
        n_features=40,
        n_informative=5,
        weights=[0.95],
        flip_y=0.02,
        random_state=seed,
    )
    X, y = torch.tensor(X, dtype=DTYPE), torch.tensor(y, dtype=DTYPE)
    (X_tr, X_va, X_te), (y_tr, y_va, y_te) = (
        X.split([300, 5000, 20000]),
        y.split([300, 5000, 20000]),
    )
    mu, sd = X_tr.mean(dim=0), X_tr.std(dim=0, correction=0)  # training statistics only
    X_tr, X_va, X_te = ((A - mu) / sd for A in (X_tr, X_va, X_te))
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def train_demo_model():
    """Unregularized logistic regression, trained long enough to become overconfident.
    Returns the validation and test logits and labels."""
    X_tr, X_va, X_te, y_tr, y_va, y_te = make_imbalanced_split()
    w, _, _ = fit_gradient_descent(X_tr, y_tr, l2=0.0, lr=0.5, n_iters=2000)
    return add_bias(X_va) @ w, add_bias(X_te) @ w, y_va, y_te


def report(z_va, z_te, y_va, y_te) -> dict:
    p = sigmoid(z_te)
    y_pred = (p >= 0.5).to(DTYPE)
    a, b = fit_platt(z_va, y_va)
    p_scaled = sigmoid(a * z_te + b)
    return {
        "positive rate": y_te.mean().item(),
        "TP, FP, FN, TN": confusion_counts(y_te, y_pred),
        "accuracy": (y_pred == y_te).to(DTYPE).mean().item(),
        "majority accuracy": 1 - y_te.mean().item(),
        "precision, recall, F1": precision_recall_f1(y_te, y_pred),
        "ROC-AUC": roc_auc(y_te, z_te),
        "average precision": average_precision(y_te, z_te),
        "Platt a, b": (a, b),
        "ECE before, after": (
            expected_calibration_error(y_te, p),
            expected_calibration_error(y_te, p_scaled),
        ),
        "Brier before, after": (brier_score(y_te, p), brier_score(y_te, p_scaled)),
    }


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def plot_results(out: Path | None = None) -> None:
    """ROC curve, precision-recall curve, and reliability diagram before and after
    Platt scaling, all on the test set."""
    import matplotlib.pyplot as plt

    z_va, z_te, y_va, y_te = train_demo_model()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

    fpr, tpr = roc_curve(y_te, z_te)
    ax1.plot(fpr, tpr, label=f"model, AUC = {roc_auc(y_te, z_te):.3f}")
    ax1.plot([0, 1], [0, 1], ":", c="gray", label="random, AUC = 0.5")
    ax1.set(title="ROC curve", xlabel="false positive rate", ylabel="true positive rate")
    ax1.legend(loc="lower right")

    precision, recall = precision_recall_curve(y_te, z_te)
    rate = y_te.mean().item()
    ax2.step(
        recall, precision, where="post", label=f"model, AP = {average_precision(y_te, z_te):.3f}"
    )
    ax2.axhline(rate, ls=":", c="gray", label=f"random, AP = {rate:.3f}")
    ax2.set(title="Precision-recall curve", xlabel="recall", ylabel="precision", ylim=(0, 1.02))
    ax2.legend(loc="upper right")

    a, b = fit_platt(z_va, y_va)
    for p, label in [(sigmoid(z_te), "before"), (sigmoid(a * z_te + b), "after Platt scaling")]:
        mean_p, freq, _ = reliability_bins(y_te, p)
        ece = expected_calibration_error(y_te, p)
        ax3.plot(mean_p, freq, "o-", label=f"{label} (ECE = {ece:.3f})")
    ax3.plot([0, 1], [0, 1], ":", c="gray", label="perfect calibration")
    ax3.set(
        title="Reliability diagram",
        xlabel="mean predicted probability",
        ylabel="observed fraction of positives",
    )
    ax3.legend(loc="upper left")
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=100)
    else:
        plt.show()


def _show_or_save(fig, out: Path | None) -> None:
    import matplotlib.pyplot as plt

    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=100)
        plt.close(fig)
    else:
        plt.show()


def _example_steps():
    """Recall and precision after each cut of the running example, and the points of the
    positives with the point (0, 1) in front, which bound the AP steps."""
    precision, recall = precision_recall_curve(EXAMPLE_LABELS, EXAMPLE_SCORES)
    is_pos = EXAMPLE_LABELS == 1
    r_pos = torch.cat([torch.zeros(1, dtype=DTYPE), recall[is_pos]])
    p_pos = torch.cat([torch.ones(1, dtype=DTYPE), precision[is_pos]])
    return recall, precision, r_pos, p_pos


def plot_roc_example(out: Path | None = None) -> None:
    """ROC curve of the running example, with one rectangle under each step to the right,
    labelled with its height (positives ranked above that negative, divided by P)."""
    import matplotlib.pyplot as plt

    fpr, tpr = roc_curve(EXAMPLE_LABELS, EXAMPLE_SCORES)
    n_pos = int(EXAMPLE_LABELS.sum())
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, label in enumerate(EXAMPLE_LABELS.tolist()):
        x0, x1, y0, y1 = fpr[i].item(), fpr[i + 1].item(), tpr[i].item(), tpr[i + 1].item()
        if label == 0:
            rect = plt.Rectangle(
                (x0, 0), x1 - x0, y0, fc=(0.12, 0.47, 0.71, 0.18), ec="white", lw=2
            )
            ax.add_patch(rect)
            ax.text((x0 + x1) / 2, y0 / 2, f"{round(y0 * n_pos)}/{n_pos}", ha="center", fontsize=9)
        tag, offset = (f"{i + 1}P", (8, -3)) if label else (f"{i + 1}N", (0, 6))
        ax.annotate(
            tag,
            ((x0 + x1) / 2, (y0 + y1) / 2),
            textcoords="offset points",
            xytext=offset,
            fontsize=8,
            color="tab:blue",
        )
    ax.plot(fpr, tpr, "o-", c="tab:blue", label="example ranking, AUC = 20/24 = 0.83")
    ax.plot([0, 0, 1], [0, 1, 1], "--", c="tab:green", label="perfect ranking, AUC = 1")
    ax.plot([0, 1], [0, 1], ":", c="gray", label="random ranking, AUC = 0.5")
    ax.set(
        title="ROC curve of the 10-sample example",
        xlabel="false positive rate, FP / 6",
        ylabel="true positive rate, TP / 4",
        xlim=(-0.03, 1.03),
        ylim=(-0.03, 1.08),
    )
    ax.legend(loc="lower right", fontsize=8)
    _show_or_save(fig, out)


def plot_pr_curves(out: Path | None = None) -> None:
    """Left: precision-recall points of the running example, with AP as shaded steps.
    Right: the same two Gaussian score distributions, 1.5 standard deviations apart, at
    three positive rates: identical ROC curves (AUC 0.86), falling precision."""
    import matplotlib.pyplot as plt

    recall, precision, r_pos, p_pos = _example_steps()
    rate = EXAMPLE_LABELS.mean().item()
    ap = average_precision(EXAMPLE_LABELS, EXAMPLE_SCORES)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for k in range(1, len(r_pos)):
        r0, r1, p1 = r_pos[k - 1].item(), r_pos[k].item(), p_pos[k].item()
        ax1.add_patch(
            plt.Rectangle((r0, 0), r1 - r0, p1, fc=(0.12, 0.47, 0.71, 0.18), ec="white", lw=2)
        )
        ax1.annotate(
            f"{p1:.2f}",
            (r1, p1),
            textcoords="offset points",
            xytext=(-6, 7),
            fontsize=8,
            ha="right",
        )
    ax1.plot(recall, precision, "o", c="tab:blue", ms=5, label="(recall, precision) after each cut")
    ax1.axhline(rate, ls=":", c="gray", label=f"positive rate P/n = {rate:.2f}")
    ax1.plot([], [], " ", label=f"AP = (1.00 + 1.00 + 0.75 + 0.57) / 4 = {ap:.2f}")
    ax1.set(
        title="Precision-recall curve of the 10-sample example",
        xlabel="recall, TP / 4",
        ylabel="precision, TP / (TP + FP)",
        xlim=(0, 1.03),
        ylim=(0, 1.12),
    )
    ax1.legend(loc="lower left", fontsize=8)

    t = torch.linspace(-6, 8, 2001, dtype=DTYPE)
    tpr, fpr = 1 - torch.special.ndtr(t - 1.5), 1 - torch.special.ndtr(t)
    for pi, style in [(0.5, "-"), (0.1, "--"), (0.01, "-.")]:
        ax2.plot(tpr, tpr * pi / (tpr * pi + fpr * (1 - pi)), style, label=f"{pi:.0%} positives")
    ax2.plot([], [], " ", label="ROC-AUC = 0.86 for all three")
    ax2.set(
        title="Same score distributions, three positive rates",
        xlabel="recall",
        ylabel="precision",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    ax2.legend(loc="upper right", fontsize=8)
    _show_or_save(fig, out)


def plot_ap_steps_vs_trapezoids(out: Path | None = None) -> None:
    """The area under the precision-recall points of the running example, as AP's flat
    steps (0.83) and as trapezoids (0.88), with the extra area of the trapezoids darker."""
    import matplotlib.pyplot as plt

    recall, precision, r_pos, p_pos = _example_steps()
    trapezoid = torch.trapezoid(p_pos, r_pos).item()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, steps in zip(axes, [True, False], strict=True):
        for k in range(1, len(r_pos)):
            r0, r1 = r_pos[k - 1].item(), r_pos[k].item()
            p0, p1 = p_pos[k - 1].item(), p_pos[k].item()
            if steps:
                ax.add_patch(
                    plt.Rectangle(
                        (r0, 0), r1 - r0, p1, fc=(0.12, 0.47, 0.71, 0.25), ec="white", lw=2
                    )
                )
            else:
                ax.fill(
                    [r0, r0, r1, r1], [0, p0, p1, 0], fc=(0.84, 0.15, 0.16, 0.22), ec="white", lw=2
                )
                ax.fill([r0, r0, r1], [p1, p0, p1], fc=(0.84, 0.15, 0.16, 0.45), lw=0)
                ax.plot([r0, r1], [p0, p1], "-", c="tab:red", lw=1.5)
            ax.annotate(
                f"{p1:.2f}",
                (r1, p1),
                textcoords="offset points",
                xytext=(-4, 6),
                fontsize=8,
                ha="right",
            )
        is_pos = EXAMPLE_LABELS == 1
        ax.plot(
            recall[is_pos], precision[is_pos], "o", c="tab:blue", ms=6, label="cut below a positive"
        )
        ax.plot(recall[~is_pos], precision[~is_pos], "x", c="k", ms=6, label="cut below a negative")
        ax.annotate(
            "rank 3 (N): precision 0.67",
            (recall[2].item(), precision[2].item()),
            textcoords="offset points",
            xytext=(-120, -55),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.8),
        )
        ax.set(xlabel="recall", xlim=(0, 1.03), ylim=(0, 1.12))
    ap = average_precision(EXAMPLE_LABELS, EXAMPLE_SCORES)
    axes[0].set(ylabel="precision", title=f"Steps (AP): area = {ap:.2f}")
    axes[1].set_title(f"Trapezoids: area = {trapezoid:.2f} (darker red = extra area)")
    axes[0].legend(loc="lower left", fontsize=8)
    _show_or_save(fig, out)


def plot_calibration_shapes(out: Path | None = None) -> None:
    """Reliability diagram and histogram for synthetic data whose labels are drawn from
    sigmoid(z): the true logits are calibrated, logits times 2 are overconfident and logits
    times 0.5 are underconfident. All three rank the samples identically."""
    import matplotlib.pyplot as plt

    gen = torch.Generator().manual_seed(0)
    z = 1.5 * torch.randn(100_000, generator=gen, dtype=DTYPE)
    y = (torch.rand(100_000, generator=gen, dtype=DTYPE) < sigmoid(z)).to(DTYPE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for scale, name, style in [
        (1.0, "calibrated: true logits", "o-"),
        (2.0, "overconfident: logits × 2", "s-"),
        (0.5, "underconfident: logits × 0.5", "^-"),
    ]:
        p = sigmoid(scale * z)
        mean_p, freq, _ = reliability_bins(y, p)
        ece, auc = expected_calibration_error(y, p), roc_auc(y, scale * z)
        ax1.plot(mean_p, freq, style, ms=4, label=f"{name} (ECE {ece:.3f}, AUC {auc:.3f})")
        ax2.hist(p.numpy(), bins=20, range=(0, 1), histtype="step", lw=1.5, label=name)
    ax1.plot([0, 1], [0, 1], ":", c="gray", label="perfect calibration")
    ax1.set(
        title="Reliability diagram: same ranking, three scalings",
        xlabel="mean predicted probability in bin",
        ylabel="observed fraction of positives",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax1.legend(fontsize=7.5, loc="upper left")
    ax2.set(
        title="How the predictions spread over the bins",
        xlabel="predicted probability",
        ylabel="number of samples",
    )
    ax2.legend(fontsize=7.5, loc="upper center")
    _show_or_save(fig, out)


def plot_kfold(out: Path | None = None, k: int = 5) -> None:
    """k-fold cross-validation: k training runs, each holding out a different fold."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 2.8))
    for run in range(k):
        for fold in range(k):
            held_out = fold == run
            color = "tab:orange" if held_out else "tab:blue"
            ax.add_patch(plt.Rectangle((fold, k - 1 - run), 0.96, 0.8, fc=color, alpha=0.8))
            label = "held out" if held_out else "train"
            ax.text(
                fold + 0.48,
                k - 0.6 - run,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color="white",
            )
        ax.text(-0.1, k - 0.6 - run, f"run {run + 1}", ha="right", va="center", fontsize=9)
        ax.text(k + 0.1, k - 0.6 - run, f"score {run + 1}", ha="left", va="center", fontsize=9)
    for fold in range(k):
        ax.text(fold + 0.48, k + 0.05, f"fold {fold + 1}", ha="center", va="bottom", fontsize=9)
    ax.set(xlim=(-0.9, k + 0.9), ylim=(-0.2, k + 0.5))
    ax.axis("off")
    ax.set_title(
        f"{k}-fold cross-validation: report the mean and spread of the {k} scores", fontsize=10
    )
    _show_or_save(fig, out)


# ---------------------------------------------------------------------------
# Tests (collected by pytest)
# ---------------------------------------------------------------------------


def _random_scores(n: int = 500, seed: int = 0):
    """Labels with 10% positives and noisy scores that are higher for positives, with
    rounded values so that some scores tie."""
    gen = torch.Generator().manual_seed(seed)
    y = (torch.rand(n, generator=gen, dtype=DTYPE) < 0.1).to(DTYPE)
    scores = (y + torch.randn(n, generator=gen, dtype=DTYPE)).round(decimals=1)
    return y, scores


def test_confusion_metrics_match_sklearn():
    from sklearn import metrics

    y, scores = _random_scores()
    y_pred = (scores > 0.5).to(DTYPE)
    tn, fp, fn, tp = metrics.confusion_matrix(y.numpy(), y_pred.numpy()).ravel()
    assert confusion_counts(y, y_pred) == (tp, fp, fn, tn)
    expected = metrics.precision_recall_fscore_support(y.numpy(), y_pred.numpy(), average="binary")
    assert torch.allclose(torch.tensor(precision_recall_f1(y, y_pred)), torch.tensor(expected[:3]))


def test_curve_areas_match_sklearn_with_ties():
    from sklearn import metrics

    y, scores = _random_scores()
    assert abs(roc_auc(y, scores) - metrics.roc_auc_score(y.numpy(), scores.numpy())) < 1e-12
    expected = metrics.average_precision_score(y.numpy(), scores.numpy())
    assert abs(average_precision(y, scores) - expected) < 1e-12


def test_roc_auc_is_the_probability_that_a_positive_outranks_a_negative():
    y, scores = _random_scores()
    pos, neg = scores[y == 1], scores[y == 0]
    diff = pos[:, None] - neg[None, :]
    pairwise = ((diff > 0).to(DTYPE) + 0.5 * (diff == 0).to(DTYPE)).mean().item()
    assert abs(roc_auc(y, scores) - pairwise) < 1e-12


def test_calibration_metrics():
    from sklearn import metrics

    y, scores = _random_scores()
    p = sigmoid(scores)
    assert abs(brier_score(y, p) - metrics.brier_score_loss(y.numpy(), p.numpy())) < 1e-12
    # Labels drawn from the predicted probabilities are calibrated, so the ECE is small.
    gen = torch.Generator().manual_seed(1)
    p = torch.rand(100_000, generator=gen, dtype=DTYPE)
    y = (torch.rand(100_000, generator=gen, dtype=DTYPE) < p).to(DTYPE)
    assert expected_calibration_error(y, p) < 0.01


def test_platt_scaling_softens_an_overconfident_model():
    z_va, z_te, y_va, y_te = train_demo_model()
    a, b = fit_platt(z_va, y_va)
    assert 0 < a < 1  # overconfident logits are shrunk towards zero
    before = expected_calibration_error(y_te, sigmoid(z_te))
    assert expected_calibration_error(y_te, sigmoid(a * z_te + b)) < before / 2
    # A positive scale and a shift do not change the ranking, so the AUC is unchanged.
    assert abs(roc_auc(y_te, a * z_te + b) - roc_auc(y_te, z_te)) < 1e-12


def test_running_example_matches_the_note():
    assert abs(roc_auc(EXAMPLE_LABELS, EXAMPLE_SCORES) - 20 / 24) < 1e-12
    expected_ap = (1 + 1 + 3 / 4 + 4 / 7) / 4
    assert abs(average_precision(EXAMPLE_LABELS, EXAMPLE_SCORES) - expected_ap) < 1e-12
    _, _, r_pos, p_pos = _example_steps()
    assert abs(torch.trapezoid(p_pos, r_pos).item() - 0.884) < 1e-3  # trapezoids overstate


def test_random_ranking_ap_is_close_to_the_positive_rate():
    # Exact expected AP of a random ranking: (P-1)/(n-1) + (H_n / n) * (1 - (P-1)/(n-1)),
    # which tends to P/n for large n but is 0.53 for the 10-sample example (P/n = 0.40).
    def expected(n, n_pos):
        base = (n_pos - 1) / (n - 1)
        return base + sum(1 / k for k in range(1, n + 1)) / n * (1 - base)

    assert abs(expected(10, 4) - 0.529) < 1e-3
    gen = torch.Generator().manual_seed(0)
    y = torch.zeros(100, dtype=DTYPE)
    y[:40] = 1
    aps = [average_precision(y, torch.rand(100, generator=gen, dtype=DTYPE)) for _ in range(2000)]
    assert abs(sum(aps) / len(aps) - expected(100, 40)) < 0.01


if __name__ == "__main__":
    for name, value in report(*train_demo_model()).items():
        print(f"{name}: {value}")
    save = "--save" in sys.argv
    plot_results(out=ASSETS / "evaluation.png" if save else None)
    plot_roc_example(out=ASSETS / "roc-example.png" if save else None)
    plot_pr_curves(out=ASSETS / "pr-curves.png" if save else None)
    plot_ap_steps_vs_trapezoids(out=ASSETS / "ap-steps-vs-trapezoids.png" if save else None)
    plot_calibration_shapes(out=ASSETS / "calibration-shapes.png" if save else None)
    plot_kfold(out=ASSETS / "kfold.png" if save else None)
