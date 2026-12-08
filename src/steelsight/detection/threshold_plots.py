"""Plot validation operating points and localization errors as standalone PNGs."""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from steelsight.detection.operating_points import IOUS, OperatingPoint
from steelsight.detection.review import ID_TO_CLASS, MATCH_IOU

COLORS = ("#172b4d", "#9467bd", "#008b8b", "#d97706", "#3775be", "#b54272", "#59832c")


def plot_sweep(output: Path, rows: Sequence[OperatingPoint], best: OperatingPoint) -> None:
    """Save precision–recall, confidence–F1, and localization diagnostics."""
    grouped: dict[tuple[float, str], list[OperatingPoint]] = defaultdict(list)
    for row in rows:
        grouped[row.iou, row.class_name].append(row)
    names = ("overall", *ID_TO_CLASS.values())

    pr = Figure(figsize=(11, 5.5), layout="constrained")
    FigureCanvasAgg(pr)
    pr.suptitle("Precision and recall across confidence cutoffs", fontsize=15, fontweight="bold")
    pr_axes = pr.subplots(1, 2, sharex=True, sharey=True)
    f1 = Figure(figsize=(11, 5.5), layout="constrained")
    FigureCanvasAgg(f1)
    f1.suptitle("F1 by confidence cutoff", fontsize=15, fontweight="bold")
    f1_axes = f1.subplots(1, 2, sharex=True, sharey=True)

    for iou, pr_axis, f1_axis in zip(IOUS, pr_axes, f1_axes, strict=True):
        for name, color in zip(names, COLORS, strict=True):
            points = grouped[iou, name]
            retained = [row for row in reversed(points) if row.tp + row.fp]
            style = {"color": color, "linewidth": 2.7 if name == "overall" else 1.5, "label": name}
            pr_axis.plot([row.recall for row in retained], [row.precision for row in retained], marker=".", **style)
            f1_axis.plot([row.confidence for row in points], [row.f1 for row in points], **style)
        pr_axis.set(title=f"IoU {iou:.2f}", xlabel="Recall", xlim=(0, 1), ylim=(0, 1.03))
        f1_axis.set(title=f"IoU {iou:.2f}", xlabel="Confidence cutoff", xlim=(0.04, 0.96), ylim=(0, 1.03))
        f1_axis.axvline(best.confidence, color="#475569", alpha=0.6, linestyle="--", linewidth=1)
        for axis in (pr_axis, f1_axis):
            axis.set_axisbelow(True)
            axis.grid(alpha=0.22)
    pr_axes[0].set_ylabel("Precision")
    f1_axes[0].set_ylabel("F1")
    f1_axes[0].scatter(best.confidence, best.f1, color=COLORS[0], s=35, zorder=4)
    f1_axes[0].annotate(
        f"Overall best {best.confidence:.2f}",
        (best.confidence, best.f1), xytext=(6, 11), textcoords="offset points", fontsize=9,
    )
    for figure, axis, filename in ((pr, pr_axes[0], "precision-recall.png"), (f1, f1_axes[0], "confidence-f1.png")):
        handles, labels = axis.get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
        figure.savefig(output / filename, dpi=150)

    at_best = {(row.iou, row.class_name): row for row in rows if row.confidence == best.confidence}
    localization = Figure(figsize=(11, 5.1), layout="constrained")
    FigureCanvasAgg(localization)
    localization.suptitle(f"Localization and false positives at confidence {best.confidence:.2f}",
                          fontsize=14, fontweight="bold")
    recall_ax, error_ax = localization.subplots(1, 2, gridspec_kw={"width_ratios": (1, 1.15)})
    errors = ("Duplicate", "Class confusion", "Localization", "Class and localization", "Background")
    for iou, offset, color in zip(IOUS, (-0.19, 0.19), ("#3775be", "#d97706"), strict=True):
        recalls = [at_best[iou, name].recall for name in names]
        recall_ax.barh([i + offset for i in range(len(names))], recalls, height=0.34, color=color, label=f"IoU {iou:.2f}")
        total = at_best[iou, "overall"]
        counts = (total.fp_duplicate, total.fp_class_confusion, total.fp_localization,
                  total.fp_class_and_localization, total.fp_background)
        bars = error_ax.barh([i + offset for i in range(len(errors))], counts, height=0.34, color=color)
        error_ax.bar_label(bars, padding=3, fontsize=8)
    recall_ax.set(yticks=range(len(names)), yticklabels=names, xlim=(0, 1), xlabel="Recall")
    error_ax.set(yticks=range(len(errors)), yticklabels=errors, xlabel="Unmatched predictions")
    error_ax.margins(x=0.17)
    for axis in (recall_ax, error_ax):
        axis.invert_yaxis()
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=0.22)
    handles, labels = recall_ax.get_legend_handles_labels()
    localization.legend(handles, labels, loc="outside lower center", ncols=len(IOUS), frameon=False)
    localization.savefig(output / "localization-errors.png", dpi=150)
