"""Match validation detections for visual review and render side-by-side panels."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torchvision.ops import box_iou

from steelsight.data.detection import CLASS_TO_ID, DetectionTarget

MATCH_IOU = 0.50
TIGHT_IOU = 0.75
ID_TO_CLASS = {category: name for name, category in CLASS_TO_ID.items()}
EXAMPLE_TITLES = {
    "good": "Good detection",
    "missed": "Missed defect",
    "false-positive": "False positive",
    "localization": "Loose localization",
}


@dataclass(frozen=True)
class BoxMatch:
    target: int
    prediction: int
    iou: float


@dataclass(frozen=True)
class ImageReview:
    filename: str
    target: DetectionTarget
    predictions: DetectionTarget
    matches: tuple[BoxMatch, ...]
    missed: tuple[int, ...]
    false_positives: tuple[int, ...]


@dataclass(frozen=True)
class ReviewExample:
    kind: str
    focus_class: int
    rank: float
    review: ImageReview


def match_boxes(
    overlaps: Sequence[Sequence[float]],
    prediction_labels: Sequence[int],
    target_labels: Sequence[int],
    iou_threshold: float,
) -> tuple[BoxMatch, ...]:
    """Match confidence-ordered predictions to the best free target of the same class."""
    unmatched = set(range(len(target_labels)))
    matches = []
    for index, (row, label) in enumerate(zip(overlaps, prediction_labels, strict=True)):
        eligible = [
            target for target, expected in enumerate(target_labels)
            if target in unmatched and expected == label and row[target] >= iou_threshold
        ]
        if eligible:
            best = max(eligible, key=row.__getitem__)
            matches.append(BoxMatch(best, index, row[best]))
            unmatched.remove(best)
    return tuple(matches)


def compare_image(
    filename: str, target: DetectionTarget, prediction: DetectionTarget, score_threshold: float
) -> ImageReview:
    """Match each retained box to at most one same-class target, in score order."""
    scores = prediction["scores"]
    order = scores.argsort(descending=True, stable=True)
    keep = order[scores[order] >= score_threshold]
    predictions = {name: prediction[name][keep] for name in ("boxes", "scores", "labels")}
    overlaps = box_iou(predictions["boxes"], target["boxes"]).tolist()
    matches = match_boxes(overlaps, predictions["labels"].tolist(), target["labels"].tolist(), MATCH_IOU)
    matched_targets = {match.target for match in matches}
    matched_predictions = {match.prediction for match in matches}
    return ImageReview(
        filename,
        target,
        predictions,
        matches,
        tuple(index for index in range(len(target["labels"])) if index not in matched_targets),
        tuple(index for index in range(len(predictions["labels"])) if index not in matched_predictions),
    )


def select_examples(reviews: Sequence[ImageReview], per_kind: int) -> list[ReviewExample]:
    """Choose ranked examples, preferring distinct images and classes within each kind."""
    candidates: dict[str, list[ReviewExample]] = {kind: [] for kind in EXAMPLE_TITLES}
    for review in reviews:
        targets = review.target["labels"].tolist()
        labels = review.predictions["labels"].tolist()
        scores = review.predictions["scores"].tolist()
        if review.matches and not (review.missed or review.false_positives):
            strongest = max(review.matches, key=lambda match: match.iou)
            mean_iou = sum(match.iou for match in review.matches) / len(review.matches)
            candidates["good"].append(ReviewExample("good", targets[strongest.target], mean_iou, review))
        if review.missed:
            candidates["missed"].append(
                ReviewExample("missed", targets[review.missed[0]], float(len(review.missed)), review)
            )
        if review.false_positives:
            index = review.false_positives[0]
            candidates["false-positive"].append(ReviewExample("false-positive", labels[index], scores[index], review))
        loose = [match for match in review.matches if match.iou < TIGHT_IOU]
        if loose:
            match = max(loose, key=lambda item: scores[item.prediction])
            candidates["localization"].append(
                ReviewExample("localization", targets[match.target], scores[match.prediction], review)
            )

    examples = []
    used_images: set[str] = set()
    for kind_candidates in candidates.values():
        used_classes: set[int] = set()
        for _ in range(min(per_kind, len(kind_candidates))):
            def priority(index: int) -> tuple[bool, bool, float]:
                candidate = kind_candidates[index]
                return (
                    candidate.review.filename not in used_images,
                    candidate.focus_class not in used_classes,
                    candidate.rank,
                )

            example = kind_candidates.pop(max(range(len(kind_candidates)), key=priority))
            used_images.add(example.review.filename)
            used_classes.add(example.focus_class)
            examples.append(example)
    return examples


def save_comparison(image_path: Path, output: Path, example: ReviewExample, score_threshold: float) -> None:
    """Render matched and unmatched boxes on separate ground-truth and prediction panels."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    review = example.review
    matched_targets = {match.target: match for match in review.matches}
    matched_predictions = {match.prediction: match for match in review.matches}
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    rows = max(len(review.target["boxes"]), len(review.predictions["boxes"]), 2)
    caption_height = 0.45 + 0.24 * rows
    figure = Figure(figsize=(10, 5.65 + caption_height), layout="constrained", facecolor="#f5f7fa")
    FigureCanvasAgg(figure)
    figure.suptitle(f"{EXAMPLE_TITLES[example.kind]}  ·  {review.filename}", fontsize=15, fontweight="bold")
    panels, captions = figure.subplots(2, 2, gridspec_kw={"height_ratios": [4.9, caption_height]})
    sides = (
        ("Ground truth", "G", review.target, matched_targets),
        (f"Predictions with score ≥ {score_threshold:.2f}", "P", review.predictions, matched_predictions),
    )
    for panel, caption, (title, prefix, objects, matches) in zip(panels, captions, sides, strict=True):
        panel.imshow(image, extent=(0, image.width, image.height, 0))
        panel.set_title(title, loc="left", fontsize=12, fontweight="semibold")
        panel.set_axis_off()
        caption.set_axis_off()
        labels = objects["labels"].tolist()
        scores = objects["scores"].tolist() if prefix == "P" else []
        if not labels:
            caption.text(0.03, 0.93, "No boxes at this threshold", va="top", color="#475569")
        for index, (box, label) in enumerate(zip(objects["boxes"].tolist(), labels, strict=True)):
            match = matches.get(index)
            if match is None:
                color = "#ffd36a" if prefix == "G" else "#ff8696"
                status = "missed" if prefix == "G" else "false positive"
            else:
                color = "#53e4d0"
                status = f"IoU {match.iou:.2f}"
            key = f"{prefix}{index + 1}"
            xmin, ymin, xmax, ymax = box
            panel.add_patch(Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin, fill=False,
                edgecolor=color, linewidth=2.0, linestyle="-" if match else "--",
            ))
            panel.annotate(
                key, (xmin, ymin), xytext=(2, -2), textcoords="offset points", va="top",
                color="#192637", fontsize=8, fontweight="bold",
                bbox={"boxstyle": "round,pad=0.24", "facecolor": color, "edgecolor": "none"},
            )
            confidence = f"  ·  score {scores[index]:.2f}" if scores else ""
            caption.text(
                0.03, 1 - (index + 0.6) / (rows + 0.25),
                f"{key}   {ID_TO_CLASS[label]}{confidence}  ·  {status}",
                va="center", fontsize=9.5, color="#192637",
            )
    figure.savefig(output, dpi=130)
