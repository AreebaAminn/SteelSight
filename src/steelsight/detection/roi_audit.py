"""Trace ROI candidates and final detections for crazing on validation."""

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from pickle import UnpicklingError

import torch
import torchvision  # type: ignore[import-untyped]
from torch import Tensor, nn
from torchvision.models.detection import FasterRCNN  # type: ignore[import-untyped]
from torchvision.models.detection.image_list import ImageList  # type: ignore[import-untyped]
from torchvision.ops import (  # type: ignore[import-untyped]
    batched_nms,
    box_iou,
    clip_boxes_to_image,
    remove_small_boxes,
)

from steelsight.data.detection import (
    CLASS_TO_ID,
    DetectionTarget,
    NEUDETDetectionDataset,
)
from steelsight.detection.evaluate import detector_postprocessing, load_checkpoint
from steelsight.detection.proposal_audit import (
    CLASS_ID,
    SCORE_THRESHOLD,
    WIDE_ASPECT_RATIO,
    AuditConfig,
)
from steelsight.detection.review import MATCH_IOU, TIGHT_IOU, match_boxes

TALL_ASPECT_RATIO = 2 / 3
MIN_BOX_SIZE = 1e-2  # TorchVision ROIHeads.postprocess_detections, in resized pixels.
STAGES = ("rpn", "refined", "at_cutoff", "after_size_filter", "after_nms", "after_cap", "final_matched")
LINEAGE_STAGES = STAGES[1:]
OUTCOMES = (
    "matched", "no_qualifying_proposal", "low_confidence", "roi_localization_failure",
    "classification_confusion", "nms_or_filtering", "ambiguous",
)
DEFINITIONS = {
    "rpn": "Any RPN proposal reaches the requested IoU before ROI refinement.",
    "refined": "Any clipped crazing-class ROI box reaches the requested IoU at any score.",
    "at_cutoff": "Any such box has score at least 0.30.",
    "after_size_filter": "Any such box survives the native score and minimum-size filters.",
    "after_nms": "Any such box survives class-wise NMS before the detection cap.",
    "after_cap": "Any such postprocessed box survives the cap, before one-to-one matching.",
    "final_matched": "The GT is assigned a final same-class detection in stable descending score order.",
    "rpn_covered": "Stage counts restricted to GT with at least one qualifying raw RPN proposal. A qualifying candidate can come from a different proposal.",
    "from_qualifying_proposal": "Stage counts additionally require that the exact candidate descends from a raw proposal that meets IoU for this same GT.",
    "classification_confusion": "An ROI with localized crazing geometry below cutoff also produces a localized, above-cutoff alternative foreground class, and no localized crazing candidate reaches cutoff.",
    "low_confidence": "A localized crazing candidate exists at a sub-cutoff score and the confusion criterion is absent.",
    "roi_localization_failure": "At least one qualifying raw proposal scores as crazing at the cutoff, but no refined crazing box localizes and no qualifying raw proposal has a localized above-cutoff alternative class.",
    "nms_or_filtering": "A localized above-cutoff crazing candidate exists before native filtering, and none survives to the final output.",
    "no_qualifying_proposal": "Neither a raw proposal nor a refined crazing box reaches the requested IoU.",
    "ambiguous": "Final assignment contention or multiple plausible barriers, including simultaneous weak scores and geometry.",
}


@dataclass(frozen=True)
class Candidates:
    boxes: Tensor  # Proposal × class × XYXY, clipped in resized coordinates.
    scores: Tensor
    after_size_filter: Tensor
    after_nms: Tensor
    after_cap: Tensor
    final_indices: Tensor
    final_resized: DetectionTarget


def shape_group(aspect_ratio: float) -> str:
    if aspect_ratio >= WIDE_ASPECT_RATIO:
        return "wide"
    if aspect_ratio <= TALL_ASPECT_RATIO:
        return "tall"
    return "balanced"


def trace_filters(
    boxes: Tensor, scores: Tensor, image_size: tuple[int, int], *, score_floor: float, nms_iou: float, cap: int,
) -> Candidates:
    """Replay ROIHeads filtering on the same device and retain proposal/class indices."""
    boxes = clip_boxes_to_image(boxes, image_size)
    labels = torch.arange(scores.shape[1], device=scores.device).expand_as(scores)
    flat_boxes, flat_scores, flat_labels = boxes.reshape(-1, 4), scores.flatten(), labels.flatten()
    passed_score = ((flat_labels > 0) & (flat_scores > score_floor)).nonzero(as_tuple=True)[0]
    passed_size = passed_score[remove_small_boxes(flat_boxes[passed_score], MIN_BOX_SIZE)]
    passed_nms = passed_size[batched_nms(
        flat_boxes[passed_size], flat_scores[passed_size], flat_labels[passed_size], nms_iou,
    )]
    passed_cap = passed_nms[:cap]

    def mask(indices: Tensor) -> Tensor:
        result = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
        result[indices] = True
        return result.reshape_as(scores)

    return Candidates(boxes, scores, mask(passed_size), mask(passed_nms), mask(passed_cap), passed_cap, {
        "boxes": flat_boxes[passed_cap], "scores": flat_scores[passed_cap], "labels": flat_labels[passed_cap],
    })


def final_matches(target_boxes: Tensor, prediction: DetectionTarget, threshold: float) -> dict[int, tuple[float, int]]:
    scores = prediction["scores"]
    order = scores.argsort(descending=True, stable=True)
    keep = order[(scores[order] >= SCORE_THRESHOLD) & (prediction["labels"][order] == CLASS_ID)]
    overlaps = box_iou(prediction["boxes"][keep], target_boxes).tolist()
    matches = match_boxes(overlaps, [CLASS_ID] * len(keep), [CLASS_ID] * len(target_boxes), threshold)
    return {match.target: (match.iou, int(keep[match.prediction])) for match in matches}


def explain_miss(
    stages: dict[str, bool], *, competing_class: bool, qualifying_proposal_at_cutoff: bool, alternative_on_qualifying: bool,
) -> str:
    """Assign an observed barrier when the stage and class evidence agree."""
    if stages["final_matched"]:
        return "matched"
    if stages["after_cap"]:
        return "ambiguous"
    if stages["at_cutoff"]:
        return "nms_or_filtering"
    if stages["refined"]:
        return "classification_confusion" if competing_class else "low_confidence"
    if not stages["rpn"]:
        return "no_qualifying_proposal"
    if qualifying_proposal_at_cutoff and not alternative_on_qualifying:
        return "roi_localization_failure"
    return "ambiguous"


def analyze_image(
    name: str, target: DetectionTarget, resized_targets: Tensor, proposals: Tensor,
    trace: Candidates, prediction: DetectionTarget,
) -> list[dict[str, object]]:
    """Derive one record per GT and threshold, matching jointly within each image."""
    indices = (target["labels"] == CLASS_ID).nonzero(as_tuple=True)[0]
    original_boxes = target["boxes"][indices]
    resized_boxes = resized_targets[indices]
    overlaps = box_iou(proposals, resized_boxes)
    refined = box_iou(trace.boxes.flatten(0, 1), resized_boxes).reshape(*trace.scores.shape, len(indices))
    score_ok = trace.scores >= SCORE_THRESHOLD
    foreground_other = (torch.arange(trace.scores.size(1), device=trace.scores.device) > 0)
    foreground_other[CLASS_ID] = False
    rows: list[dict[str, object]] = []
    for threshold in (MATCH_IOU, TIGHT_IOU):
        matches = final_matches(original_boxes, prediction, threshold)
        for index, (gt_index, box) in enumerate(zip(indices.tolist(), original_boxes.tolist(), strict=True)):
            x1, y1, x2, y2 = box
            width, height = x2 - x1, y2 - y1
            qualified = overlaps[:, index] >= threshold
            crazing_iou = refined[:, CLASS_ID, index]
            localized = crazing_iou >= threshold
            at_cutoff = localized & score_ok[:, CLASS_ID]
            other = ((refined[:, :, index] >= threshold) & score_ok & foreground_other).any(dim=1)
            candidates = {
                "refined": localized, "at_cutoff": at_cutoff,
                "after_size_filter": at_cutoff & trace.after_size_filter[:, CLASS_ID],
                "after_nms": at_cutoff & trace.after_nms[:, CLASS_ID], "after_cap": at_cutoff & trace.after_cap[:, CLASS_ID],
            }
            match = matches.get(index)
            stages = {"rpn": bool(qualified.any()), **{key: bool(mask.any()) for key, mask in candidates.items()},
                      "final_matched": match is not None}
            matched_proposal = int(trace.final_indices[match[1]]) // trace.scores.size(1) if match else None
            lineage = {
                **{f"from_qualifying_proposal_{stage}": bool((mask & qualified).any()) for stage, mask in candidates.items()},
                "from_qualifying_proposal_final_matched": matched_proposal is not None and bool(qualified[matched_proposal]),
            }
            competing = bool((localized & other).any())
            qualified_at_cutoff = bool((qualified & score_ok[:, CLASS_ID]).any())
            alternative_on_qualifying = bool((qualified & other).any())
            rows.append({
                "image": name, "gt_index": gt_index, "xmin": x1, "ymin": y1, "xmax": x2, "ymax": y2,
                "aspect_ratio": width / height, "shape": shape_group(width / height), "area_px2": width * height,
                "iou_threshold": threshold, "max_proposal_iou": overlaps[:, index].max().item() if len(proposals) else 0.0,
                "qualifying_proposals": int(qualified.sum()),
                "max_crazing_score_on_qualifying_proposals": trace.scores[qualified, CLASS_ID].max().item() if stages["rpn"] else None,
                "max_crazing_score_on_localized_boxes": trace.scores[localized, CLASS_ID].max().item() if stages["refined"] else None,
                "best_refined_crazing_iou": crazing_iou.max().item() if len(proposals) else 0.0,
                "localized_alternative_on_same_proposal": competing,
                "localized_alternative_on_qualifying_proposal": alternative_on_qualifying,
                "final_match_iou": match[0] if match else None, "final_match_proposal_index": matched_proposal, **stages, **lineage,
                "outcome": explain_miss(stages, competing_class=competing, qualifying_proposal_at_cutoff=qualified_at_cutoff,
                                        alternative_on_qualifying=alternative_on_qualifying),
            })
    return rows


@torch.inference_mode()
def observe(
    model: FasterRCNN, image: Tensor, target: DetectionTarget, device: torch.device,
) -> tuple[Tensor, Tensor, Candidates, DetectionTarget, tuple[int, int]]:
    """Capture the real forward pass and check the filter replay against its outputs."""
    rpn: list[tuple[Tensor, Tensor, tuple[int, int]]] = []
    roi: list[tuple[Tensor, Tensor]] = []

    def capture_rpn(module: nn.Module, inputs: tuple[ImageList, object, list[DetectionTarget]],
                    output: tuple[list[Tensor], dict[str, Tensor]]) -> None:
        rpn.append((inputs[2][0]["boxes"], output[0][0], inputs[0].image_sizes[0]))

    def capture_roi(module: nn.Module, inputs: tuple[Tensor], output: tuple[Tensor, Tensor]) -> None:
        roi.append(output)

    with model.rpn.register_forward_hook(capture_rpn), model.roi_heads.box_predictor.register_forward_hook(capture_roi):
        prediction, = model([image.to(device)], [{key: value.to(device) for key, value in target.items()}])
    (resized_targets, proposals, size), = rpn
    (logits, regression), = roi
    scores = logits.softmax(dim=-1)
    decoded = model.roi_heads.box_coder.decode(regression, [proposals]).reshape(*scores.shape, 4)
    trace = trace_filters(decoded, scores, size, score_floor=model.roi_heads.score_thresh,
                          nms_iou=model.roi_heads.nms_thresh, cap=model.roi_heads.detections_per_img)
    replay, = model.transform.postprocess([trace.final_resized.copy()], [size], [tuple(image.shape[-2:])])
    for key in ("boxes", "scores", "labels"):
        torch.testing.assert_close(replay[key], prediction[key], rtol=0, atol=0)
    return resized_targets, proposals, trace, prediction, size


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for shape in ("wide", "balanced", "tall", "non-wide"):
        shapes = {"balanced", "tall"} if shape == "non-wide" else {shape}
        for threshold in (MATCH_IOU, TIGHT_IOU):
            group = [row for row in rows if row["shape"] in shapes and row["iou_threshold"] == threshold]
            counts = {stage: sum(bool(row[stage]) for row in group) for stage in STAGES}
            covered = [row for row in group if row["rpn"]]
            covered_outcomes = Counter(row["outcome"] for row in covered if not row["final_matched"])
            outcomes = Counter(row["outcome"] for row in group)
            summaries.append({
                "shape": shape, "iou_threshold": threshold, "gt_count": len(group), **counts,
                **{f"{stage}_pct": count * 100 / len(group) if group else None for stage, count in counts.items()},
                **{f"rpn_covered_{stage}": sum(bool(row[stage]) for row in covered) for stage in STAGES[1:]},
                **{f"from_qualifying_proposal_{stage}": sum(bool(row[f"from_qualifying_proposal_{stage}"]) for row in group)
                   for stage in LINEAGE_STAGES},
                **{f"outcome_{name}": outcomes[name] for name in OUTCOMES},
                **{f"rpn_covered_miss_{name}": covered_outcomes[name] for name in OUTCOMES if name != "matched"},
            })
    return summaries


@torch.inference_mode()
def run_audit(config: AuditConfig) -> list[dict[str, object]]:
    """Read validation samples and save per-image evidence plus per-GT and summary tables."""
    if config.output_dir.exists() or config.output_dir.resolve().is_relative_to(config.dataset_dir.resolve()):
        raise ValueError("Choose a new report directory outside the raw dataset")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device = torch.device("cuda:0" if config.device == "cuda" else config.device)
    manifest_hash = sha256(config.manifest.read_bytes()).hexdigest()
    model, checkpoint = load_checkpoint(config.checkpoint, manifest_hash, device)
    if checkpoint["dry_run"] or model.roi_heads.score_thresh >= SCORE_THRESHOLD:
        raise ValueError("Use a full checkpoint with a native score floor below the audit cutoff")
    dataset = NEUDETDetectionDataset(config.dataset_dir, config.manifest, split="validation")
    print(f"Tracing the ROI stage on {len(dataset)} validation images (epoch {checkpoint['epoch']})", flush=True)
    rows: list[dict[str, object]] = []
    evidence: dict[str, object] = {}
    parity: dict[str, str] = {}
    for index, name in enumerate(dataset.filenames):
        image, target = dataset[index]
        resized_targets, proposals, trace, prediction, size = observe(model, image, target, device)
        # Move the observations to CPU for deterministic matching and compact serialization.
        cpu_trace = Candidates(trace.boxes.cpu(), trace.scores.cpu(), trace.after_size_filter.cpu(),
                               trace.after_nms.cpu(), trace.after_cap.cpu(), trace.final_indices.cpu(), {})
        final = {key: tensor.cpu() for key, tensor in prediction.items()}
        image_rows = analyze_image(name, target, resized_targets.cpu(), proposals.cpu(), cpu_trace, final)
        rows.extend(image_rows)
        if image_rows:
            evidence[name] = {
                "original_size_hw": list(image.shape[-2:]), "resized_size_hw": list(size),
                "resized_gt_xyxy": resized_targets.tolist(), "resized_proposals_xyxy": proposals.tolist(),
                "roi_scores": cpu_trace.scores.tolist(), "resized_refined_xyxy": cpu_trace.boxes.tolist(),
                "after_size_filter": cpu_trace.after_size_filter.tolist(), "after_nms": cpu_trace.after_nms.tolist(),
                "after_cap": cpu_trace.after_cap.tolist(), "final_candidate_flat_indices": cpu_trace.final_indices.tolist(),
                "original_final": {key: tensor.tolist() for key, tensor in final.items()},
            }
        shapes = {str(row["shape"]) for row in image_rows} or {"no_crazing"}
        unseen = sorted(shapes - parity.keys())
        if unseen:
            normal, = model([image.to(device)])
            for key in ("boxes", "scores", "labels"):
                torch.testing.assert_close(prediction[key], normal[key], rtol=0, atol=0)
            parity.update(dict.fromkeys(unseen, name))

    if not rows:
        raise ValueError("No crazing ground-truth boxes were found on validation")
    summary = summarize(rows)
    metadata = {
        "checkpoint": checkpoint, "dataset_dir": str(config.dataset_dir), "manifest": str(config.manifest), "manifest_sha256": manifest_hash,
        "split": "validation", "images": len(dataset), "crazing_images": len(evidence),
        "confidence": SCORE_THRESHOLD, "class_to_id": {"background": 0, **CLASS_TO_ID},
        "shape_thresholds": {"wide_min": WIDE_ASPECT_RATIO, "tall_max": TALL_ASPECT_RATIO},
        "roi": {**detector_postprocessing(model), "min_box_size_resized_px": MIN_BOX_SIZE},
        "rpn": {"pre_nms_top_n": model.rpn.pre_nms_top_n(), "post_nms_top_n": model.rpn.post_nms_top_n(),
                "nms_threshold": model.rpn.nms_thresh, "score_threshold": model.rpn.score_thresh},
        "inference": {"device": str(device), "torch": str(torch.__version__), "torchvision": str(torchvision.__version__)},
        "definitions": DEFINITIONS, "filter_replay_exact_images": len(dataset), "normal_inference_exact_images_by_shape": parity,
        "summary": summary, "per_image_evidence": "image-evidence.json",
    }
    config.output_dir.mkdir(parents=True, exist_ok=False)
    (config.output_dir / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (config.output_dir / "image-evidence.json").open("w", encoding="utf-8") as file:
        json.dump(evidence, file, separators=(",", ":"), allow_nan=False)
        file.write("\n")
    for filename, table in (("summary.csv", summary), ("per-ground-truth.csv", rows)):
        with (config.output_dir / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"))
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/NEU-DET/splits/seed-42.json"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    try:
        run_audit(AuditConfig(**vars(args)))
    except (OSError, RuntimeError, ValueError, AssertionError, UnpicklingError, EOFError) as error:
        print(f"SteelSight ROI audit failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved ROI audit reports to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
