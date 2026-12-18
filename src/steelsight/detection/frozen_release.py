"""Verify the frozen Milestone 18 selection without opening dataset samples."""

import json
import os
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from subprocess import DEVNULL, CalledProcessError, TimeoutExpired, check_output
from typing import Any

import torch
import torchvision  # type: ignore[import-untyped]
from torchvision.models.detection import FasterRCNN  # type: ignore[import-untyped]

from steelsight.data.detection import CLASS_TO_ID
from steelsight.detection.evaluate import detector_postprocessing
from steelsight.detection.model import ARCHITECTURE

SPEC_PATH = Path("docs/release-candidate.json")
SELECTION_REVISION = "ecd656bc80ac5e5f1420b983b8f36af50ba095c9"
# Canonical JSON of the committed Milestone 18 selection, excluding the
# status and freeze-provenance fields that Milestone 19 is authorized to add.
SELECTION_SHA256 = "52ce83e7e844c62f3dbe864fe127a86dc82716866eabe25cfe9483942111c6e6"


def validate_selection(spec: dict[str, Any]) -> None:
    """Reject changes to any approved model, dataset or evaluation settings."""
    if spec.get("architecture") != ARCHITECTURE:
        raise ValueError("Release architecture differs from the approved detector")
    if spec.get("class_to_id") != {"background": 0, **CLASS_TO_ID}:
        raise ValueError("Release class mapping differs from the NEU-DET label mapping")
    protected = {key: value for key, value in spec.items() if key not in {"status", "freeze"}}
    encoded = json.dumps(protected, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if sha256(encoded).hexdigest() != SELECTION_SHA256:
        raise ValueError("Release specification differs from the committed Milestone 18 selection")


def load_frozen_specification(path: Path) -> tuple[dict[str, Any], str]:
    """Read the sole release specification and require its frozen status."""
    content = path.read_bytes()
    spec = json.loads(content)
    if not isinstance(spec, dict) or spec.get("status") != "frozen_for_test":
        raise ValueError("Release specification must have status frozen_for_test")
    validate_selection(spec)
    freeze = spec.get("freeze")
    if (
        not isinstance(freeze, dict)
        or freeze.get("selection_git_revision") != SELECTION_REVISION
        or "configuration_freeze_git_revision" not in freeze
    ):
        raise ValueError("Release specification is missing the original selection revision")
    return spec, sha256(content).hexdigest()


def verify_artifacts(spec: dict[str, Any], root: Path) -> tuple[Path, Path]:
    """Check checkpoint and manifest bytes before constructing a model or dataset."""
    checkpoint = root / spec["checkpoint"]["path"]
    manifest = root / spec["dataset"]["manifest"]
    for path, expected, name in (
        (checkpoint, spec["checkpoint"]["sha256"], "Checkpoint"),
        (manifest, spec["dataset"]["manifest_sha256"], "Manifest"),
    ):
        with path.open("rb") as file:
            digest = file_digest(file, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"{name} SHA-256 mismatch: {path}")
    return checkpoint, manifest


def verify_environment(spec: dict[str, Any]) -> dict[str, object]:
    """Verify the pinned software used for decoding, inference and metrics."""
    actual: dict[str, object] = {
        "python": python_version(), "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "cuda_runtime": torch.version.cuda,
        **{name: version(name) for name in ("numpy", "pillow", "pycocotools", "matplotlib")},
    }
    expected = spec["verified_environment"]
    for name, value in actual.items():
        if value != expected[name]:
            raise ValueError(f"Software version mismatch for {name}: expected {expected[name]}, got {value}")
    return actual


def verify_detector(model: FasterRCNN, provenance: dict[str, object], spec: dict[str, Any]) -> None:
    """Check the restored native transform, predictor, filtering and selected epoch."""
    checkpoint = spec["checkpoint"]
    inference = spec["inference"]
    expected_provenance = {
        "sha256": checkpoint["sha256"], "epoch": checkpoint["selected_epoch"], "architecture": spec["architecture"],
        "input_resolution": inference["input_resolution"], "max_input_size": inference["max_input_size"], "dry_run": False,
    }
    if any(provenance.get(name) != value for name, value in expected_provenance.items()):
        raise ValueError("Loaded checkpoint provenance differs from the frozen selection")
    native = detector_postprocessing(model)
    if native != {
        "score_threshold": inference["native_score_floor"], "nms_threshold": inference["native_nms_iou"],
        "detections_per_image": inference["detections_per_image"],
    }:
        raise ValueError("Restored detector postprocessing differs from the frozen configuration")
    if (
        list(model.transform.min_size) != [inference["input_resolution"]]
        or model.transform.max_size != inference["max_input_size"]
        or list(model.transform.image_mean) != inference["image_mean"]
        or list(model.transform.image_std) != inference["image_std"]
        or model.transform.size_divisible != inference["size_divisible"]
        or model.rpn.nms_thresh != inference["rpn_nms_iou"]
    ):
        raise ValueError("Restored detector preprocessing or RPN settings differ from the frozen configuration")
    predictor = model.roi_heads.box_predictor
    if predictor.cls_score.out_features != len(spec["class_to_id"]) or predictor.bbox_pred.out_features != 4 * len(spec["class_to_id"]):
        raise ValueError("Restored detector predictor has the wrong class count")
    if model.training or any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("Final evaluation requires the restored detector in FP32 evaluation mode")
    environment = spec["verified_environment"]
    if (
        not torch.are_deterministic_algorithms_enabled()
        or not torch.is_deterministic_algorithms_warn_only_enabled()
        or torch.backends.cudnn.benchmark
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != environment["cublas_workspace_config"]
    ):
        raise ValueError("Restored inference kernel policy differs from the frozen configuration")


def git_provenance(root: Path, spec: dict[str, Any]) -> dict[str, object]:
    """Resolve the committed freeze revision when it exists, alongside evaluation HEAD."""
    result: dict[str, object] = {
        "selection_git_revision": SELECTION_REVISION, "configuration_freeze_git_revision": None,
        "evaluation_git_revision": None, "working_tree_dirty": None,
    }

    def git(*args: str) -> str:
        return check_output(["git", *args], cwd=root, encoding="utf-8", stderr=DEVNULL, timeout=10).strip()

    try:
        result["evaluation_git_revision"] = git("rev-parse", "HEAD")
        result["working_tree_dirty"] = bool(git("status", "--porcelain"))
        revision = git("log", "-1", "--format=%H", "--", SPEC_PATH.as_posix())
        if revision and json.loads(git("show", f"{revision}:{SPEC_PATH.as_posix()}")) == spec:
            result["configuration_freeze_git_revision"] = revision
    except (OSError, CalledProcessError, TimeoutExpired, ValueError):
        # The specification digest provides provenance even outside a Git checkout.
        pass
    return result
