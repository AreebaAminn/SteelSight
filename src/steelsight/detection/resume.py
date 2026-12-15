"""Read epoch checkpoints and restore training state without mutating the source."""

import random
from dataclasses import dataclass
from hashlib import file_digest
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np
import torch

from steelsight.detection.engine import (
    DEFAULT_ROI_BOX_LOSS_WEIGHT,
    validate_roi_box_loss_weight,
)
from steelsight.detection.roi_classification import (
    CRAZING_HARD_NEGATIVE_FRACTION,
    DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT,
    DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT,
    DEFAULT_ROI_FOCAL_GAMMA,
    validate_crazing_hard_negative_weight,
    validate_crazing_roi_classification_weight,
    validate_roi_focal_gamma,
)

RESUME_CONTROLS = (
    "architecture", "initial_weights", "trainable_backbone_layers", "optimizer", "precision",
    "train_split", "evaluation_split", "class_to_id", "manifest_sha256", "determinism", "cublas_workspace_config",
)


@dataclass(frozen=True)
class ResumeCheckpoint:
    path: Path
    sha256: str
    epoch: int
    model_state: dict[str, Any]
    optimizer_state: dict[str, Any]
    metadata: dict[str, Any]
    training_state: dict[str, Any]
    learning_rate: float
    roi_box_loss_weight: float = DEFAULT_ROI_BOX_LOSS_WEIGHT
    crazing_roi_classification_weight: float = DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT
    roi_focal_gamma: float = DEFAULT_ROI_FOCAL_GAMMA
    crazing_hard_negative_weight: float = DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT


def read_resume_checkpoint(path: Path) -> ResumeCheckpoint:
    """Load legacy v1 and current epoch checkpoints on CPU using weights-only loading."""
    with path.open("rb") as file:
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        file.seek(0)
        digest = file_digest(file, "sha256").hexdigest()
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Resume requires a SteelSight format_version 1 checkpoint")
    epoch = checkpoint.get("epoch")
    model = checkpoint.get("model_state_dict")
    optimizer = checkpoint.get("optimizer_state_dict")
    metadata = checkpoint.get("metadata")
    state = checkpoint.get("training_state", {})
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Checkpoint is missing a valid completed epoch")
    if not isinstance(model, dict) or not model or not isinstance(optimizer, dict):
        raise ValueError("Checkpoint must contain model and optimizer state")
    if not isinstance(metadata, dict) or not isinstance(metadata.get("configuration"), dict):
        raise ValueError("Checkpoint is missing its training configuration")
    settings = metadata["configuration"]
    if (
        type(settings.get("batch_size")) is not int or type(settings.get("seed")) is not int
        or settings.get("device") not in ("cpu", "cuda") or type(settings.get("dry_run")) is not bool
        or type(metadata.get("trainable_backbone_layers")) is not int
    ):
        raise ValueError("Checkpoint contains invalid batch size, seed, device, run mode, or stage metadata")
    groups = optimizer.get("param_groups")
    if not (isinstance(groups, list) and len(groups) == 1 and isinstance(groups[0], dict)):
        raise ValueError("Checkpoint must contain one SGD parameter group")
    lr = groups[0].get("lr")
    if not isinstance(lr, (int, float)) or not isfinite(lr) or lr <= 0:
        raise ValueError("Checkpoint is missing a positive optimizer learning rate")
    if not isinstance(optimizer.get("state"), dict) or not isinstance(state, dict):
        raise ValueError("Checkpoint contains invalid training state")
    weight = validate_roi_box_loss_weight(settings.get("roi_box_loss_weight", DEFAULT_ROI_BOX_LOSS_WEIGHT))
    classification_weight = validate_crazing_roi_classification_weight(
        settings.get("crazing_roi_classification_weight", DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT)
    )
    gamma = validate_roi_focal_gamma(settings.get("roi_focal_gamma", DEFAULT_ROI_FOCAL_GAMMA))
    hard_negative_weight = validate_crazing_hard_negative_weight(
        settings.get("crazing_hard_negative_weight", DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT)
    )
    if settings.get("crazing_hard_negative_fraction", CRAZING_HARD_NEGATIVE_FRACTION) != CRAZING_HARD_NEGATIVE_FRACTION:
        raise ValueError("Checkpoint crazing hard-negative fraction must be 0.25")
    return ResumeCheckpoint(
        path, digest, epoch, model, optimizer, metadata, state, float(lr),
        weight, classification_weight, gamma, hard_negative_weight,
    )


def validate_resume(
    checkpoint: ResumeCheckpoint, metadata: dict[str, Any], *, dry_run: bool,
    allow_roi_box_loss_weight_change: bool = False,
    allow_crazing_roi_classification_weight_change: bool = False,
    allow_roi_focal_gamma_change: bool = False,
    allow_crazing_hard_negative_weight_change: bool = False,
) -> None:
    """Validate the data, model, and optimizer controls that must match the source run."""
    differences = [name for name in RESUME_CONTROLS if checkpoint.metadata.get(name) != metadata[name]]
    saved = checkpoint.metadata["configuration"]
    for name in ("dataset_dir", "seed", "batch_size", "device"):
        if saved.get(name) != metadata["configuration"][name]:
            differences.append(name)
    weight = metadata["configuration"].get("roi_box_loss_weight", DEFAULT_ROI_BOX_LOSS_WEIGHT)
    if weight != checkpoint.roi_box_loss_weight and not allow_roi_box_loss_weight_change:
        differences.append("roi_box_loss_weight (use an explicit override to start a new experiment)")
    classification_weight = metadata["configuration"].get("crazing_roi_classification_weight", DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT)
    if classification_weight != checkpoint.crazing_roi_classification_weight and not allow_crazing_roi_classification_weight_change:
        differences.append("crazing_roi_classification_weight (use an explicit override to start a new experiment)")
    gamma = metadata["configuration"].get("roi_focal_gamma", DEFAULT_ROI_FOCAL_GAMMA)
    if gamma != checkpoint.roi_focal_gamma and not allow_roi_focal_gamma_change:
        differences.append("roi_focal_gamma (use an explicit override to start a new experiment)")
    hard_negative_weight = metadata["configuration"].get("crazing_hard_negative_weight", DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT)
    if hard_negative_weight != checkpoint.crazing_hard_negative_weight and not allow_crazing_hard_negative_weight_change:
        differences.append("crazing_hard_negative_weight (use an explicit override to start a new experiment)")
    if differences:
        raise ValueError(f"Incompatible resume settings: {', '.join(differences)}")
    if saved.get("dry_run") and not dry_run:
        raise ValueError("A bounded dry-run checkpoint cannot supply a completed epoch for full training")


def capture_rng(generator: torch.Generator, device: torch.device) -> dict[str, Any]:
    """Capture the random streams used by training and the shuffle generator."""
    algorithm, keys, position, has_gauss, cached_gauss = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gauss),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "shuffle": generator.get_state(),
    }


def restore_rng(state: dict[str, Any], generator: torch.Generator, device: torch.device) -> None:
    """Restore the saved streams after model and optimizer initialization."""
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    generator.set_state(state["shuffle"])
