"""Train and validate the SteelSight Faster R-CNN baseline."""

import argparse
import os
import random
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
from math import isfinite
from pathlib import Path
from pickle import UnpicklingError
from platform import python_version
from subprocess import DEVNULL, CalledProcessError, check_output
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from steelsight.data.detection import CLASS_TO_ID, NEUDETDetectionDataset
from steelsight.detection.engine import (
    DEFAULT_ROI_BOX_LOSS_WEIGHT,
    collate_detection,
    train_batch,
    validate_roi_box_loss_weight,
)
from steelsight.detection.evaluation import evaluate
from steelsight.detection.model import (
    ARCHITECTURE,
    DEFAULT_INPUT_RESOLUTION,
    DEFAULT_MAX_INPUT_SIZE,
    MAX_TRAINABLE_BACKBONE_STAGES,
    TRAINABLE_BACKBONE_LAYERS,
    WEIGHTS,
    build_detector,
    checkpoint_input_resolution,
    configure_input_resolution,
    freeze_mobile_backbone,
)
from steelsight.detection.reporting import (
    EpochResult,
    plot_history,
    save_checkpoint,
    write_history,
)
from steelsight.detection.resume import (
    ResumeCheckpoint,
    capture_rng,
    read_resume_checkpoint,
    restore_rng,
    validate_resume,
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

DRY_RUN_BATCHES = 2
BYTES_PER_MIB = 1024**2


@dataclass(frozen=True)
class TrainingConfig:
    """Settings for a normal run or a bounded dry run."""

    dataset_dir: Path
    manifest: Path
    output_dir: Path
    weights_cache: Path = Path("artifacts/torch/hub")
    epochs: int = 10
    batch_size: int = 1
    learning_rate: float = 0.001
    seed: int = 42
    device: str = "cuda"
    dry_run: bool = False
    trainable_backbone_stages: int = TRAINABLE_BACKBONE_LAYERS
    lr_scheduler: str = "none"
    early_stopping_patience: int = 0
    input_resolution: int = DEFAULT_INPUT_RESOLUTION
    roi_box_loss_weight: float = DEFAULT_ROI_BOX_LOSS_WEIGHT
    crazing_roi_classification_weight: float = DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT
    roi_focal_gamma: float = DEFAULT_ROI_FOCAL_GAMMA
    crazing_hard_negative_weight: float = DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT


def _validate_config(config: TrainingConfig) -> None:
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive integers")
    if type(config.input_resolution) is not int or config.input_resolution < 1:
        raise ValueError("Input resolution must be a positive integer")
    if not isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    validate_roi_box_loss_weight(config.roi_box_loss_weight)
    validate_crazing_roi_classification_weight(config.crazing_roi_classification_weight)
    validate_roi_focal_gamma(config.roi_focal_gamma)
    validate_crazing_hard_negative_weight(config.crazing_hard_negative_weight)
    if not 0 <= config.seed < 2**32:
        raise ValueError("Seed must be between 0 and 4294967295")
    if config.device not in ("cuda", "cpu"):
        raise ValueError("Device must be cuda or cpu")
    if config.lr_scheduler not in ("none", "plateau") or config.early_stopping_patience < 0:
        raise ValueError("Use scheduler none or plateau and a nonnegative early-stopping patience")
    if not 0 <= config.trainable_backbone_stages <= MAX_TRAINABLE_BACKBONE_STAGES:
        raise ValueError(f"Trainable backbone stages must be between 0 and {MAX_TRAINABLE_BACKBONE_STAGES}")
    raw_dir = config.dataset_dir.resolve()
    if any(path.resolve().is_relative_to(raw_dir) for path in (config.output_dir, config.weights_cache)):
        raise ValueError("Run artifacts and the weights cache must be outside the raw dataset")
    if config.output_dir.exists():
        raise ValueError(f"Run directory already exists: {config.output_dir}. Choose a new --output-dir.")


def _seed_run(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _git_metadata() -> dict[str, object]:
    try:
        revision = check_output(["git", "rev-parse", "HEAD"], text=True, stderr=DEVNULL).strip()
        changes = check_output(["git", "status", "--porcelain"], text=True, stderr=DEVNULL).strip()
    except (OSError, CalledProcessError):
        return {"revision": None, "working_tree_dirty": None}
    return {"revision": revision, "working_tree_dirty": bool(changes)}


def _run_metadata(
    config: TrainingConfig, device: torch.device, epochs: int, limit: int | None
) -> dict[str, object]:
    options = {
        name: str(value.resolve()) if isinstance(value, Path) else value
        for name, value in asdict(config).items()
    }
    options["crazing_hard_negative_fraction"] = CRAZING_HARD_NEGATIVE_FRACTION
    return {
        "configuration": options,
        "effective_epochs": epochs,
        "max_batches_per_split_per_epoch": limit,
        "manifest_sha256": sha256(config.manifest.read_bytes()).hexdigest(),
        "train_split": "train",
        "evaluation_split": "validation",
        "class_to_id": {"background": 0, **CLASS_TO_ID},
        "architecture": ARCHITECTURE,
        "initial_weights": WEIGHTS.name,
        "trainable_backbone_layers": config.trainable_backbone_stages,
        "optimizer": "SGD",
        "precision": "float32",
        "determinism": "warn_only",
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "cuda_runtime": torch.version.cuda if device.type == "cuda" else None,
        "python": python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": np.__version__,
        "pillow": version("Pillow"),
        "pycocotools": version("pycocotools"),
        "matplotlib": version("matplotlib"),
        "git": _git_metadata(),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _report(output: Path, message: str) -> None:
    print(message, flush=True)
    with (output / "train.log").open("a", encoding="utf-8") as log:
        print(message, file=log)


def run_training(
    config: TrainingConfig, *, resume: ResumeCheckpoint | None = None, allow_roi_box_loss_weight_change: bool = False,
    allow_crazing_roi_classification_weight_change: bool = False,
    allow_roi_focal_gamma_change: bool = False,
    allow_crazing_hard_negative_weight_change: bool = False,
) -> list[EpochResult]:
    """Run the configured epochs using train for updates and validation for selection."""
    _validate_config(config)
    _seed_run(config.seed)
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device = torch.device("cuda:0" if config.device == "cuda" else "cpu")
    completed_epoch = resume.epoch if resume else 0
    if config.epochs <= completed_epoch:
        raise ValueError(f"--epochs is the total target and must exceed completed epoch {completed_epoch}")
    end_epoch = completed_epoch + 1 if config.dry_run else config.epochs
    limit = DRY_RUN_BATCHES if config.dry_run else None
    metadata = _run_metadata(config, device, end_epoch - completed_epoch, limit)
    metadata["start_epoch"] = completed_epoch + 1
    if resume:
        validate_resume(
            resume, metadata, dry_run=config.dry_run, allow_roi_box_loss_weight_change=allow_roi_box_loss_weight_change,
            allow_crazing_roi_classification_weight_change=allow_crazing_roi_classification_weight_change,
            allow_roi_focal_gamma_change=allow_roi_focal_gamma_change,
            allow_crazing_hard_negative_weight_change=allow_crazing_hard_negative_weight_change,
        )
        metadata["resume"] = {
            "path": str(resume.path.resolve()), "sha256": resume.sha256, "completed_epoch": resume.epoch,
            "previous_learning_rate": resume.learning_rate, "starting_learning_rate": config.learning_rate,
            "previous_input_resolution": checkpoint_input_resolution(resume.metadata),
            "previous_roi_box_loss_weight": resume.roi_box_loss_weight,
            "previous_crazing_roi_classification_weight": resume.crazing_roi_classification_weight,
            "crazing_roi_classification_weight_overridden": (
                resume.crazing_roi_classification_weight != config.crazing_roi_classification_weight
            ),
            "previous_roi_focal_gamma": resume.roi_focal_gamma,
            "roi_focal_gamma_overridden": resume.roi_focal_gamma != config.roi_focal_gamma,
            "previous_crazing_hard_negative_weight": resume.crazing_hard_negative_weight,
            "crazing_hard_negative_weight_overridden": (
                resume.crazing_hard_negative_weight != config.crazing_hard_negative_weight
            ),
        }

    train_data = NEUDETDetectionDataset(config.dataset_dir, config.manifest, split="train")
    validation_data = NEUDETDetectionDataset(config.dataset_dir, config.manifest, split="validation")
    shuffle_seed = config.seed + completed_epoch
    generator = torch.Generator().manual_seed(shuffle_seed)
    train_loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=collate_detection,
    )
    validation_loader = DataLoader(
        validation_data, batch_size=config.batch_size, num_workers=0, collate_fn=collate_detection,
    )
    if resume:
        model = build_detector(pretrained=False)
        freeze_mobile_backbone(model, config.trainable_backbone_stages)
        model.load_state_dict(resume.model_state)
        model.to(device)
    else:
        torch.hub.set_dir(str(config.weights_cache.resolve()))
        model = build_detector(trainable_backbone_stages=config.trainable_backbone_stages).to(device)
    if config.input_resolution != DEFAULT_INPUT_RESOLUTION:
        configure_input_resolution(model, config.input_resolution)
    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=config.learning_rate
    )
    scheduler = (
        ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, threshold=0.0, min_lr=1e-6)
        if config.lr_scheduler == "plateau" else None
    )
    rng_restored = scheduler_restored = False
    if resume:
        optimizer.load_state_dict(resume.optimizer_state)
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate
        saved_scheduler = resume.training_state.get("scheduler")
        if (
            scheduler is not None and saved_scheduler is not None
            and resume.metadata["configuration"].get("lr_scheduler") == config.lr_scheduler
            and config.learning_rate == resume.learning_rate
        ):
            scheduler.load_state_dict(saved_scheduler)
            scheduler_restored = True
        rng = resume.training_state.get("rng")
        if rng is not None:
            restore_rng(rng, generator, device)
            rng_restored = True
        else:
            _seed_run(config.seed)
        metadata["rng_restored"] = rng_restored
        metadata["scheduler_restored"] = scheduler_restored

    output = config.output_dir
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ValueError(f"Run directory already exists: {output}. Choose a new --output-dir.") from error
    _report(output, f"Run directory: {output}")
    _report(output, f"Device: {metadata['device']} | batch size {config.batch_size} | seed {config.seed}")
    _report(output, f"Manifest: {config.manifest} | {len(train_data)} train, {len(validation_data)} validation")
    long_side = max(DEFAULT_MAX_INPUT_SIZE, config.input_resolution)
    _report(output, f"Detector resize: short side {config.input_resolution} px | long-side cap {long_side} px")
    _report(output, f"ROI box regression loss weight: {config.roi_box_loss_weight:g}")
    _report(output, f"Crazing ROI classification weight: {config.crazing_roi_classification_weight:g}")
    _report(output, f"ROI focal gamma: {config.roi_focal_gamma:g}")
    _report(output, f"Crazing hard-negative weight: {config.crazing_hard_negative_weight:g} | fraction: {CRAZING_HARD_NEGATIVE_FRACTION:g}")
    if config.dry_run:
        _report(output, f"Dry run: one epoch with up to {limit} train and {limit} validation batches")

    backbone_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("backbone.body.") and parameter.requires_grad
    )
    metadata["trainable_backbone_parameters"] = backbone_parameters
    _report(output, f"Trainable MobileNet stages: {config.trainable_backbone_stages} ({backbone_parameters:,} parameters)")
    if resume:
        _report(output, f"Restored {resume.path} at epoch {resume.epoch} | LR {resume.learning_rate:g} -> {config.learning_rate:g}")
        if resume.roi_box_loss_weight != config.roi_box_loss_weight:
            _report(output, f"Explicit ROI box loss weight override: {resume.roi_box_loss_weight:g} -> {config.roi_box_loss_weight:g}")
        if resume.crazing_roi_classification_weight != config.crazing_roi_classification_weight:
            _report(
                output, f"Explicit crazing ROI classification override: {resume.crazing_roi_classification_weight:g}"
                f" -> {config.crazing_roi_classification_weight:g}",
            )
        if resume.roi_focal_gamma != config.roi_focal_gamma:
            _report(output, f"Explicit ROI focal gamma override: {resume.roi_focal_gamma:g} -> {config.roi_focal_gamma:g}")
        if resume.crazing_hard_negative_weight != config.crazing_hard_negative_weight:
            _report(
                output, f"Explicit crazing hard-negative weight override: {resume.crazing_hard_negative_weight:g}"
                f" -> {config.crazing_hard_negative_weight:g}",
            )
        rng_summary = "restored RNG streams" if rng_restored else f"reseeded RNG | shuffle seed {shuffle_seed}"
        _report(output, f"Resume: {rng_summary} | scheduler state restored: {scheduler_restored}")
    _report(output, f"Scheduler: {config.lr_scheduler} | early-stopping patience: {config.early_stopping_patience}")
    history: list[EpochResult] = []
    best_score = -1.0
    stale_epochs = 0
    uses_alternative_objective = (
        config.roi_box_loss_weight != DEFAULT_ROI_BOX_LOSS_WEIGHT
        or config.crazing_roi_classification_weight != DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT
        or config.roi_focal_gamma != DEFAULT_ROI_FOCAL_GAMMA
        or config.crazing_hard_negative_weight != DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT
    )
    for epoch in range(completed_epoch + 1, end_epoch + 1):
        learning_rate = float(optimizer.param_groups[0]["lr"])
        _report(output, f"Starting epoch {epoch}/{end_epoch} | LR {learning_rate:g}")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        model.train()
        train_loss = 0.0
        train_weighted_loss = 0.0
        train_batches = 0
        for batch in islice(train_loader, limit):
            losses, weighted = train_batch(
                model, optimizer, batch, device, roi_box_loss_weight=config.roi_box_loss_weight,
                crazing_roi_classification_weight=config.crazing_roi_classification_weight,
                roi_focal_gamma=config.roi_focal_gamma,
                crazing_hard_negative_weight=config.crazing_hard_negative_weight,
            )
            weighted_value = float(weighted.item())
            unweighted_value = weighted_value
            if uses_alternative_objective:
                unweighted_value = float(torch.stack(tuple(losses.values())).sum().item())
            train_loss += unweighted_value
            train_weighted_loss += weighted_value
            train_batches += 1
        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        training_duration = perf_counter() - started
        metrics = evaluate(model, islice(validation_loader, limit), device)

        allocated = reserved = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            allocated = torch.cuda.max_memory_allocated(device) / BYTES_PER_MIB
            reserved = torch.cuda.max_memory_reserved(device) / BYTES_PER_MIB
        duration = perf_counter() - started
        if scheduler is not None:
            scheduler.step(metrics.map_50_95)
        next_lr = float(optimizer.param_groups[0]["lr"])
        mean_weighted_loss = train_weighted_loss / train_batches
        result = EpochResult(
            epoch=epoch,
            train_batches=train_batches,
            validation_images=metrics.images,
            train_loss=train_loss / train_batches,
            val_map_50=metrics.map_50,
            val_map_50_95=metrics.map_50_95,
            duration_seconds=duration,
            peak_gpu_allocated_mib=allocated,
            peak_gpu_reserved_mib=reserved,
            learning_rate=learning_rate,
            next_learning_rate=next_lr,
            training_duration_seconds=training_duration,
            train_weighted_loss=mean_weighted_loss,
        )
        history.append(result)
        memory = "CPU run"
        if allocated is not None and reserved is not None:
            memory = f"{allocated:.2f} MiB allocated / {reserved:.2f} MiB reserved"
        _report(
            output,
            f"Epoch {epoch}/{end_epoch} | unweighted loss {result.train_loss:.6f}"
            f" | weighted total loss {mean_weighted_loss:.6f} | val mAP@0.5 {result.val_map_50:.6f}"
            f" | val mAP@0.5:0.95 {result.val_map_50_95:.6f} | {result.duration_seconds:.2f} s"
            f" | peak GPU memory {memory} | {train_batches} train batches, {metrics.images} validation images",
        )
        if next_lr != learning_rate:
            _report(output, f"Scheduler reduced LR {learning_rate:g} -> {next_lr:g} for the next epoch")
        state = {"rng": capture_rng(generator, device), "scheduler": scheduler.state_dict() if scheduler else None}
        save_checkpoint(output / "last.pt", model, optimizer, result, metadata, state)
        if result.val_map_50_95 > best_score:
            save_checkpoint(output / "best.pt", model, optimizer, result, metadata, state)
            best_score = result.val_map_50_95
            stale_epochs = 0
            _report(output, f"Saved best.pt (epoch {epoch}, val mAP@0.5:0.95 {best_score:.6f})")
        else:
            stale_epochs += 1
        write_history(output / "history.csv", history)
        if config.early_stopping_patience and stale_epochs >= config.early_stopping_patience:
            _report(output, f"Early stopping at epoch {epoch} after {stale_epochs} epochs without improving validation mAP")
            break

    plot_history(output / "curves.png", history)
    _report(output, f"Saved history.csv and curves.png to {output}")
    return history


def main(argv: Sequence[str] | None = None) -> int:
    """Run the baseline CLI and report a failed run with a nonzero exit status."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"), help="Dataset root")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/NEU-DET/splits/seed-42.json"),
        help="Existing split manifest",
    )
    parser.add_argument("--output-dir", type=Path, help="New run directory under artifacts/runs by default")
    parser.add_argument("--weights-cache", type=Path, default=Path("artifacts/torch/hub"), help="Torch Hub cache")
    parser.add_argument("--epochs", type=int, default=10, help="Total target epoch, including completed epochs")
    parser.add_argument("--batch-size", type=int, help="Images per batch (fresh run: 1; otherwise inherited)")
    parser.add_argument("--learning-rate", type=float, help="Starting SGD rate (fresh run: 0.001; otherwise restored)")
    parser.add_argument("--seed", type=int, help="Random seed (fresh run: 42; otherwise inherited)")
    parser.add_argument("--device", choices=("cuda", "cpu"), help="Compute device (fresh run: cuda; otherwise inherited)")
    parser.add_argument("--resume", type=Path, help="Existing best.pt or last.pt checkpoint from a completed epoch")
    parser.add_argument("--lr-scheduler", choices=("none", "plateau"), help="Optional validation mAP plateau scheduler")
    parser.add_argument("--early-stopping-patience", type=int, default=0, help="Epochs without a new best mAP (0 disables)")
    parser.add_argument("--dry-run", action="store_true", help="Run one epoch with at most two batches per split")
    parser.add_argument("--input-resolution", type=int, help="Short-side resize target in pixels (fresh run: 320; otherwise inherited)")
    parser.add_argument(
        "--roi-box-loss-weight", type=float, help="Positive ROI loss multiplier (fresh run: 1.0; otherwise inherited)",
    )
    parser.add_argument(
        "--crazing-roi-classification-weight", type=float,
        help="Positive multiplier on crazing ROI targets (fresh run: 1.0; otherwise inherited)",
    )
    parser.add_argument(
        "--roi-focal-gamma", type=float,
        help="Nonnegative focusing exponent for ROI classification (fresh run: 0.0; otherwise inherited)",
    )
    parser.add_argument(
        "--crazing-hard-negative-weight", type=float,
        help="Positive multiplier on selected background ROIs (fresh run: 1.0; otherwise inherited)",
    )
    parser.add_argument(
        "--trainable-backbone-stages", type=int, choices=range(MAX_TRAINABLE_BACKBONE_STAGES + 1),
        help="Final MobileNet stages to train (fresh run: 1; otherwise inherited)",
    )
    args = parser.parse_args(argv)
    try:
        options = vars(args).copy()
        source = options.pop("resume")
        resume = read_resume_checkpoint(source) if source else None
        defaults = {"batch_size": 1, "seed": 42, "device": "cuda", "lr_scheduler": "none"}
        if resume:
            saved = resume.metadata["configuration"]
            defaults.update({name: saved.get(name, default) for name, default in defaults.items()})
        defaults["trainable_backbone_stages"] = resume.metadata.get("trainable_backbone_layers") if resume else TRAINABLE_BACKBONE_LAYERS
        defaults["learning_rate"] = resume.learning_rate if resume else 0.001
        defaults["input_resolution"] = checkpoint_input_resolution(resume.metadata) if resume else DEFAULT_INPUT_RESOLUTION
        defaults["roi_box_loss_weight"] = resume.roi_box_loss_weight if resume else DEFAULT_ROI_BOX_LOSS_WEIGHT
        defaults["crazing_roi_classification_weight"] = (
            resume.crazing_roi_classification_weight if resume else DEFAULT_CRAZING_ROI_CLASSIFICATION_WEIGHT
        )
        defaults["roi_focal_gamma"] = resume.roi_focal_gamma if resume else DEFAULT_ROI_FOCAL_GAMMA
        defaults["crazing_hard_negative_weight"] = (
            resume.crazing_hard_negative_weight if resume else DEFAULT_CRAZING_HARD_NEGATIVE_WEIGHT
        )
        weight_override = args.roi_box_loss_weight is not None
        classification_override = args.crazing_roi_classification_weight is not None
        gamma_override = args.roi_focal_gamma is not None
        hard_negative_override = args.crazing_hard_negative_weight is not None
        for name, default in defaults.items():
            if options[name] is None:
                options[name] = default
        if options["output_dir"] is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            stages = options["trainable_backbone_stages"]
            if resume:
                options["output_dir"] = Path("artifacts/experiments") / f"neudet-resume-{timestamp}"
            elif stages == TRAINABLE_BACKBONE_LAYERS:
                mode = "dry" if args.dry_run else "baseline"
                options["output_dir"] = Path("artifacts/runs") / f"neudet-{mode}-{timestamp}"
            else:
                mode = "dry" if args.dry_run else "train"
                options["output_dir"] = Path("artifacts/experiments") / f"neudet-backbone-{stages}-{mode}-{timestamp}"
        args.batch_size = options["batch_size"]
        run_training(
            TrainingConfig(**options), resume=resume, allow_roi_box_loss_weight_change=weight_override,
            allow_crazing_roi_classification_weight_change=classification_override,
            allow_roi_focal_gamma_change=gamma_override,
            allow_crazing_hard_negative_weight_change=hard_negative_override,
        )
    except torch.cuda.OutOfMemoryError as error:
        print(f"CUDA out of memory at batch size {args.batch_size}: {error}", file=sys.stderr)
        return 1
    except PackageNotFoundError:
        print("Install the detection and train extras in the active environment.", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError, ImportError, UnpicklingError, EOFError, KeyError, TypeError) as error:
        print(f"SteelSight training failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
