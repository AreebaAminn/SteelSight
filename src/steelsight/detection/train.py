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
from platform import python_version
from subprocess import DEVNULL, CalledProcessError, check_output
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from steelsight.data.detection import CLASS_TO_ID, NEUDETDetectionDataset
from steelsight.detection.engine import collate_detection, train_batch
from steelsight.detection.evaluation import evaluate
from steelsight.detection.model import (
    ARCHITECTURE,
    MAX_TRAINABLE_BACKBONE_STAGES,
    TRAINABLE_BACKBONE_LAYERS,
    WEIGHTS,
    build_detector,
)
from steelsight.detection.reporting import EpochResult, plot_history, save_best_checkpoint, write_history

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


def _validate_config(config: TrainingConfig) -> None:
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive integers")
    if not isfinite(config.learning_rate) or config.learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    if not 0 <= config.seed < 2**32:
        raise ValueError("Seed must be between 0 and 4294967295")
    if config.device not in ("cuda", "cpu"):
        raise ValueError("Device must be cuda or cpu")
    if not 0 <= config.trainable_backbone_stages <= MAX_TRAINABLE_BACKBONE_STAGES:
        raise ValueError(f"Trainable backbone stages must be between 0 and {MAX_TRAINABLE_BACKBONE_STAGES}")
    raw_dir = config.dataset_dir.resolve()
    if any(path.resolve().is_relative_to(raw_dir) for path in (config.output_dir, config.weights_cache)):
        raise ValueError("Run artifacts and the weights cache must be outside the raw dataset")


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


def run_training(config: TrainingConfig) -> list[EpochResult]:
    """Run the configured epochs using train for updates and validation for selection."""
    _validate_config(config)
    _seed_run(config.seed)
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    device = torch.device("cuda:0" if config.device == "cuda" else "cpu")
    epochs = 1 if config.dry_run else config.epochs
    limit = DRY_RUN_BATCHES if config.dry_run else None
    metadata = _run_metadata(config, device, epochs, limit)

    train_data = NEUDETDetectionDataset(config.dataset_dir, config.manifest, split="train")
    validation_data = NEUDETDetectionDataset(config.dataset_dir, config.manifest, split="validation")
    generator = torch.Generator().manual_seed(config.seed)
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
    output = config.output_dir
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise ValueError(f"Run directory already exists: {output}. Choose a new --output-dir.") from error
    _report(output, f"Run directory: {output}")
    _report(output, f"Device: {metadata['device']} | batch size {config.batch_size} | seed {config.seed}")
    _report(output, f"Manifest: {config.manifest} | {len(train_data)} train, {len(validation_data)} validation")
    if config.dry_run:
        _report(output, f"Dry run: one epoch with up to {limit} train and {limit} validation batches")

    torch.hub.set_dir(str(config.weights_cache.resolve()))
    model = build_detector(trainable_backbone_stages=config.trainable_backbone_stages).to(device)
    backbone_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("backbone.body.") and parameter.requires_grad
    )
    metadata["trainable_backbone_parameters"] = backbone_parameters
    _report(output, f"Trainable MobileNet stages: {config.trainable_backbone_stages} ({backbone_parameters:,} parameters)")
    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad), lr=config.learning_rate
    )
    history: list[EpochResult] = []
    best_score = -1.0
    for epoch in range(1, epochs + 1):
        _report(output, f"Starting epoch {epoch}/{epochs}")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        model.train()
        train_loss = 0.0
        train_batches = 0
        for batch in islice(train_loader, limit):
            _, loss = train_batch(model, optimizer, batch, device)
            train_loss += float(loss.item())
            train_batches += 1
        optimizer.zero_grad(set_to_none=True)
        metrics = evaluate(model, islice(validation_loader, limit), device)

        allocated = reserved = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            allocated = torch.cuda.max_memory_allocated(device) / BYTES_PER_MIB
            reserved = torch.cuda.max_memory_reserved(device) / BYTES_PER_MIB
        result = EpochResult(
            epoch=epoch,
            train_batches=train_batches,
            validation_images=metrics.images,
            train_loss=train_loss / train_batches,
            val_map_50=metrics.map_50,
            val_map_50_95=metrics.map_50_95,
            duration_seconds=perf_counter() - started,
            peak_gpu_allocated_mib=allocated,
            peak_gpu_reserved_mib=reserved,
        )
        history.append(result)
        memory = "CPU run"
        if allocated is not None and reserved is not None:
            memory = f"{allocated:.2f} MiB allocated / {reserved:.2f} MiB reserved"
        _report(
            output,
            f"Epoch {epoch}/{epochs} | loss {result.train_loss:.6f} | val mAP@0.5 {result.val_map_50:.6f}"
            f" | val mAP@0.5:0.95 {result.val_map_50_95:.6f} | {result.duration_seconds:.2f} s"
            f" | peak GPU memory {memory} | {train_batches} train batches, {metrics.images} validation images",
        )
        if result.val_map_50_95 > best_score:
            save_best_checkpoint(output / "best.pt", model, optimizer, result, metadata)
            best_score = result.val_map_50_95
            _report(output, f"Saved best.pt (epoch {epoch}, val mAP@0.5:0.95 {best_score:.6f})")
        write_history(output / "history.csv", history)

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
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=1, help="Images per train or validation batch")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="SGD learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Compute device")
    parser.add_argument("--dry-run", action="store_true", help="Run one epoch with at most two batches per split")
    parser.add_argument(
        "--trainable-backbone-stages", type=int, choices=range(MAX_TRAINABLE_BACKBONE_STAGES + 1),
        default=TRAINABLE_BACKBONE_LAYERS, help="Number of final MobileNet feature stages to train",
    )
    args = parser.parse_args(argv)
    if args.output_dir is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        mode = "dry" if args.dry_run else "baseline"
        if args.trainable_backbone_stages == TRAINABLE_BACKBONE_LAYERS:
            args.output_dir = Path("artifacts/runs") / f"neudet-{mode}-{timestamp}"
        else:
            mode = "dry" if args.dry_run else "train"
            args.output_dir = Path("artifacts/experiments") / (
                f"neudet-backbone-{args.trainable_backbone_stages}-{mode}-{timestamp}"
            )

    try:
        run_training(TrainingConfig(**vars(args)))
    except torch.cuda.OutOfMemoryError as error:
        print(f"CUDA out of memory at batch size {args.batch_size}: {error}", file=sys.stderr)
        return 1
    except PackageNotFoundError:
        print("Install the detection and train extras in the active environment.", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(f"SteelSight training failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
