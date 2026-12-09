"""Train a SteelSight YOLO26n recipe or check it on six images per split."""

import argparse
import json
import sys
from collections.abc import Sequence
from hashlib import file_digest
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter
from typing import Any

import torch

from steelsight.detection.train import _git_metadata
from steelsight.yolo.data import CLASS_NAMES, DATASET, MANIFEST, MANIFEST_SHA256, SPLIT_COUNTS, export_dataset
from steelsight.yolo.runtime import WEIGHTS, WEIGHTS_SHA256, WEIGHTS_URL, device_info, load_yolo

AUGMENTATION = dict.fromkeys((
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "flipud", "fliplr",
    "bgr", "mosaic", "mixup", "cutmix", "copy_paste", "multi_scale",
), 0.0)
BASELINE = "baseline"
COSINE_40 = "cosine-40"


def training_settings(recipe: str, *, size: int, epochs: int | None = None) -> dict[str, Any]:
    """Resolve fresh Ultralytics settings for one full training run."""
    if recipe not in (BASELINE, COSINE_40):
        raise ValueError(f"Unknown YOLO training recipe: {recipe}")
    epochs = (40 if recipe == COSINE_40 else 10) if epochs is None else epochs
    if recipe == COSINE_40 and (size, epochs) != (320, 40):
        raise ValueError("The cosine-40 recipe uses 320-pixel inputs and 40 epochs")
    if size < 32 or size % 32 or epochs < 1:
        raise ValueError("Use a positive epoch count and an image size that is a positive multiple of 32")
    settings = {
        "imgsz": size, "epochs": epochs, "batch": 1, "workers": 0, "seed": 42, "deterministic": True,
        "optimizer": "SGD", "lr0": 0.001, "lrf": 1.0, "warmup_epochs": 0.0, "nbs": 1, "patience": 0,
        "momentum": 0.937, "weight_decay": 0.0005, "amp": False, "pretrained": True, "cls_remap": False,
        "fraction": 1.0, "cos_lr": False, "freeze": 0, "resume": False,
        "rect": False, "cache": False, "close_mosaic": 0, "augmentations": [], "val": True, "split": "val",
        "plots": False, "save": True, **AUGMENTATION,
    }
    if recipe == COSINE_40:
        settings.update(
            cos_lr=True, lrf=0.1, warmup_epochs=1.0, warmup_bias_lr=0.0,
            fliplr=0.5, translate=0.05, scale=0.10, hsv_v=0.05, plots=True,
        )
    return settings


def train_yolo(
    dataset: Path, manifest: Path, weights: Path, output: Path,
    *, size: int, epochs: int | None, device: torch.device, smoke: bool, recipe: str = BASELINE,
) -> Path:
    """Build the export, train the configured run, and save auditable metadata."""
    settings = training_settings(recipe, size=size, epochs=epochs)
    planned_epochs = settings["epochs"]
    if smoke:
        # Ultralytics leaves the final epoch outside warmup even for very short runs.
        settings["epochs"] = 2 if recipe == COSINE_40 else 1
    requested_epochs = settings["epochs"]
    if output.exists() or output.resolve().is_relative_to(dataset.resolve()):
        raise ValueError("Choose a new run directory outside the raw dataset")
    if weights.name != WEIGHTS.name:
        raise ValueError("Training requires the official local yolo26n.pt pretrained checkpoint")
    with weights.open("rb") as file:
        pretrained_sha = file_digest(file, "sha256").hexdigest()
    if recipe == COSINE_40 and pretrained_sha != WEIGHTS_SHA256:
        raise ValueError("cosine-40 requires the original COCO-pretrained yolo26n.pt release SHA-256")
    model = load_yolo(weights)
    environment = device_info(device)
    cuda = device.type == "cuda"
    dataset_yaml = export_dataset(dataset, manifest, output / "dataset", smoke=smoke)

    training_model: dict[str, int] = {}

    def record_training_setup(trainer: Any) -> None:
        train_count = len(trainer.train_loader.dataset)
        validation_count = len(trainer.test_loader.dataset)
        expected = (len(CLASS_NAMES),) * 2 if smoke else (SPLIT_COUNTS["train"], SPLIT_COUNTS["validation"])
        if (train_count, validation_count) != expected:
            raise RuntimeError("Ultralytics loaded a different number of images than the fixed export")
        parameters = list(trainer.model.parameters())
        training_model["train_images"] = train_count
        training_model["validation_images"] = validation_count
        training_model["parameters"] = sum(parameter.numel() for parameter in parameters)
        training_model["trainable_parameters"] = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)

    def record_checkpoint_epoch(trainer: Any) -> None:
        # Ultralytics strips the epoch from the final exported checkpoint.
        if trainer.fitness == trainer.best_fitness:
            training_model["framework_best_epoch"] = trainer.epoch + 1

    model.add_callback("on_train_start", record_training_setup)
    model.add_callback("on_model_save", record_checkpoint_epoch)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    model.train(
        data=str(dataset_yaml), device=0 if cuda else "cpu", project=str(output.resolve()), name="ultralytics",
        exist_ok=False, **settings,
    )
    if cuda:
        torch.cuda.synchronize(device)
    allocated = torch.cuda.max_memory_allocated(device) if cuda else None
    reserved = torch.cuda.max_memory_reserved(device) if cuda else None
    duration = perf_counter() - started
    if model.trainer.epoch + 1 != requested_epochs or model.trainer.batch_size != 1:
        raise RuntimeError("Ultralytics did not complete the configured epoch or batch-size budget")
    best = Path(model.trainer.best)
    if not best.is_file() or "framework_best_epoch" not in training_model:
        raise RuntimeError(f"Ultralytics did not produce the expected best checkpoint: {best}")
    if tuple(model.names.values()) != CLASS_NAMES:
        raise RuntimeError("The trained model's class order differs from the NEU-DET manifest mapping")
    with best.open("rb") as file:
        best_sha = file_digest(file, "sha256").hexdigest()
    (output / "training.json").write_text(json.dumps({
        "model": "YOLO26n", "scope": "bounded_smoke" if smoke else "full_training",
        "recipe": recipe, "planned_epochs": planned_epochs,
        "pretrained": {"file": str(weights.resolve()), "sha256": pretrained_sha, "release_url": WEIGHTS_URL},
        "checkpoint": {"path": str(best.relative_to(output.resolve())), "bytes": best.stat().st_size, "sha256": best_sha},
        "manifest_sha256": MANIFEST_SHA256, "dataset_dir": str(dataset.resolve()), "class_names": CLASS_NAMES,
        "training_settings": settings, "training_wall_seconds": duration, "environment": environment,
        "framework_validation_metrics": model.ckpt["train_metrics"],
        "peak_gpu_allocated_mib": None if allocated is None else allocated / 1024**2,
        "peak_gpu_reserved_mib": None if reserved is None else reserved / 1024**2,
        "git": _git_metadata(), **training_model,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return best


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--recipe", choices=(BASELINE, COSINE_40), default=BASELINE)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--epochs", type=int, help="Training budget (baseline defaults to 10, cosine-40 uses 40)")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--smoke", action="store_true", help="Six train and six validation images (one baseline or two cosine-40 epochs)",
    )
    args = parser.parse_args(argv)
    try:
        best = train_yolo(
            args.dataset_dir, args.manifest, args.weights, args.output_dir, size=args.imgsz, epochs=args.epochs,
            device=torch.device(args.device), smoke=args.smoke, recipe=args.recipe,
        )
    except (OSError, ValueError, RuntimeError, SyntaxError, ImportError, UnpicklingError, EOFError) as error:
        print(f"SteelSight YOLO training failed: {error}", file=sys.stderr)
        return 1
    print(f"Saved Ultralytics-selected checkpoint to {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
