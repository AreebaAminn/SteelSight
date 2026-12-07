"""Run exactly one Faster R-CNN optimizer step on a NEU-DET training image using CUDA."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
import torchvision
from torch import Tensor
from torchvision.models.detection import FasterRCNN

from steelsight.data.detection import DetectionTarget, NEUDETTrainingDataset
from steelsight.detection.engine import train_batch
from steelsight.detection.model import TRAINABLE_BACKBONE_LAYERS, WEIGHTS, build_detector

SEED = 42
LEARNING_RATE = 0.001
BYTES_PER_MIB = 1024**2


def _train_one_image(
    model: FasterRCNN, image: Tensor, target: DetectionTarget, device: torch.device
) -> tuple[dict[str, float], float]:
    model.train()
    optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=LEARNING_RATE,
    )
    losses, total = train_batch(model, optimizer, ([image], [target]), device)
    return {name: float(loss.item()) for name, loss in losses.items()}, float(total.item())


def main(argv: Sequence[str] | None = None) -> int:
    """Load one sample, run one CUDA step, and print losses and peak memory."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=Path("data/raw/NEU-DET"), help="NEU-DET dataset root"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/NEU-DET/splits/seed-42.json"),
        help="Existing split manifest",
    )
    parser.add_argument("--sample-index", type=int, default=0, help="Index in splits.train")
    parser.add_argument(
        "--weights-cache", type=Path, default=Path("artifacts/torch/hub"), help="Torch Hub cache"
    )
    args = parser.parse_args(argv)

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment")
        device = torch.device("cuda:0")
        dataset = NEUDETTrainingDataset(args.dataset_dir, args.manifest)
        if not 0 <= args.sample_index < len(dataset):
            raise ValueError(f"sample index must be between 0 and {len(dataset) - 1}")
        image, target = dataset[args.sample_index]

        print(f"PyTorch {torch.__version__} | TorchVision {torchvision.__version__}")
        print(f"CUDA device: {torch.cuda.get_device_name(device)}")
        print(f"Training manifest: {args.manifest}")
        print(f"Training image: {dataset.filenames[args.sample_index]} ({len(target['boxes'])} boxes)")
        print(f"Seed {SEED} | batch size 1 | SGD learning rate {LEARNING_RATE} | FP32")
        print(
            f"Weights: {WEIGHTS.name} | trainable MobileNet stages: {TRAINABLE_BACKBONE_LAYERS}",
            flush=True,
        )

        torch.manual_seed(SEED)
        torch.hub.set_dir(str(args.weights_cache.resolve()))
        model = build_detector()

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        model.to(device)
        losses, total = _train_one_image(model, image, target, device)
        torch.cuda.synchronize(device)
        allocated = torch.cuda.max_memory_allocated(device) / BYTES_PER_MIB
        reserved = torch.cuda.max_memory_reserved(device) / BYTES_PER_MIB
    except torch.cuda.OutOfMemoryError as error:
        print(f"CUDA out of memory during the single-image step: {error}", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Detection smoke test failed: {error}", file=sys.stderr)
        return 1

    print("\nLosses from one training step")
    for name, loss in losses.items():
        print(f"  {name}: {loss:.6f}")
    print(f"  total: {total:.6f}")
    print(f"Peak CUDA memory allocated by PyTorch: {allocated:.2f} MiB")
    print(f"Peak CUDA memory reserved by PyTorch: {reserved:.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
