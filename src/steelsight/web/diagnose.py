"""Inspect the frozen detector's native predictions for a local upload."""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
from torchvision.transforms.functional import pil_to_tensor  # type: ignore[import-untyped]

from steelsight.web.images import MAX_UPLOAD_BYTES, decode_upload
from steelsight.web.predictor import (
    InspectionService,
    load_service,
    serialize_predictions,
)
from steelsight.web.schemas import ID_TO_CLASS


def diagnose_image(service: InspectionService, data: bytes) -> str:
    """Run one native forward pass and report both frozen score boundaries."""
    # Match InspectionService.predict: EXIF-corrected RGB and float32 CHW in [0, 1].
    with decode_upload(data) as image:
        width, height = image.size
        pixels = pil_to_tensor(image).to(dtype=torch.float32).div_(255)
        with torch.inference_mode():
            raw, = service.model([pixels.to(service.device)])
            prediction = {name: value.cpu() for name, value in raw.items()}

    # Reuse production validation and its inclusive application cutoff.
    retained = serialize_predictions(prediction, service.info)
    scores, labels = prediction["scores"], prediction["labels"]
    top = scores.argsort(descending=True, stable=True)[:10]
    transform = service.model.transform
    info = service.info
    lines = [
        f"Frozen model: {info.model.name}, epoch {info.model.epoch} ({service.device})",
        f"Input dimensions (displayed width x height): {width} x {height} px",
        f"Model resize: min_size={tuple(transform.min_size)}, max_size={transform.max_size} px",
        f"Native NMS IoU: {info.native_nms_iou:.2f}; detection cap: {info.detection_cap}",
        f"Total native predictions (score > {info.native_score_floor:.2f}): {len(scores)}",
        "Top 10 native predictions (before application cutoff):",
    ]
    for rank, index in enumerate(top.tolist(), start=1):
        lines.append(f"  {rank:2d}. {ID_TO_CLASS[int(labels[index])]}: {scores[index].item():.8f}")
    if not len(top):
        lines.append("  No native predictions.")
    lines.append(f"Remaining at application cutoff (score >= {info.confidence_threshold:.2f}): {len(retained)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Local JPEG or PNG upload outside the project dataset directory")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default=os.environ.get("STEELSIGHT_DEVICE", "auto"))
    args = parser.parse_args(argv)
    root = Path(os.environ.get("STEELSIGHT_ROOT", str(Path.cwd()))).resolve()
    try:
        image_path = args.image.resolve()
        if image_path.is_relative_to((root / "data").resolve()):
            raise ValueError("Use a local upload outside the project dataset directory.")
        with image_path.open("rb") as image_file:
            data = image_file.read(MAX_UPLOAD_BYTES + 1)
        service = load_service(root, args.device)
        print(diagnose_image(service, data))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Diagnostic failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
