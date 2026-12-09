"""Load the pinned optional runtime and record the execution environment."""

from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from platform import python_version
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ultralytics import YOLO

ULTRALYTICS_VERSION = "8.4.231"
WEIGHTS = Path("artifacts/yolo/pretrained/yolo26n.pt")
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
WEIGHTS_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"


def load_yolo(checkpoint: Path) -> YOLO:
    """Use a trusted local YOLO26 nano detection checkpoint with the pinned API."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing local YOLO checkpoint: {checkpoint}")
    try:
        installed = version("ultralytics")
    except PackageNotFoundError as error:
        raise RuntimeError("Install the pinned YOLO extra in the separate environment described in README.md") from error
    if installed != ULTRALYTICS_VERSION:
        raise RuntimeError(f"Expected ultralytics=={ULTRALYTICS_VERSION}, found {installed}")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("artifacts/yolo/config").resolve()))
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO, settings

    settings.update({name: False for name in ("sync", "clearml", "comet", "dvc", "mlflow", "raytune", "tensorboard", "wandb")})
    model = YOLO(str(checkpoint.resolve()), task="detect")
    if model.task != "detect" or Path(model.model.yaml.get("yaml_file", "")).stem != "yolo26n":
        raise ValueError(f"Expected a YOLO26n detection checkpoint: {checkpoint}")
    return model


def device_info(device: torch.device) -> dict[str, object]:
    """Check CUDA availability and report package and hardware versions."""
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    packages = ("ultralytics", "opencv-python", "torch", "torchvision", "numpy", "Pillow", "pycocotools", "matplotlib")
    return {
        "device": torch.cuda.get_device_name(device) if cuda else str(device),
        "cuda_runtime": torch.version.cuda if cuda else None,
        "python": python_version(),
        "packages": {package: version(package) for package in packages},
    }
