"""Write baseline checkpoints, history, and plots to a run directory."""

import csv
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.optim import Optimizer
from torchvision.models.detection import FasterRCNN


@dataclass(frozen=True)
class EpochResult:
    """Training and validation measurements for one completed epoch."""

    epoch: int
    train_batches: int
    validation_images: int
    train_loss: float
    val_map_50: float
    val_map_50_95: float
    duration_seconds: float
    peak_gpu_allocated_mib: float | None
    peak_gpu_reserved_mib: float | None
    learning_rate: float | None = None
    next_learning_rate: float | None = None
    training_duration_seconds: float | None = None
    train_weighted_loss: float | None = None


@contextmanager
def _atomic_output(path: Path) -> Iterator[Path]:
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(
    path: Path, model: FasterRCNN, optimizer: Optimizer, result: EpochResult,
    metadata: dict[str, object], training_state: dict[str, object],
) -> None:
    """Atomically save a complete epoch checkpoint, including continuation state."""
    checkpoint = {
        "format_version": 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": result.epoch,
        "selection_metric": "val_map_50_95",
        "best_score": result.val_map_50_95,
        "epoch_metrics": asdict(result),
        "metadata": metadata,
        "training_state": training_state,
    }
    with _atomic_output(path) as temporary:
        torch.save(checkpoint, temporary)


def write_history(path: Path, history: Sequence[EpochResult]) -> None:
    """Save one CSV row per completed epoch."""
    with _atomic_output(path) as temporary, temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[field.name for field in fields(EpochResult)])
        writer.writeheader()
        writer.writerows(asdict(result) for result in history)


def plot_history(path: Path, history: Sequence[EpochResult]) -> None:
    """Save the loss and validation mAP curves in a two-panel PNG."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    epochs = [result.epoch for result in history]
    figure = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(figure)
    loss_axis, metric_axis = figure.subplots(2, 1, sharex=True)
    losses = [result.train_loss for result in history]
    weighted = [result.train_weighted_loss if result.train_weighted_loss is not None else result.train_loss for result in history]
    loss_axis.plot(epochs, losses, color="#356399", marker="o", label="Unweighted total")
    if losses != weighted:
        loss_axis.plot(epochs, weighted, color="#b54272", linestyle="--", marker="x", label="Weighted total")
        loss_axis.legend()
    loss_axis.set_ylabel("Mean training loss")
    metric_axis.plot(
        epochs, [result.val_map_50 for result in history], marker="o", markerfacecolor="none",
        markersize=7, label="mAP@0.5",
    )
    metric_axis.plot(
        epochs, [result.val_map_50_95 for result in history], marker="x", linestyle="--",
        markersize=5, label="mAP@0.5:0.95",
    )
    metric_axis.set(xlabel="Epoch", ylabel="Validation mAP", ylim=(-0.025, 1.025))
    if len(epochs) == 1:
        metric_axis.set_xlim(epochs[0] - 0.5, epochs[0] + 0.5)
        metric_axis.set_xticks(epochs)
    else:
        metric_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    metric_axis.legend()
    for axis in (loss_axis, metric_axis):
        axis.grid(axis="y", alpha=0.25)
    with _atomic_output(path) as temporary:
        figure.savefig(temporary, dpi=150)
