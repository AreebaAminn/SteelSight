"""Measure CPU application startup and request resources using synthetic images only."""

import argparse
import json
import platform
import subprocess
from hashlib import file_digest
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from statistics import mean, median
from threading import Event, Thread
from time import perf_counter
from typing import Any, Self

import numpy as np
import psutil
import torch
from fastapi.testclient import TestClient
from PIL import Image

from steelsight.web.app import create_app
from steelsight.web.config import WebSettings
from steelsight.web.predictor import InspectionService, load_service

MIB = 1024 ** 2


class MemorySampler:
    """Sample process resident memory, including the application client and worker."""

    def __init__(self, process: psutil.Process) -> None:
        self.process = process
        self.stop = Event()
        self.before = process.memory_info().rss
        self.peak = self.before
        self.after = self.before
        self.thread = Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.wait(0.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()
        self.after = self.process.memory_info().rss
        self.peak = max(self.peak, self.after)

    def report(self) -> dict[str, float]:
        return {
            "rss_before_mib": self.before / MIB,
            "peak_sampled_rss_mib": self.peak / MIB,
            "rss_after_mib": self.after / MIB,
            "peak_rss_increase_mib": (self.peak - self.before) / MIB,
        }


def synthetic_jpeg(width: int, height: int) -> bytes:
    """Produce a deterministic, high-texture JPEG without any dataset access."""
    pixels = np.random.default_rng(42).integers(0, 256, (height, width, 3), dtype=np.uint8)
    with Image.fromarray(pixels) as image, BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()


def measure_request(client: TestClient, process: psutil.Process, data: bytes) -> dict[str, Any]:
    with MemorySampler(process) as memory:
        started = perf_counter()
        response = client.post("/api/predict", content=data, headers={"Content-Type": "image/jpeg"})
        response.raise_for_status()
        body = response.json()
        elapsed = (perf_counter() - started) * 1000
        report = {
            "width": body["width"], "height": body["height"],
            "request_bytes": len(data), "response_bytes": len(response.content),
            "application_ms": elapsed, "detector_ms": body["inference_ms"],
            "detections": body["detection_count"], "threshold": body["confidence_threshold"],
        }
    return {**report, **memory.report()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh JSON file")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if not 1 <= args.threads <= 16:
        parser.error("Threads must be between 1 and 16")
    root = Path.cwd()
    torch.set_num_threads(args.threads)
    process = psutil.Process()
    initialization_seconds = 0.0

    def factory() -> InspectionService:
        nonlocal initialization_seconds
        started = perf_counter()
        service = load_service(root, "cpu")
        initialization_seconds = perf_counter() - started
        return service

    settings = WebSettings.from_environment({
        "STEELSIGHT_ENV": "production", "STEELSIGHT_DEVICE": "cpu",
        "STEELSIGHT_ROOT": str(root), "STEELSIGHT_ALLOWED_HOSTS": "testserver",
        "STEELSIGHT_PREDICTIONS_PER_MINUTE": "60",
    })
    app = create_app(factory, settings=settings)
    # TestClient includes startup, request handling, JSON serialization and
    # client-side response parsing without a network or an actual dataset.
    startup = MemorySampler(process)
    with startup:
        start = perf_counter()
        client_context = TestClient(app)
        client = client_context.__enter__()
        startup_seconds = perf_counter() - start
    try:
        health = client.get("/api/health").json()
        ready = client.get("/api/ready")
        ready.raise_for_status()
        assert health["status"] == "ready" and health["device"] == "cpu"
        identity = client.get("/api/model").json()["model"]
        small = synthetic_jpeg(200, 200)
        cold = measure_request(client, process, small)
        batches = []
        for width, height, repeats in ((200, 200, 5), (4000, 2000, 3)):
            data = synthetic_jpeg(width, height)
            rows = [measure_request(client, process, data) for _ in range(repeats)]
            batches.append({
                "width": width, "height": height, "repetitions": repeats, "requests": rows,
                "mean_detector_ms": mean(row["detector_ms"] for row in rows),
                "median_detector_ms": median(row["detector_ms"] for row in rows),
                "mean_application_ms": mean(row["application_ms"] for row in rows),
                "median_application_ms": median(row["application_ms"] for row in rows),
                "max_sampled_rss_mib": max(row["peak_sampled_rss_mib"] for row in rows),
                "max_request_rss_increase_mib": max(row["peak_rss_increase_mib"] for row in rows),
            })
    finally:
        client_context.__exit__(None, None, None)
    with (root / "docs/release-candidate.json").open("rb") as specification:
        specification_hash = file_digest(specification, "sha256").hexdigest()
    memory_info = process.memory_info()
    # Windows exposes the process lifetime peak working set. On other hosts,
    # the sampled phase peaks remain available.
    high_water = getattr(memory_info, "peak_wset", None)
    report = {
        "model": identity, "specification_sha256": specification_hash,
        "hardware": {
            "platform": platform.platform(), "processor": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(),
            "total_ram_mib": psutil.virtual_memory().total / MIB,
        },
        "versions": {name: version(name) for name in (
            "torch", "torchvision", "numpy", "pillow", "fastapi", "starlette", "pydantic", "uvicorn", "httpx", "psutil",
        )},
        "python_version": platform.python_version(), "device": "cpu",
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "sampling_interval_ms": 10, "synthetic_seed": 42, "jpeg_quality": 85,
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip()),
        "model_initialization_seconds": initialization_seconds,
        "asgi_startup_seconds": startup_seconds, "startup_memory": startup.report(),
        "health": health, "readiness_http_status": ready.status_code,
        "cold_request": cold, "steady_requests": batches,
        "lifetime_peak_working_set_mib": None if high_water is None else high_water / MIB,
        "scope": "Synthetic JPEGs; in-process TestClient; no network or dataset; RSS includes test client.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2, allow_nan=False)
        target.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
