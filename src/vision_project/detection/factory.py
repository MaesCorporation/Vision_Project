"""Pick the fastest backend that really works on this machine, and fall back to the CPU."""

from __future__ import annotations

import importlib.util
import logging
import time
from pathlib import Path

import numpy as np

from ..config import AppConfig, Backend
from ..models import cache_dir
from .base import Detector
from .letterbox import network_size
from .runtimes import OnnxDetector, OpenVinoDetector, TorchDetector

log = logging.getLogger(__name__)
FAST_ENOUGH_MS = 25.0  # keeps up with 30 FPS: no need to try the other backends
PROVIDERS = {
    "onnx-directml": "DmlExecutionProvider",
    "onnx-cuda": "CUDAExecutionProvider",
    "onnx-cpu": "CPUExecutionProvider",
}


def available_backends() -> list[Backend]:
    """Installed backends, in the order to try them.

    OpenVINO comes before DirectML: other programs can hold a shared GPU for seconds at a time.
    """
    found: list[Backend] = []
    providers: list[str] = []
    if importlib.util.find_spec("onnxruntime"):
        import onnxruntime

        providers = onnxruntime.get_available_providers()
    import torch

    cuda = torch.cuda.is_available()
    if "CUDAExecutionProvider" in providers and cuda:
        found.append("onnx-cuda")
    if cuda:
        found.append("torch")
    if importlib.util.find_spec("openvino"):
        found.append("openvino")
    if "DmlExecutionProvider" in providers:
        found.append("onnx-directml")
    if "CPUExecutionProvider" in providers:
        found.append("onnx-cpu")
    if not cuda:
        found.append("torch")
    return found


def resolve_weights(weights: str) -> Path:
    """A path given by the user, or an official model kept in the cache."""
    path = Path(weights)
    return path if path.exists() or path.parent != Path() else cache_dir() / path.name


def export_onnx(weights: Path, size: tuple[int, int]) -> Path:
    """Export once per input size. Requires the ``onnx`` package."""
    target = cache_dir() / f"{weights.stem}-{size[0]}x{size[1]}.onnx"
    fresh = target.exists() and (
        not weights.exists() or weights.stat().st_mtime <= target.stat().st_mtime
    )
    if not fresh:
        from ultralytics import YOLO

        log.info("Exporting %s for %dx%d input", weights.name, size[1], size[0])
        exported = YOLO(str(weights)).export(
            format="onnx", imgsz=list(size), simplify=False, nms=False, verbose=False
        )
        Path(exported).replace(target)
    return target


def create_detector(config: AppConfig, width: int, height: int) -> Detector:
    """Build the requested backend, or the fastest one right now when set to ``auto``.

    A busy GPU can be far slower than the CPU, so speed is measured, not assumed.
    """
    wanted = config.model.backend
    candidates: list[Backend] = available_backends() if wanted == "auto" else [wanted]
    if "torch" not in candidates:
        candidates.append("torch")
    best: tuple[float, Detector] | None = None
    for backend in candidates:
        if best and backend == "torch":
            break  # the slowest one on a CPU: only a last resort
        try:
            detector = _build(backend, config, width, height)
            speed = _milliseconds(detector, np.zeros((height, width, 3), np.uint8))
        except Exception as error:
            if best is None and backend == candidates[-1]:
                raise
            log.warning("Backend %s unavailable: %s", backend, error)
            continue
        if best is None or speed < best[0]:
            best = speed, detector
        if wanted != "auto" or speed <= FAST_ENOUGH_MS:
            break
    if best is None:
        raise RuntimeError("No detection backend available")
    log.info("Detector: %s, %.0f ms per frame", best[1].name, best[0])
    return best[1]


def _milliseconds(detector: Detector, image: np.ndarray) -> float:
    detector.detect(image, 0.5)  # the first run includes the warm-up
    runs = []
    for _ in range(10):
        start = time.perf_counter()
        detector.detect(image, 0.5)
        runs.append((time.perf_counter() - start) * 1000)
    return min(runs)  # the others were slowed down by something else


def _build(backend: Backend, config: AppConfig, width: int, height: int) -> Detector:
    weights = resolve_weights(config.model.weights)
    classes = sorted(config.classes)
    if backend == "torch":
        return TorchDetector(weights, config.model.imgsz, classes, config.model.half)
    size = network_size(width, height, config.model.imgsz)
    model = export_onnx(weights, size)
    if backend == "openvino":
        return OpenVinoDetector(model, size, classes)
    return OnnxDetector(model, size, classes, PROVIDERS[backend])
