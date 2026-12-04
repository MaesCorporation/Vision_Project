"""The detectors: PyTorch through ultralytics, or the exported network run directly."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .base import NO_DETECTIONS
from .letterbox import letterbox, to_blob, to_image_boxes


class TorchDetector:
    def __init__(self, weights: Path, imgsz: int, classes: list[int], half: bool) -> None:
        import torch
        from ultralytics import YOLO

        self._model = YOLO(str(weights))
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self.name = f"torch ({self._device})"
        self._options: dict[str, Any] = {
            "imgsz": imgsz,
            "classes": classes,
            "device": self._device,
            "verbose": False,
        }
        if half and self._device == "cuda":
            self._options["quantize"] = 16

    def detect(self, image: np.ndarray, confidence: float) -> np.ndarray:
        result: Any = next(iter(self._model.predict(image, conf=confidence, **self._options)))
        return NO_DETECTIONS if result.boxes is None else result.boxes.data.cpu().numpy()


class _ExportedDetector:
    """Runs a YOLO26 export, whose output needs no NMS: 300 rows of box, score, class."""

    name = "exported"

    def __init__(self, size: tuple[int, int], classes: list[int]) -> None:
        self._size = size
        self._classes = np.array(classes)

    def _infer(self, blob: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def detect(self, image: np.ndarray, confidence: float) -> np.ndarray:
        padded, scale, left, top = letterbox(image, self._size)
        rows = self._infer(to_blob(padded))[0]
        if rows.shape[-1] != 6:
            raise RuntimeError("This model has no NMS-free output; use the torch backend")
        rows = rows[(rows[:, 4] >= confidence) & np.isin(rows[:, 5], self._classes)]
        return to_image_boxes(rows, scale, left, top, image.shape)


class OnnxDetector(_ExportedDetector):
    def __init__(
        self, model: Path, size: tuple[int, int], classes: list[int], provider: str
    ) -> None:
        import onnxruntime as ort

        super().__init__(size, classes)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        if provider == "DmlExecutionProvider":  # both are required by DirectML
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(str(model), options, providers=[provider])
        if self._session.get_providers()[0] != provider:
            raise RuntimeError(f"{provider} is not usable on this machine")
        self._input = self._session.get_inputs()[0].name
        self.name = f"onnxruntime ({provider.removesuffix('ExecutionProvider')})"

    def _infer(self, blob: np.ndarray) -> np.ndarray:
        return np.asarray(self._session.run(None, {self._input: blob})[0])


class OpenVinoDetector(_ExportedDetector):
    def __init__(self, model: Path, size: tuple[int, int], classes: list[int]) -> None:
        import openvino as ov

        super().__init__(size, classes)
        self._compiled = ov.Core().compile_model(str(model), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        self.name = "openvino (CPU)"

    def _infer(self, blob: np.ndarray) -> np.ndarray:
        return self._compiled(blob)[0]
