from __future__ import annotations

from typing import Protocol

import numpy as np

NO_DETECTIONS = np.empty((0, 6), dtype=np.float32)


class Detector(Protocol):
    name: str

    def detect(self, image: np.ndarray, confidence: float) -> np.ndarray:
        """Return an (N, 6) array of x1, y1, x2, y2, score, class, in image pixels."""
        ...
