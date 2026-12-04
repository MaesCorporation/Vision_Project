"""Video export that always lasts as long as the original."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SIZES = {"480p": (854, 480), "720p": (1280, 720), "1080p": (1920, 1080)}


class Recorder:
    """Writes at a constant rate, repeating or dropping frames to follow their timestamps."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        self.path = path
        self._fps = fps
        self._size = size
        self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Cannot write {path}")
        self._start: float | None = None
        self._written = 0
        self._previous: np.ndarray | None = None

    def write(self, t: float, image: np.ndarray) -> None:
        if self._start is None:
            self._start = t
        image = fit(image, self._size)
        due = round((t - self._start) * self._fps)
        while self._previous is not None and self._written < due:
            self._writer.write(self._previous)
            self._written += 1
        self._previous = image

    def close(self) -> None:
        if self._previous is not None:
            self._writer.write(self._previous)
            self._previous = None
        self._writer.release()


def output_dims(name: str, width: int, height: int) -> tuple[int, int]:
    """Output size. Most codecs refuse odd dimensions."""
    w, h = SIZES.get(name, (width, height))
    return w // 2 * 2, h // 2 * 2


def fit(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize without stretching: black bars fill what is left."""
    w, h = size
    if image.shape[1::-1] == size:
        return image
    scale = min(w / image.shape[1], h / image.shape[0])
    new_w, new_h = round(image.shape[1] * scale), round(image.shape[0] * scale)
    canvas = np.zeros((h, w, 3), np.uint8)
    left, top = (w - new_w) // 2, (h - new_h) // 2
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(image, (new_w, new_h))
    return canvas
