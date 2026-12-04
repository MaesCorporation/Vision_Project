"""Resize with padding, and map boxes back to the original image."""

from __future__ import annotations

import math

import cv2
import numpy as np


def network_size(width: int, height: int, imgsz: int, stride: int = 32) -> tuple[int, int]:
    """Smallest (height, width) input that keeps the aspect ratio: fewer pixels to compute."""
    scale = imgsz / max(width, height)
    return (
        math.ceil(round(height * scale) / stride) * stride,
        math.ceil(round(width * scale) / stride) * stride,
    )


def letterbox(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, int, int]:
    """Return the padded image, the scale applied, and the left and top padding."""
    h, w = image.shape[:2]
    out_h, out_w = size
    scale = min(out_h / h, out_w / w)
    new_w, new_h = round(w * scale), round(h * scale)
    left, top = (out_w - new_w) // 2, (out_h - new_h) // 2
    if (new_w, new_h) != (w, h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if (new_w, new_h) == (out_w, out_h):
        return image, scale, 0, 0
    canvas = np.full((out_h, out_w, 3), 114, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = image
    return canvas, scale, left, top


def to_blob(image: np.ndarray) -> np.ndarray:
    return cv2.dnn.blobFromImage(image, 1 / 255.0, swapRB=True)


def to_image_boxes(
    rows: np.ndarray, scale: float, left: int, top: int, shape: tuple[int, ...]
) -> np.ndarray:
    rows = rows.copy()
    rows[:, [0, 2]] = ((rows[:, [0, 2]] - left) / scale).clip(0, shape[1])
    rows[:, [1, 3]] = ((rows[:, [1, 3]] - top) / scale).clip(0, shape[0])
    return rows
