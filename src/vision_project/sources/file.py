from __future__ import annotations

from pathlib import Path

import cv2

from .base import SourceError, VideoSource


def open_file(path: str) -> VideoSource:
    if not Path(path).is_file():
        raise SourceError(f"File not found: {path}")
    return VideoSource(lambda: cv2.VideoCapture(path), Path(path).name, live=False)
