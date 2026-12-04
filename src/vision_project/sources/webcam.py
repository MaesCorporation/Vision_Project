from __future__ import annotations

import cv2

from .base import VideoSource


def open_webcam(index: int) -> VideoSource:
    def opener() -> cv2.VideoCapture:
        cap = cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    return VideoSource(opener, f"webcam {index}", live=True)
