"""Turns pixels into metres."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import CalibrationConfig


class Calibration:
    """Ground speed from a homography, from metres per pixel, or from the size of the object."""

    def __init__(self, config: CalibrationConfig, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.meter_per_pixel = config.meter_per_pixel
        self.matrix: np.ndarray | None = None
        if config.image_points:
            size = np.array([width, height], np.float32)
            image = np.array(config.image_points, np.float32) * size
            world = np.array(config.world_points, np.float32)
            if abs(cv2.contourArea(image)) < 1 or abs(cv2.contourArea(world)) < 1e-6:
                raise ValueError("Calibration points must form a four-sided area, in order")
            self.matrix = cv2.getPerspectiveTransform(image, world)

    @property
    def mode(self) -> str:
        if self.matrix is not None:
            return "homography"
        return "meter_per_pixel" if self.meter_per_pixel else "object_height"

    def to_ground(self, points: np.ndarray) -> np.ndarray:
        """Map (N, 2) pixel positions on the ground to metres."""
        assert self.matrix is not None
        mapped = np.c_[points, np.ones(len(points))] @ self.matrix.T
        return mapped[:, :2] / mapped[:, 2:]
