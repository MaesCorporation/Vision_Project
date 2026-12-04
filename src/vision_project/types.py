"""Small data types shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class Frame:
    """A decoded image and the moment it was captured, in seconds."""

    index: int
    t: float
    image: np.ndarray


@dataclass(frozen=True, slots=True)
class SourceInfo:
    label: str
    width: int
    height: int
    fps: float
    live: bool
    frame_count: int = 0
    segmented: bool = False  # live, but sent in chunks of several seconds (HLS)


@dataclass(slots=True)
class TrackedBox:
    """One tracked object in one frame. ``id`` is None when the tracker has not confirmed it."""

    id: int | None
    cls: int
    score: float
    xyxy: tuple[float, float, float, float]
