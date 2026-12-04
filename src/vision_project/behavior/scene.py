"""What the rules see: every tracked object, with its recent motion in real units."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ..calibration import Calibration
from ..config import BehaviorConfig, Kind

HISTORY_S = 2.0
SPEED_WINDOW_S = 0.5


class Sample(NamedTuple):
    t: float
    x: float  # centre of the box
    foot: float  # bottom of the box: where the object touches the ground
    width: float
    height: float
    full: float  # height of the whole object, even when the frame cuts it
    cut: bool  # it is entering or leaving by a side: its centre is not reliable


@dataclass
class TrackState:
    id: int
    cls: int
    kind: Kind
    height_m: float
    samples: deque[Sample] = field(default_factory=deque)
    first_seen: float = 0.0
    speed_mps: float = 0.0  # used by the rules
    shown_mps: float = 0.0  # same, unless metres per pixel was set by hand
    velocity: tuple[float, float] = (0.0, 0.0)  # pixels per second
    status: str = "unknown"
    anchor: Sample | None = None  # where the object settled
    fallen: bool = False
    attended_at: float = 0.0  # bags: last time someone was close
    fast_since: float | None = None

    @property
    def last(self) -> Sample:
        return self.samples[-1]

    @property
    def pixels_per_metre(self) -> float:
        """Local scale, from the typical height of this kind of object."""
        heights = [s.full for s in self.samples]
        return max(float(np.median(heights)), 1.0) / self.height_m

    def distance_m(self, other: TrackState) -> float:
        scale = (self.pixels_per_metre + other.pixels_per_metre) / 2
        return math.hypot(self.last.x - other.last.x, self.last.foot - other.last.foot) / scale

    def settled_for(self, t: float) -> float:
        return t - self.anchor.t if self.anchor else 0.0

    def observe(self, sample: Sample, cal: Calibration, cfg: BehaviorConfig) -> None:
        self.samples.append(sample)
        while sample.t - self.samples[0].t > HISTORY_S:
            self.samples.popleft()
        self._measure_speed(cal)
        self._update_status(cfg)
        radius = cfg.loitering_radius_m * self.pixels_per_metre
        if (
            self.anchor is None
            or math.hypot(sample.x - self.anchor.x, sample.foot - self.anchor.foot) > radius
        ):
            self.anchor = sample

    def _measure_speed(self, cal: Calibration) -> None:
        usable = [s for s in self.samples if not s.cut]
        recent = [s for s in usable if self.last.t - s.t <= SPEED_WINDOW_S]
        if len(recent) < 2 and not self.last.cut:
            recent = usable[-2:]  # very low frame rate
        if len(recent) < 2:
            return
        t = np.array([s.t for s in recent])
        points = np.array([(s.x, s.foot) for s in recent])
        # The centre is steadier than the feet, so it is used whenever no ground plane is known.
        centres = np.array([(s.x, s.foot - s.height / 2) for s in recent])
        pixel = _slope(t, centres)
        self.velocity = (float(pixel[0]), float(pixel[1]))
        pixel_speed = float(np.hypot(*pixel))
        if cal.matrix is not None:
            self.speed_mps = float(np.hypot(*_slope(t, cal.to_ground(points))))
        else:
            self.speed_mps = pixel_speed / self.pixels_per_metre
        manual = cal.mode == "meter_per_pixel" and cal.meter_per_pixel
        self.shown_mps = pixel_speed * manual if manual else self.speed_mps

    def _update_status(self, cfg: BehaviorConfig) -> None:
        if len(self.samples) < 2:
            return
        fast = cfg.fast_vehicle_mps if self.kind == "vehicle" else cfg.fast_person_mps
        if self.speed_mps < cfg.stationary_mps:
            self.status = "stationary"
        elif self.speed_mps < cfg.slow_mps:
            self.status = "slow"
        else:
            self.status = "normal" if self.speed_mps < fast else "fast"


def _slope(t: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Least-squares speed: much less sensitive to box jitter than summing every step."""
    dt = t - t.mean()
    return dt @ (values - values.mean(axis=0)) / max(float(dt @ dt), 1e-9)


@dataclass
class Scene:
    t: float
    tracks: list[TrackState]

    def of_kind(self, kind: Kind) -> list[TrackState]:
        return [track for track in self.tracks if track.kind == kind]
