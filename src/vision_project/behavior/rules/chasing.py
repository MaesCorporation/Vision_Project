"""One person runs after another: same direction, one behind the other."""

from __future__ import annotations

import math
from itertools import combinations

from ...config import BehaviorConfig
from ..scene import Scene, TrackState

SAME_DIRECTION = math.cos(math.radians(30))
ONE_BEHIND = math.cos(math.radians(45))


def detect(scene: Scene, cfg: BehaviorConfig) -> set[int]:
    fast = [p for p in scene.of_kind("person") if p.speed_mps >= cfg.chasing_mps]
    found: set[int] = set()
    for a, b in combinations(fast, 2):
        if cfg.chasing_min_m <= a.distance_m(b) <= cfg.chasing_max_m and _follows(a, b):
            found |= {a.id, b.id}
    return found


def _follows(a: TrackState, b: TrackState) -> bool:
    gap = (b.last.x - a.last.x, b.last.foot - a.last.foot)
    return (
        _cosine(a.velocity, b.velocity) >= SAME_DIRECTION
        and abs(_cosine(a.velocity, gap)) >= ONE_BEHIND
    )


def _cosine(u: tuple[float, float], v: tuple[float, float]) -> float:
    norm = math.hypot(*u) * math.hypot(*v)
    return (u[0] * v[0] + u[1] * v[1]) / norm if norm else 0.0
