"""A standing person ends up lying down within two seconds."""

from __future__ import annotations

from statistics import median

from ...config import BehaviorConfig
from ..scene import Scene, TrackState

MIN_HISTORY_S = 0.6


def detect(scene: Scene, cfg: BehaviorConfig) -> set[int]:
    people = scene.of_kind("person")
    for person in people:
        person.fallen = _is_down(person, cfg)
    return {person.id for person in people if person.fallen}


def _is_down(person: TrackState, cfg: BehaviorConfig) -> bool:
    samples = list(person.samples)
    third = max(1, len(samples) // 3)
    ratio_now = median(s.width / max(s.height, 1.0) for s in samples[-third:])
    if person.fallen:  # stays true until the person gets up
        return ratio_now > 1.0
    if samples[-1].t - samples[0].t < MIN_HISTORY_S:
        return False
    before = samples[:third]
    ratio_before = median(s.width / max(s.height, 1.0) for s in before)
    top_before = median(s.foot - s.height for s in before)
    top_now = median(s.foot - s.height for s in samples[-third:])
    dropped = top_now - top_before > 0.25 * median(s.height for s in before)
    return ratio_before < cfg.fall_standing_ratio and ratio_now > cfg.fall_lying_ratio and dropped
