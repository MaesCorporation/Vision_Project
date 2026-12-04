"""A bag stays still with nobody near it."""

from __future__ import annotations

from ...config import BehaviorConfig
from ..scene import Scene


def detect(scene: Scene, cfg: BehaviorConfig) -> set[int]:
    people = scene.of_kind("person")
    found: set[int] = set()
    for bag in scene.of_kind("bag"):
        # The scale comes from people: their height is far more reliable than a bag's.
        if any(
            abs(p.last.x - bag.last.x) < cfg.abandoned_owner_m * p.pixels_per_metre
            and abs(p.last.foot - bag.last.foot) < cfg.abandoned_owner_m * p.pixels_per_metre
            for p in people
        ):
            bag.attended_at = scene.t
        alone = scene.t - max(bag.attended_at, bag.first_seen)
        if min(alone, bag.settled_for(scene.t)) >= cfg.abandoned_s:
            found.add(bag.id)
    return found
