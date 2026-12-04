"""A person moves faster than a brisk walk, for more than an instant."""

from __future__ import annotations

from ...config import BehaviorConfig
from ..scene import Scene


def detect(scene: Scene, cfg: BehaviorConfig) -> set[int]:
    found: set[int] = set()
    for person in scene.of_kind("person"):
        if person.speed_mps < cfg.running_mps:
            person.fast_since = None
            continue
        if person.fast_since is None:
            person.fast_since = scene.t
        if scene.t - person.fast_since >= cfg.running_s:
            found.add(person.id)
    return found
