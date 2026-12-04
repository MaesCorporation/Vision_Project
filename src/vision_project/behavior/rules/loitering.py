"""A person stays in the same small area for a long time."""

from __future__ import annotations

from ...config import BehaviorConfig
from ..scene import Scene


def detect(scene: Scene, cfg: BehaviorConfig) -> set[int]:
    return {p.id for p in scene.of_kind("person") if p.settled_for(scene.t) >= cfg.loitering_s}
