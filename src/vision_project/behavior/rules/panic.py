"""Several people run at the same time."""

from __future__ import annotations

from ...config import BehaviorConfig
from ..scene import Scene
from . import running


def detect(scene: Scene, cfg: BehaviorConfig) -> set[int]:
    runners = running.detect(scene, cfg)
    return runners if len(runners) >= cfg.panic_people else set()
