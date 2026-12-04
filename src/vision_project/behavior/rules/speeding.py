"""A speed that is abnormal for this kind of object."""

from __future__ import annotations

from ...config import BehaviorConfig
from ..scene import Scene


def detect(scene: Scene, cfg: BehaviorConfig) -> set[int]:
    limits = {"person": cfg.speeding_person_mps, "vehicle": cfg.speeding_vehicle_mps}
    return {
        track.id
        for track in scene.tracks
        if len(track.samples) >= 4 and track.speed_mps > limits.get(track.kind, float("inf"))
    }
