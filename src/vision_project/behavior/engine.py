from __future__ import annotations

from ..calibration import Calibration
from ..config import AppConfig, Kind, RuleName
from ..types import TrackedBox
from .rules import RULES
from .scene import Sample, Scene, TrackState

FORGET_S = 5.0
EDGE_PX = 3
BODY_RATIO = 2.2  # a person is at least this many times taller than wide


def _sample(t: float, box: TrackedBox, kind: Kind, cal: Calibration) -> Sample:
    x1, y1, x2, y2 = box.xyxy
    width, height = x2 - x1, y2 - y1
    full = height
    if kind == "person" and (y1 <= EDGE_PX or y2 >= cal.height - EDGE_PX):
        full = max(height, width * BODY_RATIO)  # legs or head out of the picture
    cut = x1 <= EDGE_PX or x2 >= cal.width - EDGE_PX
    return Sample(t, (x1 + x2) / 2, y2, width, height, full, cut)


class BehaviorEngine:
    """Keeps the history of each track and runs the enabled rules."""

    def __init__(self) -> None:
        self._states: dict[int, TrackState] = {}

    def update(
        self, t: float, boxes: list[TrackedBox], cal: Calibration, config: AppConfig
    ) -> Scene:
        visible: list[TrackState] = []
        for box in boxes:
            if box.id is None or box.cls not in config.classes:
                continue  # without a stable identity there is no motion to analyse
            state = self._states.get(box.id)
            if state is None:
                info = config.classes[box.cls]
                state = TrackState(box.id, box.cls, info.kind, info.height_m, first_seen=t)
                self._states[box.id] = state
            state.observe(_sample(t, box, state.kind, cal), cal, config.behavior)
            visible.append(state)
        self._states = {i: s for i, s in self._states.items() if t - s.last.t <= FORGET_S}
        return Scene(t, visible)

    def alerts(
        self, scene: Scene, config: AppConfig, inside: dict[str, set[int]]
    ) -> dict[int, list[RuleName]]:
        """Alerts per track. ``inside`` gives the IDs present in each zone."""
        found: dict[int, list[RuleName]] = {}
        for name in config.behavior.enabled:
            ids = RULES[name](scene, config.behavior)
            zones = [zone.name for zone in config.zones if name in zone.rules]
            if zones:
                ids &= set().union(*(inside.get(zone, set()) for zone in zones))
            for track_id in ids:
                found.setdefault(track_id, []).append(name)
        return found
