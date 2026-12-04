"""Zones and counting lines, on top of supervision."""

from __future__ import annotations

import numpy as np
import supervision as sv

from ..config import AppConfig
from ..types import TrackedBox

CROSSING_S = 0.4  # time to spend on the other side: standing on the line is not crossing it


class ZoneMonitor:
    def __init__(self, config: AppConfig, width: int, height: int, rate: float) -> None:
        size = np.array([width, height])
        feet = (sv.Position.BOTTOM_CENTER,)
        self._zones = {
            zone.name: sv.PolygonZone((np.array(zone.polygon) * size).astype(int), feet)
            for zone in config.zones
        }
        self._lines = {
            line.name: sv.LineZone(
                sv.Point(*(np.array(line.start) * size)),
                sv.Point(*(np.array(line.end) * size)),
                feet,
                minimum_crossing_threshold=max(1, round(rate * CROSSING_S)),
            )
            for line in config.lines
        }

    def update(
        self, boxes: list[TrackedBox]
    ) -> tuple[dict[str, set[int]], list[tuple[str, str, int]]]:
        """Return who is in each zone, and the (line, "in" or "out", id) crossings."""
        known = [box for box in boxes if box.id is not None]
        ids = np.array([box.id for box in known], dtype=int)
        detections = sv.Detections(
            xyxy=np.array([box.xyxy for box in known], dtype=float).reshape(-1, 4),
            class_id=np.array([box.cls for box in known], dtype=int),
            tracker_id=ids,
        )
        inside = {
            name: {int(i) for i in ids[zone.trigger(detections)]} if len(known) else set()
            for name, zone in self._zones.items()
        }
        crossings: list[tuple[str, str, int]] = []
        for name, line in self._lines.items():
            entered, left = line.trigger(detections)
            crossings += [(name, "in", int(i)) for i in ids[entered]]
            crossings += [(name, "out", int(i)) for i in ids[left]]
        return inside, crossings

    @property
    def line_counts(self) -> dict[str, dict[str, int]]:
        return {
            name: {"in": line.in_count, "out": line.out_count} for name, line in self._lines.items()
        }
