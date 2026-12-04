"""The analysis itself: one frame in, one annotated result out. No threads, no display."""

from __future__ import annotations

import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .behavior import BehaviorEngine, Scene
from .calibration import Calibration
from .config import AppConfig, RuleName
from .detection import Detector, create_detector
from .events import Event, Journal
from .faces import NOTICE, FaceAnalyzer
from .render.annotator import draw
from .tracking import LOW_CONFIDENCE, Tracker
from .types import Frame, SourceInfo, TrackedBox
from .zones import ZoneMonitor

log = logging.getLogger(__name__)
MIN_SEEN_S = 1.0  # a track shorter than this is not counted as an object


@dataclass(slots=True)
class Result:
    frame: Frame
    boxes: list[TrackedBox]
    scene: Scene
    alerts: dict[int, list[RuleName]]
    faces: dict[int, dict[str, str]]
    events: list[Event]
    image: np.ndarray  # annotated


class Pipeline:
    def __init__(
        self,
        config: AppConfig,
        info: SourceInfo,
        detector: Detector | None = None,
        rate: float | None = None,
    ) -> None:
        self.info = info
        self.detector = detector or create_detector(config, info.width, info.height)
        self.journal = Journal()
        self.frames = 0
        self.timings: dict[str, list[float]] = defaultdict(list)
        self._rate = rate or info.fps
        self._tracker = Tracker(
            self._rate,
            config.model.confidence,
            [i for i, info in config.classes.items() if info.kind == "bag"],
        )
        self._behavior = BehaviorEngine()
        self._faces: FaceAnalyzer | None = None
        self._seen: dict[int, tuple[float, float, int]] = {}  # first time, last time, class
        self._first_t = self._last_t = 0.0
        self._peak = 0
        self.configure(config)

    def configure(self, config: AppConfig) -> None:
        """Apply new settings, between two frames."""
        old = getattr(self, "config", None)
        calibration = Calibration(config.calibration, self.info.width, self.info.height)
        if old is None or (old.zones, old.lines) != (config.zones, config.lines):
            self._zones = ZoneMonitor(config, self.info.width, self.info.height, self._rate)
        if config.faces.enabled and self._faces is None:
            log.warning(NOTICE)
            self._faces = FaceAnalyzer()
        self.calibration = calibration
        self._tracker.set_confidence(config.model.confidence)
        self.config = config

    @property
    def line_counts(self) -> dict[str, dict[str, int]]:
        return self._zones.line_counts

    def process(self, frame: Frame) -> Result:
        config, clock = self.config, _Clock(self.timings)
        found = self.detector.detect(frame.image, min(LOW_CONFIDENCE, config.model.confidence))
        if config.hidden_classes:
            found = found[~np.isin(found[:, 5], config.hidden_classes)]
        clock.lap("inference")
        boxes = self._tracker.update(found, frame.image.shape)
        clock.lap("tracking")
        scene = self._behavior.update(frame.t, boxes, self.calibration, config)
        inside, crossings = self._zones.update(boxes)
        alerts = self._behavior.alerts(scene, config, inside)
        events = self._record(scene, alerts, inside, crossings)
        clock.lap("behaviour")
        faces = self._estimate_faces(frame, boxes)
        if config.faces.enabled:
            clock.lap("faces")
        image = draw(frame.image, boxes, scene, alerts, faces, self.line_counts, config)
        clock.lap("render")
        self._count(frame, scene)
        return Result(frame, boxes, scene, alerts, faces, events, image)

    def _estimate_faces(self, frame: Frame, boxes: list[TrackedBox]) -> dict[int, dict[str, str]]:
        cfg = self.config.faces
        if not cfg.enabled or self._faces is None:
            return {}
        self._faces.update(frame.t, frame.image, boxes, cfg)
        known = self._faces.estimates
        return {b.id: known[b.id].labels(cfg.attributes) for b in boxes if b.id in known}

    def _record(
        self,
        scene: Scene,
        alerts: dict[int, list[RuleName]],
        inside: dict[str, set[int]],
        crossings: list[tuple[str, str, int]],
    ) -> list[Event]:
        t, journal, classes = scene.t, self.journal, self.config.classes
        new: list[Event | None] = []
        for track in scene.tracks:
            args = (track.id, classes[track.cls].name)
            zones = [name for name, ids in inside.items() if track.id in ids]
            speed = track.shown_mps
            new += [journal.observe(t, "zone_enter", *args, zone, speed) for zone in zones]
            new += [
                journal.observe(t, rule, *args, zones[0] if zones else None, track.shown_mps)
                for rule in alerts.get(track.id, [])
            ]
            new += [
                journal.add(t, f"line_{way}", *args, line, track.shown_mps)
                for line, way, track_id in crossings
                if track_id == track.id
            ]
        ended = journal.ended(t, "zone_enter")
        names = {i: classes[self._seen[i][2]].name for i, _ in ended if i in self._seen}
        new += [
            journal.add(t, "zone_exit", track_id, names.get(track_id, "?"), zone, None)
            for track_id, zone in ended
        ]
        return [event for event in new if event is not None]

    def _count(self, frame: Frame, scene: Scene) -> None:
        if not self.frames:
            self._first_t = frame.t
        self.frames += 1
        self._last_t = frame.t
        for track in scene.tracks:
            first = self._seen.get(track.id, (frame.t,))[0]
            self._seen[track.id] = (first, frame.t, track.cls)
        self._peak = max(self._peak, len(scene.tracks))

    def totals(self) -> dict[str, int]:
        """Distinct objects seen so far, per class."""
        totals: Counter[str] = Counter()
        for first, last, cls in list(self._seen.values()):  # also read by the interface
            if last - first >= MIN_SEEN_S and cls in self.config.classes:
                totals[self.config.classes[cls].name] += 1
        return dict(totals)

    def summary(self) -> dict[str, object]:
        duration = self._last_t - self._first_t
        summary: dict[str, object] = {
            "source": self.info.label,
            "duration": f"{duration:.1f} s",
            "frames": self.frames,
            "detector": self.detector.name,
            "speeds_from": self.calibration.mode,
            "objects": self.totals(),
            "most_at_once": self._peak,
            "events": dict(self.journal.counts),
        }
        if self.journal.reviewed:
            summary["second_opinion"] = dict(
                Counter(e.verdict or "described" for e in self.journal.reviewed)
            )
        if self.line_counts:
            summary["lines"] = {
                name: f"{count['in']} in, {count['out']} out"
                for name, count in self.line_counts.items()
            }
        if self._faces is not None:
            for name, totals in self._faces.summary(self.config.faces.attributes).items():
                summary[f"{name}_estimates"] = totals
        return summary


class _Clock:
    def __init__(self, timings: dict[str, list[float]]) -> None:
        self._timings, self._last = timings, time.perf_counter()

    def lap(self, stage: str) -> None:
        now = time.perf_counter()
        stored = self._timings[stage]
        stored.append((now - self._last) * 1000)
        if len(stored) > 5000:
            del stored[:2500]
        self._last = now
