"""ByteTrack, fed with plain arrays so it works with any detection backend."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from ..types import TrackedBox

LOW_CONFIDENCE = 0.1  # weak detections only extend existing tracks, they never create one
NEW_TRACK = 0.5  # creating an identity needs more certainty than keeping one
LOST_SECONDS = 1.5


class Tracker:
    def __init__(self, fps: float, confidence: float, small: Iterable[int] = ()) -> None:
        self._small = list(small)  # classes the network is rarely sure about, such as bags
        self._args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=confidence,
            track_low_thresh=LOW_CONFIDENCE,
            new_track_thresh=max(confidence, NEW_TRACK),
            track_buffer=max(5, round(fps * LOST_SECONDS)),
            match_thresh=0.9,
            fuse_score=True,
        )
        self._tracker = BYTETracker(self._args)

    def set_confidence(self, confidence: float) -> None:
        self._args.track_high_thresh = confidence
        self._args.new_track_thresh = max(confidence, NEW_TRACK)

    def update(self, detections: np.ndarray, shape: tuple[int, ...]) -> list[TrackedBox]:
        scored = detections.copy()
        easy = np.isin(scored[:, 5], self._small) & (scored[:, 4] >= self._args.track_high_thresh)
        scored[easy, 4] = scored[easy, 4].clip(min=self._args.new_track_thresh)
        rows = np.asarray(self._tracker.update(Boxes(scored, (shape[0], shape[1]))))
        tracked = [
            TrackedBox(
                int(r[4]), int(r[6]), float(detections[int(r[7]), 4]), (r[0], r[1], r[2], r[3])
            )
            for r in rows.tolist()
        ]
        # Strong detections the tracker has not confirmed yet are shown, but get no ID.
        used = rows[:, 7].astype(int) if len(rows) else []
        free = np.ones(len(detections), dtype=bool)
        free[used] = False
        free &= scored[:, 4] >= self._args.new_track_thresh
        tracked += [
            TrackedBox(None, int(r[5]), r[4], (r[0], r[1], r[2], r[3]))
            for r in detections[free].tolist()
        ]
        return tracked
