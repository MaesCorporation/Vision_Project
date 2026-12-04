"""Frame reading with real timestamps, shared by every kind of source."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator

import cv2

from ..types import Frame, SourceInfo

log = logging.getLogger(__name__)
DEFAULT_FPS = 30.0
MAX_RECONNECTS = 5
MAX_JUMP_S = 2.0


class SourceError(RuntimeError):
    """The source cannot be opened. The message is meant for the user."""


class Sampler:
    """Decides which frames to process, from --skip and --max-fps."""

    def __init__(self, skip: int = 0, max_fps: float | None = None) -> None:
        self.skip = skip
        self.period = 1.0 / max_fps if max_fps else 0.0
        self._due = float("-inf")

    def keep(self, index: int, t: float) -> bool:
        if index % (self.skip + 1):
            return False
        if t < self._due - 1e-6:
            return False
        if t - self._due >= self.period:  # first frame, or too late to catch up
            self._due = t
        self._due += self.period
        return True


class VideoSource:
    def __init__(
        self,
        opener: Callable[[], cv2.VideoCapture],
        label: str,
        *,
        live: bool,
        retry: bool = False,
        segmented: bool = False,
    ) -> None:
        self._opener = opener
        self._shift = 0.0
        self._retry = retry
        self._cap = opener()
        if not self._cap.isOpened():
            raise SourceError(f"Cannot open {label}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self.info = SourceInfo(
            label=label,
            width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=fps if 1.0 <= fps <= 240.0 else DEFAULT_FPS,
            live=live,
            frame_count=0 if live else max(0, int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))),
            segmented=segmented,
        )

    def frames(self, skip: int = 0, max_fps: float | None = None) -> Iterator[Frame]:
        """Yield the frames to process. Skipped frames are never fully decoded."""
        sampler = Sampler(skip, max_fps)
        start = time.monotonic()
        arrival = self.info.live and not self.info.segmented
        index, last_t = 0, -1.0 / self.info.fps
        while self._grab():
            t = time.monotonic() - start if arrival else self._media_time(last_t)
            last_t = t
            if sampler.keep(index, t):
                ok, image = self._cap.retrieve()
                if ok:
                    yield Frame(index, t, image)
            index += 1

    def _media_time(self, last_t: float) -> float:
        t = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 - self._shift
        following = last_t + 1.0 / self.info.fps
        if self.info.live and not last_t < t < last_t + MAX_JUMP_S:
            self._shift += t - following  # the clock restarts after an ad or a reconnection
            return following
        # Some containers report no timestamps, or the same one twice.
        return t if t > last_t else following

    def _grab(self) -> bool:
        if self._cap.grab():
            return True
        if not self._retry:
            return False
        for attempt in range(1, MAX_RECONNECTS + 1):
            log.warning("Stream lost, reconnecting (%d/%d)", attempt, MAX_RECONNECTS)
            self._cap.release()
            time.sleep(min(2.0 ** (attempt - 1), 10.0))
            self._cap = self._opener()
            if self._cap.isOpened() and self._cap.grab():
                return True
        return False

    def close(self) -> None:
        self._cap.release()
