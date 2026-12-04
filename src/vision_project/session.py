"""Runs a pipeline in the background: capture and analysis never wait for the display."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .config import AppConfig
from .pipeline import Pipeline, Result
from .render.recorder import Recorder, output_dims
from .review import Reviewer
from .sources import is_url, open_source
from .types import Frame, SourceInfo

log = logging.getLogger(__name__)
BUFFER_S = 2.0  # read ahead, to play through the pauses of a connection
BUFFER_BYTES = 200_000_000
MAX_LATE_S = 0.25


@dataclass(frozen=True, slots=True)
class SessionOptions:
    source: str
    quality: str = "high"
    skip: int = 0
    max_fps: float | None = None
    record: Path | None = None
    realtime: bool = False  # play files at their own speed, instead of as fast as possible


class Session:
    """One analysis, from opening the source to the last frame."""

    def __init__(self, config: AppConfig, options: SessionOptions) -> None:
        self.options = options
        self.source = open_source(options.source, options.quality)
        info = self.source.info
        rate = min(info.fps / (options.skip + 1), options.max_fps or float("inf"))
        self.output_fps = rate
        self.output_size = output_dims(config.display.output_size, info.width, info.height)
        try:
            self.pipeline = Pipeline(config, info, rate=rate)
            self._reviewer = self._new_reviewer(config)
            self._recorder = self._new_recorder(options.record) if options.record else None
        except BaseException:
            self.source.close()
            raise
        self.recorded: Path | None = options.record
        self.latest: Result | None = None
        self.fps = 0.0  # frames really analysed per second
        self._last_step = 0.0
        self.error: str | None = None
        self.done = threading.Event()
        self.changed = threading.Condition()
        self._stop = threading.Event()
        self._running = threading.Event()
        self._running.set()
        self._lock = threading.Lock()  # config and recorder changes happen between two frames
        self._frames: queue.Queue[Frame | None] = queue.Queue(_buffer_size(info))
        self._threads = [
            threading.Thread(target=self._read, name="capture", daemon=True),
            threading.Thread(target=self._analyse, name="analysis", daemon=True),
        ]

    # --- control -------------------------------------------------------------

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._running.set()
        if self._reviewer:
            self._reviewer.cancel()
        if self._threads[1].is_alive():
            self._threads[1].join(timeout=10)

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    def pause(self, paused: bool) -> None:
        if paused:
            self._running.clear()
        else:
            self._running.set()

    def configure(self, config: AppConfig) -> None:
        old, changed = self._reviewer, self.pipeline.config.review != config.review
        reviewer = self._new_reviewer(config) if changed else old
        with self._lock:
            self.pipeline.configure(config)
            self._reviewer = reviewer
        if changed and old:
            old.cancel()

    def _new_reviewer(self, config: AppConfig) -> Reviewer | None:
        return Reviewer(config.review, self.pipeline.journal) if config.review.enabled else None

    def wait_reviews(self) -> None:
        """Block until the last alerts got their second opinion, or the session is stopped."""
        if self._reviewer:
            self._reviewer.join()

    def record(self, path: Path | None) -> None:
        """Start recording to ``path``, or stop with None."""
        with self._lock:
            if self._recorder:
                self._recorder.close()
            self._recorder = self._new_recorder(path) if path else None
            self.recorded = path or self.recorded

    @property
    def recording(self) -> bool:
        return self._recorder is not None

    def _new_recorder(self, path: Path) -> Recorder:
        return Recorder(path, self.output_fps, self.output_size)

    # --- threads -------------------------------------------------------------

    def _read(self) -> None:
        try:
            for frame in self.source.frames(self.options.skip, self.options.max_fps):
                if not self._put(frame):
                    break
        except Exception as error:  # reported through self.error
            log.exception("Capture stopped")
            self.error = str(error)
        finally:
            self._put(None)
            self.source.close()

    def _put(self, frame: Frame | None) -> bool:
        info = self.source.info
        live = info.live and not info.segmented and frame is not None
        while not self._stop.is_set():
            try:
                self._frames.put(frame, timeout=0 if live else 0.1)
                return True
            except queue.Full:
                if live:
                    self._drop_oldest()  # live: being late is worse than missing a frame
        return False

    def _drop_oldest(self) -> None:
        with contextlib.suppress(queue.Empty):
            self._frames.get_nowait()

    def _analyse(self) -> None:
        info = self.source.info
        watched = info.live or is_url(self.options.source)
        pace = _Pace(enabled=info.segmented or (self.options.realtime and not info.live))
        try:
            while not self._stop.is_set():
                if self.paused:
                    self._running.wait()
                    pace.reset()
                    self._last_step = 0.0
                    continue
                ready = not self._frames.empty()
                try:
                    frame = self._frames.get(timeout=0.1)
                except queue.Empty:
                    pace.reset()  # the connection is stuck: carry on from there
                    continue
                if frame is None:
                    break
                if pace.late(frame.t):
                    if watched and ready:
                        continue  # the analysis is too slow: skip pictures to keep the speed
                    pace.reset()
                pace.wait(frame.t, self._stop)
                self._step(frame)
        except Exception as error:  # reported through self.error
            log.exception("Analysis stopped")
            self.error = str(error)
        finally:
            self._stop.set()
            with self._lock:
                if self._recorder:
                    self._recorder.close()
                    self._recorder = None
                if self._reviewer:
                    self._reviewer.finish()
            self.done.set()
            with self.changed:
                self.changed.notify_all()

    def _step(self, frame: Frame) -> None:
        with self._lock:
            result = self.pipeline.process(frame)
            if self._reviewer:
                self._reviewer.see(result)
            if self._recorder:
                self._recorder.write(frame.t, result.image)
        now = time.perf_counter()
        if self._last_step:
            speed = 1.0 / max(now - self._last_step, 1e-6)
            self.fps = speed if not self.fps else self.fps * 0.9 + speed * 0.1
        self._last_step = now
        with self.changed:
            self.latest = result
            self.changed.notify_all()

    def wait(self, on_result: Callable[[Result], None] | None = None) -> None:
        """Block until the end. ``on_result`` gets the newest result and may miss some."""
        shown = None
        while not self.done.is_set():
            with self.changed:
                self.changed.wait(timeout=0.2)
                result = self.latest
            if on_result and result is not None and result is not shown:
                shown = result
                on_result(result)


def _buffer_size(info: SourceInfo) -> int:
    """How many frames to read ahead. A camera has none: being late is worse."""
    if info.live and not info.segmented:
        return 1
    fits = BUFFER_BYTES // max(1, info.width * info.height * 3)
    return max(4, min(round(info.fps * BUFFER_S), fits))


class _Pace:
    """Plays a video at its own speed."""

    def __init__(self, enabled: bool) -> None:
        self._enabled = enabled
        self._offset: float | None = None

    def reset(self) -> None:
        self._offset = None

    def late(self, t: float) -> bool:
        """Small delays are caught up. After a long one, playback carries on from there."""
        return self._offset is not None and time.perf_counter() - t > self._offset + MAX_LATE_S

    def wait(self, t: float, stop: threading.Event) -> None:
        if not self._enabled:
            return
        if self._offset is None:
            self._offset = time.perf_counter() - t
        # Event.wait is only accurate to 16 ms on Windows, as long as a frame at 60 FPS.
        while (left := self._offset + t - time.perf_counter()) > 0 and not stop.is_set():
            time.sleep(min(left, 0.1))
