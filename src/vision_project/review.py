"""Optional second opinion: a local vision model looks at each alert and says what it sees.

It runs through Ollama, in its own thread, so the video never waits for it.
"""

from __future__ import annotations

import base64
import json
import logging
import queue
import threading
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import ALL_RULES, ReviewConfig
from .events import Event, Journal, Verdict
from .pipeline import Result

log = logging.getLogger(__name__)

# What the person must be seen doing for an alert to be confirmed. The model is not told which alert
# was raised: asked "has this person fallen?", it tends to agree. Other alerts depend on a duration
# or a speed, which pictures do not show: they only get a description.
EXPECTED = {"fall": "lying", "running": "running", "chasing": "running", "panic": "running"}
ACTIONS = ["standing", "walking", "running", "sitting", "bending", "lying", "cycling", "unclear"]
PROMPT = (
    "These {count} pictures come from one video, about a second apart, oldest first. "
    "In the last one, a red box marks a {cls}. "
    "Describe in one short sentence what this {cls} is doing. {choice}"
    "Judge only what is visible."
)
CHOICE = f"Then choose the word that fits best: {', '.join(ACTIONS)}. "
PICTURE_GAP_S = 1.0
PICTURE_SIZE = 640
MAX_WAITING = 50
TIMEOUT_S = 180


class ReviewError(RuntimeError):
    """The vision model cannot be used. The message says what to do."""


@dataclass(frozen=True, slots=True)
class _Job:
    event: Event
    pictures: list[str]


class Reviewer:
    def __init__(self, config: ReviewConfig, journal: Journal) -> None:
        self._config, self._journal = config, journal
        self._post("/api/show", {"model": config.model}, timeout=5)  # fail now, not at first alert
        self._before: deque[tuple[float, np.ndarray]] = deque(maxlen=2)
        self._jobs: queue.Queue[_Job | None] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, name="review", daemon=True)
        self._thread.start()

    def see(self, result: Result) -> None:
        """Remember the latest pictures, and queue the new alerts."""
        boxes = {box.id: box for box in result.boxes}
        for event in result.events:
            if event.type not in ALL_RULES or event.track_id not in boxes:
                continue
            if self._jobs.qsize() >= MAX_WAITING:
                log.warning("Too many alerts to check: skipping %s", event.type)
                continue
            images = [image for _, image in self._before] + [result.frame.image]
            self._jobs.put(_Job(event, _pictures(images, boxes[event.track_id].xyxy)))
        t = result.frame.t
        if not self._before or t - self._before[-1][0] >= PICTURE_GAP_S:
            self._before.append((t, result.frame.image))

    def finish(self) -> None:
        """Check the alerts still waiting, then end."""
        self._jobs.put(None)

    def join(self) -> None:
        while self._thread.is_alive() and not self._stop.is_set():
            self._thread.join(timeout=0.2)

    def cancel(self) -> None:
        self._stop.set()
        self.finish()

    def _work(self) -> None:
        while (job := self._jobs.get()) is not None and not self._stop.is_set():
            try:
                verdict, note = self._ask(job)
            except (ReviewError, ValueError, KeyError) as error:
                log.warning("Alert not checked: %s", error)
                continue
            if not self._stop.is_set():
                self._journal.review(job.event, verdict, note)

    def _ask(self, job: _Job) -> tuple[Verdict | None, str]:
        expected = EXPECTED.get(job.event.type)
        properties: dict[str, Any] = {"description": {"type": "string", "maxLength": 160}}
        if expected:
            properties["action"] = {"type": "string", "enum": ACTIONS}
        prompt = PROMPT.format(
            count=len(job.pictures), cls=job.event.cls.lower(), choice=CHOICE if expected else ""
        )
        answer = self._post(
            "/api/chat",
            {
                "model": self._config.model,
                "messages": [{"role": "user", "content": prompt, "images": job.pictures}],
                "format": {"type": "object", "properties": properties, "required": [*properties]},
                "stream": False,
                "think": False,
                "options": {"temperature": 0, "num_predict": 200},
            },
            timeout=TIMEOUT_S,
        )
        reply = json.loads(answer["message"]["content"])
        note = str(reply["description"]).strip()
        if not expected:
            return None, note
        if reply["action"] == "unclear":
            return "unclear", note
        return "confirmed" if reply["action"] == expected else "doubtful", note

    def _post(self, path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
        request = urllib.request.Request(  # noqa: S310 - the address comes from the settings
            self._config.url.rstrip("/") + path,
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                message = f"The AI model is missing. Run: ollama pull {self._config.model}"
                raise ReviewError(message) from error
            raise ReviewError(f"Ollama answered: {error.read().decode()[:200]}") from error
        except OSError as error:
            message = "Checking alerts needs Ollama. Install it from ollama.com, then start it."
            raise ReviewError(message) from error


def _pictures(images: list[np.ndarray], box: tuple[float, float, float, float]) -> list[str]:
    """The same area at each moment, with the subject framed in the last picture."""
    height, width = images[-1].shape[:2]
    x1, y1, x2, y2 = box
    side = int(max(2.5 * max(x2 - x1, y2 - y1), 0.35 * width))
    crop_w, crop_h = min(side, width), min(side, height)
    left = int(np.clip((x1 + x2 - crop_w) / 2, 0, width - crop_w))
    top = int(np.clip((y1 + y2 - crop_h) / 2, 0, height - crop_h))
    last = images[-1].copy()
    thickness = max(2, crop_w // 200)
    cv2.rectangle(last, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), thickness)
    encoded = []
    for image in [*images[:-1], last]:
        part = image[top : top + crop_h, left : left + crop_w]
        scale = min(1.0, PICTURE_SIZE / max(part.shape[:2]))
        part = cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        encoded.append(base64.b64encode(cv2.imencode(".jpg", part)[1].tobytes()).decode())
    return encoded
