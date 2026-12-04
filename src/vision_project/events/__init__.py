"""Structured event journal (JSONL or CSV) and end-of-session summary."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter, deque
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

MERGE_GAP_S = 2.0  # an alert that flickers for less than this is a single event
MAX_EVENTS = 100_000
Verdict = Literal["confirmed", "doubtful", "unclear"]


@dataclass(slots=True)
class Event:
    n: int
    time: str  # clock time, UTC
    t: float  # seconds since the start of the video
    type: str
    track_id: int
    cls: str
    zone: str | None
    speed_kmh: float | None
    verdict: Verdict | None = None  # second opinion, see review.py
    note: str | None = None


class Journal:
    def __init__(self) -> None:
        self.events: deque[Event] = deque(maxlen=MAX_EVENTS)
        self.counts: Counter[str] = Counter()
        self.reviewed: list[Event] = []
        self._total = 0
        self._active: dict[tuple[str, int, str | None], float] = {}

    def observe(
        self, t: float, type_: str, track_id: int, cls: str, zone: str | None, speed_mps: float
    ) -> Event | None:
        """Report an ongoing situation. Only its start creates an event."""
        key = (type_, track_id, zone)
        last = self._active.get(key)
        self._active[key] = t
        if last is not None and t - last <= MERGE_GAP_S:
            return None
        return self.add(t, type_, track_id, cls, zone, speed_mps)

    def add(
        self,
        t: float,
        type_: str,
        track_id: int,
        cls: str,
        zone: str | None,
        speed_mps: float | None,
    ) -> Event:
        self._total += 1
        event = Event(
            n=self._total,
            time=datetime.now(UTC).isoformat(timespec="milliseconds"),
            t=round(t, 3),
            type=type_,
            track_id=track_id,
            cls=cls,
            zone=zone,
            speed_kmh=None if speed_mps is None else round(speed_mps * 3.6, 1),
        )
        self.events.append(event)
        self.counts[type_] += 1
        return event

    def review(self, event: Event, verdict: Verdict | None, note: str) -> None:
        event.note, event.verdict = note, verdict
        self.reviewed.append(event)

    def ended(self, t: float, type_: str) -> list[tuple[int, str | None]]:
        """Forget, and return, the situations of this type that stopped."""
        over = [k for k, last in self._active.items() if k[0] == type_ and t - last > MERGE_GAP_S]
        for key in over:
            del self._active[key]
        return [(track_id, zone) for _, track_id, zone in over]

    def to_jsonl(self) -> str:
        return "".join(json.dumps(asdict(event)) + "\n" for event in self.events)

    def to_csv(self) -> str:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, [f.name for f in fields(Event)], lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(event) for event in self.events)
        return buffer.getvalue()

    def save(self, path: Path) -> None:
        text = self.to_csv() if path.suffix.lower() == ".csv" else self.to_jsonl()
        path.write_text(text, encoding="utf-8")


def format_summary(summary: dict[str, object]) -> str:
    def text(value: object) -> str:
        if isinstance(value, dict):
            return ", ".join(f"{k}: {v}" for k, v in value.items()) or "none"
        return str(value)

    return "\n".join(f"  {k.replace('_', ' '):<18} {text(v)}" for k, v in summary.items())
