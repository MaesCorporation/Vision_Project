"""Draws the analysis on a copy of the frame."""

from __future__ import annotations

import cv2
import numpy as np

from ..behavior import Scene
from ..config import AppConfig, RuleName
from ..types import TrackedBox

ALERT = (70, 70, 255)
DARK = (28, 22, 18)
WHITE = (245, 245, 245)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def bgr(color: str) -> tuple[int, int, int]:
    return int(color[5:7], 16), int(color[3:5], 16), int(color[1:3], 16)


def draw(
    image: np.ndarray,
    boxes: list[TrackedBox],
    scene: Scene,
    alerts: dict[int, list[RuleName]],
    faces: dict[int, dict[str, str]],
    line_counts: dict[str, dict[str, int]],
    config: AppConfig,
) -> np.ndarray:
    out = image.copy()
    unit = max(out.shape[0] / 720, 0.8)  # keeps text and strokes readable at any resolution
    _draw_zones(out, line_counts, config, unit)
    states = {state.id: state for state in scene.tracks}
    for box in boxes:
        info = config.classes.get(box.cls)
        if info is None or box.cls in config.hidden_classes:
            continue
        state = states.get(box.id) if box.id is not None else None
        flags = alerts.get(box.id, []) if box.id is not None else []
        color = ALERT if flags else bgr(info.color)
        if state and config.display.show_trails and len(state.samples) > 1:
            trail = np.array([(s.x, s.foot) for s in state.samples], np.int32)
            cv2.polylines(out, [trail], False, color, max(1, round(2 * unit)), cv2.LINE_AA)
        _draw_box(out, box, color, unit)
        label = info.name if box.id is None else f"{info.name} {box.id}"
        if config.display.show_confidence:
            label += f"  {box.score:.0%}"
        if state and state.status != "unknown":
            if config.display.show_speed:
                label += f"  {state.shown_mps * 3.6:.0f} km/h"
            elif not flags:
                label += f"  {state.status}"
        lines = [label]
        if flags:
            lines.append(" + ".join(flags).upper())
        traits = faces.get(box.id) if box.id is not None else None
        if traits:
            lines.append("  ".join(traits.values()))
        _draw_label(out, box, lines, color, unit)
    if any("panic" in flags for flags in alerts.values()):
        _draw_banner(out, "PANIC DETECTED", unit)
    return out


def _draw_box(out: np.ndarray, box: TrackedBox, color: tuple[int, int, int], unit: float) -> None:
    x1, y1, x2, y2 = map(int, box.xyxy)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, max(1, round(unit)), cv2.LINE_AA)
    size, thick = max(6, min(x2 - x1, y2 - y1) // 5), max(2, round(3 * unit))
    for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(out, (x, y), (x + dx * size, y), color, thick, cv2.LINE_AA)
        cv2.line(out, (x, y), (x, y + dy * size), color, thick, cv2.LINE_AA)


def _draw_label(
    out: np.ndarray, box: TrackedBox, lines: list[str], color: tuple[int, int, int], unit: float
) -> None:
    scale, pad = 0.5 * unit, round(6 * unit)
    sizes = [cv2.getTextSize(line, FONT, scale, 1)[0] for line in lines]
    step = sizes[0][1] + pad
    width, height = max(w for w, _ in sizes) + 2 * pad, step * len(lines) + pad
    x = min(max(0, int(box.xyxy[0])), max(0, out.shape[1] - width))
    y = int(box.xyxy[1]) - height
    y = y if y >= 0 else max(0, int(box.xyxy[1]))
    cv2.rectangle(out, (x, y), (x + width, y + height), DARK, -1)
    cv2.rectangle(out, (x, y), (x + max(2, round(3 * unit)), y + height), color, -1)
    for i, line in enumerate(lines, 1):
        cv2.putText(out, line, (x + pad, y + i * step), FONT, scale, WHITE, 1, cv2.LINE_AA)


def _draw_zones(
    out: np.ndarray, line_counts: dict[str, dict[str, int]], config: AppConfig, unit: float
) -> None:
    size = np.array([out.shape[1], out.shape[0]])
    thick = max(1, round(2 * unit))
    if config.zones:
        tint = out.copy()
        for zone in config.zones:
            cv2.fillPoly(tint, [(np.array(zone.polygon) * size).astype(np.int32)], bgr(zone.color))
        cv2.addWeighted(tint, 0.15, out, 0.85, 0, dst=out)
    for zone in config.zones:
        points = (np.array(zone.polygon) * size).astype(np.int32)
        cv2.polylines(out, [points], True, bgr(zone.color), thick, cv2.LINE_AA)
        _text(out, zone.name, points[0], unit)
    for line in config.lines:
        start, end = (np.array([line.start, line.end]) * size).astype(int)
        cv2.line(out, tuple(map(int, start)), tuple(map(int, end)), WHITE, thick, cv2.LINE_AA)
        count = line_counts.get(line.name, {"in": 0, "out": 0})
        _text(out, f"{line.name}  in {count['in']}  out {count['out']}", (start + end) // 2, unit)


def _text(out: np.ndarray, text: str, at: np.ndarray, unit: float) -> None:
    scale, pad = 0.5 * unit, round(5 * unit)
    (w, h), _ = cv2.getTextSize(text, FONT, scale, 1)
    x = min(max(0, int(at[0])), max(0, out.shape[1] - w - 2 * pad))
    y = max(h + 2 * pad, int(at[1]))
    cv2.rectangle(out, (x, y - h - 2 * pad), (x + w + 2 * pad, y), DARK, -1)
    cv2.putText(out, text, (x + pad, y - pad), FONT, scale, WHITE, 1, cv2.LINE_AA)


def _draw_banner(out: np.ndarray, text: str, unit: float) -> None:
    (w, h), _ = cv2.getTextSize(text, FONT, unit, 2)
    x, pad = (out.shape[1] - w) // 2, round(12 * unit)
    cv2.rectangle(out, (x - pad, pad), (x + w + pad, h + 3 * pad), ALERT, -1)
    cv2.putText(out, text, (x, h + 2 * pad), FONT, unit, WHITE, 2, cv2.LINE_AA)
