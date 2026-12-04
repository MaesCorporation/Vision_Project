"""One module per rule. A rule takes the scene and returns the IDs it applies to."""

from __future__ import annotations

from collections.abc import Callable

from ...config import BehaviorConfig, RuleName
from ..scene import Scene
from . import abandoned, chasing, fall, loitering, panic, running, speeding

Rule = Callable[[Scene, BehaviorConfig], set[int]]

RULES: dict[RuleName, Rule] = {
    "loitering": loitering.detect,
    "fall": fall.detect,
    "running": running.detect,
    "abandoned": abandoned.detect,
    "chasing": chasing.detect,
    "panic": panic.detect,
    "speeding": speeding.detect,
}
