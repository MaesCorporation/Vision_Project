"""Validated configuration. Every threshold, class, colour and zone lives here."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Kind = Literal["person", "vehicle", "bag", "other"]
RuleName = Literal["loitering", "fall", "running", "abandoned", "chasing", "panic", "speeding"]
FaceAttribute = Literal["age", "gender", "emotion"]
Backend = Literal["auto", "torch", "onnx-cpu", "onnx-directml", "onnx-cuda", "openvino"]
Unit = Annotated[float, Field(ge=0, le=1)]
Point = tuple[Unit, Unit]  # relative to the frame, so a config works at any resolution
ALL_RULES: tuple[RuleName, ...] = (
    "loitering",
    "fall",
    "running",
    "abandoned",
    "chasing",
    "panic",
    "speeding",
)


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ClassConfig(Model):
    """A COCO class to detect. ``height_m`` gives a speed scale when nothing is calibrated."""

    name: str
    kind: Kind
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    height_m: float = Field(gt=0)


def _default_classes() -> dict[int, ClassConfig]:
    rows: list[tuple[int, str, Kind, str, float]] = [
        (0, "Person", "person", "#3ddc97", 1.70),
        (1, "Bicycle", "other", "#ffb454", 1.10),
        (2, "Car", "vehicle", "#5aa9ff", 1.50),
        (3, "Moto", "vehicle", "#5aa9ff", 1.40),
        (5, "Bus", "vehicle", "#5aa9ff", 3.00),
        (7, "Truck", "vehicle", "#5aa9ff", 3.00),
        (24, "Backpack", "bag", "#d58cff", 0.45),
        (25, "Umbrella", "other", "#ffe066", 0.90),
        (26, "Handbag", "bag", "#d58cff", 0.30),
        (28, "Suitcase", "bag", "#d58cff", 0.65),
    ]
    return {i: ClassConfig(name=n, kind=k, color=c, height_m=h) for i, n, k, c, h in rows}


class ModelConfig(Model):
    weights: str = "yolo26n.pt"
    backend: Backend = "auto"
    imgsz: int = Field(default=640, ge=160, le=1920, multiple_of=32)
    confidence: float = Field(default=0.25, ge=0.05, le=0.95)
    half: bool = False


class BehaviorConfig(Model):
    """Speeds are in m/s, distances in metres, durations in seconds."""

    enabled: list[RuleName] = Field(default_factory=lambda: list(ALL_RULES))
    stationary_mps: float = Field(default=0.25, gt=0)
    slow_mps: float = Field(default=0.9, gt=0)
    fast_person_mps: float = Field(default=3.0, gt=0)
    fast_vehicle_mps: float = Field(default=14.0, gt=0)
    loitering_s: float = Field(default=20.0, gt=0)
    loitering_radius_m: float = Field(default=1.5, gt=0)
    running_mps: float = Field(default=3.0, gt=0)
    running_s: float = Field(default=0.4, ge=0)
    abandoned_s: float = Field(default=10.0, gt=0)
    abandoned_owner_m: float = Field(default=2.0, gt=0)
    fall_standing_ratio: float = Field(default=0.8, gt=0)
    fall_lying_ratio: float = Field(default=1.2, gt=0)
    chasing_mps: float = Field(default=2.0, gt=0)
    chasing_min_m: float = Field(default=0.8, ge=0)
    chasing_max_m: float = Field(default=8.0, gt=0)
    panic_people: int = Field(default=3, ge=2)
    speeding_person_mps: float = Field(default=9.0, gt=0)
    speeding_vehicle_mps: float = Field(default=36.0, gt=0)


class CalibrationConfig(Model):
    """Homography (4 points) if given, else metres per pixel, else estimated from object height."""

    meter_per_pixel: float | None = Field(default=None, gt=0)
    image_points: list[Point] = Field(default_factory=list)
    world_points: list[tuple[float, float]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _four_matching_points(self) -> Self:
        if len(self.image_points) != len(self.world_points):
            raise ValueError("image_points and world_points must have the same length")
        if len(self.image_points) not in (0, 4):
            raise ValueError("calibration needs exactly 4 points")
        return self


class ZoneConfig(Model):
    """A polygon. Rules listed here only run inside the zones that list them."""

    name: str = Field(min_length=1, max_length=40)
    polygon: list[Point] = Field(min_length=3)
    rules: list[RuleName] = Field(default_factory=list)
    color: str = Field(default="#ffd166", pattern=r"^#[0-9a-fA-F]{6}$")


class LineConfig(Model):
    name: str = Field(min_length=1, max_length=40)
    start: Point
    end: Point


class FaceConfig(Model):
    """Optional estimates. Off by default; nothing identifies a person and no face is stored."""

    enabled: bool = False
    attributes: list[FaceAttribute] = Field(default_factory=lambda: ["age", "gender", "emotion"])
    interval_s: float = Field(default=0.5, ge=0)
    min_face_px: int = Field(default=32, ge=16)


class ReviewConfig(Model):
    """A vision model, run by Ollama, gives a second opinion on each alert."""

    enabled: bool = False
    model: str = "lfm3-vl"
    url: str = Field(default="http://127.0.0.1:11434", pattern=r"^https?://")


class DisplayConfig(Model):
    show_speed: bool = False
    show_trails: bool = True
    show_confidence: bool = True
    output_size: Literal["480p", "720p", "1080p", "original"] = "720p"


class AppConfig(Model):
    model: ModelConfig = Field(default_factory=ModelConfig)
    classes: dict[int, ClassConfig] = Field(default_factory=_default_classes)
    hidden_classes: list[int] = Field(default_factory=list)
    behavior: BehaviorConfig = Field(default_factory=BehaviorConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    zones: list[ZoneConfig] = Field(default_factory=list)
    lines: list[LineConfig] = Field(default_factory=list)
    faces: FaceConfig = Field(default_factory=FaceConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    display: DisplayConfig = Field(default_factory=DisplayConfig)

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        for kind, items in (("zone", self.zones), ("line", self.lines)):
            names = [item.name for item in items]
            if len(names) != len(set(names)):
                raise ValueError(f"{kind} names must be unique")
        return self

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
