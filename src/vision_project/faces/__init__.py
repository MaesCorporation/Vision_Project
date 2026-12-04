"""Optional age, gender and emotion estimates.

Nothing here can identify anyone: no face template is computed, compared or stored. Images stay in
memory for the time of one inference, and only averaged estimates are kept.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..config import FaceAttribute, FaceConfig
from ..models import fetch
from ..types import TrackedBox

NOTICE = (
    "Face attributes are rough estimates, for education and research. Tell the people you film, "
    "and have a legal basis (GDPR). The EU AI Act bans emotion recognition at work and in schools."
)
EMOTIONS = ("neutral", "happy", "sad", "surprised", "angry")
OMZ = "https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/models_bin/1"
AGE_GENDER, EMOTION = "age-gender-recognition-retail-0013", "emotions-recognition-retail-0003"
FILES = {
    f"{AGE_GENDER}.xml": "1f782803ee26efb41af72affad34b5c60ff736de60507dedeccaeb4f47b1b6c6",
    f"{AGE_GENDER}.bin": "827dd202bea64dd755ed2b767ef8625e89d84b27dd14ed53a9d194592fa90d3a",
    f"{EMOTION}.xml": "11768c788fdf242ac93fa749504674878e3c797a5dce5b1d874e387a6b88f1fc",
    f"{EMOTION}.bin": "faaef5507627692057ac3b4dcd465de23568d59677f0f71c36d06bb9947904da",
}
YUNET_URL = (
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/"
    "face_detection_yunet_2023mar.onnx"
)
YUNET_SHA = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SEARCH_WIDTH = 960
MIN_SEEN = 3  # estimates from fewer looks than this are not shown


@dataclass
class FaceEstimate:
    seen: int = 0
    last_t: float = 0.0
    _age: float = 0.0
    _female: float = 0.0
    _emotion: np.ndarray = field(default_factory=lambda: np.zeros(len(EMOTIONS)))

    def add(self, t: float, age: float, female: float, emotion: np.ndarray) -> None:
        self.seen += 1
        self.last_t = t
        # Age and gender do not change: average everything. Emotion does: favour the recent looks.
        self._age += (age - self._age) / self.seen
        self._female += (female - self._female) / self.seen
        self._emotion += (emotion - self._emotion) * max(0.4, 1 / self.seen)

    def labels(self, wanted: list[FaceAttribute]) -> dict[str, str]:
        if self.seen < MIN_SEEN:
            return {}
        decade = int(self._age // 10 * 10)
        gender = max(self._female, 1 - self._female)
        top = int(self._emotion.argmax())
        values = {
            "age": f"{decade}-{decade + 9}",
            "gender": ("female" if self._female > 0.5 else "male") if gender > 0.7 else "uncertain",
            "emotion": EMOTIONS[top] if self._emotion[top] > 0.5 else "uncertain",
        }
        return {name: values[name] for name in wanted}


class FaceAnalyzer:
    def __init__(self) -> None:
        import openvino as ov

        paths = {
            name: fetch(name, f"{OMZ}/{Path(name).stem}/FP32/{name}", sha)
            for name, sha in FILES.items()
        }
        core = ov.Core()
        self._age_gender = core.compile_model(str(paths[f"{AGE_GENDER}.xml"]), "CPU")
        self._emotion = core.compile_model(str(paths[f"{EMOTION}.xml"]), "CPU")
        yunet = fetch("face_detection_yunet_2023mar.onnx", YUNET_URL, YUNET_SHA)
        self._finder = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), 0.7)
        self._next_t = float("-inf")
        self.estimates: dict[int, FaceEstimate] = {}

    def update(self, t: float, image: np.ndarray, boxes: list[TrackedBox], cfg: FaceConfig) -> None:
        people = [box for box in boxes if box.id is not None and box.cls == 0]
        if t < self._next_t or not people:
            return
        self._next_t = t + cfg.interval_s
        for x, y, w, h in self._faces(image):
            owner = _owner(x + w / 2, y + h / 2, people)
            crop = _square_crop(image, x, y, w, h)
            if owner is None or min(w, h) < cfg.min_face_px or crop.size == 0:
                continue
            result = self._age_gender(cv2.dnn.blobFromImage(crop, size=(62, 62)))
            emotion = self._emotion(cv2.dnn.blobFromImage(crop, size=(64, 64)))[0].ravel()
            age = float(result["age_conv3"].ravel()[0]) * 100
            estimate = self.estimates.setdefault(owner, FaceEstimate())
            estimate.add(t, age, float(result["prob"].ravel()[0]), emotion)

    def _faces(self, image: np.ndarray) -> list[tuple[float, float, float, float]]:
        scale = min(1.0, SEARCH_WIDTH / image.shape[1])
        small = cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image
        self._finder.setInputSize((small.shape[1], small.shape[0]))
        faces = self._finder.detect(small)[1]
        return [] if faces is None else [tuple(row) for row in (faces[:, :4] / scale).tolist()]

    def summary(self, wanted: list[FaceAttribute]) -> dict[str, dict[str, int]]:
        """Anonymous totals: nothing in it points to one track."""
        totals: dict[str, Counter[str]] = {name: Counter() for name in wanted}
        for estimate in self.estimates.values():
            for name, value in estimate.labels(wanted).items():
                totals[name][value] += 1
        return {name: dict(sorted(counter.items())) for name, counter in totals.items()}


def _owner(x: float, y: float, people: list[TrackedBox]) -> int | None:
    """The smallest person box whose upper half holds the face."""
    holders = []
    for person in people:
        x1, y1, x2, y2 = person.xyxy
        if x1 <= x <= x2 and y1 <= y <= (y1 + y2) / 2:
            holders.append(((x2 - x1) * (y2 - y1), person.id))
    return min(holders)[1] if holders else None


def _square_crop(image: np.ndarray, x: float, y: float, w: float, h: float) -> np.ndarray:
    half = max(w, h) * 0.6
    cx, cy = x + w / 2, y + h / 2
    top, left = max(0, int(cy - half)), max(0, int(cx - half))
    return image[top : int(cy + half), left : int(cx + half)]
