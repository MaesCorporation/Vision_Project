"""Open a webcam, a file or a link with one call."""

from __future__ import annotations

from .base import SourceError, VideoSource
from .file import open_file
from .url import is_url, open_url
from .webcam import open_webcam

__all__ = ["SourceError", "VideoSource", "is_url", "open_source"]


def open_source(spec: str, quality: str = "high") -> VideoSource:
    """``spec`` is "webcam", a camera number, a file path or any video link."""
    spec = spec.strip()
    if spec.lower() == "webcam":
        return open_webcam(0)
    if spec.isdecimal():
        return open_webcam(int(spec))
    if is_url(spec):
        return open_url(spec, quality)
    return open_file(spec)
