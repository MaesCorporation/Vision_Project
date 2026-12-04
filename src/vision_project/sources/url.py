"""Video links: YouTube and the other sites yt-dlp supports, direct files, HLS and RTSP cameras."""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import urlsplit

import cv2

from .base import SourceError, VideoSource

STREAM_SCHEMES = {"rtsp", "rtsps", "rtmp", "rtmps", "srt", "udp"}
DIRECT_SUFFIXES = (".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".ts", ".mjpg", ".mjpeg")
MAX_HEIGHT = {"fast": 480, "high": 720, "best": 1080}
TIMEOUT_MS = 15_000
MAX_WAIT_S = 15.0


def is_url(spec: str) -> bool:
    return urlsplit(spec).scheme.lower() in STREAM_SCHEMES | {"http", "https"}


def _capture(url: str) -> cv2.VideoCapture:
    params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS]
    params += [cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS]
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)


def open_url(url: str, quality: str = "high") -> VideoSource:
    parts = urlsplit(url)
    host = parts.hostname or "stream"  # never log the full link: it may hold a camera password
    path = parts.path.lower()
    if parts.scheme.lower() in STREAM_SCHEMES or path.endswith((".m3u8", ".mjpg", ".mjpeg")):
        segmented = path.endswith(".m3u8")
        return VideoSource(lambda: _capture(url), host, live=True, retry=True, segmented=segmented)
    if path.endswith(DIRECT_SUFFIXES):
        return VideoSource(lambda: _capture(url), host, live=False)
    info = _resolve(url, MAX_HEIGHT.get(quality, 720))
    live = bool(info.get("is_live"))
    segmented = live and "m3u8" in str(info.get("protocol"))

    def opener() -> cv2.VideoCapture:
        cap = _capture(info["url"])
        wait = float(info.get("available_at") or 0) + 1.0 - time.time()
        if not cap.isOpened() and wait > 0:  # YouTube refuses some links for a few seconds
            time.sleep(min(wait, MAX_WAIT_S))
            cap = _capture(info["url"])
        return cap

    title = str(info.get("title") or "video")
    return VideoSource(opener, title, live=live, retry=live, segmented=segmented)


def _resolve(url: str, height: int) -> dict[str, Any]:
    try:
        import yt_dlp
        from yt_dlp.utils import DownloadError
    except ImportError as error:
        raise SourceError('This link needs: pip install ".[youtube]"') from error
    # Only the picture is needed, so a video-only stream is fine. H.264 decodes everywhere.
    wanted = (
        f"bestvideo[height<={height}][vcodec^=avc1]/best[height<={height}]"
        f"/bestvideo[height<={height}]/best"
    )
    options = {"format": wanted, "quiet": True, "no_warnings": True, "noplaylist": True}
    try:
        with yt_dlp.YoutubeDL(options) as ydl:  # pyright: ignore[reportArgumentType]
            info: Any = ydl.extract_info(url, download=False)
    except DownloadError as error:
        raise SourceError(f"Cannot read this link: {error}") from error
    if info and info.get("entries"):
        info = next(iter(info["entries"]), None)
    if not info or not info.get("url"):
        raise SourceError("No playable video found at this link")
    return info
