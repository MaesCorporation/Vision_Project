"""Where model files live, and how the ones we host nowhere are fetched on first use."""

from __future__ import annotations

import hashlib
import logging
import os
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


def cache_dir() -> Path:
    """The user's cache folder, or the current one where Windows or a sandbox forbids the first."""
    root = os.environ.get("VISION_PROJECT_CACHE")
    folders = [Path(root)] if root else [Path.home() / ".cache" / "vision-project", Path(".models")]
    for path in folders:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / f".write-test-{os.getpid()}"
            probe.touch()
            probe.unlink()
        except OSError:
            log.debug("Cannot write to %s", path)
        else:
            return path.resolve()
    raise RuntimeError(f"Cannot write to {folders[-1].resolve()}. Set VISION_PROJECT_CACHE.")


def fetch(name: str, url: str, sha256: str) -> Path:
    """Download ``url`` once, and refuse a file whose checksum does not match."""
    path = cache_dir() / name
    if path.exists():
        return path
    log.info("Downloading %s", name)
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - constant https URLs
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"Checksum mismatch for {name}: got {digest}")
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(data)
    partial.replace(path)
    return path
