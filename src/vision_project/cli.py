"""Command line: "run" analyses a source, "ui" opens the interface."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Literal

import cv2
import typer
from pydantic import ValidationError

from .config import AppConfig, Backend
from .events import format_summary
from .faces import NOTICE
from .pipeline import Result
from .render.recorder import fit
from .review import ReviewError
from .session import Session, SessionOptions
from .sources import SourceError

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
log = logging.getLogger("vision_project")
WINDOW = "Vision Project - press q to quit"


@app.callback()
def _setup(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(format="%(levelname)-7s %(message)s", level=logging.WARNING)
    log.setLevel(logging.DEBUG if verbose else logging.INFO)


def _load(path: Path | None) -> AppConfig:
    if path is None:
        return AppConfig()
    try:
        return AppConfig.load(path)
    except (OSError, ValidationError, ValueError) as error:
        typer.secho(f"Invalid configuration {path}: {error}", fg="red", err=True)
        raise typer.Exit(2) from error


@app.command()
def run(
    source: Annotated[str, typer.Option(help="webcam, camera number, file or any link")] = "webcam",
    config_file: Annotated[Path | None, typer.Option("--config", help="YAML settings")] = None,
    model: Annotated[str | None, typer.Option(help="YOLO weights")] = None,
    backend: Annotated[Backend | None, typer.Option(help="Inference engine")] = None,
    conf: Annotated[float | None, typer.Option(help="Confidence threshold")] = None,
    imgsz: Annotated[int | None, typer.Option(help="Network input size (480 is faster)")] = None,
    half: Annotated[bool, typer.Option("--half", help="FP16, NVIDIA only")] = False,
    skip: Annotated[int, typer.Option(min=0, help="Frames to skip between two analyses")] = 0,
    max_fps: Annotated[
        float | None, typer.Option(min=0.1, help="Analyse at most this rate")
    ] = None,
    quality: Annotated[
        Literal["fast", "high", "best"], typer.Option(help="Links: 480p, 720p or 1080p")
    ] = "high",
    save: Annotated[bool, typer.Option("--save", help="Export the annotated video")] = False,
    output: Annotated[Path, typer.Option(help="Where --save writes")] = Path("output.mp4"),
    output_size: Annotated[
        Literal["480p", "720p", "1080p", "original"] | None, typer.Option()
    ] = None,
    events: Annotated[Path | None, typer.Option(help="Event journal, .jsonl or .csv")] = None,
    no_behavior: Annotated[bool, typer.Option("--no-behavior", help="Disable alerts")] = False,
    speed: Annotated[bool, typer.Option("--speed", help="Show speeds in km/h")] = False,
    meter_per_pixel: Annotated[float | None, typer.Option(help="Simple speed calibration")] = None,
    face_attributes: Annotated[
        bool, typer.Option("--face-attributes", help="Estimate age, gender and emotion")
    ] = False,
    review: Annotated[
        bool, typer.Option("--review", help="Check alerts with a local AI (needs Ollama)")
    ] = False,
    display: Annotated[bool, typer.Option("--display/--no-display", help="Show a window")] = True,
) -> None:
    """Analyse a webcam, a file or a link."""
    config = _load(config_file)
    try:
        for section, name, value in (
            (config.model, "weights", model),
            (config.model, "backend", backend),
            (config.model, "confidence", conf),
            (config.model, "imgsz", imgsz),
            (config.model, "half", half or None),
            (config.behavior, "enabled", [] if no_behavior else None),
            (config.calibration, "meter_per_pixel", meter_per_pixel),
            (config.display, "show_speed", speed or None),
            (config.display, "output_size", output_size),
            (config.faces, "enabled", face_attributes or None),
            (config.review, "enabled", review or None),
        ):
            if value is not None:
                setattr(section, name, value)
        options = SessionOptions(
            source, quality, skip, max_fps, output if save else None, realtime=display
        )
        session = Session(config, options)
    except (SourceError, ReviewError, ValidationError, ValueError) as error:
        typer.secho(str(error), fg="red", err=True)
        raise typer.Exit(1) from error
    session.start()
    try:
        session.wait(_Window(session) if display else None)
        session.wait_reviews()
    except KeyboardInterrupt:
        log.info("Interrupted")
    finally:
        session.stop()
        if display:
            _close_windows()
    typer.echo("\nSession summary\n" + format_summary(session.pipeline.summary()))
    if events:
        session.pipeline.journal.save(events)
        typer.echo(f"  events saved to    {events}")
    if save:
        typer.echo(f"  video saved to     {output}")
    if session.error:
        typer.secho(f"Stopped early: {session.error}", fg="red", err=True)
        raise typer.Exit(1)


class _Window:
    """Shows results, and lets the analysis go on if there is no screen."""

    def __init__(self, session: Session) -> None:
        self._session = session
        self._usable = True

    def __call__(self, result: Result) -> None:
        if not self._usable:
            return
        try:
            cv2.imshow(WINDOW, fit(result.image, self._session.output_size))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self._session.stop()
        except cv2.error:
            log.warning("No screen available: continuing without display")
            self._usable = False


def _close_windows() -> None:
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        log.debug("No window to close")


@app.command()
def ui(
    host: Annotated[str, typer.Option(help="Keep 127.0.0.1 unless you trust the network")] = (
        "127.0.0.1"
    ),
    port: Annotated[int, typer.Option()] = 8000,
    config_file: Annotated[Path | None, typer.Option("--config", help="YAML settings")] = None,
    open_browser: Annotated[bool, typer.Option("--open/--no-open")] = True,
) -> None:
    """Open the web interface."""
    try:
        from .web.server import serve
    except ImportError as error:
        typer.secho('The interface needs: pip install ".[ui]"', fg="red", err=True)
        raise typer.Exit(1) from error
    serve(_load(config_file), host, port, open_browser)


@app.command()
def init(path: Annotated[Path, typer.Argument()] = Path("vision.yaml")) -> None:
    """Write a configuration file with every setting and its default."""
    if path.exists():
        typer.secho(f"{path} already exists", fg="red", err=True)
        raise typer.Exit(1)
    path.write_text(AppConfig().to_yaml(), encoding="utf-8")
    typer.echo(f"Wrote {path}")


@app.command()
def backends() -> None:
    """List the inference engines usable here, in the order "auto" tries them."""
    from .detection import available_backends

    typer.echo("\n".join(available_backends()))
    typer.echo(f"\nFace attributes: {NOTICE}")


def main() -> None:
    app(prog_name="python -m vision_project")
