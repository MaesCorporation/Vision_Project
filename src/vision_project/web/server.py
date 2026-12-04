"""Local web interface. There is no login: it is meant to be opened on the same machine."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import statistics
import tempfile
import threading
import webbrowser
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import cv2
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Receive, Scope, Send

from ..config import ALL_RULES, AppConfig
from ..detection import available_backends
from ..faces import NOTICE
from ..pipeline import Result
from ..session import Session, SessionOptions
from ..sources import SourceError

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 4 * 2**30
STREAM_WIDTH = 1280
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class StartRequest(BaseModel):
    source: str = Field(min_length=1, max_length=2000)
    quality: Literal["fast", "high", "best"] = "high"
    skip: int = Field(0, ge=0, le=30)
    max_fps: float | None = Field(None, gt=0, le=240)
    record: bool = False


class Studio:
    """The one session the interface controls."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.session: Session | None = None
        self.folder = Path(tempfile.mkdtemp(prefix="vision-project-"))
        self._lock = threading.Lock()

    def start(self, request: StartRequest) -> None:
        with self._lock:
            if self.session:
                self.session.stop()
                self.session = None
            options = SessionOptions(
                source=request.source,
                quality=request.quality,
                skip=request.skip,
                max_fps=request.max_fps,
                record=self.new_recording() if request.record else None,
                realtime=True,
            )
            self.session = Session(self.config.model_copy(deep=True), options)
            self.session.start()

    def configure(self, config: AppConfig) -> None:
        with self._lock:
            if self.session and not self.session.done.is_set():
                self.session.configure(config)
            self.config = config

    def stop(self) -> None:
        with self._lock:
            if self.session:
                self.session.stop()

    def close(self) -> None:
        """Uploads and recordings do not outlive the app."""
        self.stop()
        shutil.rmtree(self.folder, ignore_errors=True)

    def new_recording(self) -> Path:
        return self.folder / f"recording-{datetime.now():%Y%m%d-%H%M%S-%f}.mp4"

    def current(self) -> Session:
        if self.session is None:
            raise HTTPException(409, "Nothing has been analysed yet")
        return self.session


class SameOrigin:
    """Refuse requests from other websites: they could otherwise watch the webcam."""

    def __init__(self, app: ASGIApp, any_host: bool) -> None:
        self.app, self.any_host = app, any_host

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode().lower(): v.decode("latin-1") for k, v in scope["headers"]}
            host, origin = headers.get("host", ""), headers.get("origin")
            known = self.any_host or urlsplit(f"//{host}").hostname in LOCAL_HOSTS
            if not known or (origin and urlsplit(origin).netloc != host):
                if scope["type"] == "websocket":
                    await receive()
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await JSONResponse({"detail": "Forbidden"}, 403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_app(config: AppConfig, any_host: bool = False) -> FastAPI:
    studio = Studio(config)
    app = FastAPI(title="Vision Project", docs_url=None, redoc_url=None)
    app.state.studio = studio
    app.add_middleware(SameOrigin, any_host=any_host)  # pyright: ignore[reportArgumentType]
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return {
            "config": studio.config.model_dump(mode="json"),
            "rules": ALL_RULES,
            "backends": ["auto", *available_backends()],
            "face_notice": NOTICE,
        }

    @app.put("/api/config")
    def put_config(new: AppConfig) -> dict[str, bool]:
        try:
            studio.configure(new)
        except ImportError as error:
            raise HTTPException(422, 'Face attributes need: pip install ".[faces]"') from error
        except (ValueError, RuntimeError, OSError) as error:
            raise HTTPException(422, str(error)) from error
        return {"ok": True}

    @app.post("/api/session")
    def start(request: StartRequest) -> dict[str, Any]:
        try:
            studio.start(request)
        except (SourceError, ValueError, RuntimeError, ImportError, OSError) as error:
            raise HTTPException(422, str(error)) from error
        return asdict(studio.current().source.info)

    @app.delete("/api/session")
    def stop() -> dict[str, bool]:
        studio.stop()
        return {"ok": True}

    @app.post("/api/session/pause")
    def pause(paused: Annotated[bool, Body(embed=True)]) -> dict[str, bool]:
        studio.current().pause(paused)
        return {"paused": paused}

    @app.post("/api/session/record")
    def record(on: Annotated[bool, Body(embed=True)]) -> dict[str, bool]:
        session = studio.current()
        if session.done.is_set():
            raise HTTPException(409, "The session is over")
        session.record(studio.new_recording() if on else None)
        return {"recording": on}

    @app.post("/api/upload")
    async def upload(request: Request, name: str) -> dict[str, str]:
        safe = re.sub(r"[^\w.-]", "_", Path(name).name)[-100:] or "video"
        path = studio.folder / f"upload-{safe}"
        size = 0
        with path.open("wb") as file:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "This file is too large")
                await run_in_threadpool(file.write, chunk)
        return {"source": str(path)}

    @app.get("/api/frame.jpg")
    def frame() -> Response:
        result = studio.current().latest
        if result is None:
            raise HTTPException(409, "No frame yet")
        return Response(_jpeg(result.frame.image, 90), media_type="image/jpeg")

    @app.get("/api/export/{name}")
    def export(name: str) -> Response:
        if name == "config.yaml":
            return _download(studio.config.to_yaml(), name, "application/yaml")
        session = studio.current()
        journal = session.pipeline.journal
        if name == "events.jsonl":
            return _download(journal.to_jsonl(), name, "application/x-ndjson")
        if name == "events.csv":
            return _download(journal.to_csv(), name, "text/csv")
        if name == "video.mp4":
            if session.recording:
                raise HTTPException(409, "Stop the recording first")
            if session.recorded is None:
                raise HTTPException(409, "Nothing was recorded")
            return FileResponse(session.recorded, filename="vision-project.mp4")
        raise HTTPException(404)

    @app.websocket("/ws")
    async def stream(socket: WebSocket) -> None:
        """The page asks for each frame, so a slow browser never builds up a delay."""
        await socket.accept()
        shown: tuple[Session, int] | None = None
        try:
            while True:
                request = await socket.receive_json()
                since, reviewed = int(request.get("event", 0)), int(request.get("review", 0))
                session = studio.session
                if session is None:
                    await asyncio.sleep(0.2)
                    await socket.send_json({"idle": True})
                    continue
                last = shown[1] if shown and shown[0] is session else -1
                result = await run_in_threadpool(_next_result, session, last)
                fresh = result is not None and result.frame.index != last
                state = await run_in_threadpool(_state, session, result, since, reviewed)
                await socket.send_json(state | {"image": fresh})
                if fresh and result is not None:
                    shown = (session, result.frame.index)
                    await socket.send_bytes(await run_in_threadpool(_jpeg, result.image, 80))
        except (WebSocketDisconnect, RuntimeError):
            log.debug("Page closed")

    return app


def _next_result(session: Session, last: int) -> Result | None:
    with session.changed:
        session.changed.wait_for(
            lambda: session.latest is not None and session.latest.frame.index != last, timeout=0.3
        )
        return session.latest


def _state(session: Session, result: Result | None, since: int, reviewed: int) -> dict[str, Any]:
    pipeline, info = session.pipeline, session.source.info
    classes = pipeline.config.classes
    state: dict[str, Any] = {
        "session": id(session),
        "source": info.label,
        "live": info.live,
        "duration": info.frame_count / info.fps,
        "detector": pipeline.detector.name,
        "calibration": pipeline.calibration.mode,
        "fps": round(session.fps, 1),
        "paused": session.paused,
        "recording": session.recording,
        "recorded": session.recorded is not None,
        "done": session.done.is_set(),
        "error": session.error,
        "totals": pipeline.totals(),
        "lines": pipeline.line_counts,
        "events": [asdict(e) for e in list(pipeline.journal.events)[-200:] if e.n > since],
        "reviews": [asdict(e) for e in pipeline.journal.reviewed[reviewed:]],
    }
    if result is None:
        return state
    inference = pipeline.timings["inference"][-30:]
    return state | {
        "t": round(result.frame.t, 2),
        "latency": round(statistics.fmean(inference), 1) if inference else 0,
        "tracks": [
            {
                "id": track.id,
                "cls": track.cls,
                "name": classes[track.cls].name,
                "status": track.status,
                "kmh": round(track.shown_mps * 3.6, 1),
                "alerts": result.alerts.get(track.id, []),
                "face": result.faces.get(track.id, {}),
            }
            for track in result.scene.tracks
            if track.cls in classes
        ],
    }


def _jpeg(image: Any, quality: int) -> bytes:
    if image.shape[1] > STREAM_WIDTH:
        scale = STREAM_WIDTH / image.shape[1]
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def _download(text: str, name: str, media_type: str) -> Response:
    headers = {"Content-Disposition": f'attachment; filename="{name}"'}
    return Response(text, media_type=media_type, headers=headers)


def serve(config: AppConfig, host: str, port: int, open_browser: bool) -> None:
    local = host in LOCAL_HOSTS
    if not local:
        log.warning("Anyone who can reach %s:%d can use this app and its cameras", host, port)
    app = create_app(config, any_host=not local)
    url = f"http://{'localhost' if not local else host}:{port}"
    log.info("Interface: %s", url)
    if open_browser:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    finally:
        app.state.studio.close()
