"""flat-color-web: the same thing in a browser window. Runs on this computer only."""

import argparse
import functools
import hashlib
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from video_core.segment import CACHE_DIR
from video_core.video import open_clip, video_length

from ..project import Project, Settings
from ..style import PALETTE

STATIC = Path(__file__).parent / "static"
HAS_SAM3 = sys.platform == "darwin" and platform.machine() == "arm64"


class Stopped(Exception):
    """The person pressed Stop."""


@dataclass
class Job:
    kind: Literal["find", "export"]
    step: str
    done: int = 0
    total: int = 0
    seconds_left: float | None = None
    frame: int | None = None  # the frame looked at last
    state: Literal["running", "finished", "stopped", "failed"] = "running"
    error: str | None = None
    stop: threading.Event = field(default_factory=threading.Event)

    def update(self, done: int, total: int, elapsed: float | None = None, frame: int | None = None) -> None:
        if self.stop.is_set():
            raise Stopped
        self.done, self.total, self.frame = done, total, frame
        self.seconds_left = elapsed / done * (total - done) if elapsed is not None else None

    def summary(self) -> dict:
        names = ("kind", "step", "done", "total", "seconds_left", "frame", "state", "error")
        return {name: getattr(self, name) for name in names}


class Session:
    """What is open right now. One person, one video at a time."""

    def __init__(self):
        self.video: Path | None = None
        self.length = 0.0
        self.trim = (0.0, 0.0)
        self.model = "sam3" if HAS_SAM3 else "fast"
        self.project: Project | None = None  # set once its dancers are found
        self.finding: Project | None = None
        self.job: Job | None = None
        self.exported: Path | None = None
        self.drawing = threading.Lock()
        # Always the same thread: the SAM 3 library ties its work to the thread it started on.
        self._worker = ThreadPoolExecutor(max_workers=1)

    def open(self, path: Path) -> None:
        open_clip(path)  # raises if it isn't a video
        self.length = video_length(path)
        self.video = path
        self.trim = (0.0, min(5.0, self.length))
        self.project = self.finding = self.job = self.exported = None

    def busy(self) -> bool:
        return self.job is not None and self.job.state == "running"

    def start(self, job: Job, work) -> None:
        if self.busy():
            raise HTTPException(409, "Something is still running. Stop it first.")
        self.job = job

        def run():
            try:
                work(job)
                job.state = "finished"
            except Stopped:
                job.state = "stopped"
            except Exception as error:  # noqa: BLE001 - shown to the person, whatever it is
                job.state, job.error = "failed", str(error) or type(error).__name__

        self._worker.submit(run)


session = Session()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
# Only answer pages this server sent, so other websites can't use it behind your back.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@app.middleware("http")
async def same_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and origin != f"http://{request.headers.get('host')}":
        return JSONResponse({"detail": "Not allowed"}, status_code=403)
    response = await call_next(request)
    if not request.url.path.startswith("/api/video"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ValueError)
async def bad_value(_: Request, error: ValueError):
    return JSONResponse({"detail": str(error)}, status_code=400)


HexColor = Field(pattern=r"^#[0-9a-fA-F]{6}$")


class ColorPair(BaseModel):
    background: str = HexColor
    dancer: str = HexColor


class LookSettings(BaseModel):
    keep: list[int] | None = None
    palette: list[ColorPair] = Field(min_length=1, max_length=500)
    black_shift: float = Field(0, ge=-120, le=120)
    lines: float = Field(1, ge=0, le=4)
    shadows: Literal["off", "real", "fake"] = "off"

    def settings(self, project: Project) -> Settings:
        if self.keep is not None and any(not 0 <= i < len(project.dancers) for i in self.keep):
            raise ValueError("That dancer isn't in this clip.")
        return Settings(
            keep=None if self.keep is None else tuple(sorted(set(self.keep))),
            palette=tuple((_rgb(p.background), _rgb(p.dancer)) for p in self.palette),
            black_shift=self.black_shift,
            lines=self.lines,
            shadows=self.shadows,
        )


class FindRequest(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    model: Literal["sam3", "fast"]


class FrameRequest(BaseModel):
    frame: int = Field(ge=0)
    look: LookSettings
    view: Literal["result", "dancers"] = "result"


class PickRequest(BaseModel):
    frame: int = Field(ge=0)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


@app.get("/api/state")
def state() -> dict:
    video = session.video
    project = session.project
    return {
        "has_sam3": HAS_SAM3,
        "palette": [{"background": _hex(b), "dancer": _hex(d)} for b, d in PALETTE],
        "video": video and {"name": video.name, "length": session.length, "id": _video_id()},
        "trim": session.trim,
        "model": session.model,
        "job": session.job and session.job.summary(),
        "project": project and {
            "frames": project.frame_count,
            "fps": float(project.clip.fps),
            "width": project.clip.width,
            "height": project.clip.height,
            "shots": [shot.start for shot in project.shots],
            "dancers": [{"shot": d.shot, "lasting": i in project.lasting()} for i, d in enumerate(project.dancers)],
            "main": project.kept(Settings()),
        },
        "exported": session.exported and str(session.exported).replace(str(Path.home()), "~", 1),
    }  # fmt: skip


@app.post("/api/video")
async def upload(request: Request, name: str) -> dict:
    """Takes the file itself as the request body."""
    if session.busy():
        raise HTTPException(409, "Something is still running. Stop it first.")
    folder = CACHE_DIR / "videos"
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / f"incoming-{id(request)}"
    digest = hashlib.sha256()
    try:
        with partial.open("wb") as file:
            async for chunk in request.stream():
                digest.update(chunk)
                file.write(chunk)
        # Named by content, so dropping the same video again finds its saved dancers.
        home = folder / digest.hexdigest()[:16]
        existing = next(home.iterdir(), None) if home.exists() else None
        if existing is None:
            try:
                open_clip(partial)
            except ValueError:
                raise ValueError(f"{Path(name).name} isn't a video. Try an .mp4 or .mov file.") from None
            home.mkdir(exist_ok=True)
            existing = home / _safe_name(name)
            partial.rename(existing)
        session.open(existing)
    finally:
        partial.unlink(missing_ok=True)
    return state()


@app.get("/api/video/{video_id}")
def original_video(video_id: str) -> FileResponse:
    if session.video is None or video_id != _video_id():
        raise HTTPException(404)
    return FileResponse(session.video)


@app.post("/api/close")
def close() -> dict:
    if session.busy():
        raise HTTPException(409, "Something is still running. Stop it first.")
    session.video = session.project = session.finding = session.job = session.exported = None
    return state()


@app.post("/api/trim")
def back_to_trim() -> dict:
    if session.busy():
        raise HTTPException(409, "Something is still running. Stop it first.")
    session.project = session.finding = session.job = session.exported = None
    return state()


@app.post("/api/find")
def find(request: FindRequest) -> dict:
    if session.video is None:
        raise HTTPException(409, "Open a video first.")
    if request.model == "sam3" and not HAS_SAM3:
        raise ValueError("SAM 3 needs an Apple Silicon Mac.")
    if request.end <= request.start:
        raise ValueError("The end must come after the start.")
    whole = request.start == 0 and request.end >= session.length - 0.05
    clip = open_clip(session.video, request.start, None if whole else round(request.end - request.start, 3))
    project = Project(clip, fast=request.model == "fast")

    def work(job: Job) -> None:
        session.trim, session.model = (request.start, request.end), request.model
        project.find_shots()
        project.save_previews()
        job.update(0, 0)
        job.step = "Finding dancers"
        session.finding = project
        project.find_dancers(job.update)
        job.step = "Choosing what to paint black"
        project.looks(Settings())
        session.project, session.finding = project, None

    session.start(Job("find", "Reading the video"), work)
    session.project = session.exported = None
    return state()


@app.get("/api/found/{frame}")
def found(frame: int) -> Response:
    """A small picture of a frame the model just looked at, with the people it found."""
    project = session.finding
    if project is None or not project.store.has(frame):
        raise HTTPException(404)
    image = project.store.thumbnail(frame)
    labels = cv2.resize(project.store.labels(frame), image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    background, dancer = PALETTE[0]
    flat = np.empty_like(image)
    flat[:] = background
    flat[labels > 0] = dancer
    return _png(flat)


@app.post("/api/frame")
def frame(request: FrameRequest) -> Response:
    project = _open_project()
    settings = request.look.settings(project)
    number = min(request.frame, project.frame_count - 1)
    with session.drawing:
        shot = project.shot_of(number)
        if request.view == "dancers":
            color = settings.palette[shot % len(settings.palette)][0]
            return _png(project.cast_picture(number, project.kept(settings), color))
        problem = project.shadow_problem(shot, settings)
        picture = _result(project, number, settings)
    return Response(picture, media_type="image/png", headers={"X-Shadow-Problem": problem} if problem else None)


@app.post("/api/pick")
def pick(request: PickRequest) -> dict:
    project = _open_project()
    with session.drawing:
        return {"dancer": project.dancer_at(min(request.frame, project.frame_count - 1), request.x, request.y)}


@app.post("/api/export")
def export(look: LookSettings) -> dict:
    project = _open_project()
    settings = look.settings(project)
    if settings.keep == ():
        raise ValueError("Keep at least one dancer.")
    folder = _export_folder()
    output = _unused(folder / f"{project.clip.path.stem}-flat.mp4")

    def work(job: Job) -> None:
        # Drawing keeps notes between frames, so previews wait their turn.
        project_copy = _fresh(project)
        project_copy.render(output, settings, job.update)
        session.exported = output

    session.start(Job("export", "Exporting"), work)
    session.exported = None
    return state()


@app.post("/api/stop")
def stop() -> dict:
    if session.job:
        session.job.stop.set()
    return state()


@app.get("/api/exported")
def exported() -> FileResponse:
    if session.exported is None or not session.exported.exists():
        raise HTTPException(404, "The exported video isn't there any more.")
    return FileResponse(session.exported)


@app.post("/api/edit")
def back_to_edit() -> dict:
    session.exported = None
    return state()


@app.post("/api/reveal")
def reveal() -> dict:
    if session.exported is None or not session.exported.exists():
        raise HTTPException(404, "The exported video isn't there any more.")
    if sys.platform == "darwin":
        subprocess.run(["open", "-R", str(session.exported)], check=False)
    else:
        subprocess.run(["xdg-open", str(session.exported.parent)], check=False)
    return {}


app.mount("/", StaticFiles(directory=STATIC, html=True))


def _open_project() -> Project:
    if session.project is None:
        raise HTTPException(409, "Find the dancers first.")
    return session.project


def _fresh(project: Project) -> Project:
    """The same clip and dancers, with its own shadow finder."""
    fresh = Project.__new__(Project)
    fresh.__dict__.update(project.__dict__)
    return fresh


def _video_id() -> str:
    return hashlib.sha256(str(session.video).encode()).hexdigest()[:12]


def _export_folder() -> Path:
    movies = Path.home() / "Movies"
    folder = (movies if movies.is_dir() else Path.home()) / "dtp-dance"
    folder.mkdir(exist_ok=True)
    return folder


def _unused(path: Path) -> Path:
    number, result = 2, path
    while result.exists():
        result = path.with_stem(f"{path.stem}-{number}")
        number += 1
    return result


def _safe_name(name: str) -> str:
    return re.sub(r"[^\w .()-]", "_", Path(name).name).lstrip(".")[-120:] or "video"


def _rgb(color: str) -> tuple[int, int, int]:
    return tuple(bytes.fromhex(color[1:]))


def _hex(color: tuple[int, int, int]) -> str:
    return "#" + bytes(color).hex()


def _encode(image: np.ndarray) -> bytes:
    # PNG keeps the flat background exactly the color of the page around it.
    _, data = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return data.tobytes()


def _png(image: np.ndarray) -> Response:
    return Response(_encode(image), media_type="image/png")


@functools.lru_cache(maxsize=1000)  # about 50 MB; makes the second time through play smoothly
def _result(project: Project, number: int, settings: Settings) -> bytes:
    return _encode(project.preview(number, settings))


def main() -> None:
    parser = argparse.ArgumentParser(prog="flat-color-web", description="Make flat-color dance videos in your browser")
    parser.add_argument("video", type=Path, nargs="?", help="open this video straight away")
    parser.add_argument("--port", type=int, default=8420)
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    args = parser.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("Error: ffmpeg is missing. Install it with: brew install ffmpeg")
    if args.video:
        try:
            session.open(args.video.expanduser())
        except ValueError as error:
            sys.exit(f"Error: {error}")

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", args.port))
    except OSError:
        sys.exit(f"Error: port {args.port} is taken. Is flat-color-web already open? If not, try --port {args.port + 1}")
    listener.listen()
    address = f"http://localhost:{args.port}"
    print(f"flat-color is open at {address}\nPress Ctrl+C here to quit.")
    if not args.no_browser:
        webbrowser.open(address)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=1))

    # Quitting should also end a running job. Its finished frames are already saved.
    try:
        server.run(sockets=[listener])
    except KeyboardInterrupt:
        pass
    if session.job:
        session.job.stop.set()


if __name__ == "__main__":
    main()
