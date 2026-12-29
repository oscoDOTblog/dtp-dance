"""Read and write video through ffmpeg.

ffmpeg handles the things that trip up OpenCV on phone footage: rotation flags,
variable frame rates and audio.
"""

import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Clip:
    """A stretch of a video, at the size and frame rate we process it at."""

    path: Path
    width: int
    height: int
    fps: Fraction
    start: float = 0.0
    duration: float | None = None

    def _input_args(self) -> list[str]:
        args = ["-ss", str(self.start)] if self.start else []
        if self.duration is not None:
            args += ["-t", str(self.duration)]
        return [*args, "-i", str(self.path)]


def open_clip(
    path: str | Path,
    start: float = 0.0,
    duration: float | None = None,
    max_fps: int = 30,
    max_short_side: int = 1080,
) -> Clip:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"No such file: {path}")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate,r_frame_rate:stream_side_data=rotation",
         "-of", "json", str(path)],
        capture_output=True, text=True,
    )  # fmt: skip
    streams = json.loads(probe.stdout or "{}").get("streams")
    if not streams:
        raise ValueError(f"No video found in {path}")
    stream = streams[0]

    width, height = stream["width"], stream["height"]
    rotation = next((int(d["rotation"]) for d in stream.get("side_data_list", []) if "rotation" in d), 0)
    if rotation % 180:
        width, height = height, width
    scale = min(1.0, max_short_side / min(width, height))
    # H.264 needs even sizes.
    width, height = (max(2, round(side * scale / 2) * 2) for side in (width, height))

    rate = stream["avg_frame_rate"]
    if rate.startswith("0/") or rate.endswith("/0"):
        rate = stream["r_frame_rate"]
    fps = min(Fraction(rate).limit_denominator(1001), Fraction(max_fps))
    return Clip(path, width, height, fps, start, duration)


def read_frames(clip: Clip) -> Iterator[np.ndarray]:
    """Yield RGB frames as (height, width, 3) uint8 arrays."""
    process = subprocess.Popen(
        ["ffmpeg", "-v", "error", *clip._input_args(), "-map", "0:v:0",
         "-vf", f"fps={clip.fps},scale={clip.width}:{clip.height}:flags=area",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )  # fmt: skip
    size = clip.width * clip.height * 3
    try:
        while len(data := process.stdout.read(size)) == size:
            yield np.frombuffer(data, np.uint8).reshape(clip.height, clip.width, 3)
    finally:
        # Kill before closing the pipe, or ffmpeg complains when we stop early.
        process.kill()
        process.stdout.close()
        process.wait()


def video_length(path: Path) -> float:
    """Length in seconds."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )  # fmt: skip
    try:
        return float(probe.stdout)
    except ValueError:
        raise ValueError(f"Can't tell how long {path.name} is") from None


def save_stills(clip: Clip, folder: Path, short_side: int) -> None:
    """Save every frame as a smaller JPEG: 000000.jpg, 000001.jpg..."""
    folder.mkdir(parents=True, exist_ok=True)
    scale = min(1.0, short_side / min(clip.width, clip.height))
    width, height = (round(side * scale / 2) * 2 for side in (clip.width, clip.height))
    done = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *clip._input_args(), "-map", "0:v:0",
         "-vf", f"fps={clip.fps},scale={width}:{height}:flags=area",
         "-q:v", "2", "-start_number", "0", str(folder / "%06d.jpg")],
        capture_output=True, text=True,
    )  # fmt: skip
    if done.returncode:
        raise RuntimeError(f"ffmpeg could not read the video: {done.stderr.strip()}")


class Writer:
    """Write RGB frames to an H.264 mp4, with the clip's original audio."""

    def __init__(self, output: Path, clip: Clip):
        self._process = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{clip.width}x{clip.height}",
             "-r", str(clip.fps), "-i", "-",
             *clip._input_args(),
             "-map", "0:v", "-map", "1:a:0?",
             # Tag the colors, or players guess and flat colors shift.
             "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             "-c:v", "libx264", "-crf", "14", "-preset", "medium",
             "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
             str(output)],
            stdin=subprocess.PIPE,
        )  # fmt: skip

    def write(self, frame: np.ndarray) -> None:
        self._process.stdin.write(frame.tobytes())

    def __enter__(self) -> "Writer":
        return self

    def __exit__(self, exc_type, *_) -> None:
        self._process.stdin.close()
        if self._process.wait() and exc_type is None:
            raise RuntimeError("ffmpeg could not write the output video")
