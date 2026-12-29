"""One clip from start to finish. The command and the web app both run on this."""

import functools
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from video_core.masks import MaskStore, Progress, find_people, key_frames
from video_core.segment import Fast, Sam3
from video_core.shadows import ShadowFinder
from video_core.shots import find_shots
from video_core.track import Dancer, find_dancers, frames_with_masks, main_dancers, masks_at
from video_core.video import Clip, Writer, read_frames, save_stills

from .cast import CastShadow
from .style import PALETTE, Color, Look, auto_black, clear_haze, draw

PREVIEW_SHORT_SIDE = 720


@dataclass(frozen=True)
class Settings:
    keep: tuple[int, ...] | None = None  # places in Project.dancers; None picks the main ones
    palette: tuple[tuple[Color, Color], ...] = field(default=tuple(PALETTE))  # (background, dancer), in turn per shot
    black: float | None = None  # brightness 0-255; None chooses it per shot
    black_shift: float = 0.0  # added to the chosen one
    lines: float = 1.0
    shadows: Literal["off", "real", "fake"] = "off"


class Project:
    def __init__(self, clip: Clip, fast: bool = False, every: int = 2, resolution: int = 1008):
        self.clip = clip
        # The fast model remembers earlier frames, so it needs all of them.
        self._every = 1 if fast else every
        self._load = Fast if fast else lambda: Sam3(resolution)
        settings = {"model": "fast"} if fast else {"model": Sam3.MODEL, "resolution": resolution, "every": every}
        self.store = MaskStore(clip, settings)
        self.shots: list[range] = []
        self.keys: list[list[int]] = []
        self.dancers: list[Dancer] = []

    @property
    def frame_count(self) -> int:
        return self.shots[-1].stop if self.shots else 0

    def find_shots(self) -> None:
        self.shots = find_shots(read_frames(self.clip))
        if not self.shots:
            raise ValueError("There are no frames in this part of the video.")
        self.keys = key_frames(self.shots, self._every)

    def find_dancers(self, report: Progress | None = None) -> int:
        """Returns how many frames the model had to look at. 0 means all were saved earlier."""
        looked_at = find_people(self.clip, self.store, [k for shot in self.keys for k in shot], self._load, report)
        self.dancers = find_dancers(self.store, self.keys)
        if not self.dancers:
            raise ValueError("No people found in this clip.")
        return looked_at

    def kept(self, settings: Settings) -> tuple[int, ...]:
        return tuple(main_dancers(self.dancers)) if settings.keep is None else settings.keep

    @functools.lru_cache(maxsize=1)  # noqa: B019
    def lasting(self) -> frozenset[int]:
        """Everyone who is there for at least half a second, plus the main dancers."""
        fps = float(self.clip.fps)
        long = {i for i, d in enumerate(self.dancers) if max(d.labels) - min(d.labels) >= fps / 2}
        return frozenset(long | set(main_dancers(self.dancers)))

    def looks(self, settings: Settings) -> list[Look]:
        """One look per shot. A fixed cutoff for the whole shot keeps black areas from flickering."""
        looks = []
        for shot, chosen in enumerate(self._auto_black(self.kept(settings))):
            cutoff = chosen if settings.black is None else settings.black
            background, dancer = settings.palette[shot % len(settings.palette)]
            looks.append(Look(background, dancer, float(np.clip(cutoff + settings.black_shift, 0, 255)), settings.lines))
        return looks

    @functools.lru_cache(maxsize=32)  # noqa: B019 - a project lives as long as its cache should
    def _auto_black(self, kept: tuple[int, ...]) -> list[float]:
        levels = []
        for shot in range(len(self.shots)):
            cast = [self.dancers[i] for i in kept if self.dancers[i].shot == shot]
            pixels = [self._brightness(d, f) for d in cast for f in list(d.labels)[::5]]
            levels.append(auto_black(np.concatenate(pixels)) if pixels else 0.0)
        return levels

    def _brightness(self, dancer: Dancer, frame: int) -> np.ndarray:
        gray = cv2.cvtColor(self.store.thumbnail(frame), cv2.COLOR_RGB2GRAY)
        person = self.small_mask(dancer, frame, gray.shape)
        return clear_haze(gray, person)[person].astype(np.uint8)

    def small_mask(self, dancer: Dancer, frame: int, shape: tuple[int, int]) -> np.ndarray:
        mask = (self.store.labels(frame) == dancer.labels[frame]).astype(np.uint8)
        return cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)

    @functools.lru_cache(maxsize=None)  # noqa: B019
    def shadow_finder(self, shot: int) -> ShadowFinder:
        return ShadowFinder(self.store, self.keys[shot])

    @functools.lru_cache(maxsize=None)  # noqa: B019
    def _caster(self, dancer: int) -> CastShadow:
        return CastShadow(self.store, self.dancers[dancer], float(self.clip.fps))

    def shadow_problem(self, shot: int, settings: Settings) -> str | None:
        """Why there is no real shadow in this shot, if one was asked for."""
        if settings.shadows != "real":
            return None
        finder = self.shadow_finder(shot)
        if finder.camera_moves:
            return "the camera moves too much"
        return None if finder.has_shadows else "no clear shadows found"

    def _draw(self, number: int, shot: int, image: np.ndarray, masks: dict[int, np.ndarray], settings: Settings) -> np.ndarray:
        shadow = None
        if settings.shadows == "real" and self.shadow_finder(shot).has_shadows:
            shadow = self.shadow_finder(shot)(image, list(masks.values()))
        elif settings.shadows == "fake" and masks:
            shadow = np.max([self._caster(i)(mask, number) for i, mask in masks.items()], axis=0)
        return draw(image, list(masks.values()), self.looks(settings)[shot], shadow)

    def render(self, output: Path, settings: Settings, report: Callable[[int, int], None] | None = None) -> None:
        kept = self.kept(settings)
        partial = output.with_name(f".{output.stem}-partial{output.suffix}")
        try:
            with Writer(partial, self.clip) as writer:
                played = frames_with_masks(read_frames(self.clip), self.keys, self.store, [self.dancers[i] for i in kept])
                for number, (shot, image, masks) in enumerate(played):
                    masks = {kept[place]: mask for place, mask in masks.items()}
                    writer.write(self._draw(number, shot, image, masks, settings))
                    if report:
                        report(number + 1, self.frame_count)
            partial.replace(output)
        finally:
            partial.unlink(missing_ok=True)

    # Single frames, for looking around in a clip. Smaller than the export, and otherwise the same.

    def save_previews(self) -> None:
        folder = self.store.folder / f"preview-{PREVIEW_SHORT_SIDE}"
        if not (folder / "done").exists():
            save_stills(self.clip, folder, PREVIEW_SHORT_SIDE)
            (folder / "done").touch()

    @functools.lru_cache(maxsize=24)  # noqa: B019
    def original(self, frame: int) -> np.ndarray:
        path = self.store.folder / f"preview-{PREVIEW_SHORT_SIDE}" / f"{frame:06d}.jpg"
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    @functools.lru_cache(maxsize=24)  # noqa: B019
    def masks(self, frame: int) -> dict[int, np.ndarray]:
        """Everyone in this frame, kept or not."""
        return masks_at(frame, self.original, self.keys, self.store, self.dancers)

    def shot_of(self, frame: int) -> int:
        return next(i for i, shot in enumerate(self.shots) if frame in shot)

    def preview(self, frame: int, settings: Settings) -> np.ndarray:
        kept = self.kept(settings)
        masks = {i: mask for i, mask in self.masks(frame).items() if i in kept}
        return self._draw(frame, self.shot_of(frame), self.original(frame), masks, settings)

    def cast_picture(self, frame: int, kept: tuple[int, ...], color: Color) -> np.ndarray:
        """The original frame, with everyone outlined and the kept dancers filled in."""
        image = self.original(frame).copy()
        for i, mask in self.masks(frame).items():
            solid = (mask > 0.5).astype(np.uint8)
            if i in kept:
                image[solid > 0] = (image[solid > 0] * 0.35 + np.float32(color) * 0.65).astype(np.uint8)
            outlines, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(image, outlines, -1, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.drawContours(image, outlines, -1, (255, 255, 255), 2, cv2.LINE_AA)
        return image

    def dancer_at(self, frame: int, x: float, y: float) -> int | None:
        """Who is at this spot (0-1 across and down)? A near miss counts."""
        best, best_distance = None, 0.03
        for i, mask in self.masks(frame).items():
            height, width = mask.shape
            distance = cv2.distanceTransform((mask <= 0.5).astype(np.uint8), cv2.DIST_L2, 3) / max(height, width)
            here = float(distance[min(height - 1, int(y * height)), min(width - 1, int(x * width))])
            if here < best_distance:
                best, best_distance = i, here
        return best
