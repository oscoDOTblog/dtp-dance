"""Find people in a frame. Both models run on this computer."""

import shutil
import urllib.request
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

CACHE_DIR = Path.home() / ".cache" / "dtp-dance"

# Ignore anything smaller than this share of the frame.
MIN_AREA = 0.002


class Segmenter(Protocol):
    def __call__(self, frame: np.ndarray) -> list[np.ndarray]:
        """Return one boolean mask per person, best match first."""


class Sam3:
    """Meta's SAM 3 through MLX. Best quality; needs an Apple Silicon Mac."""

    MODEL = "mlx-community/sam3-8bit"

    def __init__(self, resolution: int = 1008, prompt: str = "person", threshold: float = 0.4):
        try:
            from mlx_vlm.models.sam3.generate import Sam3Predictor, nms
            from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor
            from mlx_vlm.utils import get_model_path, load_model
        except ImportError as error:
            raise ValueError("SAM 3 needs an Apple Silicon Mac. Try --fast instead.") from error

        path = get_model_path(self.MODEL)
        processor = Sam3Processor.from_pretrained(str(path))
        processor.image_size = resolution
        self._predictor = Sam3Predictor(load_model(path), processor, score_threshold=threshold)
        self._nms = nms
        self._prompt = prompt

    def __call__(self, frame: np.ndarray) -> list[np.ndarray]:
        from PIL import Image

        # Pass a PIL image: for arrays, mlx-vlm 0.8.6 swaps width and height.
        found = self._nms(self._predictor.predict(Image.fromarray(frame), text_prompt=self._prompt))
        order = np.argsort(-found.scores)
        masks = [found.masks[i].astype(bool) for i in order]
        return [m for m in masks if m.mean() >= MIN_AREA]


class Fast:
    """Robust Video Matting. Rougher, but quick on any computer.

    It cuts out all people as one shape, so people who touch count as one dancer.
    """

    URL = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx"

    def __init__(self):
        import onnxruntime

        path = CACHE_DIR / "models" / "rvm_mobilenetv3_fp32.onnx"
        if not path.exists():
            _download(self.URL, path)
        self._session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._memory = [np.zeros((1, 1, 1, 1), np.float32)] * 4

    def __call__(self, frame: np.ndarray) -> list[np.ndarray]:
        inputs = {f"r{i}i": state for i, state in enumerate(self._memory, 1)}
        inputs["src"] = frame.astype(np.float32).transpose(2, 0, 1)[None] / 255
        # The model works best with its inner picture around 512 px.
        inputs["downsample_ratio"] = np.array([min(1.0, 512 / max(frame.shape[:2]))], np.float32)
        _, alpha, *self._memory = self._session.run(None, inputs)

        solid = (alpha[0, 0] > 0.5).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(solid)
        areas = stats[:, cv2.CC_STAT_AREA]
        people = [i for i in range(1, count) if areas[i] >= MIN_AREA * solid.size]
        return [labels == i for i in sorted(people, key=lambda i: -areas[i])]


def _download(url: str, path: Path) -> None:
    print(f"Downloading {path.name} (one time only)")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    partial.rename(path)
