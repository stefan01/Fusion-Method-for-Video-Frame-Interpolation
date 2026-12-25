"""Reading and writing images, image folders and videos as RGB tensors."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from PIL import Image

if TYPE_CHECKING:
    from typing_extensions import Self

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """``(H, W, 3)`` uint8 to ``(1, 3, H, W)`` float in [0, 1]."""
    return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() / 255


def to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """Inverse of :func:`to_tensor`. Accepts one or three channels."""
    image = tensor.squeeze(0).detach().cpu().mul(255).add(0.5).clamp(0, 255).byte()
    return image.expand(3, -1, -1).permute(1, 2, 0).contiguous().numpy()


def read_image(path: str | Path) -> torch.Tensor:
    return to_tensor(np.array(Image.open(path).convert("RGB")))


def write_image(path: str | Path, tensor: torch.Tensor) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(tensor)).save(path)


def center_crop(tensor: torch.Tensor, size: int) -> torch.Tensor:
    """Crop to ``size`` in both dimensions, or less where the image is smaller."""
    height, width = tensor.shape[-2:]
    top, left = max(0, height // 2 - size // 2), max(0, width // 2 - size // 2)
    return tensor[..., top : top + size, left : left + size]


def read_frames(source: str | Path) -> Iterator[torch.Tensor]:
    """Yield the frames of a video file or of a folder of images (sorted by name)."""
    source = Path(source)
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise ValueError(f"No images found in {source}")
        yield from map(read_image, files)
        return

    capture = _open(source)
    try:
        while True:
            success, image = capture.read()
            if not success:
                return
            yield to_tensor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()


def count_frames(source: str | Path) -> int:
    """Number of frames. For videos this is the container's claim and can be slightly off."""
    source = Path(source)
    if source.is_dir():
        return sum(p.suffix.lower() in IMAGE_SUFFIXES for p in source.iterdir())
    capture = _open(source)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return count


def frame_rate(source: str | Path, default: float = 30.0) -> float:
    if Path(source).is_dir():
        return default
    capture = _open(source)
    rate = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    return rate or default


class FrameWriter:
    """Writes an ``.mp4`` file, or numbered PNGs if the target has no file suffix."""

    def __init__(self, target: str | Path, fps: float):
        self.target = Path(target)
        self.fps = fps
        self.count = 0
        self._video: cv2.VideoWriter | None = None
        self._as_images = not self.target.suffix
        if not self._as_images and self.target.suffix.lower() != ".mp4":
            raise ValueError("Output has to be an .mp4 file or a folder.")
        (self.target if self._as_images else self.target.parent).mkdir(parents=True, exist_ok=True)

    def write(self, frame: torch.Tensor) -> None:
        image = to_uint8(frame)
        if self._as_images:
            Image.fromarray(image).save(self.target / f"{self.count:05d}.png")
        else:
            if self._video is None:
                height, width = image.shape[:2]
                codec = cv2.VideoWriter.fourcc(*"mp4v")
                self._video = cv2.VideoWriter(str(self.target), codec, self.fps, (width, height))
                if not self._video.isOpened():
                    raise OSError(f"Cannot write {self.target}")
            self._video.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        self.count += 1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        if self._video is not None:
            self._video.release()


def _open(source: str | Path) -> cv2.VideoCapture:
    if not Path(source).is_file():
        raise FileNotFoundError(source)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot read video {source}")
    return capture
