"""Raise the frame rate of a whole video."""

from pathlib import Path

import torch
from tqdm import tqdm

from fusion_vfi.frames import FrameWriter, count_frames, frame_rate, read_frames
from fusion_vfi.pipeline import FusionInterpolator


def interpolate_video(
    model: FusionInterpolator,
    source: str | Path,
    target: str | Path,
    factor: int = 2,
    slow_motion: bool = False,
    max_frames: int | None = None,
) -> int:
    """Insert ``factor - 1`` frames between all neighbours and return the frames written.

    ``factor`` has to be a power of two because frames are interpolated recursively. With
    ``slow_motion`` the frame rate stays the same and the video gets longer instead.
    """
    if factor < 2 or factor & (factor - 1):
        raise ValueError("factor has to be a power of two, for example 2 or 4")
    fps = frame_rate(source) * (1 if slow_motion else factor)
    total = min(count_frames(source), max_frames or float("inf"))

    previous = None
    with FrameWriter(target, fps) as writer:
        for index, frame in enumerate(tqdm(read_frames(source), total=total, unit="frame")):
            if index == max_frames:
                break
            if previous is not None:
                for between in _frames_between(model, previous, frame, factor):
                    writer.write(between)
            writer.write(frame)
            previous = frame
        return writer.count


def _frames_between(
    model: FusionInterpolator, first: torch.Tensor, second: torch.Tensor, factor: int
) -> list[torch.Tensor]:
    if factor == 1:
        return []
    middle = model.interpolate(first, second).fusion.cpu()
    return [
        *_frames_between(model, first, middle, factor // 2),
        middle,
        *_frames_between(model, middle, second, factor // 2),
    ]
