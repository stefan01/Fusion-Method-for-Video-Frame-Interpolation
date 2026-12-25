"""Vimeo90k triplets for training."""

import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from fusion_vfi.frames import read_image


class VimeoTriplets(Dataset):
    """Yields ``(first, middle, last)`` frames with random crops, flips and time reversal.

    ``root`` is the unpacked ``vimeo_triplet`` folder. If it has a ``tri_trainlist.txt``, only
    the training split is used, otherwise everything below ``sequences``.
    """

    def __init__(self, root: str | Path, crop: int = 256, augment: bool = True):
        sequences = Path(root) / "sequences"
        split = Path(root) / "tri_trainlist.txt"
        if split.is_file():
            self.folders = [sequences / name for name in split.read_text().split()]
        else:
            self.folders = sorted(path.parent for path in sequences.glob("*/*/im1.png"))
        if not self.folders:
            raise ValueError(f"No triplets found in {sequences}")
        self.crop = crop
        self.augment = augment

    def __len__(self) -> int:
        return len(self.folders)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        folder = self.folders[index]
        frames = torch.cat([read_image(folder / f"im{i}.png") for i in (1, 2, 3)])
        height, width = frames.shape[-2:]
        if height < self.crop or width < self.crop:
            raise ValueError(f"{folder} is smaller than the crop size {self.crop}")
        top = random.randint(0, height - self.crop)
        left = random.randint(0, width - self.crop)
        frames = frames[..., top : top + self.crop, left : left + self.crop]
        if self.augment:
            for dim in (0, 2, 3):  # time, vertical, horizontal
                if random.random() < 0.5:
                    frames = frames.flip(dim)
        first, middle, last = frames
        return first, middle, last
