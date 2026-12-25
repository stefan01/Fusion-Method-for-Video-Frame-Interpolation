"""Conversion between RGB and the normalized Lab space PhaseNet works in."""

import torch
from skimage import color


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert ``(B, 3, H, W)`` RGB in [0, 1] to Lab with all channels scaled to about [0, 1]."""
    lab = color.rgb2lab(rgb.detach().float().cpu().permute(0, 2, 3, 1).numpy())
    lab[..., 0] /= 100
    lab[..., 1:] = (lab[..., 1:] + 128) / 255
    return torch.from_numpy(lab).permute(0, 3, 1, 2).float().contiguous().to(rgb.device)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`rgb_to_lab`. Out-of-gamut colors are clipped."""
    array = lab.detach().float().cpu().permute(0, 2, 3, 1).numpy().copy()
    array[..., 0] *= 100
    array[..., 1:] = array[..., 1:] * 255 - 128
    rgb = color.lab2rgb(array)
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).float().contiguous().to(lab.device)
