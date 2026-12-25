"""The fusion method: AdaCoF and PhaseNet predictions combined by FusionNet."""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, median_filter
from torch import nn

from fusion_vfi import weights
from fusion_vfi.colors import lab_to_rgb, rgb_to_lab
from fusion_vfi.device import resolve_device
from fusion_vfi.models.adacof import AdaCoFNet
from fusion_vfi.models.fusion_net import FusionNet
from fusion_vfi.models.phase_net import PhaseNet
from fusion_vfi.pyramid import PyramidValues, SteerablePyramid


@dataclass(frozen=True)
class Variant:
    """A trained version of FusionNet."""

    weights: Path
    use_uncertainty: bool = True
    base: str = "cascade"


FUSION_VARIANTS = {
    "default": Variant(weights.FUSION_NET),
    "no-uncertainty": Variant(weights.FUSION_NET_NO_UNCERTAINTY, use_uncertainty=False),
    "phase": Variant(weights.FUSION_NET_PHASE, base="phase"),
}

SIZE_MULTIPLE = 32
MIN_SIZE = 64


@dataclass
class Predictions:
    """Everything FusionNet sees. Images are ``(N, 3, H, W)`` RGB in [0, 1]."""

    adacof: torch.Tensor
    phase: torch.Tensor
    cascade: torch.Tensor  # AdaCoF applied again, with PhaseNet's frame as an extra input
    lab_frames: torch.Tensor  # (N, 6, H, W), both input frames
    uncertainty: torch.Tensor  # (N, 3, H, W): AdaCoF artifacts, PhaseNet blur, flow variance


@dataclass
class Interpolation:
    fusion: torch.Tensor
    adacof: torch.Tensor
    phase: torch.Tensor
    uncertainty: torch.Tensor
    baseline: torch.Tensor | None = None


class FusionInterpolator(nn.Module):
    """Interpolates the frame between two frames.

    >>> model = FusionInterpolator()
    >>> middle = model.interpolate(frame1, frame2).fusion
    """

    def __init__(
        self,
        device: str | torch.device = "auto",
        variant: str = "default",
        fusion_weights: str | Path | None = None,
        pretrained_fusion: bool = True,
    ):
        super().__init__()
        self.device = resolve_device(device)
        self.pyramid = SteerablePyramid(self.device)

        self.adacof = AdaCoFNet()
        self.adacof.load_state_dict(weights.load_state_dict(weights.ADACOF))
        self.phase_net = PhaseNet()
        self.phase_net.load_state_dict(weights.load_state_dict(weights.PHASE_NET))
        chosen = FUSION_VARIANTS[variant]
        self.fusion_net = FusionNet(chosen.use_uncertainty, chosen.base)
        if pretrained_fusion or fusion_weights:
            self.fusion_net.load_state_dict(
                weights.load_state_dict(fusion_weights or chosen.weights)
            )
        self.to(self.device).eval()

    @torch.no_grad()
    def interpolate(
        self, frame1: torch.Tensor, frame2: torch.Tensor, with_baseline: bool = False
    ) -> Interpolation:
        """Interpolate between two ``(N, 3, H, W)`` RGB batches in [0, 1] of any size."""
        height, width = frame1.shape[-2:]
        frame1, frame2 = self._pad(frame1), self._pad(frame2)
        parts = self.predict_parts(frame1, frame2)
        fusion = self.fuse(parts)

        def crop(x: torch.Tensor) -> torch.Tensor:
            return x[..., :height, :width].clamp(0, 1)

        return Interpolation(
            fusion=crop(fusion),
            adacof=crop(parts.adacof),
            phase=crop(parts.phase),
            uncertainty=crop(parts.uncertainty),
            baseline=crop(self.pyramid_baseline(parts)) if with_baseline else None,
        )

    def fuse(self, parts: Predictions) -> torch.Tensor:
        return self.fusion_net(
            parts.cascade, parts.adacof, parts.phase, parts.lab_frames, parts.uncertainty
        )

    @torch.no_grad()
    def predict_parts(self, frame1: torch.Tensor, frame2: torch.Tensor) -> Predictions:
        frame1, frame2 = frame1.to(self.device).float(), frame2.to(self.device).float()
        adacof, flow_variance = self.adacof(frame1, frame2)

        lab1, lab2 = rgb_to_lab(frame1), rgb_to_lab(frame2)
        phase = lab_to_rgb(self.predict_phase(lab1, lab2))

        half1 = self.adacof(frame1, phase).frame
        half2 = self.adacof(phase, frame2).frame
        cascade = self.adacof(half1, half2).frame

        artifacts, blur = self._uncertainty(adacof, phase)
        return Predictions(
            adacof=adacof,
            phase=phase,
            cascade=cascade,
            lab_frames=torch.cat([lab1, lab2], 1),
            uncertainty=torch.cat([artifacts, blur, flow_variance], 1),
        )

    def predict_phase(self, lab1: torch.Tensor, lab2: torch.Tensor) -> torch.Tensor:
        """PhaseNet prediction in Lab space. Every color channel is treated as one image."""
        first, second = self._decompose(torch.cat([lab1, lab2])).split(2)
        return self._reconstruct(self.phase_net(first, second))

    @torch.no_grad()
    def pyramid_baseline(self, parts: Predictions) -> torch.Tensor:
        """Combination without learning: fine levels of PhaseNet, coarse ones of AdaCoF."""
        images = rgb_to_lab(torch.cat([parts.adacof, parts.phase]))
        adacof, phase = self._decompose(images).split(2)
        split = len(adacof.phase) // 2
        mixed = PyramidValues(
            high=adacof.high,
            low=phase.low,
            phase=phase.phase[:split] + adacof.phase[split:],
            amplitude=phase.amplitude[:split] + adacof.amplitude[split:],
        )
        return lab_to_rgb(self._reconstruct(mixed))

    def _uncertainty(
        self, adacof: torch.Tensor, phase: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Two maps of where the predictions disagree, each ``(N, 1, H, W)`` in [0, 1]."""
        values_ada, values_phase = self._decompose(torch.cat([adacof, phase])).split(2)

        def image_of(values: PyramidValues) -> torch.Tensor:
            return self._reconstruct(values).mean(1)

        # Coarse disagreement that stands out locally hints at AdaCoF artifacts.
        artifacts = 30 * image_of(values_phase.abs_difference(values_ada).coarsest(6))
        artifacts = 5 * (artifacts - _filter2d(artifacts, _median_filter, size=50)).abs()

        # Detail that only AdaCoF has hints at blur in PhaseNet's prediction.
        blur = 100 * (image_of(values_ada.finest(1)) - image_of(values_phase.finest(1))).abs()
        blur = _filter2d(blur.clamp(0, 1), gaussian_filter, sigma=5)
        return artifacts.clamp(0, 1).unsqueeze(1), blur.unsqueeze(1)

    def _decompose(self, images: torch.Tensor) -> PyramidValues:
        return self.pyramid.decompose(images.flatten(0, 1))

    def _reconstruct(self, values: PyramidValues) -> torch.Tensor:
        return self.pyramid.reconstruct(values).unflatten(0, (-1, 3))

    @staticmethod
    def _pad(frame: torch.Tensor) -> torch.Tensor:
        height, width = (max(MIN_SIZE, size + -size % SIZE_MULTIPLE) for size in frame.shape[-2:])
        pad = (0, width - frame.shape[-1], 0, height - frame.shape[-2])
        return F.pad(frame, pad, mode="replicate") if any(pad) else frame


def _filter2d(
    batch: torch.Tensor, function: Callable[..., np.ndarray], **options: Any
) -> torch.Tensor:
    filtered = [function(image, **options) for image in batch.cpu().numpy()]
    return torch.from_numpy(np.stack(filtered)).to(batch.device)


def _median_filter(image: np.ndarray, size: int) -> np.ndarray:
    """``scipy.ndimage.median_filter``, run on overlapping strips in parallel.

    This is one of the slowest steps for large frames. The result is identical.
    """
    height = len(image)
    count = max(1, min(os.cpu_count() or 1, height // (2 * size)))
    edges = np.linspace(0, height, count + 1, dtype=int)

    def filter_strip(start: int, stop: int) -> np.ndarray:
        top = max(0, start - size)
        return median_filter(image[top : stop + size], size=size)[start - top : stop - top]

    with ThreadPoolExecutor(count) as pool:
        return np.concatenate(list(pool.map(filter_strip, edges[:-1], edges[1:])))
