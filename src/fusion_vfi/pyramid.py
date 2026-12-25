"""Complex steerable pyramid with an arbitrary scale factor between levels.

Based on https://github.com/tomrunia/PyTorchSteerablePyramid (MIT, see
``third_party/LICENSE.steerable-pyramid``). Changes compared to upstream:

* levels shrink by ``scale_factor`` instead of always by 2. PhaseNet needs sqrt(2);
* ported from the removed ``torch.rfft``/``torch.ifft`` functions to ``torch.fft``;
* the filters are cached per image size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

LUT_SIZE = 1024


@dataclass
class PyramidValues:
    """Decomposition of ``N`` single-channel images. Lists run from fine to coarse.

    ``high`` and ``low`` are ``(N, 1, h, w)``, the entries of ``phase`` (radians) and
    ``amplitude`` are ``(N, bands, h, w)``.
    """

    high: torch.Tensor
    low: torch.Tensor
    phase: list[torch.Tensor]
    amplitude: list[torch.Tensor]

    def split(self, parts: int) -> list[PyramidValues]:
        """Split the batch dimension into ``parts`` equally sized decompositions."""
        chunks = [
            [t.chunk(parts) for t in group]
            for group in ([self.high, self.low], self.phase, self.amplitude)
        ]
        (high, low), phase, amplitude = chunks
        return [
            PyramidValues(high[i], low[i], [p[i] for p in phase], [a[i] for a in amplitude])
            for i in range(parts)
        ]

    def finest(self, levels: int) -> PyramidValues:
        """Keep the high-pass residual and the ``levels`` finest levels, zero the rest."""

        def keep(group: list[torch.Tensor]) -> list[torch.Tensor]:
            return [t if i < levels else torch.zeros_like(t) for i, t in enumerate(group)]

        return PyramidValues(
            self.high, torch.zeros_like(self.low), keep(self.phase), keep(self.amplitude)
        )

    def coarsest(self, levels: int) -> PyramidValues:
        """Keep the low-pass residual and the ``levels`` coarsest levels, zero the rest."""
        first = len(self.phase) - levels

        def keep(group: list[torch.Tensor]) -> list[torch.Tensor]:
            return [t if i >= first else torch.zeros_like(t) for i, t in enumerate(group)]

        return PyramidValues(
            torch.zeros_like(self.high), self.low, keep(self.phase), keep(self.amplitude)
        )

    def abs_difference(self, other: PyramidValues) -> PyramidValues:
        def diff(a: list[torch.Tensor], b: list[torch.Tensor]) -> list[torch.Tensor]:
            return [(x - y).abs() for x, y in zip(a, b, strict=True)]

        return PyramidValues(
            (self.high - other.high).abs(),
            (self.low - other.low).abs(),
            diff(self.phase, other.phase),
            diff(self.amplitude, other.amplitude),
        )


@dataclass
class _Level:
    analysis: torch.Tensor  # (bands, h, w), complex
    synthesis: torch.Tensor  # (bands, h, w), complex
    crop: tuple[slice, slice]
    lowpass: torch.Tensor  # on the cropped grid


@dataclass
class _Filters:
    high: torch.Tensor
    low: torch.Tensor
    levels: list[_Level]


class SteerablePyramid:
    """Decomposes images into phase and amplitude per scale and orientation.

    The number of levels follows from the image size: the pyramid goes down until the
    shorter side is about 8 pixels.
    """

    def __init__(
        self,
        device: torch.device | str = "cpu",
        bands: int = 4,
        scale_factor: float = math.sqrt(2),
    ):
        self.device = torch.device(device)
        self.bands = bands
        self.scale_factor = scale_factor
        self._cache: dict[tuple[int, int], _Filters] = {}

    def num_levels(self, height: int, width: int) -> int:
        """Number of band-pass levels, not counting the high- and low-pass residuals."""
        levels = math.ceil((math.log2(min(height, width)) - 3) / math.log2(self.scale_factor))
        if levels < 1:
            raise ValueError(f"Image of size {height}x{width} is too small for a pyramid.")
        return levels

    def decompose(self, images: torch.Tensor) -> PyramidValues:
        """Decompose ``(N, H, W)`` images."""
        filters = self._filters(*images.shape[-2:])
        spectrum = _fft(images.float())
        high = _ifft(spectrum * filters.high).real
        current = spectrum * filters.low

        phase, amplitude = [], []
        for level in filters.levels:
            bands = _ifft(current.unsqueeze(1) * level.analysis)
            phase.append(bands.angle())
            amplitude.append(bands.abs())
            rows, cols = level.crop
            current = current[..., rows, cols] * level.lowpass
        low = _ifft(current).real
        return PyramidValues(high.unsqueeze(1), low.unsqueeze(1), phase, amplitude)

    def reconstruct(self, values: PyramidValues) -> torch.Tensor:
        """Inverse of :meth:`decompose`, returns ``(N, H, W)``."""
        filters = self._filters(*values.high.shape[-2:])
        current = _fft(values.low.squeeze(1))
        levels = zip(filters.levels, values.phase, values.amplitude, strict=True)
        for level, phase, amplitude in reversed(list(levels)):
            bands = torch.complex(phase.cos() * amplitude, phase.sin() * amplitude)
            spectrum = (_fft(bands) * level.synthesis).sum(1)
            upsampled = torch.zeros_like(spectrum)
            rows, cols = level.crop
            upsampled[..., rows, cols] = current * level.lowpass
            current = spectrum + upsampled
        spectrum = current * filters.low + _fft(values.high.squeeze(1)) * filters.high
        return _ifft(spectrum).real

    def _filters(self, height: int, width: int) -> _Filters:
        key = (height, width)
        if key not in self._cache:
            self._cache[key] = self._build_filters(height, width)
        return self._cache[key]

    def _build_filters(self, height: int, width: int) -> _Filters:
        log_radius, angle = _polar_grid(height, width)
        x, y = _raised_cosine()
        high_y, low_y = np.sqrt(y), np.sqrt(1 - y)

        def lookup(grid: np.ndarray, values: np.ndarray, positions: np.ndarray) -> torch.Tensor:
            mask = np.interp(grid.ravel(), positions, values).reshape(grid.shape)
            return torch.from_numpy(mask).to(self.device, torch.float32)

        high = lookup(log_radius, high_y, x)
        low = lookup(log_radius, low_y, x)

        # Angular filters: cos^order lobes, one-sided for the analysis so that bands are complex.
        order = self.bands - 1
        lut = np.pi * np.arange(-(2 * LUT_SIZE + 1), LUT_SIZE + 2) / LUT_SIZE
        norm = 2 ** (2 * order) * math.factorial(order) ** 2
        norm /= self.bands * math.factorial(2 * order)
        lobe = np.sqrt(norm) * np.cos(lut) ** order
        one_sided = 2 * lobe * (np.abs((lut + np.pi) % (2 * np.pi) - np.pi) < np.pi / 2)

        def oriented(radial: torch.Tensor, lobes: np.ndarray, factor: complex) -> torch.Tensor:
            masks = [
                lookup(angle, lobes, lut + np.pi * b / self.bands) * radial
                for b in range(self.bands)
            ]
            return torch.stack(masks) * factor

        levels = []
        for _ in range(self.num_levels(height, width)):
            x = x - math.log2(self.scale_factor)
            radial = lookup(log_radius, high_y, x)
            analysis = oriented(radial, one_sided, (-1j) ** order)
            synthesis = oriented(radial, lobe, 1j**order)
            crop = (self._center_crop(log_radius.shape[0]), self._center_crop(log_radius.shape[1]))
            log_radius, angle = log_radius[crop], angle[crop]
            levels.append(_Level(analysis, synthesis, crop, lookup(log_radius, low_y, x)))
        return _Filters(high, low, levels)

    def _center_crop(self, size: int) -> slice:
        """Part of a centered spectrum that survives downsampling by ``scale_factor``."""
        cropped = math.ceil((size - 0.5) / self.scale_factor)
        start = math.ceil((size + 0.5) / 2) - math.ceil((cropped + 0.5) / 2)
        return slice(start, start + cropped)


def _fft(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))


def _ifft(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2, -1)))


def _polar_grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    def axis(n: int) -> np.ndarray:
        return np.linspace(-(n // 2) / (n / 2), (n // 2) / (n / 2) - (1 - n % 2) * 2 / n, num=n)

    xv, yv = np.meshgrid(axis(width), axis(height))
    radius = np.sqrt(xv**2 + yv**2)
    radius[height // 2, width // 2] = radius[height // 2, width // 2 - 1]
    return np.log2(radius), np.arctan2(yv, xv)


def _raised_cosine(samples: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Squared cosine step over one octave, ending at the Nyquist frequency."""
    x = np.pi * np.arange(-samples - 1, 2) / 2 / samples
    y = np.cos(x) ** 2
    y[0], y[-1] = y[1], y[-2]
    return -0.5 + 2 / np.pi * (x + np.pi / 4), y
