"""PhaseNet for Video Frame Interpolation (Meyer et al., 2018), https://arxiv.org/abs/1804.00884"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from fusion_vfi.pyramid import PyramidValues

EPS = 1e-8


class PhaseNetBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, c_pred: int, kernel_size: int):
        super().__init__()

        def conv(channels: int) -> nn.Conv2d:
            padding = kernel_size // 2
            return nn.Conv2d(channels, c_out, kernel_size, padding=padding, padding_mode="reflect")

        self.feature_map = nn.Sequential(
            conv(c_in), nn.BatchNorm2d(c_out), nn.ELU(), conv(c_out), nn.ELU()
        )
        self.prediction_map = nn.Sequential(nn.Conv2d(c_out, c_pred, 1), nn.Tanh())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.feature_map(x)
        return features, self.prediction_map(features)


class PhaseNet(nn.Module):
    """Predicts the pyramid decomposition of the frame between two decomposed frames.

    Works from coarse to fine. All levels from the eighth on share the last block, which is
    why the network accepts any image size.
    """

    def __init__(self, bands: int = 4, features: int = 64):
        super().__init__()
        self.bands = bands
        inputs = 4 * bands  # phase and amplitude of two frames
        outputs = 2 * bands  # phase and amplitude blending weight
        later = features + outputs + inputs
        self.layers = nn.ModuleList(
            [
                PhaseNetBlock(2, features, 1, 1),
                PhaseNetBlock(features + 1 + inputs, features, outputs, 1),
                PhaseNetBlock(later, features, outputs, 1),
                *[PhaseNetBlock(later, features, outputs, 3) for _ in range(5)],
            ]
        )

    def forward(
        self, first: PyramidValues, second: PyramidValues, levels: int | None = None
    ) -> PyramidValues:
        """Predict the ``levels`` coarsest levels (default: all). Finer ones are left at zero."""
        total = len(first.phase)
        levels = total if levels is None else min(levels, total)

        low, low_max = _normalize(torch.cat([first.low, second.low], 1))
        features, prediction = self.layers[0](low)
        alpha = (prediction + 1) / 2
        low = (alpha * low[:, :1] + (1 - alpha) * low[:, 1:]) * low_max

        phases = [torch.zeros_like(p) for p in first.phase]
        amplitudes = [torch.zeros_like(a) for a in first.amplitude]
        for step in range(levels):
            level = total - 1 - step
            phase = torch.cat([first.phase[level], second.phase[level]], 1) / math.pi
            amplitude, amplitude_max = _normalize(
                torch.cat([first.amplitude[level], second.amplitude[level]], 1)
            )
            size = phase.shape[-2:]
            features = F.interpolate(features, size, mode="bilinear")
            prediction = F.interpolate(prediction, size, mode="bilinear")
            block = self.layers[min(step + 1, len(self.layers) - 1)]
            features, prediction = block(torch.cat([features, phase, amplitude, prediction], 1))

            beta = (prediction[:, self.bands :] + 1) / 2
            blended = beta * amplitude[:, self.bands :] + (1 - beta) * amplitude[:, : self.bands]
            phases[level] = prediction[:, : self.bands] * math.pi
            amplitudes[level] = blended * amplitude_max

        return PyramidValues(torch.zeros_like(first.high), low, phases, amplitudes)


def _normalize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    maximum = x.amax(dim=(1, 2, 3), keepdim=True) + EPS
    return x / maximum, maximum
