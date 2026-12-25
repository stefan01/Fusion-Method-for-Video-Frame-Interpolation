"""FusionNet: small U-Net that corrects a base prediction using all intermediate results."""

import torch
import torch.nn.functional as F
from torch import nn


class FusionNet(nn.Module):
    """Adds a learned residual to the cascade prediction (or to PhaseNet's prediction).

    Height and width of the input have to be divisible by 8.
    """

    def __init__(self, use_uncertainty: bool = True, base: str = "cascade"):
        super().__init__()
        if base not in ("cascade", "phase"):
            raise ValueError(f"Unknown base prediction: {base}")
        self.use_uncertainty = use_uncertainty
        self.base = base

        def conv(c_in: int, c_out: int, kernel_size: int) -> nn.Conv2d:
            padding = kernel_size // 2
            return nn.Conv2d(c_in, c_out, kernel_size, padding=padding, padding_mode="reflect")

        # Five RGB/Lab images and three uncertainty maps.
        self.encoder_layers = nn.ModuleList(
            [conv(15 + 3 * use_uncertainty, 32, 5), conv(32, 64, 5), conv(64, 128, 3)]
        )
        self.bottleneck_layer = conv(128, 128, 3)
        self.decoder_layers = nn.ModuleList(
            [conv(128, 64, 5), conv(64, 32, 5), nn.Conv2d(32, 3, 1)]
        )

    def forward(
        self,
        cascade: torch.Tensor,
        adacof: torch.Tensor,
        phase: torch.Tensor,
        lab_frames: torch.Tensor,
        uncertainty: torch.Tensor,
    ) -> torch.Tensor:
        inputs = [cascade, adacof, phase, lab_frames]
        if self.use_uncertainty:
            inputs.append(uncertainty)
        x = torch.cat(inputs, 1)

        skips = []
        for layer in self.encoder_layers:
            x = F.relu(layer(x))
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck_layer(x)
        for layer, skip in zip(self.decoder_layers, reversed(skips), strict=True):
            x = F.interpolate(F.relu(x), scale_factor=2, mode="bilinear")
            x = layer(x + skip)

        base = phase if self.base == "phase" else cascade
        return (base + torch.tanh(x)).clamp(0, 1)
