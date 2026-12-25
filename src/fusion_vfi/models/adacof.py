"""AdaCoF: Adaptive Collaboration of Flows for Video Frame Interpolation.

Network from https://github.com/HyeongminLEE/AdaCoF-pytorch (MIT, see
``third_party/LICENSE.adacof``), extended by a flow-variance uncertainty map. The original
CUDA kernel is replaced by plain PyTorch, so it runs on every device.
"""

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

RGB_MEAN = (0.4631, 0.4352, 0.3990)
MAX_FLOW_VARIANCE = 20


def adaptive_warp(
    image: torch.Tensor,
    weight: torch.Tensor,
    offset_i: torch.Tensor,
    offset_j: torch.Tensor,
    dilation: int = 1,
) -> torch.Tensor:
    """Sample every output pixel from ``K*K`` freely displaced, weighted positions.

    ``image`` is ``(N, C, H + p, W + p)`` with ``p = (K - 1) * dilation``. The weights and
    the vertical/horizontal offsets are ``(N, K*K, H, W)``.
    """
    n, channels, in_h, in_w = image.shape
    taps, out_h, out_w = weight.shape[1:]
    kernel = math.isqrt(taps)
    padding = (kernel - 1) * dilation
    if (in_h, in_w) != (out_h + padding, out_w + padding):
        raise ValueError(f"Image must be padded by {padding} pixels in total per dimension.")

    flat = image.flatten(2)
    rows = torch.arange(out_h, device=image.device).view(-1, 1)
    cols = torch.arange(out_w, device=image.device)

    def sample(i, j):
        index = i.clamp(0, in_h - 1) * in_w + j.clamp(0, in_w - 1)
        index = index.view(n, 1, -1).expand(-1, channels, -1)
        return flat.gather(2, index).view(n, channels, out_h, out_w)

    output = image.new_zeros(n, channels, out_h, out_w)
    for tap in range(taps):
        k, l = divmod(tap, kernel)
        di, dj = offset_i[:, tap], offset_j[:, tap]
        # Round towards zero, not down: the published weights were trained with a C cast. For
        # negative offsets this extrapolates slightly instead of interpolating.
        whole_i, whole_j = di.detach().trunc(), dj.detach().trunc()
        frac_i, frac_j = (di - whole_i).unsqueeze(1), (dj - whole_j).unsqueeze(1)
        i = rows + k * dilation + whole_i.long()
        j = cols + l * dilation + whole_j.long()
        top = sample(i, j) * (1 - frac_j) + sample(i, j + 1) * frac_j
        bottom = sample(i + 1, j) * (1 - frac_j) + sample(i + 1, j + 1) * frac_j
        output = output + weight[:, tap : tap + 1] * (top * (1 - frac_i) + bottom * frac_i)
    return output


class KernelEstimation(nn.Module):
    """U-Net that predicts weights, offsets and occlusion for both input frames."""

    def __init__(self, kernel_size: int):
        super().__init__()
        taps = kernel_size**2

        def conv(c_in, c_out):
            return nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)

        def up():
            return nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        def basic(c_in, c_out):
            return nn.Sequential(
                conv(c_in, c_out), nn.ReLU(), conv(c_out, c_out), nn.ReLU(),
                conv(c_out, c_out), nn.ReLU(),
            )  # fmt: skip

        def upsample(c):
            return nn.Sequential(up(), conv(c, c), nn.ReLU())

        def head(c_mid, c_out, *activation):
            return nn.Sequential(
                conv(64, 64), nn.ReLU(), conv(64, 64), nn.ReLU(), conv(64, c_mid), nn.ReLU(),
                up(), conv(c_mid, c_out), *activation,
            )  # fmt: skip

        # The module names are fixed by the published checkpoint.
        self.moduleConv1 = basic(6, 32)
        self.moduleConv2 = basic(32, 64)
        self.moduleConv3 = basic(64, 128)
        self.moduleConv4 = basic(128, 256)
        self.moduleConv5 = basic(256, 512)
        self.moduleDeconv5, self.moduleUpsample5 = basic(512, 512), upsample(512)
        self.moduleDeconv4, self.moduleUpsample4 = basic(512, 256), upsample(256)
        self.moduleDeconv3, self.moduleUpsample3 = basic(256, 128), upsample(128)
        self.moduleDeconv2, self.moduleUpsample2 = basic(128, 64), upsample(64)

        self.moduleWeight1 = head(taps, taps, nn.Softmax(dim=1))
        self.moduleAlpha1 = head(taps, taps)
        self.moduleBeta1 = head(taps, taps)
        self.moduleWeight2 = head(taps, taps, nn.Softmax(dim=1))
        self.moduleAlpha2 = head(taps, taps)
        self.moduleBeta2 = head(taps, taps)
        self.moduleOcclusion = head(64, 1, nn.Sigmoid())

    def forward(self, frame1: torch.Tensor, frame2: torch.Tensor):
        conv1 = self.moduleConv1(torch.cat([frame1, frame2], 1))
        conv2 = self.moduleConv2(F.avg_pool2d(conv1, 2))
        conv3 = self.moduleConv3(F.avg_pool2d(conv2, 2))
        conv4 = self.moduleConv4(F.avg_pool2d(conv3, 2))
        conv5 = self.moduleConv5(F.avg_pool2d(conv4, 2))

        x = self.moduleUpsample5(self.moduleDeconv5(F.avg_pool2d(conv5, 2))) + conv5
        x = self.moduleUpsample4(self.moduleDeconv4(x)) + conv4
        x = self.moduleUpsample3(self.moduleDeconv3(x)) + conv3
        x = self.moduleUpsample2(self.moduleDeconv2(x)) + conv2

        flow1 = self.moduleWeight1(x), self.moduleAlpha1(x), self.moduleBeta1(x)
        flow2 = self.moduleWeight2(x), self.moduleAlpha2(x), self.moduleBeta2(x)
        return flow1, flow2, self.moduleOcclusion(x)


class AdaCoFOutput(NamedTuple):
    frame: torch.Tensor  # (N, 3, H, W)
    uncertainty: torch.Tensor  # (N, 1, H, W) in [0, 1], variance of the predicted flow


class AdaCoFNet(nn.Module):
    def __init__(self, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.dilation = dilation
        self.padding = (kernel_size - 1) * dilation // 2
        self.get_kernel = KernelEstimation(kernel_size)
        self.register_buffer("mean", torch.tensor(RGB_MEAN).view(1, 3, 1, 1), persistent=False)

    def forward(self, frame1: torch.Tensor, frame2: torch.Tensor) -> AdaCoFOutput:
        if frame1.shape != frame2.shape:
            raise ValueError(f"Frame sizes differ: {frame1.shape} and {frame2.shape}")
        height, width = frame1.shape[-2:]
        # The U-Net halves the resolution five times.
        pad = (0, -width % 32, 0, -height % 32)
        if any(pad):
            frame1 = F.pad(frame1, pad, mode="reflect")
            frame2 = F.pad(frame2, pad, mode="reflect")

        flow1, flow2, occlusion = self.get_kernel(frame1 - self.mean, frame2 - self.mean)
        frame = occlusion * self._warp(frame1, flow1) + (1 - occlusion) * self._warp(frame2, flow2)

        variance = torch.maximum(_flow_variance(*flow1), _flow_variance(*flow2)).detach()
        uncertainty = variance.clamp(0, MAX_FLOW_VARIANCE) / MAX_FLOW_VARIANCE
        return AdaCoFOutput(frame[..., :height, :width], uncertainty[..., :height, :width])

    def _warp(self, frame, flow):
        padded = F.pad(frame, [self.padding] * 4, mode="replicate")
        return adaptive_warp(padded, *flow, dilation=self.dilation)


def _flow_variance(weight, alpha, beta):
    def variance(offset):
        mean = (weight * offset).sum(1, keepdim=True)
        return (weight * (mean - offset) ** 2).sum(1, keepdim=True)

    return variance(alpha) + variance(beta)
