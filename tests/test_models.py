"""Checks against the original implementation from 2021."""

import math
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import median_filter

from fusion_vfi import FusionInterpolator, weights
from fusion_vfi.colors import lab_to_rgb, rgb_to_lab
from fusion_vfi.frames import read_image, to_uint8
from fusion_vfi.models.adacof import adaptive_warp
from fusion_vfi.pipeline import FUSION_VARIANTS, _median_filter
from fusion_vfi.pyramid import SteerablePyramid

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def model():
    return FusionInterpolator("cpu")


@pytest.fixture(scope="session")
def frames():
    return [read_image(DATA / f"{name}.png") for name in ("frame1", "target", "frame2")]


def psnr(a, b):
    return -10 * math.log10(float(((a - b) ** 2).mean()))


def test_matches_original_implementation(model, frames):
    """The reference images were made with the original code, PyTorch 1.7 and its CUDA kernel."""
    result = model.interpolate(frames[0], frames[2], with_baseline=True)
    for name in ("adacof", "phase", "baseline", "fusion"):
        original = to_uint8(read_image(DATA / f"original_{name}.png")).astype(int)
        difference = abs(to_uint8(getattr(result, name)).astype(int) - original)
        assert difference.max() <= 3, name
        assert difference.mean() < 0.01, name


@pytest.mark.parametrize("variant", FUSION_VARIANTS)
def test_variants_follow_motion(variant, frames):
    """A pan by 8 pixels: the middle frame is known exactly and blending gives ghosts."""
    first, target, last = (frames[0][..., :192, x : x + 192] for x in (0, 4, 8))
    fusion = FusionInterpolator("cpu", variant).interpolate(first, last).fusion
    inner = (..., slice(16, -16), slice(16, -16))
    blended = (first + last) / 2
    assert psnr(fusion[inner], target[inner]) > psnr(blended[inner], target[inner]) + 5


@pytest.mark.parametrize("size", [(50, 75), (97, 130)])
def test_any_image_size(model, frames, size):
    first, _, last = (frame[..., : size[0], : size[1]] for frame in frames)
    result = model.interpolate(first, last)
    assert result.fusion.shape == (1, 3, *size)
    assert result.uncertainty.shape == (1, 3, *size)


def test_batch_equals_single_images(model, frames):
    first, _, last = (frame[..., :128, :128] for frame in frames)
    batch = model.interpolate(torch.cat([first, last]), torch.cat([last, first])).fusion
    torch.testing.assert_close(batch[:1], model.interpolate(first, last).fusion, atol=1e-3, rtol=0)


@pytest.mark.parametrize("size", [(256, 256), (181, 128), (96, 160)])
def test_pyramid_reconstructs_exactly(size):
    images = torch.rand(2, *size, generator=torch.Generator().manual_seed(0))
    pyramid = SteerablePyramid()
    restored = pyramid.reconstruct(pyramid.decompose(images))
    torch.testing.assert_close(restored, images, atol=1e-4, rtol=0)


def test_pyramid_scales_by_sqrt2():
    values = SteerablePyramid().decompose(torch.rand(1, 256, 256))
    assert [p.shape[-1] for p in values.phase] == [256, 181, 128, 91, 64, 45, 32, 23, 16, 11]
    assert values.low.shape[-1] == 8


@pytest.mark.parametrize("shape", [(64, 96), (331, 40)])
def test_parallel_median_filter_is_exact(shape):
    image = np.random.default_rng(0).random(shape, dtype=np.float32)
    np.testing.assert_array_equal(_median_filter(image, 50), median_filter(image, size=50))


def test_lab_round_trip():
    rgb = torch.rand(2, 3, 16, 16)
    torch.testing.assert_close(lab_to_rgb(rgb_to_lab(rgb)), rgb, atol=1e-3, rtol=0)


@pytest.mark.parametrize("dilation", [1, 2])
def test_adaptive_warp_matches_reference(dilation):
    """Compare with a literal, scalar transcription of the original CUDA kernel."""
    torch.manual_seed(0)
    kernel, height, width = 3, 5, 6
    padding = (kernel - 1) * dilation
    image = torch.rand(2, 3, height + padding, width + padding, dtype=torch.float64)
    weight = torch.rand(2, kernel**2, height, width, dtype=torch.float64)
    alpha, beta = (torch.randn(2, kernel**2, height, width, dtype=torch.float64) * 4 for _ in "ab")

    expected = torch.zeros(2, 3, height, width, dtype=torch.float64)
    for n, c, i, j in torch.cartesian_prod(*map(torch.arange, expected.shape)).tolist():
        for tap in range(kernel**2):
            a, b = alpha[n, tap, i, j].item(), beta[n, tap, i, j].item()
            y, x = i + tap // kernel * dilation + int(a), j + tap % kernel * dilation + int(b)
            fy, fx = a - int(a), b - int(b)

            def pixel(y, x, n=n, c=c):
                y = min(max(y, 0), image.shape[2] - 1)
                x = min(max(x, 0), image.shape[3] - 1)
                return image[n, c, y, x].item()

            expected[n, c, i, j] += weight[n, tap, i, j] * (
                pixel(y, x) * (1 - fy) * (1 - fx)
                + pixel(y + 1, x) * fy * (1 - fx)
                + pixel(y, x + 1) * (1 - fy) * fx
                + pixel(y + 1, x + 1) * fy * fx
            )
    torch.testing.assert_close(adaptive_warp(image, weight, alpha, beta, dilation), expected)

    inputs = [t[:1, ..., :4, :4].clone().requires_grad_() for t in (weight, alpha, beta)]
    small = image[:1, :, : 4 + padding, : 4 + padding].clone().requires_grad_()
    assert torch.autograd.gradcheck(
        lambda *args: adaptive_warp(small, *args, dilation), inputs, eps=1e-7, atol=1e-5
    )


class _Payload:
    def __reduce__(self):
        return print, ("executed",)


def test_untrusted_legacy_weights_are_rejected(tmp_path, capsys):
    path = tmp_path / "weights.pt"
    torch.save({"state_dict": _Payload()}, path, _use_new_zipfile_serialization=False)
    with pytest.raises(pickle.UnpicklingError):
        weights.load_state_dict(path)
    assert "executed" not in capsys.readouterr().out
