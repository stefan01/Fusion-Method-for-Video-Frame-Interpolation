"""Compare interpolated frames with the real ones they replace."""

import csv
from collections import defaultdict
from collections.abc import Iterator
from itertools import islice
from pathlib import Path

import numpy as np
import piq
import torch
from matplotlib.figure import Figure
from tqdm import tqdm

from fusion_vfi.frames import center_crop, count_frames, read_frames, read_image, to_uint8
from fusion_vfi.pipeline import FusionInterpolator, Interpolation

METHODS = ("adacof", "phase", "baseline", "fusion")
Triplet = tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]


def sequence_triplets(source: str | Path, max_num: int | None = None) -> Iterator[Triplet]:
    """Triplets of neighbouring frames, taken from the middle of a video or image folder."""
    count = count_frames(source) - 2
    if count < 1:
        raise ValueError(f"{source} has fewer than three frames")
    wanted = min(count, max_num or count)
    start = (count - wanted) // 2
    window = list(islice(read_frames(source), start, start + 2))
    for offset, frame in enumerate(islice(read_frames(source), start + 2, start + 2 + wanted)):
        yield f"{start + offset + 1:05d}", window[0], window[1], frame
        window = [window[1], frame]


def vimeo_triplets(root: str | Path, max_num: int | None = None) -> Iterator[Triplet]:
    """Triplets of the Vimeo90k interpolation test set (``vimeo_interp_test``)."""
    root = Path(root)
    names = (root / "tri_testlist.txt").read_text().split()
    for name in names[: max_num or None]:
        first, last = (read_image(root / "input" / name / f"im{i}.png") for i in (1, 3))
        yield name.replace("/", "_"), first, read_image(root / "target" / name / "im2.png"), last


def evaluate(
    model: FusionInterpolator,
    datasets: dict[str, Iterator[Triplet]],
    output: str | Path,
    crop: int | None = 512,
    lpips: bool = False,
    comparisons: bool = True,
) -> list[dict]:
    """Write ``metrics.csv``, ``summary.png`` and comparison images, return all rows."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    perceptual = piq.LPIPS().to(model.device) if lpips else None

    rows = []
    for dataset, triplets in datasets.items():
        for name, first, target, last in tqdm(triplets, desc=dataset, unit="frame"):
            if crop:
                first, target, last = (center_crop(x, crop) for x in (first, target, last))
            result = model.interpolate(first, last, with_baseline=True)
            target = target.to(model.device)
            for method in METHODS:
                metrics = _measure(getattr(result, method), target, perceptual)
                rows.append({"dataset": dataset, "frame": name, "method": method, **metrics})
            if comparisons:
                _save_comparison(output / dataset / f"{name}.png", target, result)
    if not rows:
        raise ValueError("Nothing to evaluate")

    with (output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    _save_summary(output / "summary.png", rows)
    return rows


def summarize(rows: list[dict]) -> dict[tuple[str, str], dict[str, float]]:
    """Mean of every metric per dataset and method."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["method"]].append(row)
    names = list(rows[0])[3:]
    return {
        key: {name: float(np.mean([row[name] for row in group])) for name in names}
        for key, group in groups.items()
    }


def _measure(
    prediction: torch.Tensor, target: torch.Tensor, perceptual: torch.nn.Module | None
) -> dict[str, float]:
    metrics = {
        "psnr": piq.psnr(prediction, target),
        "ssim": piq.ssim(prediction, target),
        "l1": (prediction - target).abs().mean(),
    }
    if perceptual is not None:
        metrics["lpips"] = perceptual(prediction, target)
    return {name: float(value) for name, value in metrics.items()}


def _save_comparison(path: Path, target: torch.Tensor, result: Interpolation) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(4 * len(METHODS) + 4, 8))
    axes = figure.subplots(2, len(METHODS) + 1)
    axes[0, 0].imshow(to_uint8(target))
    axes[0, 0].set_title("target")
    for column, method in enumerate(METHODS, start=1):
        prediction = getattr(result, method)
        error = (prediction - target).abs().mean(1).squeeze(0).cpu().numpy() * 255
        axes[0, column].imshow(to_uint8(prediction))
        axes[0, column].set_title(method)
        shown = axes[1, column].imshow(error, cmap="inferno", vmin=0, vmax=50)
    for axis in axes.flat:
        axis.axis("off")
    figure.colorbar(shown, ax=axes[1, 0], location="left", label="absolute error (of 255)")
    figure.savefig(path, bbox_inches="tight")


def _save_summary(path: Path, rows: list[dict]) -> None:
    summary = summarize(rows)
    datasets = list(dict.fromkeys(row["dataset"] for row in rows))
    metrics = list(rows[0])[3:]
    figure = Figure(figsize=(4 + 1.2 * len(datasets), 3 * len(metrics)))
    axes = figure.subplots(len(metrics), sharex=True, squeeze=False)[:, 0]
    width = 0.8 / len(METHODS)
    for axis, metric in zip(axes, metrics, strict=True):
        for index, method in enumerate(METHODS):
            values = [summary[dataset, method][metric] for dataset in datasets]
            positions = np.arange(len(datasets)) + (index - (len(METHODS) - 1) / 2) * width
            axis.bar(positions, values, width * 0.9, label=method)
        axis.set_title(metric.upper())
        axis.grid(axis="y", alpha=0.3)
        axis.set_axisbelow(True)
    axis.set_xticks(range(len(datasets)), datasets, rotation=30, ha="right")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1, 1))
    figure.savefig(path, bbox_inches="tight")
