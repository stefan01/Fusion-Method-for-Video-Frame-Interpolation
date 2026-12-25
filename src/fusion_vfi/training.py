"""Training of PhaseNet and FusionNet."""

import csv
import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from fusion_vfi import weights
from fusion_vfi.colors import lab_to_rgb, rgb_to_lab
from fusion_vfi.dataset import VimeoTriplets
from fusion_vfi.device import resolve_device
from fusion_vfi.frames import write_image
from fusion_vfi.models.phase_net import PhaseNet
from fusion_vfi.pipeline import FusionInterpolator
from fusion_vfi.pyramid import SteerablePyramid

PHASE_LOSS_WEIGHT = 0.005

# The loss, and a function that returns an example output as an RGB image.
Step = tuple[torch.Tensor, Callable[[], torch.Tensor]]


@dataclass(frozen=True)
class TrainingOptions:
    epochs: int = 1
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 0.0
    crop: int = 256
    workers: int = 4
    log_every: int = 100
    max_steps: int | None = None


class PhaseNetTask:
    """Trains PhaseNet from coarse to fine, starting with ``levels`` pyramid levels.

    Every ``levels_every`` steps one more level is predicted. Levels that are not predicted yet
    are taken from the real frame.
    """

    def __init__(
        self,
        device: torch.device,
        load: str | Path | None = None,
        levels: int = 10,
        levels_every: int = 500,
    ):
        self.model = PhaseNet().to(device)
        if load:
            self.model.load_state_dict(weights.load_state_dict(load))
        self.pyramid = SteerablePyramid(device)
        self.levels = levels
        self.levels_every = levels_every

    def step(
        self, first: torch.Tensor, target: torch.Tensor, last: torch.Tensor, index: int
    ) -> Step:
        lab = rgb_to_lab(torch.cat([first, last, target]))
        values1, values2, truth = self.pyramid.decompose(lab.flatten(0, 1)).split(3)
        levels = min(self.levels + index // self.levels_every, len(truth.phase))
        predicted = self.model(values1, values2, levels)
        for level in range(len(truth.phase) - levels):
            predicted.phase[level] = truth.phase[level]
            predicted.amplitude[level] = truth.amplitude[level]

        output = self.pyramid.reconstruct(predicted).unflatten(0, (-1, 3))
        loss = F.l1_loss(output, lab[-len(target) :])
        loss = loss + PHASE_LOSS_WEIGHT * phase_loss(predicted.phase, truth.phase)
        return loss, lambda: lab_to_rgb(output[:1])


class FusionNetTask:
    """Trains FusionNet on top of the frozen AdaCoF and PhaseNet."""

    def __init__(
        self, device: torch.device, load: str | Path | None = None, variant: str = "default"
    ):
        self.pipeline = FusionInterpolator(
            device, variant, fusion_weights=load, pretrained_fusion=False
        )
        self.model = self.pipeline.fusion_net

    def step(
        self, first: torch.Tensor, target: torch.Tensor, last: torch.Tensor, index: int
    ) -> Step:
        output = self.pipeline.fuse(self.pipeline.predict_parts(first, last))
        return F.l1_loss(output, target), lambda: output[:1]


def phase_loss(predicted: list[torch.Tensor], truth: list[torch.Tensor]) -> torch.Tensor:
    """Mean absolute angle between phases, summed over all levels and orientations."""
    loss = torch.zeros((), device=truth[0].device)
    for a, b in zip(predicted, truth, strict=True):
        difference = torch.atan2(torch.sin(b - a), torch.cos(b - a))
        loss = loss + difference.abs().mean(dim=(0, 2, 3)).sum()
    return loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(
    task: PhaseNetTask | FusionNetTask,
    data: str | Path,
    output: str | Path,
    device: str | torch.device = "auto",
    options: TrainingOptions = TrainingOptions(),
) -> nn.Module:
    """Write ``loss.csv``, ``config.json``, preview images and checkpoints to ``output``."""
    device = resolve_device(device)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = {"task": type(task).__name__, "data": str(data), "seed": torch.initial_seed()}
    (output / "config.json").write_text(json.dumps(config | asdict(options), indent=2))

    loader = DataLoader(
        VimeoTriplets(data, crop=options.crop),
        batch_size=options.batch_size,
        shuffle=True,
        num_workers=options.workers,
    )
    optimizer = torch.optim.Adam(
        task.model.parameters(), lr=options.lr, weight_decay=options.weight_decay
    )
    task.model.train()
    step = 0
    with (output / "loss.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["epoch", "step", "loss"])
        for epoch in range(options.epochs):
            progress = tqdm(loader, desc=f"epoch {epoch + 1}/{options.epochs}", unit="batch")
            for batch in progress:
                first, target, last = (frame.to(device) for frame in batch)
                loss, preview = task.step(first, target, last, step)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                log.writerow([epoch, step, loss.item()])
                progress.set_postfix(loss=f"{loss.item():.4f}")
                if step % options.log_every == 0:
                    file.flush()
                    write_image(output / "previews" / f"{step:07d}.png", preview())
                    _save(task.model, output / "latest.pt")
                step += 1
                if step == options.max_steps:
                    break
            _save(task.model, output / f"epoch_{epoch + 1}.pt")
            if step == options.max_steps:
                break
    return task.model


def _save(model: nn.Module, path: Path) -> None:
    torch.save({key: value.cpu() for key, value in model.state_dict().items()}, path)
