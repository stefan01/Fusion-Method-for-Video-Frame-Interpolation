"""Runs every command on tiny inputs."""

import csv
import shutil
from pathlib import Path

import pytest
import torch

from fusion_vfi.cli import main
from fusion_vfi.frames import count_frames, frame_rate, read_frames, read_image, write_image

DATA = Path(__file__).parent / "data"
NAMES = ("frame1", "target", "frame2")


@pytest.fixture
def sequence(tmp_path):
    folder = tmp_path / "sequence"
    for index, name in enumerate(NAMES):
        write_image(folder / f"{index}.png", read_image(DATA / f"{name}.png")[..., :96, :128])
    return folder


@pytest.fixture
def vimeo(tmp_path):
    root = tmp_path / "vimeo_triplet"
    for clip in ("0001", "0002"):
        for index, name in enumerate(NAMES, start=1):
            target = root / "sequences" / "00001" / clip / f"im{index}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(DATA / f"{name}.png", target)
    return root


def test_image(tmp_path, sequence):
    output = tmp_path / "out" / "middle.png"
    main(["image", str(sequence / "0.png"), str(sequence / "2.png"), "-o", str(output), "--all"])
    assert read_image(output).shape == (1, 3, 96, 128)
    assert len(list(output.parent.iterdir())) == 7


def test_image_reports_errors(sequence):
    with pytest.raises(SystemExit, match="error"):
        main(["image", str(sequence / "0.png"), str(sequence / "missing.png")])


def test_video_to_mp4_and_folder(tmp_path, sequence):
    doubled = tmp_path / "doubled.mp4"
    main(["video", str(sequence), str(doubled)])
    assert len(list(read_frames(doubled))) == 5
    assert frame_rate(doubled) == pytest.approx(60)

    folder = tmp_path / "frames"
    main(["video", str(doubled), str(folder), "--factor", "4", "--max-frames", "2"])
    assert count_frames(folder) == 5


def test_evaluate(tmp_path, sequence):
    output = tmp_path / "evaluation"
    main(["evaluate", str(sequence), "-o", str(output), "--crop", "96"])
    with (output / "metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert {row["method"] for row in rows} == {"adacof", "phase", "baseline", "fusion"}
    assert all(float(row["psnr"]) > 20 for row in rows)
    assert (output / "summary.png").exists()
    assert (output / "sequence" / "00001.png").exists()


@pytest.mark.parametrize("network", ["phase", "fusion"])
def test_train_and_resume(tmp_path, vimeo, network):
    output = tmp_path / "output"
    command = [
        "train", network, "--data", str(vimeo), "-o", str(output), "--batch-size", "2",
        "--crop", "64", "--workers", "0", "--epochs", "2", "--levels", "4",
    ]  # fmt: skip
    main(command)
    states = [torch.load(output / f"epoch_{i}.pt", weights_only=True) for i in (1, 2)]
    assert any(not torch.equal(states[0][key], states[1][key]) for key in states[0])
    assert len((output / "loss.csv").read_text().splitlines()) == 3
    main([*command, "--load", str(output / "epoch_2.pt"), "--max-steps", "1"])
