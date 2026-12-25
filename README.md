<h1 align="center">Fusion Method for Video Frame Interpolation</h1>

<p align="center">
  Turns low frame rates into smooth video by fusing a <b>flow-based</b> and a <b>phase-based</b> neural network.
</p>

<p align="center">
  <a href="https://github.com/stefan01/Fusion-Method-for-Video-Frame-Interpolation/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/stefan01/Fusion-Method-for-Video-Frame-Interpolation/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10+-3776ab?logo=python&logoColor=white">
  <img alt="PyTorch 2.6+" src="https://img.shields.io/badge/pytorch-2.6+-ee4c2c?logo=pytorch&logoColor=white">
  <a href="https://github.com/astral-sh/uv"><img alt="uv" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json"></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
</p>

<p align="center">
  <img src="docs/demo.webp" alt="A shark swimming past, once at 5 frames per second and once interpolated to 20" width="966">
  <br>
  <sub>Left: every sixth frame of a 30 fps clip. Right: the same frames with three generated ones between each pair.</sub>
</p>

- **Ready to use:** trained weights are included, one command converts a video.
- **Runs anywhere:** plain PyTorch without custom CUDA kernels, on an NVIDIA GPU or the CPU.
- **Reproducible:** tests compare every result with the original implementation.

## Quick start

With [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/stefan01/Fusion-Method-for-Video-Frame-Interpolation.git
cd Fusion-Method-for-Video-Frame-Interpolation
uv sync
uv run fusion-vfi video examples/shark.mp4 smooth.mp4 --max-frames 5
```

Without uv, `pip install -e .` in a virtual environment works too. Leave out the `uv run` then.

> [!TIP]
> Use a GPU for whole videos. On a 4-core CPU, a single 1280×720 frame takes about half a minute.

## Usage

| Command | What it does |
|---|---|
| `fusion-vfi video in.mp4 out.mp4` | Doubles the frame rate. `--factor 4` quadruples it, `--slow-motion` stretches the video instead. |
| `fusion-vfi image a.png b.png -o middle.png` | Computes the frame between two images. `--all` also saves the intermediate results. |
| `fusion-vfi evaluate examples/*.mp4` | Compares with real frames. Writes metrics, a chart and comparison images. |
| `fusion-vfi train phase` | Trains PhaseNet, or FusionNet with `train fusion`. |

Every command explains its options with `--help`. Videos can also be folders of images.

From Python:

```python
from fusion_vfi import FusionInterpolator

model = FusionInterpolator()  # uses the GPU if there is one
middle = model.interpolate(first, second).fusion  # (N, 3, H, W) RGB tensors in [0, 1]
```

## How it works

The two networks fail in different ways, so FusionNet gets both results and estimates of where each one is unreliable.

- **[AdaCoF](https://arxiv.org/abs/1907.10244)** moves pixels along a learned flow. Its frames are sharp, but show artifacts where the flow is wrong.
- **[PhaseNet](https://arxiv.org/abs/1804.00884)** predicts phase and amplitude in a steerable pyramid. It copes with changing light, but blurs fast motion.
- **AdaCoF cascade** runs AdaCoF again, with PhaseNet's frame as an extra step between the two inputs. FusionNet uses this as its starting point.

```mermaid
flowchart LR
    F([Two frames]) --> A[AdaCoF] & P[PhaseNet]
    A --> U[Uncertainty maps]
    P --> U
    P --> C[AdaCoF cascade]
    F --> C
    A & P & U & C --> N[FusionNet]
    N --> O([Frame in between])
```

![Results of all methods for the same frame](docs/comparison.webp)

The uncertainty maps show likely AdaCoF artifacts in red, PhaseNet blur in green and uncertain flow in blue.

FusionNet comes in three versions, selected with `--variant`:

| Variant | Corrects | Uncertainty maps |
|---|---|:---:|
| `default` | the AdaCoF cascade | ✓ |
| `no-uncertainty` | the AdaCoF cascade | – |
| `phase` | PhaseNet's frame | ✓ |

## Results

Average PSNR (dB) / SSIM, higher is better:

| Method | Fire, water, fast animation<br>(5 clips) | Calmer scenes<br>(6 clips) | All 11 clips |
|---|:---:|:---:|:---:|
| AdaCoF | 21.93 / 0.735 | **37.77** / **0.976** | **30.57** / 0.866 |
| PhaseNet | 21.72 / 0.711 | 34.11 / 0.961 | 28.48 / 0.847 |
| Pyramid mix | 21.88 / 0.713 | 35.14 / 0.963 | 29.11 / 0.850 |
| **Fusion** | **22.15** / **0.742** | 36.45 / 0.972 | 29.95 / **0.868** |

Fusion helps on hard material: by a small margin, it has the best PSNR on each of the five clips with fire, water or fast animation. In calmer scenes, AdaCoF alone is sharper and scores higher.

*Pyramid mix* combines both methods without learning, taking fine details from PhaseNet and coarse structures from AdaCoF.

<details>
<summary>How this was measured</summary>

Five consecutive frames from the middle of each example clip were each recomputed from their two neighbors and compared on the central 512×512 pixels. This is a small sample, not a benchmark. Reproduce it with:

```bash
uv run fusion-vfi evaluate examples/*.mp4 --max-num 5
```

The first group contains `water`, `beach-fire`, `campfire`, `bunny` and `squirrel`.

</details>

## Training

Training uses the triplets of [Vimeo90k](http://toflow.csail.mit.edu/) (more than 30 GB):

```bash
uv run scripts/download_data.py vimeo
uv run fusion-vfi train phase
uv run fusion-vfi train fusion
```

`train fusion` builds on the AdaCoF and PhaseNet weights in `src/fusion_vfi/weights`. Checkpoints, previews and the loss curve are written to `output_phase` and `output_fusion`.

## Development

```bash
uv run pre-commit install  # formats, lints and type-checks every commit
uv run pytest
```

<details>
<summary>Project structure</summary>

```text
src/fusion_vfi/
├── pipeline.py    the whole method, from two frames to the result
├── models/        AdaCoF, PhaseNet and FusionNet
├── pyramid.py     complex steerable pyramid
├── video.py       frame rate conversion
├── evaluate.py    metrics and charts
├── training.py    training of PhaseNet and FusionNet
├── cli.py         command line interface
└── weights/       trained networks
```

</details>

## Credits

This started as a student project in 2020, see the [contributors](https://github.com/stefan01/Fusion-Method-for-Video-Frame-Interpolation/graphs/contributors). It builds on:

- [AdaCoF-pytorch](https://github.com/HyeongminLEE/AdaCoF-pytorch) by Hyeongmin Lee: network and weights (MIT)
- [PyTorchSteerablePyramid](https://github.com/tomrunia/PyTorchSteerablePyramid) by Tom Runia: basis of the pyramid (MIT)
- [Big Buck Bunny](https://peach.blender.org/): `examples/bunny.mp4` and `examples/squirrel.mp4`, © 2008 Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

The license texts of the code are in [`third_party`](third_party).
