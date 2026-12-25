# Fusion Method for Video Frame Interpolation

Computes the frame between two video frames by combining two methods:

- **[AdaCoF](https://arxiv.org/abs/1907.10244)** moves pixels along a learned flow. Sharp, but with artifacts where the flow is wrong.
- **[PhaseNet](https://arxiv.org/abs/1804.00884)** predicts phase and amplitude in a steerable pyramid. Handles changes in brightness and motion blur well, but blurs fast motion.

**FusionNet** gets both predictions, AdaCoF's second pass over PhaseNet's frame and three maps of where the methods are uncertain, and produces the final image.

## Installation

Needs Python 3.10 or newer. Runs on an NVIDIA GPU if there is one, otherwise on the CPU.

```bash
pip install -e .
```

The trained weights are part of the repository.

## Usage

Interpolate between two images. `--all` also saves the AdaCoF, PhaseNet and baseline results and the uncertainty maps:

```bash
fusion-vfi image first.png second.png -o middle.png --all
```

Double the frame rate of a video, or use `--slow-motion` to stretch it instead:

```bash
fusion-vfi video Testset/Clip9.mp4 doubled.mp4
```

Compare with real frames. Takes videos or folders of images and writes `metrics.csv`, a chart and comparison images:

```bash
fusion-vfi evaluate Testset/Clip1.mp4 Testset/Clip2.mp4 --max-num 10
```

`fusion-vfi <command> --help` lists all options, such as `--device cuda:1` or `--variant`:

| `--variant` | FusionNet |
|---|---|
| `default` | corrects AdaCoF's second pass, uses the uncertainty maps |
| `no-uncertainty` | the same without uncertainty maps |
| `phase` | corrects PhaseNet's prediction |

From Python:

```python
from fusion_vfi import FusionInterpolator

model = FusionInterpolator()
middle = model.interpolate(first, second).fusion  # (N, 3, H, W) RGB tensors in [0, 1]
```

## Training

Training uses the [Vimeo90k](http://toflow.csail.mit.edu/) triplets:

```bash
python scripts/download_data.py vimeo
```

```bash
fusion-vfi train phase
```

```bash
fusion-vfi train fusion
```

`train fusion` builds on the PhaseNet and AdaCoF weights in `src/fusion_vfi/weights`.

## Development

```bash
pip install -e . pytest ruff
```

```bash
pytest
```

The tests compare the results with images made by the original 2021 code (PyTorch 1.7).

## Credits

- AdaCoF network and weights: [HyeongminLEE/AdaCoF-pytorch](https://github.com/HyeongminLEE/AdaCoF-pytorch) (MIT)
- Steerable pyramid: based on [tomrunia/PyTorchSteerablePyramid](https://github.com/tomrunia/PyTorchSteerablePyramid) (MIT)

The licenses are in `third_party/`.
