"""Pretrained weights and safe loading."""

import hashlib
import pickle
from pathlib import Path

import torch

WEIGHTS_DIR = Path(__file__).parent
ADACOF = WEIGHTS_DIR / "adacof_ks5.pth"
PHASE_NET = WEIGHTS_DIR / "phase_net.pt"
FUSION_NET = WEIGHTS_DIR / "fusion_net.pt"
FUSION_NET_NO_UNCERTAINTY = WEIGHTS_DIR / "fusion_net_nouncertainty.pt"
FUSION_NET_PHASE = WEIGHTS_DIR / "fusion_net_phase.pt"

# The AdaCoF checkpoint uses the file format from before PyTorch 1.6, which can only be read by
# full unpickling. That can run arbitrary code, so it is allowed for this exact file only.
TRUSTED_LEGACY_FILES = {"b08d976ed62f063f31351da99e72ecda17b914e6b5f6c9abead914fab99665a6"}


def load_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    path = Path(path)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        if hashlib.sha256(path.read_bytes()).hexdigest() not in TRUSTED_LEGACY_FILES:
            raise
        state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state)
    # Older FusionNet files contain a first draft of the network that was never used.
    return {key: value for key, value in state.items() if not key.startswith("net.")}
