"""Offline, checksum-pinned checkpoint loading for the two supported GPU runtimes."""

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .domain import PIPELINE_ID, PIPELINE_IDS, Encoder
from .networks import IResNet100, LVFaceB, RetinaFace
from .settings import Settings
from .vision import Vision

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Checkpoint:
    file: str
    sha256: str

    def verify(self, root: Path) -> Path:
        path = root / self.file
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"Checksum mismatch for {self.file}")
        return path

    def load(self, root: Path, model: nn.Module, device: torch.device) -> nn.Module:
        path = self.verify(root)
        if path.suffix == ".safetensors":
            state = load_file(str(path))
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if all(k.startswith("module.") for k in state):
                state = {k.removeprefix("module."): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
        if any(t.device.type != device.type for t in (*model.parameters(), *model.buffers())):
            raise RuntimeError("Model not completely resident on GPU")
        return model


DETECTOR = Checkpoint(
    "Resnet50_Final.pth", "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d"
)
ARCFACE = Checkpoint(
    "arcface.pth", "a566a62357f0c55b679d9ff2f022a294486568be0c00665d39029d0e46a8109b"
)
AURAFACE = Checkpoint(
    "auraface.safetensors", "6f1c30986f9df1c2a7da3b439e8bdc7d407b40ca389746ebdefbc3bf4e604c3c"
)
LVFACE_B = Checkpoint(
    "LVFace-B_Glint360K.pt", "143ded01bf5794aafff91fcd1e3f3408bfbf6b890fc8482274f1c97a82fa7542"
)
ENCODERS = {
    PIPELINE_IDS[Encoder.ARCFACE]: (ARCFACE, IResNet100),
    PIPELINE_IDS[Encoder.AURAFACE]: (AURAFACE, IResNet100),
    PIPELINE_IDS[Encoder.LVFACE_B]: (LVFACE_B, LVFaceB),
}


def manifest(pipeline_id: str) -> dict:
    return {
        "pipeline_id": pipeline_id,
        "detector": asdict(DETECTOR),
        "encoder": asdict(ENCODERS[pipeline_id][0]),
    }


def checked_device(name: str) -> torch.device:
    if name == "cuda:0" and torch.cuda.is_available():
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        return torch.device(name)
    if name == "mps" and torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return torch.device(name)
    raise RuntimeError("Requested GPU is unavailable")


@torch.inference_mode()
def load_vision(settings: Settings) -> Vision:
    device = checked_device(settings.device)
    if json.loads((settings.models / "manifest.json").read_bytes()) != manifest(PIPELINE_ID):
        raise ValueError("Model manifest does not match the selected pipeline")
    detector = DETECTOR.load(settings.models, RetinaFace(), device)
    checkpoint, backbone = ENCODERS[PIPELINE_ID]
    encoder = checkpoint.load(settings.models, backbone(), device)
    for batch in (1, 3):
        images = torch.zeros(batch, 3, 640, 640, device=device)
        boxes, scores, points = detector(images)
        vectors = encoder(torch.zeros(batch, 3, 112, 112, device=device))
        expected = ((batch, 16800, 4), (batch, 16800), (batch, 16800, 5, 2), (batch, 512))
        for tensor, shape in zip((boxes, scores, points, vectors), expected, strict=True):
            if (
                tensor.device != images.device
                or tensor.shape != shape
                or not torch.isfinite(tensor).all()
            ):
                raise RuntimeError("GPU warm-up returned an invalid tensor")
    logger.info("Model warm-up passed on %s for %s", device, PIPELINE_ID)
    return Vision(detector, encoder, device, settings.mac_key)
