"""Prepare checksum-pinned RetinaFace and the encoder selected by FACE_ENCODER.

Run from backend/ with uv run --locked. Add --group conversion for a fresh
AuraFace conversion. ArcFace and LVFace-B require --research-only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from face_search.artifacts import Checkpoint


_REPOSITORY = Path(__file__).resolve().parents[1]
_DETECTOR_URL = (
    "https://storage.openvinotoolkit.org/repositories/open_model_zoo/public/2022.1/"
    "retinaface-resnet50-pytorch/Resnet50_Final.pth"
)
_POSE_URL = "https://cloud.ovgu.de/s/Q67RnLDy6JKLRWm/download/6DRepNet_300W_LP_AFLW2000.pth"
_ARCFACE_URL = (
    "https://huggingface.co/AIRI-Institute/HairFastGAN/resolve/47855f8ea72b02294649385211a1ae1fd7dcb58e/"
    "pretrained_models/ArcFace/backbone_r100.pth"
)
_LVFACE_B_URL = (
    "https://huggingface.co/bytedance-research/LVFace/resolve/"
    "b12702ab1f5c721748e054a66dc90e1edd1f0724/LVFace-B_Glint360K/LVFace-B_Glint360K.pt"
)


def _existing(checkpoint: Checkpoint, directory: Path) -> Path | None:
    try:
        return checkpoint.verify(directory)
    except FileNotFoundError:
        return None


def _publish(checkpoint: Checkpoint, staging: Path, directory: Path) -> Path:
    temporary = checkpoint.verify(staging)
    destination = directory / checkpoint.file
    try:
        os.link(temporary, destination)
    except FileExistsError:
        # If another preparation finished first, accept only the same pinned bytes.
        return checkpoint.verify(directory)
    return destination


def _download(checkpoint: Checkpoint, directory: Path, *, url: str, size: int) -> Path:
    existing = _existing(checkpoint, directory)
    if existing is not None:
        return existing

    request = Request(url, headers={"Accept-Encoding": "identity"})
    with TemporaryDirectory(dir=directory, prefix=".download-") as temporary:
        staging = Path(temporary)
        amount = 0
        with urlopen(request, timeout=60) as response:
            if urlsplit(response.geturl()).scheme != "https":
                raise ValueError(f"Download for {checkpoint.file} must use HTTPS")
            with (staging / checkpoint.file).open("xb") as stream:
                while chunk := response.read(1024 * 1024):
                    amount += len(chunk)
                    if amount > size:
                        raise ValueError(f"Download for {checkpoint.file} exceeds its pinned size")
                    stream.write(chunk)
        if amount != size:
            raise ValueError(f"Downloaded {amount} bytes for {checkpoint.file}, expected {size}")
        return _publish(checkpoint, staging, directory)


def prepare(output: Path, device_name: str, *, research_only: bool) -> dict:
    from face_search.artifacts import (
        ARCFACE,
        AURAFACE,
        DETECTOR,
        HEAD_POSE,
        LVFACE_B,
        Checkpoint,
        checked_device,
    )
    from face_search.artifacts import manifest as artifact_manifest
    from face_search.domain import ENCODER, PIPELINE_ID, POSE_FILTER, Encoder, PoseFilter

    if ENCODER in (Encoder.ARCFACE, Encoder.LVFACE_B) and not research_only:
        raise ValueError(f"{ENCODER} requires --research-only for non-commercial research")
    bundle = artifact_manifest(PIPELINE_ID)
    existing = output / "manifest.json"
    if existing.exists() and json.loads(existing.read_bytes()) != bundle:
        raise ValueError("Use a separate output directory for each model bundle")
    if device_name == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise ValueError("Disable PYTORCH_ENABLE_MPS_FALLBACK before preparing models on MPS")
    device = checked_device(device_name)
    convert_aura = ENCODER is Encoder.AURAFACE and _existing(AURAFACE, output) is None
    if convert_aura and any(find_spec(tool) is None for tool in ("onnx", "onnxruntime")):
        raise ValueError("Install the conversion group with uv run --locked --group conversion")

    output.mkdir(parents=True, exist_ok=True)
    _download(DETECTOR, output, url=_DETECTOR_URL, size=109_497_761)
    if POSE_FILTER is PoseFilter.SIXD:
        _download(HEAD_POSE, output, url=_POSE_URL, size=157_315_191)
    if ENCODER is Encoder.ARCFACE:
        _download(ARCFACE, output, url=_ARCFACE_URL, size=261_223_796)
    elif ENCODER is Encoder.LVFACE_B:
        _download(LVFACE_B, output, url=_LVFACE_B_URL, size=455_445_494)

    with TemporaryDirectory(dir=output, prefix=".prepare-") as temporary:
        staging = Path(temporary)
        if convert_aura:
            from face_search.convert_auraface import SOURCE_SHA256, SOURCE_URL, convert

            reference = Checkpoint("auraface.onnx", SOURCE_SHA256)
            source = _existing(reference, _REPOSITORY / ".local" / "artifacts")
            if source is None:
                source = _download(reference, staging, url=SOURCE_URL, size=260_694_151)
            converted = staging / AURAFACE.file
            convert(source, converted, device)
            _publish(AURAFACE, staging, output)
            report = converted.with_suffix(".provenance.json")
            report.replace(output / report.name)

        manifest = staging / "manifest.json"
        manifest.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            os.link(manifest, existing)
        except FileExistsError:
            if json.loads(existing.read_bytes()) != bundle:
                raise ValueError("Another preparation published a different model bundle") from None
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cuda:0"), required=True)
    parser.add_argument("--output", type=Path, default=_REPOSITORY / ".local" / "models")
    parser.add_argument(
        "--research-only", action="store_true", help="Use ArcFace or LVFace-B for research only"
    )
    args = parser.parse_args()

    # Use native certificate authorities, including the macOS system keychain.
    import truststore

    truststore.inject_into_ssl()
    sys.path.insert(0, str(_REPOSITORY / "backend"))
    try:
        bundle = prepare(args.output, args.device, research_only=args.research_only)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Model preparation failed. {exc}\n")
    print(json.dumps(bundle, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
