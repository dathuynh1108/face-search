import hashlib
import importlib.util
from io import BytesIO
from pathlib import Path

import pytest
import torch

from face_search import artifacts, convert_auraface, domain
from face_search.artifacts import Checkpoint

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "prepare_models.py"
_SPEC = importlib.util.spec_from_file_location("prepare_models", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
prepare_models = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prepare_models)


def _checkpoint(name: str, payload: bytes) -> Checkpoint:
    return Checkpoint(name, hashlib.sha256(payload).hexdigest())


class _Response(BytesIO):
    def geturl(self) -> str:
        return "https://example.test/weights"


def test_download_checks_pin_and_reuses_a_verified_file(tmp_path, monkeypatch) -> None:
    calls = []

    def download(request, *, timeout):
        calls.append((request.full_url, timeout))
        return _Response(b"weights")

    monkeypatch.setattr(prepare_models, "urlopen", download)
    expected = _checkpoint("weights.pth", b"weights")
    url = "https://example.test/weights"
    for _ in range(2):
        path = prepare_models._download(expected, tmp_path, url=url, size=7)
        assert path.read_bytes() == b"weights"

    assert calls == [(url, 60)]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "body, message", [(b"corrupt", "Checksum mismatch"), (b"cut", "expected 7")]
)
def test_invalid_download_leaves_no_partial_file(tmp_path, monkeypatch, body, message) -> None:
    monkeypatch.setattr(prepare_models, "urlopen", lambda *_args, **_kwargs: _Response(body))
    expected = _checkpoint("weights.pth", b"weights")

    with pytest.raises(ValueError, match=message):
        prepare_models._download(expected, tmp_path, url="https://example.test/weights", size=7)

    assert list(tmp_path.iterdir()) == []


def test_arcface_requires_research_acknowledgement_before_preparing(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(domain, "ENCODER", domain.Encoder.ARCFACE)
    output = tmp_path / "models"

    with pytest.raises(ValueError, match="--research-only"):
        prepare_models.prepare(output, "mps", research_only=False)

    assert not output.exists()


@pytest.mark.parametrize("converted", [b"expected", b"bad file"])
def test_aura_manifest_is_published_only_after_the_converted_sha_matches(
    tmp_path, monkeypatch, converted
) -> None:
    output = tmp_path / "models"
    output.mkdir()
    (output / "detector.pth").write_bytes(b"detector")
    cached_source = tmp_path / ".local" / "artifacts" / "auraface.onnx"
    cached_source.parent.mkdir(parents=True)
    cached_source.write_bytes(b"onnx")
    monkeypatch.setattr(prepare_models, "_REPOSITORY", tmp_path)
    monkeypatch.setattr(prepare_models, "find_spec", lambda _name: object())
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    monkeypatch.setattr(artifacts, "checked_device", torch.device)
    monkeypatch.setattr(artifacts, "DETECTOR", _checkpoint("detector.pth", b"detector"))
    monkeypatch.setattr(artifacts, "AURAFACE", _checkpoint("auraface.safetensors", b"expected"))
    monkeypatch.setitem(artifacts.ENCODERS, "test-aura", artifacts.AURAFACE)
    monkeypatch.setattr(domain, "ENCODER", domain.Encoder.AURAFACE)
    monkeypatch.setattr(domain, "PIPELINE_ID", "test-aura")
    monkeypatch.setattr(convert_auraface, "SOURCE_SHA256", _checkpoint("", b"onnx").sha256)

    def convert(source, destination, device):
        assert source == cached_source
        assert device == torch.device("mps")
        destination.write_bytes(converted)
        destination.with_suffix(".provenance.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(convert_auraface, "convert", convert)
    if converted == b"expected":
        result = prepare_models.prepare(output, "mps", research_only=False)
        assert result == artifacts.manifest("test-aura")
        assert (output / "manifest.json").is_file()
        assert (output / "auraface.provenance.json").is_file()
        assert artifacts.AURAFACE.verify(output).is_file()
    else:
        with pytest.raises(ValueError, match="Checksum mismatch"):
            prepare_models.prepare(output, "mps", research_only=False)
        assert sorted(file.name for file in output.iterdir()) == ["detector.pth"]
