from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from face_search.convert_auraface import _restore_folded_bias, convert


@torch.no_grad()
def test_restore_folded_bias_matches_biased_convolution() -> None:
    generator = torch.Generator().manual_seed(42)
    image = torch.rand((2, 3, 8, 8), generator=generator)
    weights = torch.rand((4, 3, 3, 3), generator=generator)
    bias = torch.tensor([0.2, -0.3, 0.5, -0.7])
    norm = nn.BatchNorm2d(4).eval()
    _restore_folded_bias(bias, norm)

    expected = F.conv2d(image, weights, bias, padding=1)
    actual = norm(F.conv2d(image, weights, padding=1))

    torch.testing.assert_close(actual, expected)


def test_convert_rejects_unpinned_input_before_parsing(tmp_path: Path) -> None:
    source = tmp_path / "different.onnx"
    source.write_bytes(b"different checkpoint")
    destination = tmp_path / "auraface.safetensors"

    with pytest.raises(ValueError, match="pinned fal export"):
        convert(source, destination, torch.device("mps"))

    assert not destination.exists()
