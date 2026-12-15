"""Convert fal's pinned AuraFace encoder to the native GPU IResNet100 state dictionary.

ONNX and ONNX Runtime are used only by this offline conversion command. Example
    uv run --with onnx --with onnxruntime python -m face_search.convert_auraface \
        ../.local/artifacts/auraface.onnx ../.local/models/auraface.safetensors --device mps
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from .networks import IResNet100

if TYPE_CHECKING:
    from onnx import GraphProto, NodeProto

SOURCE_REVISION = "af6d057c9b0ec4071d4c49c80e3539258798b609"
SOURCE_URL = f"https://huggingface.co/fal/AuraFace-v1/resolve/{SOURCE_REVISION}/glintr100.onnx"
SOURCE_SHA256 = "a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60"
_PARAMETER_OPS = {"BatchNormalization", "Conv", "Gemm", "PRelu"}
_ABS_TOLERANCE = 1e-3
_REL_TOLERANCE = 1e-3
_MIN_COSINE = 0.99999


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _restore_folded_bias(bias: Tensor, norm: nn.BatchNorm2d) -> None:
    # The ONNX exporter folded convolution and batch norm into a biased convolution.
    # Our convolution has no bias. An identity affine transform with that bias
    # restores the exported operation without refitting any learned statistics.
    norm.weight.fill_(math.sqrt(1 + norm.eps))
    norm.bias.copy_(bias)
    norm.running_mean.zero_()
    norm.running_var.fill_(1)


class _EncoderGraph:
    """Map parameterized nodes of the pinned export back to IResNet100 modules."""

    def __init__(self, graph: GraphProto) -> None:
        self._initializers = {item.name: item for item in graph.initializer}
        self._nodes = iter(node for node in graph.node if node.op_type in _PARAMETER_OPS)
        if len(graph.input) != 1 or len(graph.output) != 1:
            raise ValueError("Expected one image input and one embedding output")
        self.input_name = graph.input[0].name
        self.output_name = graph.output[0].name

    def _next(self, op_type: str, parameters: int) -> tuple[NodeProto, list[Tensor], dict]:
        from onnx import helper, numpy_helper

        node = next(self._nodes, None)
        if node is None or node.op_type != op_type or len(node.input) != parameters + 1:
            raise ValueError(f"Expected {op_type} with {parameters} parameter tensors, got {node}")
        tensors = []
        for name in node.input[1:]:
            if name not in self._initializers:
                raise ValueError(f"Missing initializer {name}")
            array = numpy_helper.to_array(self._initializers[name])
            if array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Expected a finite FP32 initializer for {name}")
            tensors.append(torch.from_numpy(array.copy()))
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        return node, tensors, attrs

    @staticmethod
    def _copy(name: str, destination: Tensor, source: Tensor) -> None:
        if destination.shape != source.shape:
            raise ValueError(
                f"Unexpected {name} shape {source.shape}, expected {destination.shape}"
            )
        destination.copy_(source)

    def _folded_conv(self, conv: nn.Conv2d, norm: nn.BatchNorm2d) -> NodeProto:
        node, (weight, bias), attrs = self._next("Conv", 2)
        expected = {
            "kernel_shape": list(conv.kernel_size),
            "strides": list(conv.stride),
            "pads": list(conv.padding) * 2,
            "dilations": list(conv.dilation),
            "group": conv.groups,
        }
        if attrs != expected or conv.bias is not None:
            raise ValueError(f"Unexpected convolution attributes for {node.name}")
        self._copy(node.name, conv.weight, weight)
        if bias.shape != norm.bias.shape:
            raise ValueError(f"Unexpected folded bias shape for {node.name}")
        _restore_folded_bias(bias, norm)
        return node

    def _batch_norm(self, norm: nn.BatchNorm1d | nn.BatchNorm2d) -> NodeProto:
        node, tensors, attrs = self._next("BatchNormalization", 4)
        if attrs.get("training_mode", 0) or not math.isclose(
            attrs.get("epsilon", 1e-5), norm.eps, rel_tol=1e-6
        ):
            raise ValueError(f"Unexpected batch normalization attributes for {node.name}")
        fields = (norm.weight, norm.bias, norm.running_mean, norm.running_var)
        for destination, source in zip(fields, tensors, strict=True):
            self._copy(node.name, destination, source)
        return node

    def _prelu(self, prelu: nn.PReLU) -> None:
        node, (weight,), _ = self._next("PRelu", 1)
        self._copy(node.name, prelu.weight, weight.flatten())

    @torch.no_grad()
    def load(self, model: IResNet100) -> None:
        first = self._folded_conv(model.conv1, model.bn1)
        if first.input[0] != self.input_name:
            raise ValueError("Unexpected preprocessing inside AuraFace's ONNX graph")
        self._prelu(model.prelu)

        for stage in (model.layer1, model.layer2, model.layer3, model.layer4):
            for block in stage:
                self._batch_norm(block.bn1)
                self._folded_conv(block.conv1, block.bn2)
                self._prelu(block.prelu)
                self._folded_conv(block.conv2, block.bn3)
                if block.downsample is not None:
                    self._folded_conv(*block.downsample)

        self._batch_norm(model.bn2)
        node, (weight, bias), attrs = self._next("Gemm", 2)
        if attrs.get("transB") != 1 or any(attrs.get(key, 1) != 1 for key in ("alpha", "beta")):
            raise ValueError(f"Unexpected dense projection attributes for {node.name}")
        self._copy(node.name, model.fc.weight, weight)
        self._copy(node.name, model.fc.bias, bias)
        final = self._batch_norm(model.features)
        if list(final.output) != [self.output_name] or next(self._nodes, None) is not None:
            raise ValueError("Unexpected nodes after AuraFace's final batch normalization")


@torch.inference_mode()
def _compare(source: Path, model: IResNet100, device: torch.device) -> dict:
    import onnxruntime as ort

    if device.type == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS is unavailable")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise ValueError("Disable MPS CPU fallback before comparing GPU outputs")
    elif device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("The parity check requires an available MPS or CUDA device")

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    reference = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    image = reference.get_inputs()[0]
    if image.shape[1:] != [3, 112, 112] or image.type != "tensor(float)":
        raise ValueError(f"Unexpected AuraFace input shape or type {image.shape} {image.type}")
    samples = np.random.default_rng(42).random((4, 3, 112, 112), dtype=np.float32) * 2 - 1
    expected = np.concatenate(
        [reference.run(None, {image.name: sample[None]})[0] for sample in samples]
    )
    actual_tensor = model.to(device).eval()(torch.from_numpy(samples).to(device))
    if actual_tensor.device.type != device.type or actual_tensor.dtype != torch.float32:
        raise ValueError("The native encoder did not return an FP32 output on the selected GPU")
    actual = actual_tensor.cpu().numpy()
    if actual.shape != (4, 512) or expected.shape != actual.shape:
        raise ValueError(f"Unexpected AuraFace output shapes {actual.shape} and {expected.shape}")
    actual = actual.astype(np.float64)
    expected = expected.astype(np.float64)
    norms = np.linalg.norm(actual, axis=1) * np.linalg.norm(expected, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Parity check returned invalid embeddings")
    cosines = (actual * expected).sum(axis=1) / norms
    errors = np.abs(actual - expected)
    parity = {
        "device": str(actual_tensor.device),
        "torch_version": torch.__version__,
        "reference": "ONNX Runtime CPU, offline comparison only",
        "onnxruntime_version": ort.__version__,
        "shape": list(actual.shape),
        "samples": "four synthetic FP32 RGB crops in [-1, 1], seed 42",
        "minimum_cosine": float(cosines.min()),
        "maximum_absolute_error": float(errors.max()),
        "minimum_cosine_required": _MIN_COSINE,
        "absolute_tolerance": _ABS_TOLERANCE,
        "relative_tolerance": _REL_TOLERANCE,
    }
    if parity["minimum_cosine"] < _MIN_COSINE or not np.allclose(
        actual, expected, atol=_ABS_TOLERANCE, rtol=_REL_TOLERANCE
    ):
        raise ValueError(f"Native encoder did not match the ONNX reference: {parity}")
    return parity


def convert(source: Path, destination: Path, device: torch.device) -> dict:
    if source.resolve() == destination.resolve() or destination.suffix != ".safetensors":
        raise ValueError("Destination must be a separate .safetensors file")
    if _sha256(source) != SOURCE_SHA256:
        raise ValueError(f"Source SHA-256 must match the pinned fal export: {SOURCE_SHA256}")

    import onnx

    model = IResNet100().eval()
    graph = onnx.load(str(source), load_external_data=False).graph
    _EncoderGraph(graph).load(model)
    del graph
    provenance = {
        "model": "fal/AuraFace-v1",
        "source_path": "glintr100.onnx",
        "source_revision": SOURCE_REVISION,
        "source_url": SOURCE_URL,
        "source_sha256": SOURCE_SHA256,
        "source_license": "Apache-2.0",
        "source_license_url": f"https://huggingface.co/fal/AuraFace-v1/blob/{SOURCE_REVISION}/LICENSE.md",
        "input": "ArcFace five-landmark aligned RGB 112x112, NCHW FP32, pixel / 127.5 - 1",
        "output": "512 raw FP32 values per crop, downstream L2 normalization",
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        artifact = Path(directory) / destination.name
        save_file(
            model.state_dict(),
            str(artifact),
            metadata={"provenance": json.dumps(provenance, sort_keys=True)},
        )
        model.load_state_dict(load_file(str(artifact)), strict=True)
        result = {
            **provenance,
            "converted_sha256": _sha256(artifact),
            "converted_bytes": artifact.stat().st_size,
            "onnx_version": onnx.__version__,
            "parity": _compare(source, model, device),
        }
        report = artifact.with_suffix(".provenance.json")
        report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        artifact.replace(destination)
        report.replace(destination.with_suffix(".provenance.json"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--device", required=True, help="MPS or CUDA device for the parity check")
    options = parser.parse_args()
    result = convert(options.source, options.destination, torch.device(options.device))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
