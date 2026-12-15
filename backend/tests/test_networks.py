import math

import pytest
import torch

from face_search.networks import IResNet100, LVFaceB, RetinaFace


@pytest.fixture(params=["mps", "cuda"])
def gpu_device(request: pytest.FixtureRequest) -> torch.device:
    device = request.param
    available = torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()
    if not available:
        pytest.skip(f"{device} GPU is unavailable")
    return torch.device(device)


def test_retinaface_checkpoint_schema() -> None:
    with torch.device("meta"):
        state = RetinaFace().state_dict()

    assert len(state) == 456
    assert state["body.conv1.weight"].shape == (64, 3, 7, 7)
    assert state["body.layer4.2.conv3.weight"].shape == (2048, 512, 1, 1)
    assert state["fpn.output3.0.weight"].shape == (256, 2048, 1, 1)
    assert state["fpn.merge2.1.running_var"].shape == (256,)
    assert state["ssh3.conv7x7_3.0.weight"].shape == (64, 64, 3, 3)
    for level in range(3):
        assert state[f"ClassHead.{level}.conv1x1.weight"].shape == (4, 256, 1, 1)
        assert state[f"BboxHead.{level}.conv1x1.weight"].shape == (8, 256, 1, 1)
        assert state[f"LandmarkHead.{level}.conv1x1.weight"].shape == (20, 256, 1, 1)
    assert "body.fc.weight" not in state
    assert "_priors" not in state


def test_iresnet100_checkpoint_schema() -> None:
    with torch.device("meta"):
        network = IResNet100()
        state = network.state_dict()

    assert len(state) == 925
    assert tuple(map(len, (network.layer1, network.layer2, network.layer3, network.layer4))) == (
        3,
        13,
        30,
        3,
    )
    assert state["conv1.weight"].shape == (64, 3, 3, 3)
    assert state["layer1.0.downsample.0.weight"].shape == (64, 64, 1, 1)
    assert state["layer2.12.prelu.weight"].shape == (128,)
    assert state["layer3.29.conv2.weight"].shape == (256, 256, 3, 3)
    assert state["layer4.0.bn1.running_mean"].shape == (256,)
    assert state["layer4.0.downsample.0.weight"].shape == (512, 256, 1, 1)
    assert state["fc.weight"].shape == (512, 512 * 7 * 7)
    assert state["features.running_var"].shape == (512,)


def test_lvface_b_checkpoint_schema() -> None:
    with torch.device("meta"):
        model = LVFaceB()
        state = model.state_dict()
    assert len(state) == 282
    assert len(model.blocks) == 24
    assert state["patch_embed.proj.weight"].shape == (512, 3, 9, 9)
    assert state["pos_embed"].shape == (1, 144, 512)
    assert state["mask_token"].shape == (1, 1, 512)
    assert state["blocks.23.attn.qkv.weight"].shape == (1536, 512)
    assert state["blocks.0.mlp.fc1.weight"].shape == (2048, 512)
    assert state["feature.0.weight"].shape == (512, 144 * 512)


@pytest.mark.parametrize("network_type", [RetinaFace, IResNet100, LVFaceB])
def test_networks_reject_cpu_inference(network_type: type[torch.nn.Module]) -> None:
    with torch.device("meta"):
        network = network_type()
    images = torch.zeros(1, 3, network.image_size, network.image_size)

    with pytest.raises(ValueError, match="requires an MPS or CUDA tensor"):
        network(images)


def test_retinaface_randomized_forward_on_gpu(gpu_device: torch.device) -> None:
    model = RetinaFace().eval().to(gpu_device)
    images = torch.randn(2, 3, 640, 640, device=gpu_device)

    with torch.inference_mode():
        boxes, scores, landmarks = model(images)

    assert boxes.shape == (2, 16_800, 4)
    assert scores.shape == (2, 16_800)
    assert landmarks.shape == (2, 16_800, 5, 2)
    for output in (boxes, scores, landmarks):
        assert output.device.type == gpu_device.type
        assert output.dtype == torch.float32
        assert torch.isfinite(output).all()
    assert torch.all(boxes[..., 2:] > boxes[..., :2])
    assert torch.all((scores >= 0) & (scores <= 1))


def test_retinaface_decodes_anchor_order_and_regression_on_gpu(gpu_device: torch.device) -> None:
    model = RetinaFace().eval().to(gpu_device)
    with torch.inference_mode():
        for heads in (model.BboxHead, model.ClassHead, model.LandmarkHead):
            for head in heads:
                head.conv1x1.weight.zero_()
                head.conv1x1.bias.zero_()
        log_scale = math.log(2) / 0.2
        model.BboxHead[0].conv1x1.bias[:4] = torch.tensor(
            [5, -2.5, log_scale, -log_scale], device=gpu_device
        )
        model.ClassHead[0].conv1x1.bias[:] = torch.tensor(
            [0, math.log(3), math.log(3), 0], device=gpu_device
        )
        model.LandmarkHead[0].conv1x1.bias[:10] = torch.tensor(
            [1, -2, 2, -1, 0, 0, -2, 1, -1, 2], device=gpu_device, dtype=torch.float32
        )

        boxes, scores, landmarks = model(torch.randn(1, 3, 640, 640, device=gpu_device))

    torch.testing.assert_close(
        boxes[0, :3],
        torch.tensor(
            [[-4, -4, 28, 4], [-12, -12, 20, 20], [4, -4, 36, 4]],
            device=gpu_device,
            dtype=torch.float32,
        ),
        atol=2e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        scores[0, :4],
        torch.tensor([0.75, 0.25, 0.75, 0.25], device=gpu_device),
    )
    torch.testing.assert_close(
        landmarks[0, 0],
        torch.tensor([[5.6, 0.8], [7.2, 2.4], [4, 4], [0.8, 5.6], [2.4, 7.2]], device=gpu_device),
        atol=2e-5,
        rtol=0,
    )
    # The first unmodified anchors at the stride-16 and stride-32 levels.
    torch.testing.assert_close(
        boxes[0, [12_800, 16_000]],
        torch.tensor(
            [[-24, -24, 40, 40], [-112, -112, 144, 144]], device=gpu_device, dtype=torch.float32
        ),
        atol=2e-5,
        rtol=0,
    )


@pytest.mark.parametrize("encoder", [IResNet100, LVFaceB])
def test_encoder_randomized_forward_on_gpu(gpu_device: torch.device, encoder) -> None:
    model = encoder().eval().to(gpu_device)
    images = torch.rand(2, 3, 112, 112, device=gpu_device) * 2 - 1

    with torch.inference_mode():
        embeddings = model(images)

    assert embeddings.shape == (2, 512)
    assert embeddings.device.type == gpu_device.type
    assert embeddings.dtype == torch.float32
    assert torch.isfinite(embeddings).all()
    assert not torch.allclose(embeddings[0], embeddings[1])
