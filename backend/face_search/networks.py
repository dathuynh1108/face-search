"""Native PyTorch inference networks with upstream checkpoint schemas.

Architecture and checkpoint schema references
https://github.com/biubug6/Pytorch_Retinaface
https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch
https://github.com/bytedance/LVFace/tree/80bd20c8bb78e56eb708941180d800a27c396a6b/backbones
https://github.com/thohemp/6DRepNet/tree/master/sixdrepnet

The public inference contract uses FP32 MPS or CUDA tensors.
"""

from collections import OrderedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import resnet50


def _require_gpu_image_batch(images: Tensor, image_size: int) -> None:
    if images.device.type not in ("mps", "cuda"):
        raise ValueError("Network inference requires an MPS or CUDA tensor")
    if images.dtype != torch.float32:
        raise ValueError("Network inference requires FP32 images")
    if images.ndim != 4 or images.shape[1:] != (3, image_size, image_size):
        raise ValueError(f"Expected an image batch of shape (B, 3, {image_size}, {image_size})")
    if images.shape[0] == 0:
        raise ValueError("Image batch is empty")


class _RepBlock(nn.Module):
    """Fused 3x3 convolution from a deployed RepVGG-B1g2 checkpoint."""

    def __init__(self, inputs: int, outputs: int, stride: int, groups: int = 1) -> None:
        super().__init__()
        self.rbr_reparam = nn.Conv2d(inputs, outputs, 3, stride, 1, groups=groups)

    def forward(self, images: Tensor) -> Tensor:
        return F.relu(self.rbr_reparam(images))


class SixDRepNet(nn.Module):
    """Return the first two unconstrained rotation columns for each head crop."""

    def __init__(self) -> None:
        super().__init__()
        self.layer0 = _RepBlock(3, 64, stride=2)
        channels = 64
        for stage, (width, depth) in enumerate(((128, 4), (256, 6), (512, 16), (2048, 1)), 1):
            blocks = [_RepBlock(channels, width, stride=2)]
            for index in range(1, depth):
                blocks.append(_RepBlock(width, width, stride=1, groups=2 if index % 2 else 1))
            self.add_module(f"layer{stage}", nn.Sequential(*blocks))
            channels = width
        self.linear_reg = nn.Linear(channels, 6)

    def forward(self, images: Tensor) -> Tensor:
        _require_gpu_image_batch(images, 224)
        x = self.layer2(self.layer1(self.layer0(images)))
        x = self.layer4(self.layer3(x))
        return self.linear_reg(F.adaptive_avg_pool2d(x, 1).flatten(1))


class _RetinaBackbone(nn.Sequential):
    def __init__(self) -> None:
        backbone = resnet50(weights=None)
        feature_layers = ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4")
        super().__init__(OrderedDict((name, getattr(backbone, name)) for name in feature_layers))

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        stem = self.maxpool(self.relu(self.bn1(self.conv1(images))))
        fine = self.layer2(self.layer1(stem))
        middle = self.layer3(fine)
        coarse = self.layer4(middle)
        return fine, middle, coarse


def _conv_bn(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    *,
    activate: bool = True,
) -> nn.Sequential:
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    ]
    if activate:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class _Pyramid(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.output1 = _conv_bn(512, 256, kernel_size=1)
        self.output2 = _conv_bn(1024, 256, kernel_size=1)
        self.output3 = _conv_bn(2048, 256, kernel_size=1)
        self.merge1 = _conv_bn(256, 256)
        self.merge2 = _conv_bn(256, 256)

    def forward(self, features: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        fine, middle, coarse = features
        fine = self.output1(fine)
        middle = self.output2(middle)
        coarse = self.output3(coarse)
        middle = self.merge2(middle + F.interpolate(coarse, size=middle.shape[-2:], mode="nearest"))
        fine = self.merge1(fine + F.interpolate(middle, size=fine.shape[-2:], mode="nearest"))
        return fine, middle, coarse


class _Context(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # The names and casing are part of the checkpoint schema.
        self.conv3X3 = _conv_bn(256, 128, activate=False)
        self.conv5X5_1 = _conv_bn(256, 64)
        self.conv5X5_2 = _conv_bn(64, 64, activate=False)
        self.conv7X7_2 = _conv_bn(64, 64)
        self.conv7x7_3 = _conv_bn(64, 64, activate=False)

    def forward(self, features: Tensor) -> Tensor:
        shared = self.conv5X5_1(features)
        branches = (
            self.conv3X3(features),
            self.conv5X5_2(shared),
            self.conv7x7_3(self.conv7X7_2(shared)),
        )
        return F.relu(torch.cat(branches, dim=1))


class _AnchorHead(nn.Module):
    def __init__(self, values_per_anchor: int) -> None:
        super().__init__()
        self.values_per_anchor = values_per_anchor
        self.conv1x1 = nn.Conv2d(256, 2 * values_per_anchor, kernel_size=1)

    def forward(self, features: Tensor) -> Tensor:
        predictions = self.conv1x1(features).permute(0, 2, 3, 1)
        return predictions.reshape(features.shape[0], -1, self.values_per_anchor)


class RetinaFace(nn.Module):
    """ResNet-50 detector for fixed 640 × 640 BGR inputs with mean subtraction."""

    image_size = 640
    anchor_count = 16_800

    def __init__(self) -> None:
        super().__init__()
        self.body = _RetinaBackbone()
        self.fpn = _Pyramid()
        self.ssh1 = _Context()
        self.ssh2 = _Context()
        self.ssh3 = _Context()
        self.ClassHead = nn.ModuleList(_AnchorHead(2) for _ in range(3))
        self.BboxHead = nn.ModuleList(_AnchorHead(4) for _ in range(3))
        self.LandmarkHead = nn.ModuleList(_AnchorHead(10) for _ in range(3))
        # Priors are derived from the input geometry and are absent from checkpoints.
        self.register_buffer("_priors", self._build_priors(), persistent=False)

    def _build_priors(self) -> Tensor:
        levels = []
        for stride, anchor_sizes in ((8, (16, 32)), (16, (64, 128)), (32, (256, 512))):
            cells = torch.arange(self.image_size // stride, dtype=torch.float32)
            axis = (cells + 0.5) * stride / self.image_size
            rows, columns = torch.meshgrid(axis, axis, indexing="ij")
            centers = torch.stack((columns.flatten(), rows.flatten()), dim=1)
            centers = centers.repeat_interleave(repeats=2, dim=0)
            sizes = torch.tensor(anchor_sizes, dtype=torch.float32) / self.image_size
            sizes = sizes.repeat(rows.numel()).unsqueeze(1).expand(-1, 2)
            levels.append(torch.cat((centers, sizes), dim=1))
        return torch.cat(levels, dim=0)

    @staticmethod
    def _predict(heads: nn.ModuleList, features: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        return torch.cat([head(level) for head, level in zip(heads, features, strict=True)], dim=1)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return xyxy boxes, face probabilities, and five xy points for every prior.

        Box and landmark coordinates are pixels on the detector input canvas.
        Predictions may extend beyond the canvas.
        """
        _require_gpu_image_batch(images, self.image_size)
        with torch.autocast(device_type=images.device.type, enabled=False):
            fine, middle, coarse = self.fpn(self.body(images))
            features = self.ssh1(fine), self.ssh2(middle), self.ssh3(coarse)
            box_offsets = self._predict(self.BboxHead, features)
            logits = self._predict(self.ClassHead, features)
            point_offsets = self._predict(self.LandmarkHead, features).unflatten(-1, (5, 2))

            prior_center, prior_size = self._priors.split(2, dim=1)
            center = prior_center + 0.1 * box_offsets[..., :2] * prior_size
            size = prior_size * torch.exp(0.2 * box_offsets[..., 2:])
            top_left = center - 0.5 * size
            boxes = torch.cat((top_left, top_left + size), dim=-1) * self.image_size
            landmarks = prior_center[:, None] + 0.1 * point_offsets * prior_size[:, None]
            scores = logits.softmax(dim=-1)[..., 1]
        return boxes, scores, landmarks * self.image_size


class _IResNetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.prelu = nn.PReLU(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, inputs: Tensor) -> Tensor:
        features = self.conv1(self.bn1(inputs))
        features = self.conv2(self.prelu(self.bn2(features)))
        residual = inputs if self.downsample is None else self.downsample(inputs)
        return self.bn3(features) + residual


class IResNet100(nn.Module):
    """ArcFace backbone for normalized 112 × 112 RGB crops."""

    image_size = 112
    embedding_size = 512

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.prelu = nn.PReLU(64)
        self.layer1 = self._stage(64, 64, 3)
        self.layer2 = self._stage(64, 128, 13)
        self.layer3 = self._stage(128, 256, 30)
        self.layer4 = self._stage(256, 512, 3)
        self.bn2 = nn.BatchNorm2d(512)
        self.fc = nn.Linear(512 * 7 * 7, self.embedding_size)
        self.features = nn.BatchNorm1d(self.embedding_size)
        self.features.weight.requires_grad_(False)

    @staticmethod
    def _stage(in_channels: int, out_channels: int, blocks: int) -> nn.Sequential:
        return nn.Sequential(
            _IResNetBlock(in_channels, out_channels, stride=2),
            *(_IResNetBlock(out_channels, out_channels) for _ in range(blocks - 1)),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Return raw embeddings with shape (B, 512) for downstream L2 normalization."""
        _require_gpu_image_batch(images, self.image_size)
        with torch.autocast(device_type=images.device.type, enabled=False):
            features = self.prelu(self.bn1(self.conv1(images)))
            features = self.layer1(features)
            features = self.layer2(features)
            features = self.layer3(features)
            features = self.layer4(features)
            projected = self.fc(self.bn2(features).flatten(1))
            return self.features(projected)


class _LVAttention(nn.Module):
    """Eight heads, each with 64 channels. Keep the checkpoint's fused QKV matrix."""

    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(512, 3 * 512, bias=False)
        self.proj = nn.Linear(512, 512)

    def forward(self, tokens: Tensor) -> Tensor:
        qkv = self.qkv(tokens).unflatten(-1, (3, 8, 64)).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attention = F.scaled_dot_product_attention(q, k, v)
        return self.proj(attention.transpose(1, 2).flatten(2))


class _LVBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(512)
        self.attn = _LVAttention()
        self.norm2 = nn.LayerNorm(512)
        self.mlp = nn.Sequential(
            OrderedDict(
                fc1=nn.Linear(512, 2048),
                act=nn.ReLU6(),
                fc2=nn.Linear(2048, 512),
            )
        )

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = tokens + self.attn(self.norm1(tokens))
        return tokens + self.mlp(self.norm2(tokens))


class LVFaceB(nn.Module):
    """Inference path of ByteDance's Glint360K ViT-B. See NOTICE-networks.md."""

    image_size = 112
    embedding_size = 512

    def __init__(self) -> None:
        super().__init__()
        # The published stride-9 projection gives 12 × 12 patches without padding.
        self.patch_embed = nn.Sequential(
            OrderedDict(proj=nn.Conv2d(3, 512, kernel_size=9, stride=9))
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, 144, 512))
        # Present in the published state dict, used only during masked training.
        self.register_buffer("mask_token", torch.zeros(1, 1, 512))
        self.blocks = nn.Sequential(*(_LVBlock() for _ in range(24)))
        self.norm = nn.LayerNorm(512)
        self.feature = nn.Sequential(
            nn.Linear(144 * 512, 512, bias=False),
            nn.BatchNorm1d(512, eps=2e-5),
            nn.Linear(512, self.embedding_size, bias=False),
            nn.BatchNorm1d(self.embedding_size, eps=2e-5),
        )

    def forward(self, images: Tensor) -> Tensor:
        _require_gpu_image_batch(images, self.image_size)
        with torch.autocast(device_type=images.device.type, enabled=False):
            tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
            tokens = self.blocks(tokens + self.pos_embed)
            # The projection consumes every token in raster order, without a CLS token.
            return self.feature(self.norm(tokens).flatten(1))
