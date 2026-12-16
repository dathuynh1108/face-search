"""Estimate head pose on unaligned face regions, independently of the identity crop."""

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF

from .domain import PIPELINE_CONFIG, Code, Mode, Problem

# Live names always use Identify, even on the Search tab.
_LIMITS = {
    None: PIPELINE_CONFIG.pose.enrollment,
    Mode.VERIFY: PIPELINE_CONFIG.pose.verify,
    Mode.IDENTIFY: PIPELINE_CONFIG.pose.identify,
    Mode.SEARCH: PIPELINE_CONFIG.pose.search,
}


def pose_issue(yaw: float, pitch: float, mode: Mode | None) -> Code | None:
    limits = _LIMITS[mode]
    if abs(yaw) > limits.max_yaw_deg:
        return Code.EXCESSIVE_YAW
    if abs(pitch) > limits.max_pitch_deg:
        return Code.EXCESSIVE_PITCH
    return None


def _head_crop(bgr: np.ndarray, box: Tensor) -> Tensor:
    # Match the 6DRepNet RetinaFace demo's padding and the predictor's RGB input.
    left, top, right, bottom = (int(v) for v in box.tolist())
    dx, dy = int(0.2 * (bottom - top)), int(0.2 * (right - left))
    region = bgr[max(0, top - dy) : bottom + dy, max(0, left - dx) : right + dx]
    rgb = Image.fromarray(region[:, :, ::-1])
    return TF.pil_to_tensor(TF.center_crop(TF.resize(rgb, 224), 224))


def rotation_angles(columns: Tensor) -> Tensor:
    """Decode the 6D rotation in degrees, ordered as yaw, pitch."""
    first, second = columns.chunk(2, dim=1)
    x = F.normalize(first, dim=1, eps=1e-8)
    z = F.normalize(torch.linalg.cross(x, second), dim=1, eps=1e-8)
    y = torch.linalg.cross(z, x)
    horizontal = torch.linalg.vector_norm(x[:, :2], dim=1)
    yaw = torch.atan2(-x[:, 2], horizontal)
    pitch = torch.where(
        horizontal < 1e-6, torch.atan2(-z[:, 1], y[:, 1]), torch.atan2(y[:, 2], z[:, 2])
    )
    if not (torch.isfinite(columns).all() & (y.square().sum(dim=1) > 0.99).all()):
        raise Problem(Code.MODEL_UNAVAILABLE)
    return torch.stack((yaw, pitch), dim=1).rad2deg()


def estimate_pose(
    model: nn.Module, regions: list[tuple[np.ndarray, Tensor]], device: torch.device
) -> Tensor:
    batch = torch.stack([_head_crop(image, box) for image, box in regions])
    inputs = batch.to(device, dtype=torch.float32).div_(255)
    inputs = TF.normalize(inputs, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], inplace=True)
    columns = model(inputs)
    if (
        columns.shape != (len(regions), 6)
        or columns.device != inputs.device
        or columns.dtype != torch.float32
    ):
        raise Problem(Code.MODEL_UNAVAILABLE)
    return rotation_angles(columns)
