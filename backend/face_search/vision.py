"""Decode bounded image uploads and run the face pipeline on the selected GPU."""

from __future__ import annotations

import hmac
import os
import struct
from io import BytesIO

import cv2
import numpy as np
import torch
from PIL import Image, ImageCms, ImageOps
from skimage.transform import SimilarityTransform
from torch import Tensor, nn
from torch.nn import functional as F

from .domain import (
    DIMENSIONS,
    MAX_PHOTOS,
    PIPELINE_CONFIG,
    Box,
    Code,
    Encoder,
    Face,
    Mode,
    Observation,
    Problem,
    Protocol,
    Upload,
)
from .pose import estimate_pose, pose_issue

_DETECTOR_SIDE = 640
_CROP_SIDE = 112
_MIB = 1024 * 1024
_SIGNATURES = {
    "image/jpeg": ("JPEG", b"\xff\xd8\xff"),
    "image/png": ("PNG", b"\x89PNG\r\n\x1a\n"),
}
_ARCFACE_LANDMARKS = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)


class Vision:
    def __init__(
        self,
        detector: nn.Module,
        encoder: nn.Module,
        device: torch.device,
        mac_key: bytes,
        *,
        protocol: Protocol = Protocol.LEGACY,
        model: Encoder = Encoder.ARCFACE,
        pose: nn.Module | None = None,
    ) -> None:
        if device.type not in {"cuda", "mps"}:
            raise ValueError("Face inference requires an MPS or CUDA device")
        if device.type == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise ValueError("Disable MPS CPU fallback before running face inference")

        self.detector = detector.to(device).eval()
        self.encoder = encoder.to(device).eval()
        self.pose = pose.to(device).eval() if pose is not None else None
        self.device = device
        if not protocol.supports(model):
            raise ValueError("Unsupported encoder protocol")
        self.protocol = protocol
        self.model = model
        self.mac_key = mac_key
        self._bgr_mean = torch.tensor((104, 117, 123), dtype=torch.float32, device=device)[
            :, None, None
        ]
        self._rgb_indices = torch.tensor((2, 1, 0), device=device)
        self._gray_weights = torch.tensor(
            (0.299, 0.587, 0.114), dtype=torch.float32, device=device
        )[:, None, None]
        self._target = torch.tensor(_ARCFACE_LANDMARKS, dtype=torch.float32, device=device)

    @torch.inference_mode()
    def process(
        self, files: list[Upload], *, webcam: bool, mode: Mode = Mode.IDENTIFY
    ) -> list[Face | Code]:
        if (webcam and len(files) != 3) or (not webcam and not 1 <= len(files) <= MAX_PHOTOS):
            raise Problem(Code.INVALID_INPUT)

        decoded = [self._decode(upload, webcam, index) for index, upload in enumerate(files)]
        try:
            if webcam:
                return self._infer(decoded, webcam=True, mode=mode)
            return [self._infer([image], webcam=False)[0] for image in decoded]
        except RuntimeError as exc:
            raise Problem(Code.MODEL_UNAVAILABLE) from exc

    @staticmethod
    def _decode(upload: Upload, webcam: bool, index: int) -> np.ndarray:
        max_bytes = (1 if webcam else 5) * _MIB
        if len(upload.data) > max_bytes:
            raise Problem(Code.PAYLOAD_TOO_LARGE, index)
        accepted = ("image/jpeg",) if webcam else ("image/jpeg", "image/png")
        mime = upload.mime.partition(";")[0].strip().lower()
        if mime not in accepted:
            raise Problem(Code.UNSUPPORTED_MEDIA, index)
        image_format, signature = _SIGNATURES[mime]
        if not upload.data.startswith(signature):
            raise Problem(Code.UNSUPPORTED_MEDIA, index)

        try:
            with Image.open(BytesIO(upload.data), formats=[image_format]) as image:
                width, height = image.size
                max_side = 1280 if webcam else 6000
                if max(width, height) > max_side or width * height > 12_000_000:
                    raise Problem(Code.PAYLOAD_TOO_LARGE, index)
                if (
                    image.format != image_format
                    or getattr(image, "n_frames", 1) != 1
                    or (image.format == "PNG" and "loop" in image.info)
                ):
                    raise Problem(Code.INVALID_IMAGE, index)
                if (
                    image_format == "PNG"
                    and upload.data[24] == 16  # IHDR sample depth.
                    and (
                        "A" in image.getbands()
                        or ("transparency" in image.info and image.mode == "RGB")
                    )
                ):
                    # Pillow drops low alpha bits for these modes. Reject before
                    # decoding because a nonopaque pixel could appear fully opaque.
                    raise Problem(Code.INVALID_IMAGE, index)
                image.verify()

            with Image.open(BytesIO(upload.data), formats=[image_format]) as image:
                image = ImageOps.exif_transpose(image)
                profile = image.info.get("icc_profile")
                if image.mode.startswith("I;16"):
                    gray = np.asarray(image)
                    transparent_value = image.info.get("transparency")
                    if transparent_value is not None and (gray == transparent_value).any():
                        raise Problem(Code.INVALID_IMAGE, index)
                    # Pillow would otherwise clip grayscale samples above 255.
                    gray = (gray.astype(np.uint32) + 128) // 257
                    image = Image.fromarray(gray.astype(np.uint8))
                elif "A" in image.getbands() or "transparency" in image.info:
                    if image.convert("RGBA").getchannel("A").getextrema() != (255, 255):
                        raise Problem(Code.INVALID_IMAGE, index)
                if profile:
                    if image.mode in {"P", "RGBA", "RGBa"}:
                        image = image.convert("RGB")
                    elif image.mode in {"1", "LA", "La"}:
                        image = image.convert("L")
                    image = ImageCms.profileToProfile(
                        image, BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB"
                    )
                else:
                    image = image.convert("RGB")

                return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        except Image.DecompressionBombError as exc:
            raise Problem(Code.PAYLOAD_TOO_LARGE, index) from exc
        except (OSError, ValueError, TypeError, SyntaxError, ImageCms.PyCMSError) as exc:
            raise Problem(Code.INVALID_IMAGE, index) from exc

    def _detect(self, decoded: list[np.ndarray]):
        images = [torch.from_numpy(image).to(self.device).permute(2, 0, 1) for image in decoded]
        inputs, scales, offsets = zip(*(self._letterbox(image) for image in images), strict=True)
        batch = torch.stack(inputs)
        detections = self.detector(batch)
        if (
            not isinstance(detections, (tuple, list))
            or len(detections) != 3
            or not all(isinstance(tensor, Tensor) for tensor in detections)
        ):
            raise Problem(Code.MODEL_UNAVAILABLE)
        boxes, scores, landmarks = detections
        if (
            scores.ndim != 2
            or scores.shape[0] != len(images)
            or boxes.shape != (*scores.shape, 4)
            or landmarks.shape != (*scores.shape, 5, 2)
            or any(
                t.device != batch.device or t.dtype != torch.float32
                for t in (boxes, scores, landmarks)
            )
        ):
            raise Problem(Code.MODEL_UNAVAILABLE)

        return images, scales, offsets, boxes, scores, landmarks

    def _infer(
        self, decoded: list[np.ndarray], *, webcam: bool, mode: Mode = Mode.IDENTIFY
    ) -> list[Face | Code]:
        images, scales, offsets, boxes, scores, landmarks = self._detect(decoded)
        results: list[Face | Code] = [Code.NO_FACE] * len(images)
        crops: list[Tensor] = []
        selected: list[tuple[int, Tensor]] = []
        for index, image in enumerate(images):
            candidate = self._candidate(
                image,
                boxes[index],
                scores[index],
                landmarks[index],
                scales[index],
                offsets[index],
                decoded[index],
            )
            if isinstance(candidate, Code):
                results[index] = candidate
                continue
            box, crop = candidate
            selected.append((index, box))
            crops.append(crop)

        if not crops:
            return results

        regions = [(decoded[index], box) for index, box in selected]
        embeddings = self._screen_and_encode(crops, regions, mode if webcam else None)
        for (index, box), crop, embedding in zip(selected, crops, embeddings, strict=True):
            if isinstance(embedding, Code):
                results[index] = embedding
                continue
            height, width = decoded[index].shape[:2]
            normalized_box = self._normalized_box(box, width, height)
            portrait = b""
            content_mac = b""
            if not webcam:
                portrait = self._portrait(crop)
                digest = hmac.new(self.mac_key, b"face-search:content:v1\x00", "sha256")
                digest.update(struct.pack(">II", width, height))
                digest.update(memoryview(decoded[index]))
                content_mac = digest.digest()
            results[index] = Face(normalized_box, portrait, content_mac, embedding)
        return results

    def _screen_and_encode(
        self, crops: list[Tensor], regions: list[tuple[np.ndarray, Tensor]], mode: Mode | None
    ) -> list[Tensor | Code]:
        if self.pose is None:
            return list(self._encode(crops))
        # Use the original head regions for pose, keeping the aligned recognition crops intact.
        angles = estimate_pose(self.pose, regions, self.device)
        issues = [pose_issue(yaw, pitch, mode) for yaw, pitch in angles.tolist()]
        accepted = [crop for crop, issue in zip(crops, issues, strict=True) if issue is None]
        vectors = iter(self._encode(accepted)) if accepted else iter(())
        return [issue if issue is not None else next(vectors) for issue in issues]

    def _encode(self, crops: list[Tensor]) -> Tensor:
        return self._normalize(self._descriptors(crops))

    def _descriptors(self, crops: list[Tensor]) -> Tensor:
        """Keep the raw feature magnitude until all views of a template have been combined."""
        batch = torch.stack(crops)
        if self.protocol is Protocol.LEGACY:
            inputs = batch.div(127.5).sub(1)
        elif self.model is Encoder.AURAFACE:
            # InsightFace blobFromImages with swapRB applied during alignment.
            inputs = batch.sub(127.5).mul(1 / 127.5)
        else:
            if self.protocol is Protocol.FLIP:
                # Preserve [face0, mirror0, face1, mirror1, ...] for multi-face batches.
                batch = torch.stack((batch, batch.flip(-1)), dim=1).flatten(0, 1)
            inputs = batch.div(255).sub(0.5).div(0.5)
        encoded = self.encoder(inputs)
        if (
            not isinstance(encoded, Tensor)
            or encoded.shape != (len(inputs), DIMENSIONS)
            or encoded.device != crops[0].device
            or encoded.dtype != torch.float32
        ):
            raise Problem(Code.MODEL_UNAVAILABLE)
        if self.protocol is Protocol.FLIP:
            # Both publishers add the two raw descriptors before unit normalization.
            encoded = encoded[0::2] + encoded[1::2]
        return encoded

    @staticmethod
    def _normalize(encoded: Tensor) -> Tensor:
        norms = torch.linalg.vector_norm(encoded, dim=1, keepdim=True)
        if not (torch.isfinite(encoded).all() & torch.isfinite(norms).all() & (norms > 1e-8).all()):
            raise Problem(Code.MODEL_UNAVAILABLE)

        return encoded / norms

    @torch.inference_mode()
    def ijb_template(self, media: list[list[tuple[Tensor, Tensor]]]) -> Tensor:
        """Pool one known subject's aligned (crop, detection score) samples for evaluation.

        Each inner list is a single video or a single still. Grouping is supplied by the
        evaluation protocol. Never combine observations across live tracks.
        """
        if self.protocol is not Protocol.FLIP or not media or not all(media):
            raise ValueError("IJB templates require the flip protocol and nonempty media")
        features = []
        for samples in media:
            crops, scores = zip(*samples, strict=True)
            weights = torch.stack(scores)
            if weights.shape != (len(samples),) or not ((weights > 0) & (weights <= 1)).all():
                raise ValueError("Expected one positive detection score per crop")
            descriptors = self._descriptors(list(crops))
            features.append((descriptors * weights[:, None]).mean(dim=0))
        return self._normalize(torch.stack(features).sum(dim=0, keepdim=True))[0]

    @staticmethod
    def _normalized_box(box: Tensor, width: int, height: int) -> Box:
        left, top, right, bottom = box.tolist()
        return (left / width, top / height, (right - left) / width, (bottom - top) / height)

    @torch.inference_mode()
    def live(self, upload: Upload, *, recognize: bool) -> list[Observation]:
        decoded = self._decode(upload, webcam=True, index=0)
        try:
            images, scales, offsets, boxes, scores, landmarks = self._detect([decoded])
            image = images[0]
            height, width = decoded.shape[:2]
            observations: list[Observation] = []
            crops, positions, regions = [], [], []
            for index in self._face_indices(boxes[0], scores[0], PIPELINE_CONFIG.live.max_faces):
                box = self._source_box(image, boxes[0, index], scales[0], offsets[0])
                rect = self._normalized_box(box, width, height)
                if rect[2] <= 0 or rect[3] <= 0:
                    continue
                crop = (
                    self._crop(
                        image,
                        box,
                        scores[0, index],
                        landmarks[0, index],
                        scales[0],
                        offsets[0],
                        decoded,
                    )
                    if recognize
                    else None
                )
                if isinstance(crop, Tensor):
                    positions.append(len(observations))
                    regions.append((decoded, box))
                    crops.append(crop)
                    observations.append(Observation(rect, None))
                else:
                    observations.append(Observation(rect, crop))
            if crops:
                embeddings = self._screen_and_encode(crops, regions, Mode.IDENTIFY)
                for pos, vector in zip(positions, embeddings, strict=True):
                    rect = observations[pos].box
                    sample = vector if isinstance(vector, Code) else Face(rect, b"", b"", vector)
                    observations[pos] = Observation(rect, sample)
            return observations
        except RuntimeError as exc:
            raise Problem(Code.MODEL_UNAVAILABLE) from exc

    def _letterbox(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        height, width = image.shape[-2:]
        scale = _DETECTOR_SIDE / max(width, height)
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        left = (_DETECTOR_SIDE - resized_width) // 2
        top = (_DETECTOR_SIDE - resized_height) // 2
        resized = F.interpolate(
            image[None].float(),
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
        )[0]
        padded = F.pad(
            resized,
            (
                left,
                _DETECTOR_SIDE - resized_width - left,
                top,
                _DETECTOR_SIDE - resized_height - top,
            ),
        )
        scales = image.new_tensor(
            (resized_width / width, resized_height / height), dtype=torch.float32
        )
        offset = image.new_tensor((left, top), dtype=torch.float32)
        return padded - self._bgr_mean, scales, offset

    @staticmethod
    def _face_indices(boxes: Tensor, scores: Tensor, limit: int) -> list[int]:
        # Greedy NMS on the inference device. A tie selects the earliest prior.
        if not scores.numel():
            return []
        sides = boxes[:, 2:] - boxes[:, :2]
        valid = (
            torch.isfinite(scores)
            & (scores >= PIPELINE_CONFIG.detection.min_score)
            & (scores <= 1)
            & torch.isfinite(boxes).all(dim=1)
            & (sides > 0).all(dim=1)
        )
        indices = []
        areas = sides.prod(dim=1)
        while len(indices) < limit and valid.any():
            best_index = int(scores.masked_fill(~valid, -torch.inf).argmax())
            indices.append(best_index)
            if len(indices) == limit:
                break
            best = boxes[best_index]
            intersection = (
                (torch.minimum(boxes[:, 2:], best[2:]) - torch.maximum(boxes[:, :2], best[:2]))
                .clamp_min(0)
                .prod(dim=1)
            )
            iou = intersection / (areas + areas[best_index] - intersection)
            valid = valid & (iou <= PIPELINE_CONFIG.detection.nms_iou)
        return indices

    @staticmethod
    def _face_index(boxes: Tensor, scores: Tensor) -> int | Code:
        indices = Vision._face_indices(boxes, scores, 2)
        if not indices:
            return Code.NO_FACE
        return indices[0] if len(indices) == 1 else Code.MULTIPLE_FACES

    @staticmethod
    def _source_box(image: Tensor, detected: Tensor, scale: Tensor, offset: Tensor) -> Tensor:
        height, width = image.shape[-2:]
        bounds = image.new_tensor((width, height), dtype=torch.float32)
        return torch.minimum(
            ((detected.reshape(2, 2) - offset) / scale).clamp_min(0), bounds
        ).flatten()

    def _candidate(
        self,
        image: Tensor,
        boxes: Tensor,
        scores: Tensor,
        landmarks: Tensor,
        scale: Tensor,
        offset: Tensor,
        decoded: np.ndarray,
    ) -> tuple[Tensor, Tensor] | Code:
        index = self._face_index(boxes, scores)
        if isinstance(index, Code):
            return index
        box = self._source_box(image, boxes[index], scale, offset)
        crop = self._crop(image, box, scores[index], landmarks[index], scale, offset, decoded)
        return crop if isinstance(crop, Code) else (box, crop)

    def _crop(
        self,
        image: Tensor,
        box: Tensor,
        score: Tensor,
        landmarks: Tensor,
        scale: Tensor,
        offset: Tensor,
        decoded: np.ndarray,
    ) -> Tensor | Code:
        capture = PIPELINE_CONFIG.capture
        if score < capture.min_score:
            return Code.WEAK_DETECTION
        height, width = image.shape[-2:]
        bounds = image.new_tensor((width, height), dtype=torch.float32)
        if (box[2:] - box[:2]).min() < capture.min_face_side_px:
            return Code.FACE_TOO_SMALL

        points = (landmarks - offset) / scale
        if not (torch.isfinite(points) & (points >= 0) & (points < bounds)).all():
            return Code.INVALID_LANDMARKS
        eye_delta = points[1] - points[0]
        if torch.linalg.vector_norm(eye_delta) < capture.min_eye_distance_px:
            return Code.FACE_TOO_SMALL
        if torch.atan2(eye_delta[1], eye_delta[0]).abs().rad2deg() > capture.max_roll_deg:
            return Code.TILTED_FACE

        crop = (
            self._align(image, points)
            if self.protocol is Protocol.LEGACY
            else self._reference_crop(decoded, points)
        )
        if crop is None:
            return Code.INVALID_LANDMARKS
        quality = self._quality(crop)
        return crop if quality is None else quality

    def _reference_crop(self, decoded: np.ndarray, points: Tensor) -> Tensor | None:
        """Follow InsightFace and ByteDance's uint8 OpenCV path on the decoded BGR image."""
        target = np.array(_ARCFACE_LANDMARKS, dtype=np.float32)
        if self.protocol is Protocol.FLIP:
            # The IJB-C scripts construct the 96-pixel template first, then add 8 in FP32.
            target[:, 0] = np.array([30.2946, 65.5318, 48.0252, 33.5493, 62.7299], np.float32) + 8
        transform = SimilarityTransform.from_estimate(points.cpu().numpy(), target)
        if not transform:
            return None
        matrix = transform.params[:2]
        if not np.isfinite(matrix).all():
            return None
        aligned = cv2.warpAffine(decoded, matrix, (_CROP_SIDE, _CROP_SIDE), borderValue=0.0)
        rgb = torch.from_numpy(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
        return rgb.to(self.device, dtype=torch.float32).permute(2, 0, 1)

    def _align(self, image: Tensor, points: Tensor) -> Tensor | None:
        """Fit source-to-target similarity and sample with its inverse."""
        source_mean = points.mean(dim=0)
        target_mean = self._target.mean(dim=0)
        source = points - source_mean
        target = self._target - target_mean
        spread = source.square().sum()
        if spread <= 1e-8:
            return None
        a = (source * target).sum() / spread
        b = (source[:, 0] * target[:, 1] - source[:, 1] * target[:, 0]).sum() / spread
        determinant = a.square() + b.square()
        if not torch.isfinite(determinant) or determinant <= 1e-8:
            return None
        inverse = torch.stack((a, b, -b, a)).reshape(2, 2) / determinant

        height, width = image.shape[-2:]
        source_scale = points.new_tensor((2 / width, 2 / height))
        # Normalized target origin is the center of its pixel grid.
        target_center = (_CROP_SIDE - 1) / 2
        center = inverse @ (target_center - target_mean) + source_mean
        translation = (center + 0.5) * source_scale - 1
        linear = inverse * (_CROP_SIDE / 2) * source_scale[:, None]
        theta = torch.cat((linear, translation[:, None]), dim=1)[None]
        if not torch.isfinite(theta).all():
            return None
        grid = F.affine_grid(theta, (1, 3, _CROP_SIDE, _CROP_SIDE), align_corners=False)
        crop = F.grid_sample(
            image[None].float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )[0].index_select(0, self._rgb_indices)
        return crop if torch.isfinite(crop).all() else None

    def _quality(self, crop: Tensor) -> Code | None:
        gray = (crop * self._gray_weights).sum(dim=0)
        mean = gray.mean()
        capture = PIPELINE_CONFIG.capture
        if mean < capture.min_luminance:
            return Code.TOO_DARK
        if mean > capture.max_luminance:
            return Code.TOO_BRIGHT
        laplacian = (
            gray[2:, 1:-1]
            + gray[:-2, 1:-1]
            + gray[1:-1, 2:]
            + gray[1:-1, :-2]
            - 4 * gray[1:-1, 1:-1]
        )
        if laplacian.var(correction=0) < capture.min_laplacian_variance:
            return Code.BLURRY
        return None

    def _portrait(self, crop: Tensor) -> bytes:
        pixels = crop.round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        buffer = BytesIO()
        # Reference crops are already uint8. Retain those exact pixels for future encoders.
        fmt = "JPEG" if self.protocol is Protocol.LEGACY else "PNG"
        Image.fromarray(pixels).save(buffer, format=fmt)
        return buffer.getvalue()
