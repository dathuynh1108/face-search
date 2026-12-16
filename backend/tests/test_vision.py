import math
import struct
import zlib
from io import BytesIO

import cv2
import numpy as np
import pytest
import torch
from PIL import Image, ImageOps
from skimage.transform import SimilarityTransform
from torch import nn

from face_search.domain import Code, Face, Mode, Problem, Protocol, Upload
from face_search.domain import Encoder as Model
from face_search.pose import pose_issue, rotation_angles
from face_search.vision import Vision

_TARGET = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def _image(width: int = 320, height: int = 240) -> np.ndarray:
    y, x = np.indices((height, width))
    return np.stack(
        [45 + (x % 140), 55 + (y % 120), 55 + 140 * ((x // 13 + y // 17) % 2)],
        axis=-1,
    ).astype(np.uint8)


def _upload(image: Image.Image, format: str = "PNG", **kwargs: object) -> Upload:
    stream = BytesIO()
    image.save(stream, format=format, **kwargs)
    return Upload(stream.getvalue(), f"image/{format.lower()}")


class Detector(nn.Module):
    def __init__(self, boxes, scores, landmarks) -> None:
        super().__init__()
        self.register_buffer("boxes", torch.as_tensor(boxes, dtype=torch.float32))
        self.register_buffer("scores", torch.as_tensor(scores, dtype=torch.float32))
        self.register_buffer("landmarks", torch.as_tensor(landmarks, dtype=torch.float32))
        self.batches = []

    def forward(self, batch):
        assert not self.training and torch.is_inference_mode_enabled()
        assert batch.device.type in {"mps", "cuda"}
        assert batch.dtype == torch.float32 and batch.shape[1:] == (3, 640, 640)
        self.batches.append(batch)
        return self.boxes[: len(batch)], self.scores[: len(batch)], self.landmarks[: len(batch)]


class Encoder(nn.Module):
    def __init__(self, *, invalid: bool = False) -> None:
        super().__init__()
        self.batches = []
        self.invalid = invalid

    def forward(self, batch):
        assert not self.training and torch.is_inference_mode_enabled()
        assert batch.device.type in {"mps", "cuda"}
        assert batch.dtype == torch.float32 and batch.shape[1:] == (3, 112, 112)
        assert batch.min() >= -1 and batch.max() <= 1
        self.batches.append(batch)
        value = float("nan") if self.invalid else 2.0
        return batch.new_full((len(batch), 512), value)


@pytest.fixture(params=["mps", "cuda"])
def gpu(request):
    device = request.param
    available = torch.backends.mps.is_available() if device == "mps" else torch.cuda.is_available()
    if not available:
        pytest.skip(f"{device.upper()} is not available")
    return torch.device(device)


def _detector_for_video(gpu, *, scores=(0.96, 0.97, 0.98)):
    source = (_TARGET - 56) * 1.45 + [155, 126]
    landmarks = source * 2 + [0, 80]
    return Detector(
        boxes=[[[200, 200, 440, 460]]] * 3,
        scores=[[score] for score in scores],
        landmarks=[[landmarks.tolist()]] * 3,
    ).to(gpu)


def test_three_frames_batched_on_gpu(gpu):
    detector = _detector_for_video(gpu, scores=(0.96, 0.89, 0.98))
    encoder = Encoder()
    vision = Vision(detector, encoder, gpu, b"test key")
    image = _upload(Image.fromarray(_image()), "JPEG")
    result = vision.process([image, image, image], webcam=True)

    assert [tuple(batch.shape) for batch in detector.batches] == [(3, 3, 640, 640)]
    assert [tuple(batch.shape) for batch in encoder.batches] == [(2, 3, 112, 112)]
    assert detector.batches[0][0, :, 0, 0].tolist() == [-104, -117, -123]
    assert result[1] == Code.WEAK_DETECTION
    for face in (result[0], result[2]):
        assert isinstance(face, Face)
        assert face.box == pytest.approx((100 / 320, 60 / 240, 120 / 320, 130 / 240))
        assert face.portrait == face.content_mac == b""
        assert face.embedding.device.type == gpu.type
        assert face.embedding.norm().item() == pytest.approx(1)


@pytest.mark.parametrize("angle", [-23, 0, 17])
def test_gpu_alignment_matches_opencv(gpu, angle):
    vision = Vision(nn.Identity(), nn.Identity(), gpu, b"test key")
    rgb = _image().astype(np.float32)
    target_to_source = cv2.getRotationMatrix2D((56, 56), angle, 1.45)
    target_to_source[:, 2] += (104, 64)
    source = _TARGET @ target_to_source[:, :2].T + target_to_source[:, 2]
    expected = cv2.warpAffine(
        rgb,
        cv2.invertAffineTransform(target_to_source),
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    bgr = torch.tensor(rgb[:, :, ::-1].copy(), device=gpu).permute(2, 0, 1)
    actual = vision._align(bgr, torch.tensor(source, dtype=torch.float32, device=gpu))
    assert actual is not None
    assert actual.device.type == gpu.type
    error = np.abs(expected - actual.permute(1, 2, 0).cpu().numpy())
    assert error.mean() < 0.3
    assert error.max() < 3.1
    identical_landmarks = torch.ones((5, 2), device=gpu)
    assert vision._align(bgr, identical_landmarks) is None


def test_gpu_nms_counts_before_quality_filter(gpu):
    detector = _detector_for_video(gpu)
    boxes = torch.tensor(
        [[200, 200, 440, 460], [205, 205, 445, 465], [450, 260, 470, 280]],
        dtype=torch.float32,
        device=gpu,
    )
    scores = torch.tensor([0.98, 0.98, 0.82], device=gpu)
    assert Vision._face_index(boxes, scores) == Code.MULTIPLE_FACES
    assert Vision._face_index(boxes[:2], scores[:2]) == 0
    assert Vision._face_index(boxes, torch.full_like(scores, 0.79)) == Code.NO_FACE

    detector.boxes = boxes[None]
    detector.scores = scores[None]
    detector.landmarks = detector.landmarks[:1].expand(1, 3, 5, 2)
    encoder = Encoder()
    result = Vision(detector, encoder, gpu, b"test key").process(
        [_upload(Image.fromarray(_image()))], webcam=False
    )
    assert result == [Code.MULTIPLE_FACES]
    assert encoder.batches == []


def test_gpu_count_matches_full_greedy_nms(gpu):
    rng = np.random.default_rng(201)
    corner = rng.uniform(0, 150, size=(100, 2)).astype(np.float32)
    size = rng.uniform(20, 260, size=(100, 2)).astype(np.float32)
    boxes_xyxy = np.concatenate([corner, corner + size], axis=1)
    boxes_xywh = np.concatenate([corner, size], axis=1)
    scores = rng.uniform(0.74, 0.99, size=100).astype(np.float32)

    for count in (1, 5, 20, 100):
        expected = cv2.dnn.NMSBoxes(
            boxes_xywh[:count].tolist(), scores[:count].tolist(), 0.80, 0.40
        )
        actual = Vision._face_index(
            torch.tensor(boxes_xyxy[:count], device=gpu),
            torch.tensor(scores[:count], device=gpu),
        )
        match len(expected):
            case 0:
                assert actual == Code.NO_FACE
            case 1:
                assert actual == expected[0]
            case _:
                assert actual == Code.MULTIPLE_FACES


@pytest.mark.parametrize(
    ("fixture", "reason"),
    [
        ("dark", Code.TOO_DARK),
        ("bright", Code.TOO_BRIGHT),
        ("blur", Code.BLURRY),
        ("small", Code.FACE_TOO_SMALL),
        ("landmarks", Code.INVALID_LANDMARKS),
        ("tilt", Code.TILTED_FACE),
    ],
)
def test_quality_reasons_and_geometry(gpu, fixture, reason):
    detector = _detector_for_video(gpu)
    image = Image.fromarray(_image())
    if fixture in {"dark", "bright", "blur"}:
        rgb = {"dark": 20, "bright": 230, "blur": 128}[fixture]
        image = Image.new("RGB", image.size, (rgb, rgb, rgb))
    if fixture == "small":
        detector.boxes[:, :, 2] = 380
    if fixture == "landmarks":
        detector.landmarks[0, 0, 3, 1] = -1
    if fixture == "tilt":
        detector.landmarks[0, 0, 1, 1] += math.sin(math.radians(30)) * 100

    encoder = Encoder()
    result = Vision(detector, encoder, gpu, b"test key").process([_upload(image)], webcam=False)

    assert result == [reason]
    assert encoder.batches == []


@pytest.mark.parametrize(
    "mode,yaw,pitch",
    [(None, 35, 25), (Mode.SEARCH, 70, 40), (Mode.IDENTIFY, 45, 30), (Mode.VERIFY, 20, 20)],
)
def test_pose_limits_are_inclusive(mode, yaw, pitch):
    for sign in (-1, 1):
        assert pose_issue(sign * yaw, sign * pitch, mode) is None
        assert pose_issue(sign * (yaw + 0.1), 0, mode) is Code.EXCESSIVE_YAW
        assert pose_issue(0, sign * (pitch + 0.1), mode) is Code.EXCESSIVE_PITCH


def _columns(yaw, pitch):
    y, p = math.radians(yaw), math.radians(pitch)
    return [
        math.cos(y),
        0,
        -math.sin(y),
        math.sin(y) * math.sin(p),
        math.cos(p),
        math.cos(y) * math.sin(p),
    ]


def test_rotation_angles_and_degenerate_output(gpu):
    cases = [(24, -18), (-51, 25), (0, 0), (90, 12)]
    batch = torch.tensor([_columns(*case) for case in cases], device=gpu)
    assert torch.allclose(rotation_angles(batch), batch.new_tensor(cases), atol=1e-4)
    for bad in (torch.zeros_like(batch), torch.full_like(batch, float("nan"))):
        with pytest.raises(Problem) as error:
            rotation_angles(bad)
        assert error.value.code is Code.MODEL_UNAVAILABLE


class _Pose(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = values
        self.batches = []

    def forward(self, images):
        assert not self.training and torch.is_inference_mode_enabled()
        assert images.device.type in {"cuda", "mps"} and images.shape[1:] == (3, 224, 224)
        self.batches.append(len(images))
        return images.new_tensor([_columns(*pair) for pair in self.values[: len(images)]])


def test_pose_filter_uses_mode_and_excludes_rejected_faces_before_encoding(gpu):
    pose = _Pose([(54, 1), (0, -24), (4, 3)])
    encoder = Encoder()
    vision = Vision(_detector_for_video(gpu), encoder, gpu, b"test", pose=pose)
    photo = _upload(Image.fromarray(_image()), "JPEG")
    assert vision.process([photo], webcam=False) == [Code.EXCESSIVE_YAW]
    assert not encoder.batches
    identify = vision.process([photo] * 3, webcam=True)
    verify = vision.process([photo] * 3, webcam=True, mode=Mode.VERIFY)
    search = vision.process([photo] * 3, webcam=True, mode=Mode.SEARCH)
    assert identify[0] is Code.EXCESSIVE_YAW and isinstance(identify[1], Face)
    assert verify[:2] == [Code.EXCESSIVE_YAW, Code.EXCESSIVE_PITCH]
    assert isinstance(verify[2], Face) and all(isinstance(item, Face) for item in search)
    assert pose.batches == [1, 3, 3, 3]
    assert [len(batch) for batch in encoder.batches] == [2, 1, 3]


def test_live_pose_keeps_boxes_and_encodes_only_the_good_track(gpu):
    detector = _detector_for_video(gpu)
    offsets = torch.tensor([[-165, 0], [165, 0]], device=gpu)
    detector.boxes = detector.boxes[:1] + offsets.repeat(1, 2)
    detector.landmarks = detector.landmarks[:1] + offsets[:, None, :]
    detector.scores = torch.tensor([[0.99, 0.98]], device=gpu)
    pose = _Pose([(1, -39), (5, 0)])
    encoder = Encoder()
    vision = Vision(detector, encoder, gpu, b"test", pose=pose)
    photo = _upload(Image.fromarray(_image()), "JPEG")
    preview = vision.live(photo, recognize=False)
    assert not pose.batches and not encoder.batches
    first, second = vision.live(photo, recognize=True)
    assert first.box == preview[0].box and second.box == preview[1].box
    assert first.sample is Code.EXCESSIVE_PITCH and isinstance(second.sample, Face)
    assert pose.batches == [2] and len(encoder.batches[0]) == 1


def test_nonfinite_encoder_result_is_a_model_error(gpu):
    vision = Vision(_detector_for_video(gpu), Encoder(invalid=True), gpu, b"test key")
    with pytest.raises(Problem) as problem:
        vision.process([_upload(Image.fromarray(_image()))], webcam=False)
    assert problem.value.code == Code.MODEL_UNAVAILABLE


def test_enrollment_portrait_and_orientation_normalized_content_mac(gpu):
    rotated = Image.fromarray(_image(320, 320))
    exif = Image.Exif()
    exif[274] = 6
    tagged = _upload(rotated, exif=exif)
    with Image.open(BytesIO(tagged.data)) as opened:
        equivalent = _upload(ImageOps.exif_transpose(opened))
    vision = Vision(_detector_for_video(gpu), Encoder(), gpu, b"test key")
    enrolled = vision.process([tagged, equivalent], webcam=False)

    assert all(isinstance(face, Face) for face in enrolled)
    first, second = enrolled
    assert len(first.content_mac) == 32
    assert first.content_mac == second.content_mac
    assert first.portrait == second.portrait
    with Image.open(BytesIO(first.portrait)) as portrait:
        assert portrait.size == (112, 112)
        assert portrait.format == "JPEG"
        assert not portrait.getexif() and "icc_profile" not in portrait.info


def test_cpu_is_rejected():
    with pytest.raises(ValueError, match="MPS or CUDA"):
        Vision(nn.Identity(), nn.Identity(), torch.device("cpu"), b"test key")


@pytest.mark.parametrize(
    ("model", "protocol"),
    [
        (Model.ARCFACE, Protocol.SINGLE),
        (Model.ARCFACE, Protocol.FLIP),
        (Model.LVFACE_B, Protocol.SINGLE),
        (Model.LVFACE_B, Protocol.FLIP),
        (Model.AURAFACE, Protocol.SINGLE),
    ],
)
def test_reference_alignment_scaling_and_lossless_portrait(gpu, model, protocol):
    encoder = Encoder()
    detector = _detector_for_video(gpu)
    vision = Vision(detector, encoder, gpu, b"test", model=model, protocol=protocol)
    rgb = _image()
    photo = _upload(Image.fromarray(rgb))
    face = vision.process([photo], webcam=False)[0]
    assert isinstance(face, Face)
    src = (detector.landmarks[0, 0].cpu().numpy() - np.array([0, 80], np.float32)) / 2
    dest = _TARGET.copy()
    if protocol is Protocol.FLIP:
        dest[:, 0] = np.array([30.2946, 65.5318, 48.0252, 33.5493, 62.7299], np.float32) + 8
    transform = SimilarityTransform.from_estimate(src, dest)
    assert transform
    bgr = cv2.warpAffine(rgb[:, :, ::-1], transform.params[:2], (112, 112), borderValue=0.0)
    aligned = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    with Image.open(BytesIO(face.portrait)) as image:
        assert image.format == "PNG"
        np.testing.assert_array_equal(np.array(image), aligned)
    if model is Model.AURAFACE:
        expected = cv2.dnn.blobFromImages([bgr], 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
    else:
        views = [aligned, np.fliplr(aligned)] if protocol is Protocol.FLIP else [aligned]
        expected = (np.stack(views).astype(np.float32).transpose(0, 3, 1, 2) / 255 - 0.5) / 0.5
    np.testing.assert_allclose(encoder.batches[0].cpu().numpy(), expected, atol=1e-7)


def test_flip_fuses_raw_views_per_face_before_normalization(gpu):
    class UnequalOutputs(nn.Module):
        def forward(self, inputs):
            assert inputs.shape == (4, 3, 112, 112)
            assert torch.equal(inputs[1::2], inputs[::2].flip(-1))
            assert not torch.equal(inputs[0], inputs[2])
            vectors = inputs.new_zeros((4, 512))
            vectors[:, :2] = inputs.new_tensor([[3, 0], [0, 4], [0, -3], [4, 0]])
            return vectors

    vision = Vision(nn.Identity(), UnequalOutputs(), gpu, b"test", protocol=Protocol.FLIP)
    crops = [torch.rand(3, 112, 112, device=gpu) * 255 for _ in range(2)]
    encoded = vision._encode(crops)
    torch.testing.assert_close(encoded[:, :2], encoded.new_tensor([[0.6, 0.8], [0.8, -0.6]]))


def test_protocol_ids_are_distinct_and_reject_unsupported_combinations():
    ids = {p.pipeline_id(m) for p in Protocol for m in Model if p.supports(m)}
    assert len(ids) == 8
    with pytest.raises(ValueError, match="AuraFace"):
        Protocol.FLIP.pipeline_id(Model.AURAFACE)


def test_ijb_template_weights_raw_features_and_averages_within_media(gpu):
    class SumEncoder(nn.Module):
        def forward(self, batch):
            vectors = batch.new_zeros((len(batch), 512))
            vectors[:, :2] = batch[:, :2, 0, 0]
            return vectors

    def sample(red, green, score):
        crop = torch.full((3, 112, 112), 127.5, device=gpu)
        crop[0].fill_(red)
        crop[1].fill_(green)
        return crop, crop.new_tensor(score)

    vision = Vision(nn.Identity(), SumEncoder(), gpu, b"test", protocol=Protocol.FLIP)
    video = [sample(255, 127.5, 0.5), sample(127.5, 191.25, 1.0)]
    still = [sample(127.5, 255, 0.75)]
    pooled = vision.ijb_template([video, still])
    # Mean of [1,0] and [0,1] plus one still [0,1.5]. Normalize only once.
    expected = pooled.new_tensor([0.5, 2.0])
    torch.testing.assert_close(pooled[:2], expected / expected.norm())
    with pytest.raises(ValueError):
        vision.ijb_template([[]])


def test_decode_valid_grayscale_and_opaque_png():
    grayscale = _upload(Image.new("L", (3, 2), 87))
    opaque = _upload(Image.new("RGBA", (3, 2), (10, 20, 30, 255)))
    assert Vision._decode(grayscale, False, 0)[1, 2].tolist() == [87, 87, 87]
    assert Vision._decode(opaque, False, 0)[1, 2].tolist() == [30, 20, 10]
    sixteen_bit = _upload(Image.fromarray(np.array([[0, 32768, 65535]], dtype=np.uint16)))
    decoded = Vision._decode(sixteen_bit, False, 0)
    assert decoded[0].tolist() == [[0, 0, 0], [128, 128, 128], [255, 255, 255]]


@pytest.mark.parametrize(
    ("upload", "webcam", "expected"),
    [
        (Upload(b"not a JPEG", "image/jpeg"), False, Code.UNSUPPORTED_MEDIA),
        (Upload(b"\xff\xd8\xff\x00", "image/jpeg"), False, Code.INVALID_IMAGE),
        (_upload(Image.new("RGB", (2, 2))), True, Code.UNSUPPORTED_MEDIA),
        (_upload(Image.new("RGBA", (2, 2), (10, 20, 30, 254))), False, Code.INVALID_IMAGE),
        (_upload(Image.new("RGB", (1281, 1)), "JPEG"), True, Code.PAYLOAD_TOO_LARGE),
        (_upload(Image.new("RGB", (6001, 1))), False, Code.PAYLOAD_TOO_LARGE),
        (Upload(b"x" * (1024 * 1024 + 1), "image/jpeg"), True, Code.PAYLOAD_TOO_LARGE),
    ],
)
def test_rejects_invalid_upload_with_index(upload, webcam, expected):
    with pytest.raises(Problem) as problem:
        Vision._decode(upload, webcam, 2)
    assert problem.value.code == expected
    assert problem.value.file_index == 2


def test_rejects_apng_and_corrupt_png():
    first = Image.new("RGB", (10, 10), "black")
    second = Image.new("RGB", (10, 10), "white")
    animated = _upload(first, save_all=True, append_images=[second], duration=100, loop=0)
    valid = _upload(first)
    corrupt = Upload(valid.data[:-18], valid.mime)
    grayscale = Image.fromarray(np.array([[0, 257, 65535]], dtype=np.uint16))
    translucent_key = _upload(grayscale, transparency=257)
    for upload in (animated, corrupt, translucent_key):
        with pytest.raises(Problem) as problem:
            Vision._decode(upload, False, 1)
        assert problem.value.code == Code.INVALID_IMAGE
        assert problem.value.file_index == 1


@pytest.mark.parametrize("alpha", [65534, 65535])
def test_rejects_rgba16_png_when_opacity_cannot_be_verified(alpha):
    # Pillow reads both original alpha samples as 255. Even a fully opaque file
    # in this format is excluded so the opacity gate can fail closed.
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", 1, 1, 16, 6, 0, 0, 0)
    pixels = struct.pack(">BHHHH", 0, 0, 0, 0, alpha)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )
    with Image.open(BytesIO(data)) as decoded:
        assert decoded.getchannel("A").getpixel((0, 0)) == 255
    with pytest.raises(Problem) as problem:
        Vision._decode(Upload(data, "image/png"), False, 2)
    assert problem.value.code == Code.INVALID_IMAGE
    assert problem.value.file_index == 2
