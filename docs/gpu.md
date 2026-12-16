# MPS development and CUDA deployment

The backend runs the [same two networks](pipeline.md) on both targets. RetinaFace uses a ResNet-50 backbone to locate the face and its landmarks. The iResNet-100 encoder trained with ArcFace maps the aligned crop to a 512-dimensional embedding.

[RTX 4090 and MPS capture measurements](capture.md) · [Low-resolution benchmarks](qmul.md)

## Runtime contract

| Setting | Apple Silicon development | NVIDIA deployment |
| --- | --- | --- |
| Backend | Native Python 3.12 on macOS arm64 | Linux amd64 GPU container, one worker per GPU |
| Required configuration | `FACE_DEVICE=mps`, set `PYTORCH_ENABLE_MPS_FALLBACK=0` before import | `FACE_DEVICE=cuda:0`, NVIDIA Container Toolkit and visible GPU |
| Locked release pair | PyTorch 2.11.0, torchvision 0.26.0 for Mac | PyTorch 2.11.0 cu128, torchvision 0.26.0 cu128, CUDA 12.8.1, cuDNN 9, [image digest and driver](research/cuda.md) |
| Measurements | Check MPS built and available, synchronize with `torch.mps.synchronize()`, inspect a Metal trace | Record CUDA, cuDNN, GPU, driver and VRAM, use CUDA Events and a profiler trace |

Use the [locked installation and launch instructions](running-cuda.md). On Mac run the backend natively so PyTorch can use Metal. The UI and database can run separately. No additional model server is required.

1. Accept only the two device values above. Fail startup or readiness for invalid configuration, absent GPU or unsupported operators. If the API remains live, GPU-dependent requests return `503 MODEL_UNAVAILABLE`. Never retry inference on CPU after an error or an out-of-memory condition.
2. The host handles HTTP, file validation and decoding, database I/O and serialization. Transfer the decoded image once. Keep resizing, model inference, box decoding, overlap suppression, alignment, quality, embedding, normalization and similarity on the GPU. Only return the minimal outputs needed for storage and decisions.
3. Load the models once. Pin source, checkpoint hashes, precision, runtime and decision policy. Validate network parameters, buffers, inputs and outputs. Warm up batches of 1 and 3. Start with one enrollment image at a time. For webcam queries, detect all three frames together and encode the two or three eligible crops as a batch. Keep attempts separate.
4. Start with FP32, autocast off and TF32 off. Evaluate AMP, TensorRT or alternate kernels against the fixed reference decisions, particularly close to thresholds. Keep separate galleries for MPS and CUDA until equivalence is established. Never switch runtimes silently.

Inspect the actual operator traces. The final tensor's GPU device cannot rule out intermediate transfers to the host. See [PyTorch MPS](https://docs.pytorch.org/docs/2.10/notes/mps.html), [fallback controls](https://docs.pytorch.org/docs/2.10/mps_environment_variables.html), [release pairs](https://pytorch.org/get-started/previous-versions/) and [NMS implementation notes](research/detection-alignment.md).

## Planning checks on 15 December 2026

The development machine was an Apple M1 Pro running macOS arm64, Python 3.12, PyTorch 2.10.0, torchvision 0.25.0 and OpenCV 5.0.0. The following FP32 tests used MPS with automatic fallback disabled. The installed PyTorch pair differs from the proposed 2.11.0 target. No trained checkpoint, personal image, live camera, database or CUDA container was used.

| Synthetic test | Observed result |
| --- | --- |
| Tensor operations, seed 19 | Convolution, top-k, affine grid, bilinear sampling, projection to 512 dimensions, normalization and cosine executed on MPS. Maximum absolute diagonal error in the self-similarity matrix was roughly 1.2 × 10⁻⁷. |
| ResNet-50 trunk | A torchvision backbone with random weights and no final pooling or classifier mapped [3,3,640,640] to finite [3,2048,20,20] outputs on MPS. RetinaFace's FPN, SSH and detection heads were outside this test. |
| iResNet-100 shape check | A randomly initialized network matching the [3/13/30/3 block layout](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/backbones/iresnet.py) had 65,156,160 parameters. Batches of 1 and 3 produced [1,512] and [3,512] outputs. Maximum unit norm error after L2 was about 6 × 10⁻⁸. |
| First-step NMS | Seed 7512, 2,000 sets of 24 boxes, score ≥ 0.80, continuous IoU > 0.40. Full greedy suppression yielded 187 empty, 240 single and 1,573 multiple detections. MPS disagreed on 0 of 2,000 categories. |
| Exact retrieval | Seed 19, 1,000 × 5 normalized vectors of dimension 512. Self-queries from rows 16, 72 and 300 recovered those three rows. The [five-photo example](research/identity-ranking.md) returned A and B with a gap of 0.0600000024. |

### Alignment parity with OpenCV

A 320×240 synthetic float32 image had a horizontal ramp, a vertical ramp and a checkerboard with 13×17 pixel cells, all in [0,255]. Transform the five target landmarks with a scale of 1.45 about (56,56), rotate using the OpenCV angle convention and translate by (104,64). Fit the inverse mapping from the resulting source landmarks to the target via the [report equations](pipeline.pdf). Compare GPU sampling to OpenCV's bilinear warp with zero padding, using the same forward coefficients.

| Rotation | Maximum landmark coordinate error, px | Mean absolute pixel difference | Maximum absolute pixel difference |
| ---: | ---: | ---: | ---: |
| 0° | 0.00000763 | 0.0000544 | 0.003891 |
| −15° | 0.00001526 | 0.0000639 | 0.007782 |
| +20° | 0.00001526 | 0.0000474 | 0.007782 |

These checks ran as standalone probes during planning. The [backend tests](../backend/tests/) exercise these operations with the locked release pair. They check arithmetic, layout and ID mapping. They do not estimate detection recall, recognition accuracy or speed.

## Trained model measurements

The [benchmark report](benchmarks.md) separates loopback HTTP timing from synchronized vision timing and records the fixtures and failures. The planning probes above use a different PyTorch release. Follow the [staging protocol](research/cuda.md) for a representative camera study, profiling and production sizing.
