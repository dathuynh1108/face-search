# Image processing and matching rules

[Report with equations and figures](pipeline.pdf) · [Measured thresholds and held-out results](lfw-1n.md) · [HTTP contract](api.md) · [GPU setup](gpu.md)

## 1. Inference contract

Load RetinaFace ResNet-50, the selected [identity encoder](recognition-protocols.md) and, when enabled, 6DRepNet once per backend process. All models share the selected GPU. Start with FP32 and a dedicated inference worker outside the HTTP event loop. There is no CPU inference path.

- `pipeline_id` identifies the embedding space, including the detector and encoder, alignment, preprocessing, normalization and vector dimension. The optional [head pose filter](recognition-protocols.md#head-pose) is versioned separately in the decision policy because it changes which frames are accepted without changing their embeddings.
- Each mode has a `policy_id` describing its pipeline, reference source, aggregation, frame count, thresholds, tested gallery and template-count ranges, and evaluation record. Missing or incompatible policies disable the affected mode. Photo management remains available with a healthy pipeline.
- Check files, hashes, model shapes, GPU, database schema and gallery version on startup. Never download weights automatically. Before release, test landmarks, embeddings and comparison scores on approved fixtures.
- Allow one active batch and one waiting request. Reject excess load early with 429. Start with server deadlines of 4 seconds for matching and 12 seconds for saving a batch. Cancel work that has not started on disconnect. If a native call is already running, wait for it to finish and discard expired results. Do not grow the worker pool or silently change devices.

## 2. From an image to a vector

Use the same preprocessing for inspection, enrollment and queries. All numerical quality gates below are **starting values for experiments**. Measure rejection rates and freeze them before held-out evaluation.

| Stage | Operation | Reject or retry |
| --- | --- | --- |
| Decode | Apply [input limits](api.md) before full decoding. Apply EXIF orientation once, convert to three-channel sRGB uint8 BGR order, replicate grayscale channels. | Malformed, animated, non-opaque or oversized images. |
| Detect | Preserve aspect ratio inside a centered black 640×640 canvas. Subtract [104,117,123] from FP32 BGR. Run RetinaFace and decode face probability, boxes and five landmarks using its priors. | No score ≥ 0.80 gives `NO_FACE`. Two or more faces after suppression give `MULTIPLE_FACES` before any quality filtering. |
| Geometry | Undo padding and scaling. Require score ≥ 0.90, shorter box side ≥ 96 original pixels, eye separation ≥ 32 pixels, finite in-frame landmarks and absolute roll ≤ 20°. | `WEAK_DETECTION`, `FACE_TOO_SMALL`, `INVALID_LANDMARKS` or `TILTED_FACE`. |
| Align | Fit a 2D similarity transform from five landmarks to the ArcFace template. Use the legacy GPU grid or the reference OpenCV warp according to the chosen protocol. | Degenerate transforms or invalid crops give `INVALID_LANDMARKS`. |
| Quality | Compute grayscale from the raw 112×112 RGB crop with weights 0.299, 0.587, 0.114. Try mean intensity in [45,210] and FP32 population variance ≥ 60 for the four-neighbor Laplacian on the interior. | `TOO_DARK`, `TOO_BRIGHT` or `BLURRY`. |
| Head pose (optional) | After the aligned face passes image quality checks, expand the original detection box. Feed a separate 224×224 unaligned head crop to 6DRepNet and check yaw and pitch against the [limits for the operation](recognition-protocols.md#head-pose). | `EXCESSIVE_YAW` or `EXCESSIVE_PITCH` skips the identity encoder for that face. |
| Recognize | Apply the selected [RGB scaling and view fusion](recognition-protocols.md#from-an-image-to-a-vector) with the encoder in evaluation and inference mode. | Require 512 finite features per face. |
| Normalize | Divide each row by its L2 norm in FP32 on the GPU. Check compatibility with the gallery. | Wrong dimension, NaN, infinity or norm ≤ 10⁻⁸ is a model error. Never store a bad vector or report unknown for this error. |

The [architecture diagram](README.md#architecture) distinguishes the two inputs. [Vision](../backend/face_search/vision.py) keeps the aligned 112×112 face while [6DRepNet](../backend/face_search/pose.py) checks the original head region. Only the aligned face enters ArcFace or LVFace-B.

### Counting faces on the GPU

The demo needs only zero, one or multiple faces. Among all valid anchors, take the highest score, breaking ties by lowest prior index. Suppress boxes with IoU > 0.40 against it. If any eligible box remains, greedy non-maximum suppression would keep a second face. Stop there. This avoids truncating before the second person can be found. Use continuous box areas without a one-pixel offset. Check against full greedy NMS with the same conventions, including crowded or overlapping faces. The [reference demo](https://github.com/biubug6/Pytorch_Retinaface/blob/master/detect.py) copies tensors into NumPy, so the GPU implementation needs a separate postprocessing path.

### Five-point alignment and the OpenCV reference

The detector returns the subject's right eye, left eye, nose tip, right mouth corner and left mouth corner. In an unmirrored frontal image the subject's right eye appears on the left of the image. Do not reorder points by x coordinate. The [ArcFace 112×112 target](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/utils/face_align.py) in pixels is

```text
(38.2946, 51.6963)   (73.5318, 51.5014)   (56.0252, 71.7366)
(41.5493, 92.3655)   (70.7299, 92.2041)
```

Fit uniform scale and rotation around the two centroids, then translate between them. Equations 2–4 in the [report](pipeline.pdf) give the closed form and a numerical example. Reject near-zero source spread or determinant. Keep pixel centers consistent between libraries.

For the offline reference, pass the forward source-to-target 2×3 matrix to `cv2.warpAffine(image, matrix, (112,112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)`. For GPU sampling invert the matrix and convert target grid coordinates to normalized source coordinates. For example, the normalized source x coordinate is `2*(x+0.5)/width-1`. Use `align_corners=False` for both `affine_grid` and `grid_sample`, zero padding and bilinear interpolation. Use an asymmetric fixture to catch swapped eyes and accidental horizontal flips. [Alignment research](research/detection-alignment.md) · [Encoder preprocessing](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/inference.py)

## 3. Enrollment

1. Inspect each file via `/photos/inspect`. Return the normalized box for a valid image. Do not persist drafts or query vectors.
2. On save, repeat validation for the entire batch and check duplicates within the batch and gallery. Never trust a previous browser result.
3. Store one unit vector and one metadata-free portrait per accepted image. The [reference protocols](recognition-protocols.md) retain the aligned RGB pixels as PNG. The legacy pipeline computes the vector before compressing the aligned 112×112 crop as JPEG. Write all photos for the selected person in [one transaction](storage.md).
4. Never merge identities or enroll from search results automatically. The operator confirms that all photos belong to the same person. The exact-content check cannot catch every mislabeled or re-encoded image.

## 4. Shared capture gates

A single attempt consists of three frames. Return `empty` for a valid Search or Identify request against an empty gallery. Verify requires an existing target. Check the relevant policy and health before inference.

- If any frame has multiple detected faces, return `retry/MULTIPLE_FACES` for the whole attempt. If fewer than two frames pass quality checks, return `retry` with the first failed frame's reason in capture order.
- Require cosine ≥ `rho` for every pair of usable query vectors, including the first and last. A failed check gives `retry/UNSTABLE`. Compare with a control without this rule. Adjacent frames share error sources. This rule cannot establish liveness.
- For an accepted frame q and the enrolled vectors of person p, compute the best score over that person's photos. Resolve photo ties by ascending UUID, then rank distinct people by score descending and UUID ascending. Compare unrounded scores.

```text
cosine(q, e) = dot(q, e) / (norm(q) * norm(e))
score(p, q)  = max_j cosine(q, e(p,j))
robust(p)    = min_q score(p, q)
```

All frames use one consistent gallery revision. For display, use the winning photo of the frame responsible for the minimum score. Resolve frame ties in capture order. Recheck profile validity before returning a name.

## 5. Search and Identify

**Search** returns up to three distinct people with `robust(p) >= tau_search`, sorted by descending robust score then ascending UUID. Compute scores for all eligible people before truncating. Two near-tied identities can both appear for review. No shortlist entry constitutes an identity decision.

**Identify** takes the two highest distinct-person scores, s1 and s2, per frame. If the leading ID changes across usable frames, return `retry/UNSTABLE`. Otherwise require `s1 >= tau`, `s1 > s2` and `s1 - s2 >= delta` on every usable frame. With only one person enrolled, apply a separately calibrated absolute threshold. If any required test fails, return `unknown` without IDs, scores or names. Otherwise return `match` with the shared leader, its robust score and the number of agreeing frames.

The [LVFace-B trial](lfw-1n.md#choosing-the-lvface-b-trial-cutoff) uses a cosine cutoff of 0.379 for seven people with one reference each. On 1,585 held-out aligned searches it returned 1,565 correct names, compared with 1,544 at 0.45. After the camera checks, only 101 of 318 known queries were usable. Correct names rose from 97 to 98 on those queries. The 0.08 lead and 0.40 inter-frame consistency requirement stayed fixed. These are supervised experiments on still images. A different gallery size, number of references, encoder or capture protocol needs its own evaluation.

**Worked example.** With synthetic scores A1 = 0.86, A2 = 0.84, A3 = 0.83, A4 = 0.82, A5 = 0.81, B1 = 0.80 and C1 = 0.62, the true margin is 0.06. An illustrative 0.08 margin rejects the result. Returning only five images hides B. Dropping B from an approximate result makes the margin look like 0.24. Test this explicitly. Never use these example cutoffs as production settings.

## 6. Verify

Select the target before capture. In a live account workflow, derive it from a [trusted server session](product.md). Load only that person's references. Return `face_match` if `robust(claimed_person) >= tau_verify`, else `no_match`. Return the number of usable frames with the result. A failed claim must not trigger a gallery search.

A profile may have several reference images but there is still only one claimed identity. Calibrate by reference source and number of samples. Results with manually enrolled photos cannot establish selfie-to-document performance. See [verification research](research/verification.md) and the [evaluation plan](validation.md).
