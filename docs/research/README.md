# Face Search research guide

Start with [recent research and the paired encoder comparison](frontier.md). The [LFW and BLUFR results](../lfw-1n.md) measure identification on aligned photographs. The [QMUL experiments](../qmul.md) test the same encoders on native low-resolution faces. The [calibration review](../calibration-evidence.md) explains which conclusions still need camera evidence.

[Implementation pipeline](../README.md) · [Foundational papers](../research.md)

| Problem | Research | What to test |
| --- | --- | --- |
| The webcam sees two people or the face is tilted | [Detection and alignment](detection-alignment.md) | Start with RetinaFace-R50, five landmarks, and a similarity transform. Compare SCRFD KPS, YOLO models with landmark output, and newer detectors. |
| A sharp image still yields the wrong identity | [Image quality](quality.md) | Measure whether OFIQ, MR-FIQA, and ViTNT-FIQA predict recognition errors better than detection confidence. |
| The recognition encoder needs a stronger baseline | [Encoders and checkpoints](encoders.md) | Use ArcFace iResNet-100 as the baseline. Compare with LVFace-B first and evaluate LVFace-L on the same data if the checkpoint can be used. |
| Three consecutive frames return different identities | [Video and face association](video.md) | Compare agreement across frames, frame-to-frame consistency checks, embedding pooling, and learned aggregation. |
| The top two image matches both belong to person A | [Multiple samples per identity](identity-ranking.md) | Compare per-identity maximum similarity, centroids, multiple prototypes, and weighted aggregation. Measure the effect of enrollment image count. |
| Two identities score almost equally, or the person is outside the gallery | [Open-set identification](open-set.md) | Test a score threshold alone, a threshold with a margin between the first and second identities, and calibration by image quality and gallery size. |
| Is this the account holder or the person on the document? | [1:1 verification](verification.md) | Retrieve the trusted reference for the claimed identity. Evaluate selfie-to-selfie and selfie-to-document separately and report FMR and FNMR. |
| Did the camera capture a live person in this session? | [Presentation attack detection and capture provenance](liveness.md) | Evaluate RGB, NIR, and depth along with device-specific capture provenance checks. Face similarity cannot establish whether a capture is live. |
| A large gallery needs location filters and record deletion | [Vector storage and retrieval](vector-search.md) | Use exact GPU search with PostgreSQL as the source of truth. Measure runner-up omissions and decision errors before switching to ANN. |
| The model needs to move from Mac to NVIDIA | [CUDA, TensorRT, and Vast.ai](cuda.md) | Start with a PyTorch FP32 comparison, then check whether optimizations change decisions. [Completed MPS tests](../gpu.md). |

## Choose an experiment based on the observed error

- **The detector misses faces or misplaces the eyes.** Keep the encoder fixed and change the detector or increase its input resolution. Measure landmark error alongside recognition errors after alignment.
- **Recognition works in good lighting but becomes unstable when the person turns.** Compare frame selection, enrollment image diversity, and encoders on difficult images. Keep exact retrieval to isolate the effects of those changes.
- **The system finds enrolled people but also assigns names to visitors.** Examine the distribution of the top score and runner-up score, gallery size, and number of attempts. Compare decision rules at the same FPIR.
- **Verification succeeds with enrollment images but fails with ID documents.** Evaluate image source, photo age, portrait quality, and identity linkage separately. Calibrate for the affected image domain.
- **Latency is high.** Break down capture, decoding, detection, embedding inference, data transfer, scoring, and database reads. Benchmark TensorRT or ANN when the stage it accelerates accounts for a meaningful share of end-to-end latency.

Use the [evaluation plan](../validation.md) to decide which configurations to keep after testing.
