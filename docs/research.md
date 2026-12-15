# Research and technical decisions

Reviewed on December 15, 2026. The figures below come from the authors or model publishers. See the separate [pilot measurements](benchmarks.md) and [checkpoint provenance](checkpoints.md).

**Use RetinaFace ResNet-50, ArcFace iResNet-100, and exact pgvector search as the GPU baseline.** Run native PyTorch on Apple Silicon with MPS and on NVIDIA hardware with CUDA. Use the same face alignment and 512-dimensional embedding format on both. Compare against SCRFD with five landmarks, AdaFace, and LVFace to test specific hypotheses. Evaluate both 1:N identification and 1:1 verification on the same data and hardware, with comparable false-positive rates within each task.

The [in-depth research notes](research/README.md) cover specific failure cases and the 1:1 Verify workflow.

## 1. Face detection and alignment

YOLO5Face and dedicated face detectors can both serve this workflow. The detector needs to return a bounding box, a confidence score, and five landmarks covering the eyes, nose tip, and corners of the mouth. A person detector that returns only body boxes leaves the alignment step without the landmarks it needs.

| Method | Evidence and limitations | Decision |
| --- | --- | --- |
| [RetinaFace](https://arxiv.org/abs/1905.00641), CVPR 2020 | Jointly learns face localization and landmark prediction, so the pilot can measure how alignment affects recognition. | Use the PyTorch ResNet-50 variant with five landmarks as the baseline. |
| [SCRFD](https://arxiv.org/abs/2105.04714), ICLR 2022 | Allocates training samples and compute according to face scale. The authors report Hard AP of 77.13 for 2.5G KPS and 82.80 for 10G KPS at VGA resolution. The variants without landmarks reach 77.87 and 83.05. [Authors’ VGA results](https://github.com/deepinsight/insightface/tree/master/detection/scrfd). | If RetinaFace misses profile or distant faces, test an SCRFD variant that returns keypoints and is licensed for the intended use. |
| [YOLO5Face](https://arxiv.org/abs/2105.12931), ECCV Workshops 2022 | Adds a five-landmark regression branch. At single-scale VGA, YOLOv5s reaches 83.03 Hard AP at 5.751 GFLOPs, and SCRFD-10GF reaches 83.05 at 9.98 GFLOPs. [Single-scale VGA results](https://github.com/deepcam-cn/yolov5-face). | The AP scores are close. Measure latency and landmark error before choosing. The reference repository uses GPL-3.0. Check redistribution terms for the code and weights separately. |
| [YuNet](https://link.springer.com/article/10.1007/s11633-023-1423-y), 2023 | A lightweight detector that connects to OpenCV’s aligner through `FaceDetectorYN`. The model card lists different AP figures in its introduction and evaluation table. [OpenCV API](https://docs.opencv.org/4.x/df/d20/classcv_1_1FaceDetectorYN.html), [model card](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). | Historical reference for lightweight detectors. |
| [SFE-DETR](https://www.mdpi.com/1424-8220/26/1/125), Sensors 2026 | A Transformer that enhances multi-scale features for small faces. The authors report 86.3% mAP50 on WIDER FACE Hard. | Consider it when images contain many small faces. Verify landmark output, compute cost, and evaluation protocol before comparing with VGA results. |

WIDER FACE measures face localization. The pilot also needs to measure whether the system selects exactly one face, rejects a frame with a second person, and aligns the selected face successfully. Report latency on both MPS and CUDA and the impact on identification accuracy.

## 2. Recognition and embeddings

An encoder turns an aligned face crop into a vector. The training loss shapes the embedding space. At inference, the backend runs the trained encoder and applies a scoring rule. In 1:N identification, it searches the gallery, groups matches by identity, and decides whether the evidence supports returning a candidate.

| Work | Contribution | Relevance to the pilot |
| --- | --- | --- |
| [ArcFace](https://arxiv.org/abs/1801.07698), CVPR 2019 | Adds an angular margin that separates classes on the unit hypersphere. | Reference loss for the cosine-based baseline. Record the backbone, training data, embedding dimension, and checkpoint license separately. |
| [SFace](https://arxiv.org/abs/2205.12010) | Uses a sigmoid to moderate how embeddings are pulled together and pushed apart during training. OpenCV Zoo uses MobileFaceNet and exposes it through `FaceRecognizerSF`. [OpenCV Zoo model](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface), [OpenCV API](https://docs.opencv.org/4.x/da/d09/classcv_1_1FaceRecognizerSF.html). | Historical reference for lightweight encoders. |
| [AdaFace](https://arxiv.org/abs/2204.00964), CVPR 2022 | Adapts the training margin using feature magnitude as a proxy for image quality. | Test if low light or blur increases missed matches. Use the feature norm before L2 normalization when testing this quality signal. |
| [LVFace](https://openaccess.thecvf.com/content/ICCV2025/papers/You_LVFace_Progressive_Cluster_Optimization_for_Large_Vision_Models_in_Face_ICCV_2025_paper.pdf), ICCV 2025 | Uses progressive cluster optimization to train a Vision Transformer. The authors report first place on MFR-Ongoing in March 2025. | GPU challenger for occluded faces. Verify its ranking on the pilot webcam data. |
| [QCFace](https://openaccess.thecvf.com/content/WACV2026/papers/Doan-Ngo_QCFace_Image_Quality_Control_for_boosting_Face_Representation__Recognition_WACV_2026_paper.pdf), WACV 2026 | Learns an embedding that encodes how recognizable an image is. Table 4 reports IJB-C Rank-1 of 96.172% for QQCFace-Arc, 94.814% for AdaFace, and 94.314% for ArcFace under the authors’ protocol. | Consider it when image quality drives errors. Rank-1 measures the ordering of candidates for people in the gallery. |

The ordering depends on the metric. QCFace Table 3 reports IJB-C TAR at FAR 10⁻⁶ of 88.85% for QCFace-Arc and 80.57% for QQCFace-Arc, even though QQCFace-Arc has the higher Rank-1 result. Set separate thresholds for the pilot. The cosine threshold of 0.363 in the LFW example applies to pairwise verification under that protocol. [OpenCV LFW example](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html).

## 3. Video, open-set identification, and recent research

- CAFace clusters and combines features across images over time. With three frames, start with a simple agreement rule and compare it with the mean of the normalized embeddings. Consider learned aggregation once longer clips and validation data are available. [CAFace, NeurIPS 2022](https://arxiv.org/abs/2210.10864).
- SigID uses relationships among embeddings as an additional signal for open-set identification. Consider it if the gap between the top two scores fails to distinguish similar-looking people. [SigID, Neurocomputing volume 712, February 2027 issue, published online](https://www.sciencedirect.com/science/article/pii/S0925231226029590).
- Rank-1 Identity Consensus studies sensitivity to gallery size, examples per person, and image quality. The study measures agreement across independent models. The pilot’s three frames share an encoder and are correlated, so treat the session as one observation. [Rank-1 Identity Consensus, July 2026 preprint](https://arxiv.org/abs/2607.12903).
- Goldilocks Test Sets shows that even clear images can cause errors when subjects look alike or when exposure and appearance vary. Include these cases when suitable examples are available. [Goldilocks Test Sets, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Goldilocks_Test_Sets_for_Face_Verification_CVPR_2026_paper.pdf).
- Manufactured Matches reports that restoring a blurry probe with guidance from the gallery candidate can increase false matches. The pilot requests a new capture when the probe lacks detail and keeps the probe independent of the gallery. [Manufactured Matches, December 2026 preprint](https://arxiv.org/abs/2612.01644).

NIST FRTE defines FPIR and FNIR and reports FNIR at FPIR 0.003 for each dataset and algorithm. NIST FIVE provides a reference for designing video evaluations. Agreement across frames measures recognition consistency. Presentation attack detection requires a separate test. [NIST FRTE 1:N](https://pages.nist.gov/frvt/html/frvt1N.html), [NIST FIVE](https://pages.nist.gov/frvt/html/frte_five.html), [NIST FATE PAD](https://pages.nist.gov/frvt/html/frvt_pad.html).

## 4. Checkpoint selection and release criteria

- **Detector.** Use the RetinaFace ResNet-50 architecture with `Resnet50_Final.pth` as the reference artifact. Verify the weight and training-data terms separately from the code license. [PyTorch RetinaFace](https://github.com/biubug6/Pytorch_Retinaface).
- **Encoder.** Use iResNet-100 trained with ArcFace loss on MS1MV3. The authors identify the R100 / MS1MV3 / ArcFace combination explicitly. Other R100 configurations can use a different training loss, as the Glint360K configuration illustrates. [MS1MV3 R100 configuration](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/configs/ms1mv3_r100.py), [official R100 / MS1MV3 / ArcFace entry](https://github.com/deepinsight/insightface/blob/master/challenges/mfr/README.md), [Glint360K R100 configuration](https://github.com/deepinsight/insightface/blob/master/recognition/arcface_torch/configs/glint360k_r100.py).
- InsightFace publishes its code under MIT and restricts the weights covered by its model policy to non-commercial research. The model zoo lists `buffalo_l` with ResNet50 and `antelopev2` with ResNet100@Glint360K. Record provenance for the selected checkpoint itself. [InsightFace licensing policy](https://github.com/deepinsight/insightface#license), [model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo).
- The reference filenames and configurations define the target stack. Production artifacts still need an approved source, a pinned revision and SHA-256, and clearance for use and redistribution. Until then, use random weights for shape checks and synthetic data for API tests. Before evaluating real people, obtain rights for the intended use or train on authorized data. Surface any model-loading failure explicitly.
- See the [GPU stack and runtime requirements](gpu.md), [storage design](storage.md), and [evaluation plan](validation.md). The final choice depends on measured results from the product’s data and hardware.
