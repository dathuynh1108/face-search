# Enrollment photo and webcam image quality

On the **Add photos** screen, users need to know which photo to replace and why. During a webcam search at the office entrance, the system needs frames with enough detail for reliable matching. Each task calls for different evidence. A sharp photo with glare over one eye, for example, can score highly for face detection while providing poor input for recognition.

## Published methods

| Method | How it works | What to evaluate |
| --- | --- | --- |
| [NIST FATE Quality](https://pages.nist.gov/frvt/html/frvt_quality.html) | Evaluates how well quality algorithms predict recognition errors across changes in pose, illumination, and resolution. Rejecting usable photos adds capture effort, while accepting poor photos increases matching errors. | Measure the recapture rate alongside changes in FNMR and FNIR. |
| [OFIQ](https://github.com/BSI-OFIQ/OFIQ-Project) | Provides a reference implementation of ISO/IEC 29794-5 for face image quality, with individual quality measures and an overall score. | Use it offline to analyze failures and refine feedback. Verify runtime support before adding any model to the MPS or CUDA inference path. |
| [MR-FIQA, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Ou_MR-FIQA_Face_Image_Quality_Assessment_with_Multi-Reference_Representations_from_Synthetic_ICCV_2025_paper.pdf) | Uses multiple synthetic references in the recognition feature space to estimate how useful an image is as pose, occlusion, and image quality vary. | Test cases where the image looks sharp but the embedding is unstable. Verify on real webcam footage because the model trains on synthetic data. |
| [ViTNT-FIQA, WACV Workshops 2026](https://openaccess.thecvf.com/content/WACV2026W/WVAQ/papers/Ozgur_ViTNT-FIQA_Training-Free_Face_Image_Quality_Assessment_with_Vision_Transformers_WACVW_2026_paper.pdf) | Estimates quality from the stability of image tokens across ViT blocks and from attention weights, without training a separate quality estimator. | Evaluate alongside a ViT encoder. Using it with iResNet-100 requires a separate network and adds inference cost. |

Table 3 of ViTNT-FIQA reports a partial area under the error-versus-rejection curve of 0.0226, compared with 0.0244 for SER-FIQ, with ArcFace on Adience at FMR 10⁻⁴ and rejection rates up to 25%. A lower value indicates less residual error over that range of rejection rates. Absolute webcam error rates and the best threshold for the webcam require a separate evaluation.

## Evaluation plan

1. Record failures in detection, landmark estimation, quality checks, and matching separately on an approved evaluation set. Treat the detector score as confidence that a face is present. Measure image quality and identity matching separately.
2. Compare four configurations on the same data. Use a baseline with no extra quality filter, the pilot's geometric and image quality checks, offline OFIQ, and one learned face image quality assessment (FIQA) method. Fix the thresholds on the calibration set. Report rejected enrollment photos separately from webcam searches with fewer than two usable frames. [Pilot pipeline](../pipeline.md).
3. For Verify, set the match threshold at the target FMR and plot FNMR at rejection rates of 0%, 5%, 10%, and 20%. For Identify, repeat the analysis using FNIR and report FPIR after filtering. Include the overall completion rate. A filter can lower the reported FNMR by excluding the hardest samples from the denominator.
4. Evaluate captures from the same and different sessions, subjects wearing glasses, head turns, and side lighting separately. Compare selecting the best frame, using all accepted frames, and combining frames with quality-based weights. When two candidates have similar scores, recapture a clearer image or switch to verification against a claimed identity. Keep recapture independent of gallery images so that candidate-guided restoration cannot bias the match score.

The pilot uses simple GPU measurements that support clear feedback when a photo or frame is rejected. Add a learned quality model only if it improves matching at the same recapture rate on both the Apple Silicon development machine and the NVIDIA target.
