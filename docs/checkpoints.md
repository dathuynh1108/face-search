# Checkpoints, training data and reproducibility

The pilot loads a RetinaFace detector and a separate identity encoder. Both use FP32 inference on the selected GPU. The detector supplies the bounding box, confidence and five landmarks. The encoder sees only the aligned face. Adding a profile changes the gallery and leaves the network weights unchanged.

## Default research pair

| Component | Source | Local file and SHA-256 |
| --- | --- | --- |
| RetinaFace ResNet-50 | [Open Model Zoo manifest](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/public/retinaface-resnet50-pytorch/model.yml) and [checkpoint notice](../backend/NOTICE-networks.md) | `Resnet50_Final.pth` · `6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d` |
| ArcFace iResNet-100 | [Pinned AIRI mirror](https://huggingface.co/AIRI-Institute/HairFastGAN/blob/47855f8ea72b02294649385211a1ae1fd7dcb58e/pretrained_models/ArcFace/backbone_r100.pth) and [SHOW mirror naming MS1MV3 R100](https://huggingface.co/camenduru/show/blob/064a379f415f674051145ec4862f54bd6a65073f/models/arcface/ms1mv3_arcface_r100_fp16.pth) | `arcface.pth` · `a566a62357f0c55b679d9ff2f022a294486568be0c00665d39029d0e46a8109b` |

The publisher's original archive returned HTTP 403 during preparation. The AIRI file matches the SHA-256 published by the SHOW mirror and loads strictly against the iResNet-100 architecture. Its training-set attribution comes from the mirror. We could not compare the file against the original archive. The mirror's filename includes “fp16”. The service casts parameters and runs both networks in FP32.

[InsightFace publishes ArcFace training recipes and dataset references](https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch), including MS1MV2, MS1MV3 and Glint360K. Availability and download permissions vary. Its [license](https://github.com/deepinsight/insightface#license) grants MIT terms for the code and limits the covered data and pretrained weights to non-commercial research. An unpaid pilot alone does not establish permitted use. Fine-tuning does not automatically change the terms. No training corpus is needed to run this experiment.

Run the [preparation command](running-cuda.md) explicitly. It downloads into a temporary directory, checks byte counts and SHA-256 digests and publishes a manifest for `retina-r50-arc-ir100-v1`. Startup rechecks both files against the pinned values, uses weights-only loading and validates tensor shapes and finiteness on batches of one and three. It never downloads on a request. Weights, policies, credentials and enrolled identities stay outside Git.

## Optional head pose model

`FACE_POSE=6drepnet-v1` adds the [6DRepNet author's checkpoint](https://github.com/thohemp/6DRepNet/blob/master/sixdrepnet/regressor.py) for the deployed RepVGG-B1g2 architecture. [6DRepNet_300W_LP_AFLW2000.pth](https://cloud.ovgu.de/s/Q67RnLDy6JKLRWm/download/6DRepNet_300W_LP_AFLW2000.pth) contains 157,315,191 bytes. Its SHA-256 is `9bdcd0e072df0d21e92288b40ea1d1b3cf7173c44728ab9c45c4d673f361e018`. The checkpoint loads strictly into the native FP32 network. See the [code notice](../backend/NOTICE-networks.md) and review rights for the weights and data separately before deployment. [Pose checks](recognition-protocols.md#head-pose) leave the identity encoder unchanged.

## Optional LVFace-B comparison

[LVFace-B](lvface.md) uses ByteDance's pretrained Glint360K Vision Transformer. Its 512 coordinates belong to a different feature space. Keep the model bundle, policy and database together when switching encoders. The [comparison](lvface.md#what-we-measured) includes two examples where the right person ranked first but the pilot withheld the name.

## Optional AuraFace comparison

[fal's AuraFace-v1 model card](https://huggingface.co/fal/AuraFace-v1) labels its encoder Apache-2.0. This is an independent evaluation option. It has a different feature space, provenance and pipeline ID. Review the whole system and training-data rights separately before deployment.

```sh
cd backend
FACE_ENCODER=auraface uv run --locked --group conversion python ../scripts/prepare_models.py \
  --device mps --output ../.local/aura
```

The [converter](../backend/face_search/convert_auraface.py) reads the publisher's [pinned ONNX export](https://huggingface.co/fal/AuraFace-v1/blob/af6d057c9b0ec4071d4c49c80e3539258798b609/glintr100.onnx), reconstructs the native iResNet layers and compares the GPU output against an offline ONNX Runtime CPU reference. That reference runs only during optional conversion. Neither the service nor the timed runs use CPU inference.

| Conversion check | Observed on MPS |
| --- | --- |
| Source SHA-256 | `a7933ea5330113b01c9b60351d8f4c33003f145d8470ac5f0e52ee2effe25c60` |
| Converted safetensors SHA-256 | `6f1c30986f9df1c2a7da3b439e8bdc7d407b40ca389746ebdefbc3bf4e604c3c` |
| Four parity inputs | Maximum absolute error 0.00000340, minimum cosine 0.9999999999967 |

To serve this option, use a separate database. As the migration owner, run the following once after migration 001 on a **new, unused** gallery and check that exactly one row changes.

```sql
UPDATE gallery SET pipeline_id = 'retina-r50-aura-ir100-v1'
WHERE id = 1 AND revision = 0 AND NOT EXISTS (SELECT 1 FROM people)
  AND NOT EXISTS (SELECT 1 FROM templates);
```

Set `FACE_ENCODER=auraface` for both the policy command and the native server. Point `FACE_MODELS` at the new bundle and `FACE_POLICY` at a separately evaluated policy. Re-enroll the test identities. The default Compose example selects ArcFace.

## Before adapting the model to an office

1. Establish a frozen baseline on separately approved enrollment and camera sessions. Include visitors outside the gallery, visually similar people, glasses, lighting changes and two-person frames. Two near-identical frames from one burst give little information about a second visit.
2. Compare a single reference with three to five varied reference photos per participant. Collect new sessions before considering training. Keep subjects disjoint across training, development, calibration and final evaluation. Keep each video burst in one split.
3. If a measured gap persists, train a separate candidate from an authorized initialization. Record dataset permissions, split hashes, seeds, optimizer, margin, checkpoint digest and hardware. Select on development data. Freeze the candidate before fitting thresholds.
4. Rebuild the gallery from approved references under a new pipeline ID. Evaluate both models against the same held-out protocol. Report false identification, false matches, misses, retries and uncertainty separately. Retain the original model, policy and gallery together for rollback. Follow the [validation plan](validation.md).
