# Open-set face identification on LFW

16–17 December 2026 · PyTorch 2.11 · FP32 on NVIDIA GeForce RTX 4090 and Apple M1 Pro

[BLUFR trial results](results/blufr-1n-mps.json) · [Calibration and held-out counts](results/lfw-1n-mps.json) · [Recognition protocols](recognition-protocols.md)

## RTX 4090 replication

We repeated all ten splits on an [RTX 4090 with CUDA 12.8](results/blufr-1n-rtx4090.json). The archive, XML split digest, batch size of 16 source images, checkpoint hashes and flip protocol match the first MPS run. The ranks below average the ten split rates. This is a repeat on the same images, so the two reports have the same statistical sample size.

| Measure | ArcFace iResNet-100 | LVFace-B |
| --- | ---: | ---: |
| Rank 1 before rejection | 99.836% | 99.811% |
| Rank-1 DIR at FPIR ≤ 1% | 99.657% ± 0.105 pp | 99.780% ± 0.067 pp |
| Rank-1 DIR at FPIR ≤ 0.3% | 99.425% ± 0.217 pp | 97.540% ± 3.589 pp |
| Correct names at the 0.3% point, pooled counts | 43,258 / 43,506 | 42,425 / 43,506 |
| False names on outsiders at that point | 125 / 43,577 | 125 / 43,577 |
| Rank-1 DIR at fixed 0.45 and lead 0.08 | 99.210% | 97.035% |
| Mean FPIR of that fixed policy | 0.201% | 0.243% |

The CUDA run took 108.52 s for shared work, 16.41 s for the CNN and 22.49 s for the ViT across all 13,231 distinct JPEGs. These cumulative times cover different stages of the same extraction pass. At the tighter point the ViT returned one more correct name than in the MPS run. With fixed settings it returned six fewer. The conclusion about relative performance at 0.3% and 1% was unchanged. See the [CUDA threshold run](results/lfw-1n-rtx4090.json) for the separate split by identity and [synchronized latency study](capture.md) for per-call costs.

## Results on the ten BLUFR splits

The following tables show the original Apple M1 Pro run.

**ArcFace was more consistent at the tighter false positive target.** With 1,000 enrolled people and no cutoff the two models differed by only 0.026 percentage points. At a 1% false positive budget LVFace-B led in all ten splits. At 0.3% it led in seven, but its three weaker splits pulled the mean below ArcFace. The operating point matters more than the raw cosine scale.

| Mean over ten splits | ArcFace iResNet-100 | LVFace-B |
| --- | ---: | ---: |
| Rank 1 before thresholding | 99.836% | 99.811% |
| Rank-1 DIR at FPIR ≤ 1% | 99.657% ± 0.105 pp | 99.780% ± 0.067 pp |
| BLUFR mean minus one standard deviation at 1% | 99.552% | 99.713% |
| Rank-1 DIR at FPIR ≤ 0.3% | 99.425% ± 0.217 pp | 97.537% ± 3.594 pp |
| Mate below threshold at FPIR ≤ 0.3% | 0.547% | 2.430% |
| Actual mean FPIR at that point | 0.287% | 0.287% |
| Range of per-split cutoffs at 0.3% | 0.404–0.448 | 0.227–0.527 |
| Correct names using the baseline 0.45 cutoff and 0.08 lead | 99.210% | 97.048% |
| Mean FPIR using the baseline settings | 0.201% | 0.243% |

Each split uses a separate threshold for each ROC point. The margin rule applies only to the fixed policy comparisons. At 0.3%, each split allows just 12 to 14 outside hits. Repeated images of one outside identity can use that entire budget. Under the baseline settings, the largest group of LVFace-B false names associated with a single outside label accounted for 13 of 22 errors in split 4, 13 of 19 in split 6 and 6 of 13 in split 8. Those splits exceeded the target. To meet it, the score-only cutoffs rose to 0.527, 0.496 and 0.505. Corresponding correct identification rates fell to 90.95%, 93.74% and 92.56%. The scores show concentration of errors. They do not establish their visual cause.

Across the 43,577 outside searches, the fixed 0.45 and 0.08 policy returned 87 false names for ArcFace and 104 for LVFace-B. Applying the smaller-gallery LVFace-B trial cutoff of 0.379 to these same searches increased the count to 108 for LVFace-B. Applying that number to ArcFace raised its count to 321. Preserve separate policies by encoder and gallery size.

All 13,231 distinct JPEGs yielded an aligned embedding for both networks. With batches of up to 16 source images and two views per face, shared decoding, detection, alignment, checks and pose took 753.4 seconds. Encoding and copying results back to the host took 226.1 seconds for ArcFace and 260.3 seconds for LVFace-B. The totals include the first inference batches and exclude loading checkpoints, writing feature blocks and scoring galleries. They measure batch throughput on this Mac. They do not predict single-frame camera latency. The [RTX 4090 study](capture.md) measures a separate capture and decision path.

## What changes in a seven-person gallery

The [RTX 4090 replication](calibration-evidence.md#did-cuda-reproduce-the-calibration) recovered the same 0.379 and 0.539 fixed-margin settings on the original split. The tables in this section report the first MPS run.

Both encoders put the correct person first on more than 99.6% of the 1,585 aligned queries from enrolled people. LVFace-B won one more search before thresholding. With the same 0.45 cosine cutoff it accepted 23 fewer correct names. Its median genuine cosine was 0.612, compared with 0.750 for ArcFace. The larger number alone does not tell us how well an encoder separates people.

| Encoder | Cosine | Rank-1 correct names | Outside false names | Three-still correct names |
| --- | ---: | ---: | ---: | ---: |
| ArcFace, baseline | 0.450 | 1,567 / 1,585 (98.86%) | 0 / 2,033 | 298 / 301 |
| LVFace-B, baseline | 0.450 | 1,544 / 1,585 (97.41%) | 0 / 2,033 | 288 / 301 |
| LVFace-B, camera trial | 0.379 | 1,565 / 1,585 (98.74%) | 0 / 2,033 | 294 / 301 |
| LVFace-B, aligned fit | 0.241 | 1,575 / 1,585 (99.37%) | 0 / 2,033 | 295 / 301 |

Each row requires a 0.08 lead. None of these settings assigned a wrong name to a known person in this experiment. The additional three-still check covered 145 outside groups. All four settings gave zero false names, but the upper 95% Wilson bound is 2.58%. At the 0.379 setting, 117 of those 145 groups triggered a retry in the matcher. Counting only completed matches would hide this limitation. The offline results at 0.450 and 0.379 also agreed with the service's [Identify implementation](../backend/face_search/matching.py) on the three-still groups.

### Choosing the LVFace-B trial cutoff

The identity split assigned 2,875 people to calibration and 2,872 to evaluation. With camera checks enabled, 174 of 841 prospective calibration references passed. We formed 24 complete galleries with 168 people. Of the queries, 100 of 316 known and 466 of 2,034 outside attempts passed the checks. This left a budget of one outside error at the 0.3% empirical target.

| LVFace-B cosine cutoff | Correct known names | Missed known names | Outside false names |
| ---: | ---: | ---: | ---: |
| 0.241 | 100 | 0 | 0 |
| 0.350 | 100 | 0 | 0 |
| 0.378 | 100 | 0 | 0 |
| **0.379** | **100** | **0** | **0** |
| 0.380 | 99 | 1 | 0 |
| 0.400 | 99 | 1 | 0 |
| 0.450 | 98 | 2 | 0 |

At a fixed lead of 0.08, the lowest genuine winner scored 0.379045 and the highest outside score that cleared the lead requirement was 0.175179. All grid values from 0.176 through 0.379 produced identical counts. The tie-break selected the highest of them. The next step of 0.001 cost one correct identification. The result depends on one difficult image. The table uses calibration searches only. The independent outcomes appear above and in the [complete trial counts](results/lfw-1n-mps.json).

The [experimental MPS policy](results/lvface-b-flip-seven-mps.json) covers seven people with one photo each for Identify. It preserves the 0.08 lead, 0.40 inter-frame minimum and three consecutive observations for live names. Search stays at 0.35 and Verify at 0.45. The profile uses LVFace-B flip with `FACE_POSE=6drepnet-v1`. The reports use `current` as the key for the original 0.45 comparison, independent of the policy selected at startup.

The fitted camera threshold for ArcFace, 0.539, transferred poorly. It reduced correct names on three stills from 298 to 286. Retain the existing 0.45 baseline for comparison. All these results are exploratory. Use separate visits from consenting participants and visitors outside the gallery to evaluate real webcam thresholds before enabling them for routine use.

## Camera checks and acquisition failures

On the 8,938-image subset, the first failure was a small face in 5,059 images and multiple faces in 1,774. Another 126 failed sharpness, roll, yaw or pitch. Only 1,979 passed all single-person Identify capture checks. This describes the size and composition of LFW photos. It is not a measured webcam rejection rate.

On the held-out side, 173 of 839 potential references passed enrollment. The complete groups used 168 of those people. Of 318 known searches, only 101 produced a usable query. ArcFace at 0.45 identified 99 of those. LVFace-B identified 97 at 0.45 and 98 at 0.379. That last figure is 97.03% of usable queries but only 30.82% of all attempts. Neither model produced a false name among the 442 usable outside queries out of 2,033 attempted. The upper 95% bound for 0/442 is 0.86%, above the target.

In the aligned seven-person evaluation only nine known probes reached 45° of absolute yaw. This sample cannot support a conclusion about side views. Lowering cosine cannot recover a frame rejected by pose checks.

## Threshold transfer to different gallery sizes

The following cutoffs were chosen separately on calibration subjects with a fixed lead of 0.08. Each row reports held-out searches with aligned faces. In the seven-person experiment, the guarded ArcFace alternative of 0.302 gave the same 1,576 correct names with one outside false name. The less conservative 0.287 produced three. All counts include one outside attempt per singleton identity.

| Gallery size | Encoder | Cutoff | Correct known searches | Wrong names on known searches | Outside false names | FPIR |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 7 | ArcFace | 0.287 | 1,576 / 1,585 | 0 | 3 / 2,033 | 0.148% |
| 7 | LVFace-B | 0.241 | 1,575 / 1,585 | 0 | 0 / 2,033 | 0.000% |
| 100 | ArcFace | 0.387 | 1,503 / 1,515 | 1 | 2 / 2,033 | 0.098% |
| 100 | LVFace-B | 0.241 | 1,505 / 1,515 | 1 | 1 / 2,033 | 0.049% |
| 500 | ArcFace | 0.403 | 927 / 937 | 1 | 2 / 2,033 | 0.098% |
| 500 | LVFace-B | 0.241 | 929 / 937 | 1 | 2 / 2,033 | 0.098% |

For 500 people both point estimates were under 0.3%, but the upper 95% Wilson bound was 0.358%. On calibration the guarded rule raised the cutoff to 0.752 for ArcFace and 0.510 for LVFace-B. Held-out correct counts fell to 452 and 854 respectively. The small number of observations in the tail makes tight risk budgets unstable. The repeated 0.241 value reflects the overlapping calibration galleries. These runs do not establish a universal cutoff.

## Experimental design

This local evaluation uses [Labeled Faces in the Wild](https://people.cs.umass.edu/~elm/papers/lfw.pdf). The [BLUFR protocol](https://liaosc.wordpress.com/wp-content/uploads/2019/01/liao-ijcb14-blufr.pdf) provides ten published open-set identification splits. A separate experiment uses disjoint identities to estimate thresholds for smaller galleries. We use the [NIST FRTE 1:N](https://pages.nist.gov/frvt/html/frvt1N.html) false positive identification target of 0.003 as a reference. NIST did not run this evaluation. Its image collections, scale and submission protocol differ.

The two systems share RetinaFace R50, five-point alignment, and 6DRepNet. Both use the same decoded images, 112 × 112 RGB crops, original and reflected views, FP32 raw-feature addition and one L2 normalization. ArcFace uses iResNet-100 and LVFace-B uses a Vision Transformer trained on Glint360K. The networks have different training histories. Their scores alone cannot isolate the effect of changing the architecture. The pretrained models may have seen some LFW identities or photos during training.

The extraction step evaluates two conditions on identical inputs.

- **Aligned faces.** On a multi-face image, use the detected box closest to the center of the LFW image among the first six boxes after suppression. Retain alignable faces even if a webcam check would reject them. This is a dataset-specific selection rule. It can occasionally select a bystander. It never runs in the service.
- **Camera checks.** Apply the pilot's single-person capture rules on the original 250 × 250 image. The enrollment yaw and pitch limits are 35° and 25°. The Identify limits are 45° and 30°. The [other quality checks](pipeline.md) remain active. The capture analysis separates acquisition failures from recognition errors. A live camera can track several faces and requires three consecutive observations for a name.

### Metrics

- **Rank 1** measures how often a known person's highest scoring candidate is correct before applying a cutoff.
- **FPIR** is the fraction of searches by people outside the gallery that produce a name. Each search counts once, regardless of gallery size.
- **Rank-1 DIR** is the fraction of known searches that return the correct name after thresholding. Its complement counts both abstentions and wrong names. A wrong name on a known search is also reported separately.
- **Mate below threshold** measures how often the correct person's score falls below the cutoff regardless of rank. This is distinct from a rank-1 miss when another candidate wins.

### Published splits

Each [OpenBR split](https://github.com/biometrics/openbr/tree/e226f0698603c968c8ac36a40fd46e499157995c/data/LFW/sigset/BLUFR) has 1,000 identities and one gallery photo per person. The ten splits contain 43,506 known and 43,577 outside searches in total. Splits reuse photos. Report the unweighted mean and sample standard deviation across splits. The source archive contains 13,233 files. Two byte-identical copies reuse their feature rows while retaining their original benchmark labels. No split has a byte-identical image on both sides.

For each split and each network, sort the highest non-mated scores and choose the lowest FP32 cutoff that keeps the observed FPIR at or below the stated target. Scores at the boundary stay together. These are descriptive points on a benchmark curve. They use the split's own negative scores and must never become live thresholds. The report includes the BLUFR mean minus standard deviation at 1% and a second operating point at 0.3%. The comparison with the existing baseline uses a fixed cosine of 0.45 and a lead of 0.08.

### Threshold selection with separate identities

After removing the duplicate JPEGs for this experiment, 5,747 identities remain. Sort images by SHA-256 and keep up to four per identity, for 8,938 images. Sort subjects by the SHA-256 of `lfw-v1/` and the subject label. Within each stratum of one, two, three or four images, alternate identities between calibration and evaluation. No identity crosses the boundary. The split controls duplication in the evaluation data only.

The first image is the only enrollment attempt. Use the remaining images as separate known searches. Take the first complete groups of 7, 100 or 500 eligible identities in hash order. Each singleton is an outside probe, assigned to one group in round-robin order. The smaller galleries pool counts across groups. Rank and error rates use only usable queries. The JSON also reports attempt totals, rejected enrollments and missed identifications including acquisition failures.

On the calibration side, test cosine thresholds from 0 through 1 in increments of 0.001. Accept a unique leader whose score and lead meet the inclusive cutoffs. Maximize correct identifications under an empirical FPIR budget of 0.003. Break ties by fewer outside false positives, fewer wrong names on known probes, a higher score cutoff and then a smaller lead requirement. Freeze each selected pair before evaluating the other identities.

| Setting | Selection rule |
| --- | --- |
| Current | Fixed 0.45 cosine and 0.08 lead |
| Score only | Tune cosine with no minimum lead beyond a unique winner |
| Fixed margin | Tune cosine with the existing 0.08 lead |
| Joint | Tune both parameters with leads from 0 through 0.12 in steps of 0.02 |
| Guarded | Keep the 0.08 lead and require the upper 95% Wilson bound on calibration FPIR to stay within budget when the sample permits it |

The reported Wilson intervals treat each outside identity as one query. Shared galleries and possible dataset bias limit their interpretation. A favorable point estimate alone does not establish the operational error rate. An additional seven-person check groups three different stills of one identity, retains the 0.40 pairwise consistency rule and requires the same leader on every image. This stress test cannot measure temporal tracking or replace evaluation with separate webcam sessions.

## Reproduction

Run from the repository root with the [locked environment](../backend/README.md#checks). Use the provisioned [checkpoint bundles](checkpoints.md) for ArcFace and LVFace-B. The ViT directory must also contain the pinned 6DRepNet and RetinaFace files. Choose a private output directory. The feature blocks contain biometric vectors. Do not publish them, the downloaded images or the label lists. Only the aggregate JSON reports belong in documentation.

```sh
set -eu
umask 077
export PYTORCH_ENABLE_MPS_FALLBACK=0
root="$PWD/.local/bench-lfw"
cnn="$PWD/.local/options/arcface-flip/models"
vit="$PWD/.local/options/lvface-b-flip-pose/models"
device=mps
mkdir -p "$root/blufr"
curl -fsSL https://ndownloader.figshare.com/files/5976018 -o "$root/lfw.tgz"
revision=e226f0698603c968c8ac36a40fd46e499157995c
base="https://raw.githubusercontent.com/biometrics/openbr/$revision/data/LFW/sigset/BLUFR"
for i in 1 2 3 4 5 6 7 8 9 10
do
  for role in gallery probe
  do
    file="$role$i.xml"
    curl -fsSL "$base/split$i/$file" -o "$root/blufr/$file"
  done
done
cd backend
set -- --archive "$root/lfw.tgz" --cnn "$cnn" --vit "$vit" --device "$device" --batch 16
uv run --locked python -m face_search.lfw_extract "$@" --output "$root/paired"
uv run --locked python -m face_search.benchmark_lfw --device "$device" \
  --features "$root/paired" --output "$root/lfw-1n.json"
uv run --locked python -m face_search.lfw_extract "$@" --remainder --output "$root/remainder"
uv run --locked python -m face_search.benchmark_blufr --device "$device" \
  --archive "$root/lfw.tgz" --splits "$root/blufr" --primary "$root/paired" \
  --extra "$root/remainder" --output "$root/blufr-1n.json"
```

The extractor verifies the [archive checksum published by scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py) and loads the models with pinned SHA-256 digests. The BLUFR reader verifies a digest of all twenty XML files before parsing. Extraction can resume at completed blocks. Use a fresh directory when changing the code or hardware. Both report writers refuse to overwrite a previous file. Use `cuda:0` with the CUDA environment and a separate output directory for an NVIDIA run.
