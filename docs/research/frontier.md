# Choosing a face encoder for open-set identification

**Keep ArcFace iResNet-100 as the reference for the stricter 0.3% benchmark and test LVFace-B alongside it on separate camera visits.** LVFace-B identifies more people at the [proposed pilot target](../validation.md) of 1% on the published BLUFR splits. At 0.3%, the result reverses because it withholds many more names on three splits. A larger transformer is a lower priority than understanding which captures lead to those misses.

## Where the two checkpoints disagree

The first [paired evaluation on MPS](../lfw-1n.md) used RetinaFace R50, the same five landmarks and 112 × 112 crops for both encoders. Each encoder added the raw descriptors of a face and its reflection before normalizing once. The [checkpoint records](../checkpoints.md) identify LVFace-B as trained on Glint360K. The MS1MV3 attribution for ArcFace comes from a mirror. Training data, loss and backbone all vary between these checkpoints.

Each split enrolled 1,000 people with one photo each. **FPIR** counts the fraction of searches by people outside the gallery that return any name. **Rank-1 DIR** counts the fraction of searches by enrolled people that return the correct name. The table sums the [ten trials](../results/blufr-1n-mps.json) across 43,506 enrolled and 43,577 outside searches. Each DIR is the unweighted mean of ten split rates. Splits reuse images.

| FPIR limit | Encoder | Correct names | Wrong names on enrolled people | No name on enrolled people | Names on outsiders | Rank-1 DIR |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1% | ArcFace | 43,358 | 24 | 124 | 431 | 99.657% |
| 1% | LVFace-B | 43,411 | 24 | 71 | 431 | 99.780% |
| 0.3% | ArcFace | 43,258 | 24 | 224 | 125 | 99.425% |
| 0.3% | LVFace-B | 42,424 | 24 | 1,058 | 125 | 97.537% |

At 0.3%, the median paired difference in DIR was **+0.24 percentage points** for LVFace-B. Its losses of 8.81, 5.86 and 6.54 points in splits 4, 6 and 8 pulled the mean difference to **−1.89 points**. LVFace-B withheld 834 more names overall. Both models returned 24 wrong names on enrolled people, possibly on different probes.

The [benchmark](../../backend/face_search/benchmark_blufr.py) sets a cutoff from each split's outside scores and requires a unique winner. In split 4, 0.3% of 4,203 outside searches allowed at most 12 false names. In a separate comparison with a fixed 0.45 cutoff and 0.08 lead, one outside label accounted for 13 of 22 LVFace-B errors in that split. Repeated high scores from a single visitor can force the cutoff up for everyone. The counts alone cannot explain the visual cause.

The [RTX 4090 replication](../lfw-1n.md#rtx-4090-replication) returned 42,425 correct LVFace-B names at the tighter point, one more than MPS. The ArcFace count was unchanged. The two runs use the same splits.

## What the training studies isolate

[Deng et al., ArcFace](https://arxiv.org/abs/1801.07698) add an angular margin during training. [Kim et al., AdaFace](https://arxiv.org/abs/2204.00964) adapt the margin using feature magnitude as a quality estimate. [You et al., LVFace, ICCV 2025, Tables 2–4](https://openaccess.thecvf.com/content/ICCV2025/papers/You_LVFace_Progressive_Cluster_Optimization_for_Large_Vision_Models_in_Face_ICCV_2025_paper.pdf#page=8) train a transformer in stages, first sampling negative classes, then stabilizing class centers and finally using all negative classes to refine the boundaries. These training margins serve a different purpose from the lead over the runner-up required at search time.

The authors report the following **IJB-C 1:1 template verification** results for models trained on Glint360K. TAR measures genuine pairs accepted at a specified false accept rate (FAR) on nonmatching pairs. The operation counts refer to one 112 × 112 input.

| Training method | Backbone | GFLOPs | TAR at FAR 10⁻⁵ | TAR at FAR 10⁻⁴ |
| --- | --- | ---: | ---: | ---: |
| ArcFace | R100 | 12.1 | 95.38% | 96.89% |
| AdaFace | R100 | 12.1 | 96.24% | 97.19% |
| LVFace-S | ViT-S | 5.7 | 96.52% | 97.31% |
| LVFace-B | ViT-B | 11.4 | 97.00% | 97.70% |
| LVFace-L | ViT-L | 25.3 | 97.02% | 97.66% |

Table 4 isolates the training schedule. Holding ViT-B, Glint360K and CosFace loss fixed, progressive cluster optimization raised TAR at FAR 10⁻⁵ from 96.15% to 97.00%. Increasing model size from B to L gained only 0.02 points at that operating point and lost 0.04 at 10⁻⁴. If compute is the constraint, measure LVFace-S on the target device. Operation counts alone cannot predict latency for two views.

A recent CNN alternative addresses noisy images directly. [Belabbaci, Wani and Terhörst, DQM-Face, ECCV 2026, Table 2](https://arxiv.org/pdf/2609.02644#page=11) combine feature magnitude with learned attention to adjust how training pulls same-person features together and separates competing identities. Their iResNet-100 trained on MS1MV2 with α = 0.4 reached 94.83% TAR at FAR 10⁻⁵ on IJB-C. The different training set prevents a controlled comparison with the table. Test this approach if errors concentrate on usable but degraded crops. Stored unit vectors have already lost the original feature magnitude.

## What a harder test should reveal

**Native low resolution.** In our [one-photo SurvFace experiment](../qmul.md), LVFace-B returned 74 correct names against 38 for ArcFace with the same 0.45 cutoff and 0.08 lead. It also returned 128 names on 2,320 outside searches against 58 for ArcFace. Comparing correct counts alone would hide this change in risk. All these crops were below the service’s 96-pixel capture rule. Measure the cost of asking someone to move closer before considering a new encoder.

The [full SurvFace run](../qmul.md#rtx-4090-results-on-all-242453-identification-images) is another warning. Near 1% FPIR, LVFace-B placed a passing mate in the first 20 for just 0.343% of known probes. The [challenge’s historical CentreFace baseline](https://qmul-survface.github.io/benchmark.html) reports 3.1% under its own training and preprocessing. Resizing the supplied test boxes and applying off-the-shelf encoders is a weak baseline for surveillance. There is no basis here to claim state-of-the-art surveillance recognition.

In [TinyFace closed-set retrieval](../qmul.md#retrieval-against-a-large-gallery), LVFace-B retained an 18.66-point rank-1 advantage after removing byte-identical query copies. It still missed 2,146 of 3,579 first choices. The difference between this test and the open-set result matters for the interface. A ranked list may help an operator, while suggesting one name requires evidence on outsiders.

The [Manufactured Matches preprint](https://arxiv.org/abs/2612.01644) reports that restoring a low-resolution query with the top candidate’s high-resolution portrait can inflate false alarms in controlled experiments. The authors did not observe the same effect on TinyFace with low-resolution gallery photographs. For an entrance camera, a candidate portrait should never influence the query pixels used to confirm that candidate.

**Changes in appearance and look-alikes.** [Wu et al., Goldilocks Test Sets, CVPR 2026, Table 2](https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Goldilocks_Test_Sets_for_Face_Verification_CVPR_2026_paper.pdf#page=7) report 99.82% pair accuracy on LFW for ArcFace R100 trained on Glint360K. The same model scored 95.68% on Hadrian (facial hair), 84.12% on Eclipse (exposure) and 84.67% on ND-Twins. In a gallery, vary whether a similar-looking person is enrolled. Measure both the lead when the correct person is present and false names when that person is absent.

**Open-set search at a specified rank.** [Su et al., Open-Set Biometrics, ECCV 2024, Section 4 and Table 3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/07925.pdf#page=10) trained on WebFace4M with batches containing people absent from the simulated gallery. On IJB-S surveillance-to-booking, their training losses reduced AdaFace's false negative identification rate from 45.98% to 43.48% at 0.1% FPIR. The paper allows the mate within rank 20. A service that displays one name must score a second-place mate as a miss even when it clears the cutoff.

**Short tracks and long templates.** [Kim et al., CAFace, NeurIPS 2022, Figure 1 and Table 4](https://proceedings.neurips.cc/paper_files/paper/2022/file/ea35a58ee3da13c01a69df2a819386b3-Paper-Conference.pdf#page=9) fixed an ArcFace iResNet-101 trained on WebFace4M. Clustering features and learning cluster weights improved IJB-S surveillance-to-single rank 1 from 69.26% with averaging to 71.61%. Probes averaged 7,114 images. The [live tracker](../../backend/face_search/live.py) checks three consecutive observations individually. If these frames were pooled, a single bad association could contaminate the descriptor. The [offline template code](../../backend/face_search/vision.py) already knows which frames belong together. It averages detection-weighted descriptors within each medium before summing across media.

**Quality filtering and coverage.** [Tu et al., TransFIRA+, November 2026 preprint, Table I](https://arxiv.org/html/2611.23442v1#S3.T1) predict recognizability from similarity to the correct and nearest competing class centers. For ArcFace trained on WebFace, BRIAR 3.1 verification TAR at a false match rate of 10⁻⁶ was 8.46% with uniform averaging, 26.92% with weighting, 57.03% with filtering and 59.84% with both. The gain from filtering depends on having usable frames left. In the [seven-person still-image trial](../lfw-1n.md), LVFace-B at 0.379 correctly named 98 of 101 usable known probes, but only 98 of 318 attempts passed capture checks and returned a correct name. That gap measures the effect of applying camera checks to LFW stills. Real visitors can reposition and try again.

**Very small faces.** [Apartsin and Aperstein, December 2026 preprint](https://arxiv.org/abs/2612.01644v2) found that restoring a low-resolution probe using the top candidate’s portrait could introduce that candidate’s features into the probe. False alarms rose with high-resolution references at a frozen cutoff. They did not observe the same effect with the low-resolution gallery on TinyFace. For a cooperative camera, request a closer capture and keep the original probe as the evidence for matching.

## A paired camera experiment

1. **Separate visits and identities.** Build disjoint calibration and evaluation groups with consenting participants. Within each group, enroll on one visit and query on another. Include repeat visits by non-enrolled people. Keep the same galleries, captures and exact search for each method. Vary gallery size and reference count separately because the [matcher](../../backend/face_search/matching.py) takes the best photo per person.
2. **Change one decision at a time.** Compare the current rule requiring one leader to clear the cutoff and lead on every frame against a normalized mean of the same three unit vectors. Preserve track resets and pairwise consistency checks. Then test weighting and filtering separately. Keep a fixed observation window and count tracks that never produce a usable template. [Wani et al., July 2026 preprint](https://arxiv.org/abs/2607.22752) explain how changing the retained population and refitting cutoffs can distort quality comparisons.
3. **Freeze the policy and measure each visit.** Select each configuration's cutoff and lead on calibration data alone. Report per-attempt FPIR with counts, rank-1 DIR, wrong names, acquisition failures, retries and time to first correct name. Separately measure the fraction of outside visits with any false name, even if later frames correct it. For paired differences, resample people with all their visits together. Keep overlapping windows out of the independent sample count.

With no observed false names, resampling alone always returns zero errors. For a separate check using one prespecified visit per independent outside visitor, the exact one-sided 95% upper bound after zero errors in `n` trials is `1 − 0.05^(1/n)`. It first falls below 0.3% at 998 visitors. This calculation assumes a fixed policy and independent trials with the same error probability. It covers neither repeated visits nor future gallery changes. See the [validation plan](../validation.md).
