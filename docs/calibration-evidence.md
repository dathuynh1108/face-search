# Evidence for identification and verification thresholds

**The 0.379 cutoff is an experimental candidate for seven people with one reference each.** The [MPS policy](results/lvface-b-flip-seven-mps.json) pairs LVFace-B flip and pose filtering with a 0.08 lead and 0.40 frame consistency. The fit used single photographs. Neither live encounter risk nor Verify accuracy at 0.45 has been measured by these experiments.

## What the saved results establish

The [LFW experiment](../backend/face_search/benchmark_lfw.py) separates 2,875 calibration and 2,872 held-out labels after [exact JPEG deduplication](../backend/face_search/lfw_extract.py). The split controls label overlap within this experiment. Near duplicates, capture occasions and overlap with pretraining remain unresolved. The aligned and gated runs reuse people. The three-still check regroups held-out people with four images as known and three as outside. These rows cannot be pooled.

At a fixed 0.08 lead, the sweep tests 1,001 cosine cutoffs. The joint sweep tests 7,007 combinations. The empirical 0.3% budget allows one false name among 466 usable calibration outsiders, or six among 2,034 aligned outsiders. The [reported plateau](lfw-1n.md#choosing-the-lvface-b-trial-cutoff) spans 204 grid values from 0.176 through 0.379. Each gives 100 correct and zero outside errors on gated calibration images. A tie-break selects the highest cutoff. The data provide no evidence that 0.379 is uniquely optimal.

| Held-out LVFace-B at 0.379 | Correct known / usable | False names / usable outsiders | Wilson upper, two-sided 95% | Exact upper, one-sided 95% |
| --- | ---: | ---: | ---: | ---: |
| Single still with capture checks | 98 / 101 | 0 / 442 | 0.8616% | 0.6755% |
| Aligned still | 1,565 / 1,585 | 0 / 2,033 | 0.1886% | 0.1472% |
| Three aligned stills | 294 / 301 | 0 / 145 | 2.5809% | 2.0448% |

The [aggregate counts](results/lfw-1n-mps.json) include 173 successful enrollments from 839 candidates, of whom 168 formed 24 complete gated galleries. Across **all** gated attempts, 98/318 known searches succeeded and 0/2,033 outside searches returned a name. Acquisition excluded 217 known and 1,591 outside attempts. Lowering the cutoff from 0.45 recovered one gated success and 21 aligned successes. The table treats each outside subject as independent for illustration. Shared galleries and selection after comparing multiple results limit inference. The 500-person aligned run used just one held-out gallery. Both fixed-margin fits produced 2/2,033 false names there, an observed 0.0984% with a one-sided upper bound of 0.3094%.

## Did CUDA reproduce the calibration?

The [RTX 4090 rerun](results/lfw-1n-rtx4090.json) used PyTorch 2.11.0+cu128 and the same fixed split. It recovered all 1,979 usable Identify crops in the 8,938-image study. With a 0.08 lead the sweep again selected 0.379 for LVFace-B and 0.539 for ArcFace. The two runtimes agreed on the gated held-out counts, including 98/101 correct and 0/442 outside errors for LVFace-B at 0.379. Repeating the same subjects on a GPU adds no independent visitors.

The baseline LVFace-B score of 0.45 returned 1,543 correct names on the aligned seven-person CUDA evaluation versus 1,544 on MPS. For groups of three aligned stills the counts were 287 and 288. Even small differences around a frozen cutoff matter. Compare the [separate input-pixel control](qmul.md#checking-the-input-pixels) before attributing differences to an inference kernel.

## How do the camera rules change the outcome?

The [full capture experiment](capture.md) uses original LFW inputs, three stills per query, the actual matcher and enrollment checks. It retained 63 of 305 potential enrollees. With LVFace-B, 50 of 63 known attempts required a retry and only eight of 145 outside attempts reached a completed decision. The 0.379 and 0.450 cutoffs gave the same outcome counts. Those stills reuse the same evaluation labels as the earlier experiment. The [native low-resolution study](qmul.md) shows how the same threshold and margin can fail after the acquisition gates are removed.

## Why BLUFR gives a different answer

The [ten published splits](lfw-1n.md#published-splits) reuse LFW. Counting XML labels and file paths across splits gives 43,577 outside searches from 11,602 paths and 5,407 labels. Each split has 3,249 outside labels. Across splits, 1,338 labels occur both in a gallery and as outsiders. One label contributes 2,645 of 43,506 known searches. A split standard deviation describes variation across overlapping trials. It cannot establish a confidence interval for new people.

The [scorer](../backend/face_search/benchmark_blufr.py) sets each curve cutoff just above the first disallowed outside score on that same split. Both encoders used all 125 allowed false names at 0.3% (12–14 per split) and 431 at 1% (40–48). This estimates [rank-1 detection and identification](https://liaosc.wordpress.com/wp-content/uploads/2019/01/liao-ijcb14-blufr.pdf) at a chosen empirical risk. A frozen policy answers a separate question.

| Frozen cosine and 0.08 lead | Outside errors / 43,577 | Pooled FPIR | Mean split FPIR | Splits above 0.3% |
| --- | ---: | ---: | ---: | ---: |
| ArcFace 0.450 | 87 | 0.1996% | 0.2012% | 0 / 10 |
| LVFace-B 0.450 | 104 | 0.2387% | 0.2433% | 3 / 10 |
| LVFace-B 0.379 | 108 | 0.2478% | 0.2530% | 3 / 10 |

The [per-split results](results/blufr-1n-mps.json) weight each split equally in the mean and each search equally in the pooled rate. The last row is a transfer check outside the seven-person policy scope. The 0.3% [1:N benchmark](https://pages.nist.gov/frvt/html/frvt1N.html) and the [pilot's proposed 1% target](validation.md#2-fix-the-operating-point-before-testing) answer different risk requirements.

## Exact error budgets

For a frozen rule and independent trials with common error probability, require the [exact binomial upper limit](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) to be at most the chosen limit `p`. Put the full 0.05 tail on one side. Equivalently, accept at most the largest count `k` with `P(Binomial(n, p) ≤ k) ≤ 0.05`. With zero errors the upper limit is `1 − 0.05^(1/n)`.

| Limit and unit | Minimum independent units with 0 errors | With 1 error | With 2 errors |
| --- | ---: | ---: | ---: |
| 1% per outside encounter | 299 | 473 | 628 |
| 0.3% per outside encounter | 998 | 1,580 | 2,097 |
| 0.1% per completed impostor claim | 2,995 | 4,742 | 6,294 |

These are minimum evidence counts. At a true rate of 0.1%, only 36.8% of 1,000 independent encounters would yield the zero errors required for the 0.3% check. Plan power before collection. At the respective limits, 10,000 relevant units average 100, 30 or 10 errors. Forecast using outside visits or completed impostor claims, never total camera frames.

## Preregister two separate evaluations

Before collecting held-out results, fix consent, sampling, exclusions, device, checkpoints, pose limits, gallery and photo counts, time limits, retry cap, endpoints, risk limits and sample sizes. Separate development, calibration and evaluation by person. Separate enrollment and query visits within each partition. Freeze one candidate per mode after calibration. Use fresh subjects after any retuning. The following are proposed designs with per-endpoint 95% bounds.

- **Live Identify.** Test the [actual tracker](../backend/face_search/live.py) and [display](../ui/src/live.tsx) over a fixed visit window, for example ten seconds. Count any false name shown to an outsider once per visit, including after a reset or crossing. Record backend responses separately. For 1,000 independent outside visits, allow at most four errors at 1% or zero at 0.3%. Choose one target in advance. For known visits, report missing the correct name by the deadline, any wrong name, time to first correct name, and acquisition failures. A 10% miss limit allows 12 misses in 200 independent visits. Seven repeat participants cannot supply 200 independent people. Limit conclusions to that gallery or recruit independent galleries.
- **Verify 1:1.** Assign claims before matching, independently of retrieval. Evaluate the [three-frame request](../backend/face_search/matching.py) against only the claimed identity. Record retries separately from completed decisions. For [FMR and FNMR](https://pages.nist.gov/frvt/html/frvt11.html), allow at most one false match in 5,000 completed independent impostor claims at 0.1% and four false non-matches in 200 completed independent genuine claims at 5%. Report completion, first-attempt retries and any acceptance across the allowed attempts per session. Keep targeted lookalike tests separate from random claims.

Keep failures and timeouts in end-to-end totals. For repeated identities, claimed identities or galleries, report unique counts and use a prespecified clustered analysis. With too few independent units, report **inconclusive**. Overlapping windows, repeated claims and all-pairs comparisons cannot supply the missing volume. Evaluate [presentation attacks](research/liveness.md) separately.
