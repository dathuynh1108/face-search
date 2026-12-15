# Decision policy and offline calibration

Pass the backend an explicit policy file to enable matching. Each mode reads its own policy. A missing policy, an incompatible pipeline, or a gallery outside the tested size or photo-count range leaves that mode unavailable. A healthy pipeline can still manage photos. Policy IDs identify immutable configurations. Use a new ID when changing thresholds, ranges, runtime, or evaluation evidence.

All current policies apply to manually enrolled photos, three-frame captures, FP32 embeddings, and the minimum frame score after taking each person's maximum photo score. Search returns at most three distinct people. Identify additionally requires the same top-ranked person in every usable frame and applies an absolute cutoff plus a gap cutoff. A one-person gallery uses a separately calibrated absolute cutoff. Verify applies its own cutoff to the claimed person's photos. [Decision rules](../docs/pipeline.md).

## Supervised experiments

Give each threshold an explicit value chosen for the experiment. The following uses required shell variables so the command supplies no default biometric cutoffs. Run it from the backend directory with the project's Python environment active.

```sh
python -m face_search.calibration experimental \
  --output "${FACE_EXPERIMENT_POLICY:?set the output path}" \
  --policy-id "${FACE_EXPERIMENT_ID:?set the policy ID prefix}" \
  --runtime "${FACE_EXPERIMENT_RUNTIME:?set mps or cuda:0}" \
  --rho "${FACE_EXPERIMENT_RHO:?set the pairwise frame cutoff}" \
  --search-tau "${FACE_EXPERIMENT_SEARCH_TAU:?set the Search cutoff}" \
  --identify-tau "${FACE_EXPERIMENT_IDENTIFY_TAU:?set the Identify cutoff}" \
  --identify-single-tau "${FACE_EXPERIMENT_SINGLE_TAU:?set the one-person Identify cutoff}" \
  --identify-delta "${FACE_EXPERIMENT_DELTA:?set the Identify gap}" \
  --verify-tau "${FACE_EXPERIMENT_VERIFY_TAU:?set the Verify cutoff}"
```

Select the generated file as the backend policy only for a supervised, consented experiment. The command marks all three policies `experimental` and records that the settings are unmeasured. Keep enrollment and capture sessions separate. Use optional `--gallery-min`, `--gallery-max`, `--photos-min`, and `--photos-max` to restrict the scope. Their defaults are the storage limits of 1–1,000 people and 1–5 photos per person. Use dedicated calibration and held-out evaluation before using the results in a real workflow. [Evaluation plan](../docs/validation.md).

## Calibration input

Produce one JSON file per mode from an authorized evaluation corpus. Run the same pipeline on approved hardware to obtain the scores. Keep labels, scores, and galleries outside Git. The file uses pseudonymous UUIDs for people and contains no images or embeddings.

- `pipeline_id` is the immutable identifier for the evaluated pipeline. Set `reference_source` to `manual_enrollment`. Set `runtime` to `mps` or `cuda:0`. The server disables policies prepared for a different device. Use `evaluation` to identify the protocol, hardware, library versions and checkpoint manifest.
- `cohorts` contains nonempty, disjoint `development`, `calibration`, and `held_out` arrays of pseudonymous UUIDs. Only calibration identities may appear in `galleries` and `attempts`, including those absent from a particular gallery.
- `galleries` maps a gallery label to an object of person UUIDs and enrollment photo counts. For Verify each gallery contains only the independently drawn claimed identity.
- Each item of `attempts` gives the `gallery` label, true `identity`, array of `scores` for usable frames, and array of `pair_cosines` for every pair of usable frames. Each score row maps every person in the gallery to their exact maximum photo cosine for that frame. Preserve capture order. Fewer than two usable frames count as a retry. Set optional `multiple_faces` to true if any frame contained multiple faces. Keep acquisition failures in the file so that the retry budget reflects the full evaluation.
- Keep recording sessions and near-duplicates out of multiple cohorts. The CLI enforces identity separation and score completeness. It relies on the evaluation manifest for the provenance and independence of captures.

```sh
python -m face_search.calibration calibrate \
  --mode identify \
  --input "${FACE_CALIBRATION_DATA:?set the score file}" \
  --output "${FACE_CALIBRATION_POLICY:?set the output path}" \
  --policy-id "${FACE_CALIBRATION_ID:?set the policy ID}" \
  --max-false-rate "${FACE_MAX_FALSE_RATE:?set the false-positive budget}" \
  --max-retry-rate "${FACE_MAX_RETRY_RATE:?set the retry budget}"
```

The sweep uses observed FP32 cutoffs and adjacent values, with a configurable `--grid` defaulting to 21 sampled observations per threshold axis. It maximizes correct outcomes within the supplied budgets. For Identify, single-person and larger galleries share a capture consistency cutoff and use separate score thresholds. Each populated group must satisfy the false-positive budget. For Verify, the false-positive denominator is completed impostor comparisons. Search and Identify use all attempts for people absent from the gallery.

If the sweep finds a qualifying setting, it writes a new policy file for the selected mode and prints aggregate counts. Otherwise it exits with an error and leaves the mode without a policy artifact. The reported limits apply to calibration data. Freeze the resulting configuration and evaluate it on held-out data before drawing performance conclusions. Test the gallery sizes, template counts, devices, and capture conditions of the intended deployment. Where evidence is insufficient, report the result as inconclusive. [Evaluation and acceptance](../docs/validation.md).
