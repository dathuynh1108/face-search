# Decision policy and offline calibration

Pass the backend an explicit policy file to enable matching. Each mode reads its own policy. A missing policy, an incompatible pipeline, or a gallery outside the tested size or photo-count range leaves that mode unavailable. A healthy pipeline can still manage photos. Policy IDs identify immutable configurations. Use a new ID when changing thresholds, ranges, runtime, or evaluation evidence.

All current policies apply to manually enrolled photos, three-frame captures, FP32 embeddings, and the minimum frame score after taking each person's maximum photo score. Search returns at most three distinct people. Identify additionally requires the same top-ranked person in every usable frame and applies an absolute cutoff plus a gap cutoff. A one-person gallery uses a separately calibrated absolute cutoff. Verify applies its own cutoff to the claimed person's photos. [Decision rules](../docs/pipeline.md).

## Pipeline and threshold files

Run the examples from `backend/`. Each process reads the configuration once. Set the same pipeline for checkpoint preparation, scoring, calibration and serving, then restart the service after a change.

| Setting | Purpose |
| --- | --- |
| `FACE_PIPELINE_CONFIG` | Versioned JSON file for model selection and capture rules. The default is [config/pipeline.json](config/pipeline.json). |
| `FACE_POLICY` | JSON file with independent Search, Identify and Verify operating points. An unset policy leaves matching disabled in a native process. |
| `FACE_MODELS` | Directory with the matching checkpoint manifest and pinned weights. |

The pipeline file specifies the encoder, protocol and pose filter. The backend derives the embedding pipeline ID and still verifies the gallery, manifest and checkpoint hashes. Switching encoder or protocol requires a matching model bundle and gallery. A change to capture thresholds preserves the embedding format but requires fresh calibration evidence.

| Pipeline section | Parameters |
| --- | --- |
| `detection` | Count faces at or above `min_score`. Suppress overlapping boxes above `nms_iou`. |
| `capture` | Require a minimum score, face side and eye separation in source pixels. Limit absolute roll in degrees, mean luminance in [0, 255] and minimum Laplacian variance on the aligned crop. |
| `pose` | Limit absolute yaw and pitch in degrees for enrollment, Verify, Identify and Search when the pose model is active. Inspection uses enrollment limits. Live names use Identify limits. |
| `live` | Track at most `max_faces` faces (1–6), associate boxes at or above `min_track_iou`, and reset history after `max_gap_ms` milliseconds. |

For a supervised MPS experiment, select the [LVFace-B flip pipeline](config/lvface-b-flip-pose.json) and its [experimental policy](config/lvface-b-flip-pose.mps.experimental.json). The example uses unmeasured thresholds and requires the matching model bundle and gallery.

```sh
unset FACE_ENCODER FACE_PROTOCOL FACE_POSE
export FACE_PIPELINE_CONFIG=config/lvface-b-flip-pose.json
export FACE_POLICY=config/lvface-b-flip-pose.mps.experimental.json
uv run --locked python -m face_search.calibration provenance
```

Within each policy mode, `rho` is the minimum pairwise frame cosine and `tau` is the decision cutoff. Identify additionally uses `delta` for the minimum lead over the runner-up and `tau_single` for a one-person gallery. Give edited settings new policy IDs and mark them `experimental`. Generate calibrated settings from scores using the calibration command below.

### Migration

- Without `FACE_PIPELINE_CONFIG`, the original `FACE_ENCODER`, `FACE_PROTOCOL` and `FACE_POSE` options override the shipped defaults. With an explicit file, a conflicting option stops startup. Unknown fields, unsupported combinations and invalid ranges also stop startup.
- Each new policy or score file carries `pipeline_id`, `pose_filter` and `gates_sha256`. The digest covers the schema version and the four validated threshold sections. The `provenance` command above prints these three fields for collection alongside new scores. Older files without a digest apply only to the original gates. A mismatch disables policy loading and rejects calibration scores. After changing a gate, collect new scores under the new configuration and generate a new policy. Retain old files with their original metadata.
- For CUDA Compose, use paths inside the container. The image includes both pipeline examples under `/app/config`. To supply a custom file, place it alongside `policy.json` in the mounted bundle's `policies/` directory and set `FACE_PIPELINE_CONFIG=/policies/pipeline.json`. Compose defaults to `FACE_POLICY=/policies/policy.json`. The CUDA policy must use runtime `cuda:0`.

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

Record the selected pose model in the top-level `pose_filter` field. Older files without this field imply `off`. Include pose rejections in the attempt totals. See the [pose limits and test results](../docs/recognition-protocols.md#head-pose).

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
