# Shared Next-POI GRU — training CLI migration log

Training moved from `notebooks/gru_shared_next_poi_masked_experiment.ipynb` (run on Colab) to
`src/training/shared_next_poi_gru.py`. This log records the checks and runs done during the migration.

## Setup

- Data: `data/processed/final/` (2,000 travels; TL 1,771 / VL 229)
- TL/VL labels: `data/processed/final/travel_sources.csv`, made with `python -m src.preprocess.source_labels`
  (travel IDs looked up in the raw AI Hub label zips; every ID was found)
- Environment: local Windows CPU, torch 2.5.1+cpu, onnxruntime 1.19.2, Python 3.9.5
- Seed 42, config grid as in the notebook (h48/e16, h64/e16, h64/e32; 8 epochs), context ablation enabled

## Reference: v1 (notebook, Colab, random split)

`artifacts/shared_next_poi_gru_experiment/shared-next-poi-gru-v1/metrics.json`

| | masked_mrr@4 | masked_hit@4 | masked_mrr@10 |
|---|---:|---:|---:|
| valid | 0.2267 | 0.3207 | 0.2489 |
| test | 0.2136 | 0.3078 | 0.2340 |
| popularity baseline (valid) | 0.2154 | 0.3125 | |

Best config h48/e16. Context ablation gain +0.0053 masked_mrr@4. Split by model_input day rows: 1,652 / 359 / 357.

## Sanity checks before full runs

- Smoke run (`--smoke`, official split, 1 epoch): split 1,505 / 266 / 229 travels, test is VL only;
  ONNX vs torch max abs diff 4.8e-07; peak working set 359 MB.
- The new `feature_encoder.pkl` references `src.inference.shared_next_poi.ContextFeatureEncoder` and loads
  in an interpreter that never imports torch. `OnnxSharedNextPoiRuntime` serves recommendations from it.
- A first smoke attempt hit `MemoryError` while hashing a 46 KB file. The machine had about 1.4 GB of free
  commit memory at the time. The rerun under the same conditions passed, so this is environment pressure, not the script.

## Runs

(appended as results arrive)

### Run 1 — `shared-next-poi-gru-v1-repro` (random split, reproduces the notebook)

`uv run python -m src.training.shared_next_poi_gru --model-version shared-next-poi-gru-v1-repro --split-strategy random`

The split matches v1 exactly: sample sizes 3,257 / 736 / 692 and known-POI counts 601 / 835 / 137 are identical.

| | v1 (notebook, Colab) | repro (CLI, local CPU) |
|---|---:|---:|
| valid masked_mrr@4 per config (h48/e16, h64/e16, h64/e32) | 0.2267 / 0.2189 / 0.2241 | 0.2240 / 0.2176 / 0.2251 |
| best config | h48/e16 | h64/e32 |
| valid masked_mrr@4 (best) | 0.2267 | 0.2251 |
| test masked_mrr@4 | 0.2136 | 0.2079 |
| test masked_hit@4 | 0.3078 | 0.2977 |
| popularity baseline valid masked_mrr@4 | 0.2154 | 0.2158 |
| context ablation gain | +0.0053 | +0.0006 |
| rollout test course_recall (empty / one / partial) | 0.334 / 0.778 / 0.934 | 0.325 / 0.773 / 0.933 |

- Per-config valid scores land within ±0.003 of v1. The best config flipped because the top two configs
  differ by about 0.001, which is inside run-to-run noise (Colab vs. local CPU kernels).
- The popularity baseline differs by 0.0004, from tie-breaking in `np.argsort` across numpy versions.
- Rollout constraint gates: area violation 0, duplicates 0, required_recall 1.0, length success 1.0, no rejected rows.
- Within this random test set, VL travels score higher than TL (masked_mrr@4 0.287 vs 0.199, n=692 samples total).
- ONNX vs torch max abs diff 2.9e-06. Wall time 708 s, most of it spent in the rollout loop. Peak working set 368 MB.
- Caveat: the margin over the popularity baseline is small (valid masked_mrr@4 0.2251 vs 0.2158), and the
  personalization gain from user context is near zero. v1 showed the same pattern.

### Run 2 — `shared-next-poi-gru-v2` (official split: test = AI Hub VL)

`uv run python -m src.training.shared_next_poi_gru --model-version shared-next-poi-gru-v2`

Split: 1,505 train / 266 valid (TL, split by user) / 229 test (all VL travels). No user appears in two splits.
Samples: 3,487 / 669 / 529. Known POIs: 588 train-input, 843 train-output, 129 unseen.

| | model | popularity baseline |
|---|---:|---:|
| valid masked_mrr@4 | 0.2258 | 0.2159 |
| valid masked_hit@4 | 0.3154 | 0.3019 |
| **test (VL) masked_mrr@4** | **0.2051** | **0.2042** |
| **test (VL) masked_hit@4** | **0.2854** | **0.2949** |
| test (VL) masked_mrr@10 | 0.2251 | 0.2250 |

- Per-config valid masked_mrr@4: 0.2258 / 0.2210 / 0.2256. Best config is h48/e16.
- Test masked_mrr@4 is 0.2305 on first_poi samples and 0.1803 on next_poi samples.
- Context ablation gain: +0.0024 masked_mrr@4 on valid.
- Rollout test course_recall (empty / one / partial / near_all / all): 0.312 / 0.752 / 0.919 / 0.835 / 1.0.
  All constraint gates pass. No rejected rows.
- ONNX vs torch max abs diff 1.9e-06. Wall time 428 s. Peak working set 350 MB.

**Finding:** on the held-out VL release the GRU does not beat ranking POIs by train popularity inside the
area mask: +0.0009 masked_mrr@4 and -0.0095 hit@4 on 529 samples (no significance test run). The valid margin
(+0.01) does not carry over to test. This is not caused by the new split: on Run 1's random test set the
model is also below the baseline (masked_mrr@4 0.2079 vs 0.2111, hit@4 0.2977 vs 0.3006). v1 compared against
the baseline only on valid, so this was never visible. The valid set chooses the epoch and config, so the
valid margin is optimistic. Any retrained model must beat the popularity baseline on the fixed test set,
not only the previous model.

`shared-next-poi-gru-v2` is a training-pipeline output, not a deployment candidate. Serving still points at
`shared-next-poi-gru-v1`.

## v1 split reconstruction (for champion comparisons)

The notebook did not save v1's split, so `shared-next-poi-gru-v1/split_assignments.csv` is reconstructed:
`split_travels(model_input, "random", seed=42)` on `data/processed/final`, the same call the notebook makes.
It matches Run 1's split travel-for-travel, and its day-row counts per split (1,652 / 359 / 357) equal
v1's recorded `split_sizes`. The retraining pipeline uses it to exclude test travels that v1 trained or
validated on before comparing a candidate with v1.

## Model deployment: local switch test (2026-12-22)

Local Docker Desktop stack (ai-api + nginx with a self-signed certificate, the models root as a named volume) and the
real `scripts/ec2/model_release.sh deploy`. A client called `/recommend` through nginx every 100 ms the whole time.

| Scenario | Script result | Non-200 responses | Container restarts |
|---|---|---|---|
| v1 -> v2 (`package_model` output) | deployed, `/health` reports v2 | 47 x 502 over 6.9 s | 0 |
| v2 -> broken `model.onnx` | degraded seen on first answer, rolled back to v2, exit 1 | 58 x 502 over 10.5 s (two restarts) | 0 |
| v2 -> package missing `poi_master.csv` | refused before the swap, exit 1 | 0 | 0 |

A second run on the final commit (rebuilt image, fresh models volume) gave the same results with longer windows:
10.9 s of 502s for the switch and 19.9 s for the broken deploy plus rollback. So expect about 7-11 s per switch
and 10-20 s when a deploy is rolled back.

The 502 window is exactly uvicorn's shutdown-to-"Uvicorn running" time (imports and model load). nginx got
connection refused, not timeouts, so it recovered as soon as ai-api listened again. On the EC2 t2.micro, expect a
longer window. `package_model` refuses a model that fails to load, so the broken case should only happen through
corruption after validation.

## Feedback-loop guards (2026-12-22)

The model's own recommendations come back as service data (`itemSource` = `ai_course` / `ai_suggestion`). Training only
on them would narrow recommendations to what the model already favors. Three guards:

- **Service share cap** (`--max-service-share`, default 0.5): in the official split, service travels are at most half of
  the train/valid pool. Every AI Hub TL travel is always kept, and the oldest service travels are left out first.
  The fixed test set (AI Hub VL + latest service holdout) does not change. The cap applies only when the pool has
  AI Hub travels, which the retraining pipeline always includes.
- **Diversity gate** (`retrain --max-diversity-drop`, default 0.10): the champion comparison also reports
  `poi_coverage@4` (distinct POIs across all top-4 lists) and `rec_entropy@4` (entropy in bits of those
  recommendations), on the same test samples for both models. A candidate is held if either value is more than 10%
  below the champion's. These are absolute values, not shares of the catalog: a model that learned new destinations has
  more candidates, and a ratio would then penalize it for knowing more.
- **user_added weight** (`--user-added-weight`, default 1.0 = off): multiplies the loss of train labels whose
  `itemSource` is `user_added`, i.e. POIs people chose themselves rather than accepted from the model.

Regression check: a `--smoke` run on `data/processed/final` (AI Hub only) with the code before and after these changes gives
identical train loss, valid/test/rollout/popularity metrics, and sample sizes. Only the split report gains
`max_service_share` / `capped_service_travels` (0).

Not measured yet: the real `itemSource` distribution. The service batches live only in S3 `incoming/`. The first
retraining run's `manifest.json` (uploaded as a workflow artifact, `service.item_source_counts`) shows it. Turn
the weight on only if `user_added` is a meaningful share and a weighted run beats the unweighted one on the fixed test set.

## First dry run on real S3 data (2026-12-22)

`retrain --force --dry-run --no-notify` against the real bucket. Read-only: S3 `mlflow.db` stayed at its 2026-10-18 version.
Candidate `retrain-20261222-7e87352a` against champion v1 (registry version 1).

- Data: AI Hub TL 1,771 / VL 229, service 7 travels from 4 batches (20260928, 20261019, 20261021, 20261022), 0 rejected.
  **No batch arrived in the last 7 days (20261215-20261221).** The newest batch is 2026-10-22.
- `itemSource`: all 97 service items are `unknown`. `user_added` weighting cannot do anything until the backend fills in
  this column, so it stays off.
- Optional flag columns (hasChild/hasElderly/hasDisabled) are still missing from all four batches.
- Comparison: 197 of 230 test travels were in v1's train/valid (v1 used the random split), so only 33 travels / 87
  samples were compared. Candidate masked_mrr@4 0.2605 vs champion 0.2816 (delta -0.0211). Diversity: POIs 51 vs 55,
  entropy 5.157 vs 5.166 bits (both within the 10% gate). All serving gates passed.
- Decision: **held**, because 87 samples < 100 (`--min-compare-samples`). The candidate would also have been held on the delta.
- On the full test set, the candidate's masked_mrr@4 is 0.2005, below the popularity baseline's 0.2060.

While v1 is champion, most of the fixed test set is excluded, so comparisons are small. They grow only as service
holdout travels accumulate.

