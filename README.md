# HEASTIA

HEASTIA is an agentic cardiac consultation on non-contrast chest CT. It is built on the frozen CARDIA encoder and disease heads.

Each case goes through four rounds:

1. **Round 0.** The foundation model gives probabilities for nine labels, a class-query attention map for each label, and the hypotheses to examine.
2. **Round 1.** Organ agents measure the case against a sex-matched healthy reference. Readouts for each disease turn those measurements into evidence.
3. **Round 2.** A Host runs a closed investigation loop. Consultants re-measure readout inputs, compare the members of a discriminating pair, and refine coronary calcium per vessel.
4. **Round 3.** A frozen fusion rule gives a posterior and an evidence-strength tier for each hypothesis, followed by triage.

The language model chooses actions and writes the report. It never produces a number that enters the decision.

## Layout

```
heastia/                      library
  config.py                   labels, organ features, readout definitions, frozen rule constants
  io.py                       volume and table I/O
  fm.py                       encoder + fold heads with attention, healthy-reference status, risk tiers
  qc.py                       QC gate before Round 0
  image_quality.py            slice thickness, kernel, noise, extreme values
  segqc.py                    segmentation quality and dependent-feature propagation
  attention.py                attention occupancy on organ masks, attention conflicts
  organs.py                   Round-1 organ agents
  readouts.py                 composite and gradient-boosted readouts, AI-CAC readout, evidence conflicts
  conflicts.py                conflict audit
  slices.py                   readout margin split into Consultant slices
  remeasure.py                Consultant probes: strict re-measurement, pair discrimination, per-vessel calcium
  host.py                     Round-2 Host loop
  fusion.py                   Round-3 fusion, evidence tiers, triage, fragility
  llm.py                      OpenAI-compatible client
  narrator.py                 per-round narrative with fact-check, retry and template fallback
  ledger.py                   evidence ledger per hypothesis
  report.py                   HTML report
  names.py                    display names
  features.py                 measurement layer on the segmentation
  calcium.py                  AI-CAC slice segmentation and Agatston scoring
  coronary.py                 coronary landmarks and per-vessel assignment
measure/
  extract_features.py         feature table from volume + segmentation
  score_calcium.py            scan-level Agatston table
  per_vessel_calcium.py       per-vessel calcium table (thin slices)
reference/
  build_reference.py          composite readouts, healthy feature reference, AI-CAC reference
  build_readouts.py           gradient-boosted readouts and their negative-score distribution
  build_fm_reference.py       foundation-model probabilities on healthy cases
  build_tolerance.py          reproducibility tolerance of the strict re-measurements
  build_risk_tiers.py         foundation-model risk tiers from out-of-fold predictions
configs/
  agent.yaml                  checkpoints, reference directory, language-model endpoint
consult.py                    consultation entry point
```

Run every command from the repository root.

## Requirements

```
pip install -r requirements.txt
export PYTHONPATH=path/to/cardia:$PYTHONPATH
```

`path/to/cardia` is the root of the CARDIA pretraining repository. HEASTIA imports `cardia.models`, `cardia.heads` and `cardia.data` from it.

### Language-model server

The Host and the narrator use any OpenAI-compatible server that supports JSON-schema structured output. To serve the model with vLLM:

```
vllm serve path/to/model --served-model-name qwen3.5-9b --port 8000 --dtype bfloat16 --max-model-len 12288 --reasoning-parser qwen3
```

Then set `llm` in `configs/agent.yaml` to match the server.

### Third-party models

- **AI-CAC.** Needed for coronary calcium. Use the TorchScript export of the non-gated model.
- **TotalSegmentator.** Needed on `PATH` for per-vessel calcium only.

## Data

### Volumes

Every volume is a blosc-compressed `.npz` in the CARDIA format, with a JSON metadata block.

- `volume`: the CT resampled to `224 x 320 x 224` at 1.0 / 1.0 / 1.5 mm, in raw HU.
- `cardiac`: the segmentation on the same grid. It has 13 channels with probability × 255, in this order: myocardium, LA, LV, RA, RV, pulmonary artery, aorta, IVC, then the five lung lobes.
- `effusion`: the effusion segmentation on the same grid. It has 2 channels, pleural then pericardial.
- `original`: the CT at native spacing, 512 × 512 in-plane. It is needed for calcium scoring only.

### Worklist

The worklist (csv, xlsx or parquet) has these columns:

- **Required:** `case_id`, `volume`, `cardiac`, `effusion`.
- **Optional:** `patient_id`, `sex` (`M`/`F`), `age_years`, `series`, `slice_thickness_mm`, `body_part`, `fov_extended`, `fold`, `original`.

## 1. Measurements

```
python -m measure.extract_features --worklist worklist.csv --out features.parquet
python -m measure.score_calcium --worklist worklist.csv --model path/to/aicac.pt --out calcium.csv
python -m measure.per_vessel_calcium --worklist worklist.csv --model path/to/aicac.pt --cache path/to/landmarks --out per_vessel.csv
```

- `score_calcium` decimates each volume along z by an integer stride. This brings the effective slice thickness into the 2.5-5 mm range the model was trained on.
- `per_vessel_calcium` scores only cases at or below `--max-thickness`.

## 2. Reference

Every frozen quantity is fitted once on a labelled reference cohort and written to `reference_dir`.

The label table has these columns:

- `case_id`
- `patient_id`
- `sex`
- one column per label: `healthy`, `cardiomegaly`, `pericardial_effusion`, `cad`, `hypertension`, `hcm`, `dcm`, `myocarditis`, `pericarditis`

Label values are `1` (positive), `0` (negative) or `-1` (unknown). Build the reference with:

```
python -m reference.build_reference --labels labels.csv --features features.parquet --calcium calcium.csv --out refs/reference.pkl
python -m reference.build_readouts --labels labels.csv --features features.parquet --out refs/readouts
python -m reference.build_fm_reference --labels labels_with_volume.csv --out refs/fm_reference.pkl
python -m reference.build_tolerance --worklist worklist.csv --features features.parquet --out refs/remeasure_tolerance.json
python -m reference.build_risk_tiers --predictions oof_predictions.csv --labels labels.csv --out refs/risk_tiers.json
```

- **`build_reference`** does three things:
  - Fits the nine composite readouts (logistic regression).
  - Builds sex-stratified quantiles of every feature on the healthy cases.
  - Builds the Agatston distribution of the healthy cases.
- **`build_readouts`** trains one gradient-boosted readout per label on all labelled cases. The boundary for each readout is the 90th percentile of its out-of-fold scores on negatives. Folds are grouped by patient.
- **`build_fm_reference`** takes one healthy case per patient and records the foundation-model probabilities on that sample. Its label table also needs a `volume` column.
- **`build_tolerance`** sets robust 95% limits on the difference between the strict re-measurement and the Round-1 measurement.
- **`build_risk_tiers`** uses the out-of-fold predictions written by `cardia`'s `downstream.predict`.
  - Low: below the sensitivity-95% cut.
  - High: above the specificity-95% cut for healthy, cardiomegaly, pericardial effusion and CAD, and above the specificity-97.5% cut for the other labels.

## 3. Consultation

```
python consult.py --worklist worklist.csv --features features.parquet --calcium calcium.csv \
    --per-vessel per_vessel.csv --out runs/consult --report
```

| Option | Effect |
| --- | --- |
| `--host llm` (default) | The language model chooses each Round-2 action from the legal set. A stop is accepted only when no decision-relevant action is left. |
| `--host rules` | Uses the deterministic ranking, with no language model. |
| `--regime differential` (default) | Always keeps the two most probable diseases as hypotheses. |
| `--regime screening` | Keeps only the hypotheses that pass the healthy-reference threshold. |
| `--budget` | The maximum number of Round-2 actions. Default 5. |
| `--oof` | Uses only the head of the case's `fold`, for out-of-fold evaluation on the training cohort. |
| `--report` | Writes an HTML report and its narrative for each case. |
| `--narrator template` | Builds the report text from the record, without a language model. |

The run writes:

- `records/<case_id>.json`: the full consultation record.
- `summary.csv`: one row per case.
- `reports/<case_id>.html`: the report, with `--report`.

## Decision rule

For each hypothesis the posterior is:

```
posterior = sigmoid( logit(p_FM)
                     + [logit(readout) - logit(readout boundary)]
                     + max(0, ln(1 + Agatston) - ln(11))          (CAD only)
                     - 0.5 * [hypothesis disfavoured by a resolved pair] )
```

- **When the readout counts.** It enters only when fewer than half of its inputs were imputed.
- **Tier from |z|** (the absolute fused log-odds): High at ≥ 3, Moderate at 1–3, Low below 1.
- **Downgrade.** High drops to Moderate when the foundation model and the readout disagree, when the call rests on a single evidence term, or when a readout input is not reproducible on re-measurement.
