# HEASTIA: Agentic Cardiac Assessment from Non-contrast Chest CT

**Frozen foundation-model predictions, quantitative anatomical evidence, and traceable consultation.**

[Results](#results) · [Pretraining guide](pretrain/README.md) · [Configuration](configs/agent.yaml) · [Dependencies](requirements.txt)

![HEASTIA study workflow and agentic reverse probing](figures/overview.png)

*Study overview. The executable inputs and outputs of this release are described below.*

## Overview

HEASTIA is an agentic cardiac consultation on non-contrast chest CT. It is built on the frozen heastia encoder and disease heads.

Each case goes through four rounds:

1. **Round 0.** The foundation model gives probabilities for nine labels, a class-query attention map for each label, and the hypotheses to examine.
2. **Round 1.** Organ agents measure the case against a sex-matched healthy reference. Readouts for each disease turn those measurements into evidence.
3. **Round 2.** A Host runs a closed investigation loop. Consultants re-measure readout inputs, compare the members of a discriminating pair, and refine coronary calcium per vessel.
4. **Round 3.** A frozen fusion rule gives a posterior and an evidence-strength tier for each hypothesis, followed by triage.

The language model chooses actions and writes the report. It never produces a number that enters the decision.

## Results

The study pretrained HEASTIA-FM on **234,786 CT examinations** and developed and internally evaluated HEASTIA using **46,194 examinations from four centers**, with further testing at three external centers. The results below summarize the study experiments, rather than a benchmark rerun of this repository.

### Multicenter performance and evidence strength

The full HEASTIA system achieved internal AUROCs of **0.900–0.979** across nine endpoints. Adding quantitative phenotype evidence improved discrimination over HEASTIA-FM alone: AUROC increased from **0.813 to 0.900** for coronary artery calcification and from **0.825 to 0.901** for hypertrophic cardiomyopathy.

| Evaluation cohort | AUROC range across nine endpoints |
| --- | --- |
| Internal, pooled held-out predictions | 0.900–0.979 |
| External center ED1 | 0.750–0.975 |
| External center ED2 | 0.832–0.978 |
| External center ED3 | 0.817–0.966 |

![HEASTIA internal and external ROC curves, comparison with the foundation model, runtime and evidence-strength stratification](figures/system_results.png)

*Study Figure 3. (a) Internal and external ROC curves with 95% confidence intervals. (b) Foundation-model versus full-system performance. (c) Workflow runtime. (d) Assessment proportions and AUROC by evidence-strength tier.*

High-strength assessments accounted for **62.2–85.7%** of assessments across endpoints, with AUROCs of **0.854–0.988**. Discrimination declined from High to Moderate to Low for every endpoint, making evidence strength useful for prioritizing review. In the study's image-only timing experiment on 1,000 examinations, the complete workflow averaged **43.6 seconds per examination**; this is a study measurement, not a hardware-independent runtime guarantee.

### Clinician reader study

Fourteen clinicians completed **430 paired reader–case assessments**, progressing from unaided review to predictions alone and then to the detailed HEASTIA report. Detailed-report assistance increased mean reader macro-sensitivity from **42.4% to 55.0%** and macro-balanced accuracy from **64.2% to 71.1%**, while macro-specificity was **86.0% and 87.1%**, respectively.

![Sequential clinician reader study, diagnostic revisions, reader operating points and endpoint-level changes](figures/reader_results.png)

*Study Figure 4. Reader-study design, diagnostic revisions, questionnaire responses, and changes in sensitivity, specificity and balanced accuracy. Changes in panel (f) are percentage-point differences.*

Of the 430 assessments, **111 (25.8%)** showed beneficial diagnostic revisions, **16 (3.7%)** balanced changes, **11 (2.6%)** net decline, and **292 (67.9%)** no change. These results describe the sequential paired study; the detailed report was always reviewed after the earlier phases.

### Real-world evaluation

Silent deployment covered **72,871 examinations** from Harbin and Shanghai, of which **72,492** had the quantitative features required for analysis. For coronary artery calcification, sensitivity relative to findings documented in routine reports reached **92.5% in RW1** and **93.2% in RW2**. Findings flagged without a report mention were treated as additional candidates, rather than automatically counted as confirmed diagnoses.

![HEASTIA real-world cohorts, report comparisons, clinical validation and an illustrative confirmed case](figures/realworld_results.png)

*Study Figure 5. Cohort coverage, comparison with routine reports, positivity rates, validation against clinical diagnoses, a retrospective resource-use scenario, and an illustrative case with subsequent CMR confirmation.*

Clinical-diagnosis validation included **574 symptomatic RW2 patients** who underwent further investigation. The resource-use reductions shown in panel (f) are estimates from a retrospective scenario, not observed reductions in care. The silent-deployment outputs did not influence patient management. Separately, outside that deployment, four patients underwent further imaging following HEASTIA recommendations and received revised diagnoses consistent with its assessments.

<details>
<summary>Endpoint abbreviations and code identifiers</summary>

| Figure label | Study endpoint | Code identifier |
| --- | --- | --- |
| NKCD | No known cardiac disease | `healthy` |
| CMG | Cardiomegaly | `cardiomegaly` |
| PEff | Pericardial effusion | `pericardial_effusion` |
| CAC | Coronary artery calcification | `cad` |
| HCR | Hypertensive cardiac remodelling | `hypertension` |
| HCM | Hypertrophic cardiomyopathy | `hcm` |
| DCM | Dilated cardiomyopathy | `dcm` |
| MYO | Myocarditis | `myocarditis` |
| PERI | Pericarditis | `pericarditis` |

The figure labels describe the study endpoints; the identifiers are retained for compatibility with tables and checkpoints.

</details>

## Release scope

This repository includes self-supervised volumetric pretraining, frozen-encoder disease-head training, consultation, measurement, and reference-building code. Supply the training volumes, heart-model weights, trained checkpoints, and reference data separately. See the [pretraining guide](pretrain/README.md) for the complete training workflow.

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
pretrain/                     pretraining, preprocessing, downstream heads, and training configs
heastia/pretraining/          shared encoder, JEPA, data, masking, and head library
consult.py                    consultation entry point
```

Run every command from the repository root.

## Requirements

```
pip install -r requirements.txt
```

The shared model code is included under `heastia/pretraining/`; no external encoder repository or `PYTHONPATH` change is required when running from this repository root.

The implementation uses CUDA and bfloat16 autocasting. Distributed pretraining uses NCCL on Linux. The dependency list is not a fully pinned, tested environment.

Check the shared interfaces:

```bash
python -c "from heastia.pretraining.models import load_encoder; from heastia.pretraining.heads import CrossAttnHead; from heastia.pretraining.data import to_three_windows"
```

### Configuration

Edit `configs/agent.yaml` before running model reference construction or consultation:

```yaml
encoder_ckpt: runs/pretrain/ckpt_final.pt
heads:
  - runs/head/fold*_best.pt
heart_bias: []
pool: 2
reference_dir: refs
llm:
  base_url: http://127.0.0.1:8000/v1
  model: qwen3.5-9b
  temperature: 0.0
```

For out-of-fold evaluation, `fold` indexes the sorted head checkpoint list. Verify that the checkpoint order matches the training folds. Heads trained with heart bias need the corresponding files configured in `heart_bias`.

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

Every volume is a blosc-compressed `.npz` in the heastia format, with a JSON metadata block.

- `volume`: the CT resampled to `224 x 320 x 224` at 1.0 / 1.0 / 1.5 mm, in raw HU.
- `cardiac`: the segmentation on the same grid. It has 13 channels with probability × 255, in this order: myocardium, LA, LV, RA, RV, pulmonary artery, aorta, IVC, then the five lung lobes.
- `effusion`: the effusion segmentation on the same grid. It has 2 channels, pleural then pericardial.
- `original`: the CT at native spacing, 512 × 512 in-plane. It is needed for calcium scoring only.

### Worklist

The worklist (csv, xlsx or parquet) has these columns:

- **Required:** `case_id`, `volume`, `cardiac`, `effusion`.
- **Optional:** `patient_id`, `sex` (`M`/`F`), `age_years`, `series`, `slice_thickness_mm`, `body_part`, `fov_extended`, `fold`, `original`.

## Training the foundation model

The [pretraining README](pretrain/README.md) covers manifest construction, heart-prior caching, self-supervised training and resume, feature caching, five-fold head training, and prediction. After configuring data and model paths, launch from this repository root:

```bash
torchrun --nproc_per_node=2 -m pretrain.train --config pretrain/configs/pretrain.yaml
```

Use `runs/pretrain/ckpt_final.pt` and `runs/head/fold*_best.pt` in the consultation configuration after completing both training stages.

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
- **`build_risk_tiers`** requires out-of-fold predictions assembled from `pretrain.downstream.train_head`'s `fold*_test_preds.npz` files. The ensemble predictor does not produce out-of-fold estimates; see the [pretraining guide](pretrain/README.md#4-transfer-to-consultation).
  - Low: below the sensitivity-95% cut.
  - High: above the specificity-95% cut for healthy, cardiomegaly, pericardial effusion and CAD, and above the specificity-97.5% cut for the other labels.

## 3. Consultation

After preparing checkpoints, features and references, run one case without a language-model server:

```bash
python consult.py --worklist worklist.csv --features features.parquet --out runs/check --host rules --narrator template --report --limit 1
```

For the language-model Host with coronary calcium evidence:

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

## Reproducibility

Preserve the configuration, checkpoint versions, input worklist, and frozen reference files with each run. Fit references on the designated reference/training cohort, separately from evaluation cases. `--cases CASE_ID ...` selects cases; `--resume` skips cases with existing records.

Multiline examples above use Bash syntax. In PowerShell, put each command on one line.

## Related project

[HorusEye](https://github.com/Arturia-Pendragon-Iris/HorusEye_XRT_Restoration) is our related CT-restoration project. Its checkpoints are not substitutes for the heastia checkpoints required here.
