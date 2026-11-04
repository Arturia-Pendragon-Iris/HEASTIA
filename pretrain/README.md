# HEASTIA Pretraining

This repository covers three stages:

1. Self-supervised Vol-JEPA pretraining of a 3D ViT-B encoder on chest CT, with heart-guided masking.
2. Disease-prediction heads trained on top of the frozen encoder.
3. Inference with a 5-fold ensemble of those heads.

[Back to the project overview](../README.md)

![Heart-guided volumetric pretraining](../figures/pretraining.png)

The context encoder predicts target-encoder features through a JEPA predictor. The target encoder is updated by exponential moving average (EMA). The frozen teacher encoder is transferred to disease-head training and consultation.

## Foundation-model results

HEASTIA-FM was pretrained on **234,786 CT examinations**. With disease-prediction heads trained on the frozen encoder, it achieved pooled held-out AUROCs of **0.813–0.961** across nine endpoints under patient-grouped five-fold evaluation. These are foundation-model results; the full system additionally uses quantitative evidence and consultation.

![Foundation-model discrimination, phenotype decoding, anatomical controls and complementary measurement evidence](../figures/foundation_results.png)

*Study Figure 2. (a) Foundation-model discrimination and operating-point metrics. (b) Linear decoding of 45 measured phenotypes. (c) Heart-region versus background representations. (d) Relative error risk under agreement or conflict with measurement evidence. (e) Reconstruction of model outputs from explicit measurements.*

| Representation analysis | Study result |
| --- | --- |
| Myocardial mass decoded from frozen features | Out-of-fold R² = 0.804 |
| 95th percentile of wall thickness | Out-of-fold R² = 0.883 |
| Interquartile range of myocardial attenuation | Out-of-fold R² = 0.916 |
| Heart-region representations | AUROC 0.809–0.946 |
| Background-region control | AUROC 0.515–0.674 |

The representations captured measurable cardiac phenotypes, but recovery was uneven across measurements. Agreement between model predictions and measurement-based assessments was associated with lower relative error risk (**0.29–0.68**), while conflict marked higher risk (**2.50–5.00**), relative to each endpoint's overall foundation-model error rate. This motivates the full system's use of independently measured evidence to examine its initial hypotheses.

These values summarize the study experiments, not a fresh training run of this release. See the [full-system, reader-study and real-world results](../README.md#results) for evaluation beyond the frozen encoder.

## Layout

```
heastia/pretraining/                       library
  models.py                   3D ViT encoder, JEPA predictor, EMA teacher, load_encoder
  data.py                     volume I/O, dataset, HU windowing, GPU augmentation, heart ROI prior
  masking.py                  heart-guided context/target sampling
  optim.py                    AdamW parameter groups, cosine schedule, optimizer resume
  trainer.py                  pretraining loop (single GPU or DDP)
  features.py                 frozen-feature caches, view augmentation, patient folds, heart bias
  heads.py                    class-query cross-attention head
  metrics.py                  AUC, AUPRC, SEN@SPEC90, SPEC@SEN90, Youden J
pretrain/preprocess/
  build_ssl_manifest.py       QC scan and pretraining manifest
  build_heart_roi_cache.py    precompute the heart ROI prior (optional)
pretrain/downstream/
  build_labels.py             label table from the annotation workbook
  build_feature_cache.py      encode every case once with the frozen teacher, 6 views
  build_heart_bias.py         per-case soft attention bias toward the heart
  train_head.py               train one fold of the disease head
  predict.py                  fold-ensemble prediction (and evaluation if labels are given)
pretrain/configs/
  pretrain.yaml               pretraining configuration
  head.yaml                   disease-head configuration
  cardiac_exempt_datasets.json
pretrain/train.py             pretraining entry point
```

Run every command from the HEASTIA repository root, not from `pretrain/`. The distributed examples use Linux/CUDA with NCCL. Multiline commands and the fold loop use Bash syntax.

## Requirements

```
pip install -r pretrain/requirements.txt
```

## Data

### Volume format

Each case is a blosc-compressed `.npz` file written by `heastia.pretraining.data.save_blosc`:

- **Values:** raw HU.
- **Shape:** `224 x 320 x 224`.
- **Axis order:** anterior-posterior, left-right, superior-inferior.
- **Spacing:** 1.0 / 1.0 / 1.5 mm.

Volumes are grouped into one directory per source dataset:

```
<root>/<dataset>/<case_id>.npz
```

### Heart model

The heart prior uses the TotalSegmentator heart TorchScript model. Set `heart_roi.model_path` in `pretrain/configs/pretrain.yaml` to its location.

## 1. Pretraining

**Build the manifest.**

```
python -m pretrain.preprocess.build_ssl_manifest --root path/to/volumes --out path/to/ssl_manifest.parquet
```

The script first scans every volume and computes the bounding box of the foreground (HU > -1000), then applies these rules:

- Cases that are unreadable or not of the target shape are excluded.
- Cases whose foreground box covers less of the volume than `--threshold` are excluded, except for datasets listed in `pretrain/configs/cardiac_exempt_datasets.json`.

**Precompute the heart ROI (optional).** The trainer also fills this cache on first use.

```
torchrun --nproc_per_node=2 -m pretrain.preprocess.build_heart_roi_cache --config pretrain/configs/pretrain.yaml
```

**Train.**

```
torchrun --nproc_per_node=2 -m pretrain.train --config pretrain/configs/pretrain.yaml
```

Before launching, set `data.manifest`, `heart_roi.model_path`, `heart_roi.cache_root`, and `experiment.out_dir` in `pretrain/configs/pretrain.yaml`. Data and TorchScript heart-model weights are supplied separately.

| Setting | Supplied configuration |
| --- | --- |
| Encoder | 3D ViT, 12 blocks, 768 dimensions, 12 heads |
| Patch size | 16 × 16 × 8 voxels |
| Predictor | 4 blocks, 384 dimensions, 6 heads |
| Context / target fraction | 0.20 / 0.50 |
| Masks per volume | 2 |
| Optimizer | AdamW, peak learning rate 1.5e-4 |
| Batch size | 8 volumes per GPU; 16 with the two-GPU example |
| Training steps | 150,000 |
| Precision | bfloat16 |
| EMA momentum | 0.996 → 1.0 |

For a single GPU:

```bash
python -m pretrain.train --config pretrain/configs/pretrain.yaml
```

The CLI accepts `--max-steps` and `--batch-size` overrides. A short run still requires valid input data and the heart model; it is not a bundled synthetic-data demo.

Resume with the same configuration and intended total training schedule:

```bash
torchrun --nproc_per_node=2 -m pretrain.train --config pretrain/configs/pretrain.yaml --resume runs/pretrain/ckpt_last.pt
```

The default output directory is `runs/pretrain`. Periodic checkpoints and `ckpt_last.pt` contain student, teacher, predictor, optimizer, step, configuration, and RNG state. The completed run writes `ckpt_final.pt`; downstream stages load its teacher weights.

## 2. Disease head

The encoder stays frozen throughout this stage.

**Build the label table.**

```
python -m pretrain.downstream.build_labels --table path/to/annotations.csv --out path/to/labels.parquet
```

The input table (csv, xlsx or parquet) needs these columns:

- `path`: the volume file. Its file stem becomes `case_id`.
- `patient_id`
- `set` (optional): the source cohort.
- one column per label: `healthy`, `cardiomegaly`, `pericardial_effusion`, `cad`, `hypertension`, `hcm`, `dcm`, `myocarditis`, `pericarditis`

Label values:

- `1` = positive, `0` = negative.
- `-1` = unknown. It is masked out of the loss and out of evaluation.

Additional cohorts can be supplied as extra parquet files with the same columns. List them under `labels` in `pretrain/configs/head.yaml`.

**Encode features.** Each case is encoded once:

- View 0 is the canonical, unaugmented encode. It is the only view used for validation and test.
- Views 1-5 are augmented and are used for training.

```
torchrun --nproc_per_node=2 -m pretrain.downstream.build_feature_cache \
    --ckpt runs/pretrain/ckpt_final.pt --manifest path/to/labels.parquet --out-root path/to/feature_cache
```

**Build the heart attention bias.**

```
python -m pretrain.downstream.build_heart_bias --config pretrain/configs/pretrain.yaml \
    --labels path/to/labels.parquet --out path/to/heart_bias.npz
```

**Train the five folds.**

```
for f in 0 1 2 3 4; do python -m pretrain.downstream.train_head --config pretrain/configs/head.yaml --test-fold $f; done
```

How the folds are built:

- Folds are assigned with `GroupKFold` on the patient ID, so every scan of a patient lands in the same fold.
- In each run, fold `f` is the test set, fold `f+1` is the validation set, and the remaining three folds are used for training.
- The epoch with the highest validation macro AUC is kept.

What `pretrain/configs/head.yaml` controls:

- `use_heart_bias` adds the heart attention bias.
- `use_cohort_downweight` lowers the loss weight that a single-outcome cohort carries on its own label. List those cohorts under `deterministic_cohorts`, as `label: [set, ...]`.
- Set both to `false` to train the plain head.

## 3. Prediction

```
python -m pretrain.downstream.predict --heads "runs/head/fold*_best.pt" \
    --feature-caches path/to/feature_cache --heart-bias path/to/heart_bias.npz --out predictions.csv
```

Pass `--labels` to also report metrics for the ensemble.

## Using the encoder

```python
from heastia.pretraining.models import load_encoder
encoder = load_encoder("ckpt_final.pt", weights="teacher", device="cuda")
```

- **Input:** shape `[B, 3, 224, 320, 224]`, built from raw HU with `heastia.pretraining.data.to_three_windows(hu)`.
- **Output:** tokens of shape `[B, 7840, 768]` on a `14 x 20 x 28` grid.


## 4. Transfer to consultation

In `configs/agent.yaml`, set `encoder_ckpt: runs/pretrain/ckpt_final.pt`, `heads: [runs/head/fold*_best.pt]`, and the same heart-bias files used by the heads. Keep `pool` consistent with feature-cache creation (default 2). Then follow the measurement and reference-building steps in the [main README](../README.md).

`pretrain.downstream.predict` averages the selected heads. It does **not** automatically generate out-of-fold predictions. For reference risk tiers, assemble the held-out predictions saved by head training (`runs/head/fold*_test_preds.npz`): use `case_id` and the columns of `P` in the stored `labels` order to produce `case_id,p_healthy,...`. Each case must use only its held-out fold prediction. Do not substitute ensemble predictions on the training cohort.

After the references are ready:

```bash
python consult.py --worklist worklist.csv --features features.parquet --out runs/check --host rules --narrator template --report --limit 1
```

## Assets and environment

Training volumes, heart-model weights, and trained checkpoints are not included. Install the root `requirements.txt` as well if running consultation. The requirements are not a pinned benchmark environment; full training requires suitable CUDA hardware and sufficient memory.
