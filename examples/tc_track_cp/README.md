# TC Track CP: Transformer + GeometryHead + Conformal Calibration

The submitted implementation uses **PaddlePaddle**, not PyTorch. The supported
entry point is `tc_track_cp.py`, configured by `conf/tc_track_cp.yaml`.

See the [Chinese case documentation](../../docs/zh/examples/tc_track_cp.md) for
model equations, CSV fields, year splits, commands, outputs and limitations.

## Setup and commands

Install PaddlePaddle following the PaddleScience installation guide, then run
from `examples/tc_track_cp`:

```sh
python -m pip install -r requirements.txt
python tc_track_cp.py mode=train DATA.csv_path=./data/data_processed.csv
python tc_track_cp.py mode=eval DATA.csv_path=./data/data_processed.csv
python tc_track_cp.py mode=export
python tc_track_cp.py mode=infer INFER.csv_path=./data/predictors.csv
```

Use `python tc_track_cp.py --cfg job` to inspect all settings. CPU is the default;
use `device=gpu:0` with a compatible Paddle GPU installation. Set
`DATA.feature_cols` explicitly to the predictors in your CSV. The default
`[lon, lat]` list is a minimal example, not the paper's complete predictor set.

## Files

| Path | Purpose |
| --- | --- |
| `tc_track_cp.py` | Unified training, evaluation, static export and inference |
| `conf/tc_track_cp.yaml` | Hydra configuration |
| `tc_track_data.py` | CSV validation, continuous windows, splits and scores |
| `uncertainty_modules.py` | Original Paddle backbone and GeometryHead layers |
| `test_tc_track_cp.py` | Synthetic workflow and leakage regression checks |

The original `transformer_track.py`, `transformer_estimator.py`,
`uncertainty_train_loyo.py`, and `uncertainty_from_det_loyo.py` remain as research
reference code. Some depend on modules/checkpoints from the original research
project that were not uploaded. They are **not** the supported case entry point;
the new workflow does not import those missing modules. It reuses the joint
multi-horizon network, rather than the separate frozen-backbone experimental
pipeline. Legacy and PyTorch checkpoints are not interchangeable with its
`model.pdparams` format.

## Data and evaluation

The PR does not include the real dataset or pretrained weights. Supply a CSV
with `storm_id`, `init_time`, `basin`, predictor columns and, for training/eval,
`lon_truth_006h`, `lat_truth_006h`, etc. Inference does not require future truth.
Test year Y uses calibration year Y-1 and validation year Y-2. Missing years
raise an error. Other available years form training by default; specify earlier
`DATA.train_years` for a prospective experiment.

Evaluation defaults to frozen conformal thresholds. `EVAL.online=true` enables
clipped ACI with feedback delayed until each forecast's verification time.
Exported inference uses frozen thresholds. Coverage is evaluated per horizon,
not jointly over the whole trajectory. Synthetic tests are not paper results.

## Validation

```sh
python -m pip install pytest
python -m pytest -q test_tc_track_cp.py
```
