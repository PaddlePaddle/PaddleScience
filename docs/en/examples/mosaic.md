# Mosaic global probabilistic weather forecasting

## Background

[Mosaic](https://github.com/maxxxzdn/mosaic) predicts global atmospheric fields, including temperature, wind, pressure and upper-air variables. Sparse attention preserves local spatial detail while connecting distant weather systems. Noise conditioning produces ensemble members to represent forecast uncertainty.

This example uses the ERA5 base model on a 1.5° longitude-latitude grid. Two historical states, spaced 24 hours apart, produce a forecast 24 hours after the latest input. Feeding each prediction back into the history extends the forecast horizon.

## Architecture

The model is registered as `ppsci.arch.Mosaic`. It interpolates atmospheric and static fields onto a HEALPix sphere, processes them with a Transformer U-Net, and maps the result back to the longitude-latitude grid. It directly predicts the next state.

Attention combines local, compressed and selected-block branches to capture nearby detail and long-range dependencies. GQA shares key/value heads, RoPE encodes spatial position, and noise is injected into feed-forward layers. The ERA5 base contains 214,184,448 parameters.

| Stage | HEALPix Nside | Hidden width | Attention heads | Encoder / decoder depth |
| --- | ---: | ---: | ---: | --- |
| First level | 64 | 768 | 12 | 4 / 2 |
| Second level | 32 | 1024 | 16 | 4 / 2 |
| Bottleneck | 16 | 1280 | 20 | 2 layers |

### Inputs and outputs

The 82 channels comprise four surface variables and six atmospheric variables at 13 pressure levels. Surface geopotential, land/sea mask and soil type provide static conditioning. Variable order is defined in `model/config.json`.

| Array | Shape | Meaning |
| --- | --- | --- |
| NPZ `state` | `[N,2,240,121,82]` | Two historical states in physical units |
| NPZ `target` | `[N,240,121,82]` | Reference state at the next timestep |
| NPZ `time` | `[N,2]` | Time-of-day and time-of-year conditions |
| Output `forecast` | `[N,E,240,121,82]` | One-step forecasts for E ensemble members |

Longitude precedes latitude. The loader applies the bundled normalization statistics; inference saves both normalized and physical forecasts. The unified entry point uses the existing dataset and Solver interfaces for batching.

## Setup, data and weights

Install PaddleScience and a CUDA-compatible Paddle build. Run from the repository root:

```bash
python -m pip install -r examples/mosaic/requirements.txt
export PYTHONPATH="$PWD:$PYTHONPATH"
mkdir -p data/mosaic
curl -fL 'https://git.aistudio.baidu.com/api/v1/repos/beluga/Mosaic-PaddleScience/media/weights%2Fmosaic_era5_paddle.tar.gz' \
  -o data/mosaic/mosaic_era5_paddle.tar.gz
tar -xzf data/mosaic/mosaic_era5_paddle.tar.gz -C data/mosaic
(cd data/mosaic && sha256sum -c SHA256SUMS)
python examples/mosaic/prepare_data.py --samples 3 \
  --init-time 2020-01-02T00:00 --output data/mosaic/era5_samples.npz
```

The [AI Studio Paddle ERA5 package](https://aistudio.baidu.com/modelsdetail/56659) contains configuration, Paddle weights with geometry buffers, static fields and normalization statistics. Forecast samples are extracted by date from public WeatherBench2 ERA5; the package does not contain the full ERA5 dataset.

The data script writes `state`, `target`, `time`, `longitude` and `latitude`. Prepare separate dates and NPZ files for training, validation and testing, selected with `DATA.train_path`, `DATA.eval_path` and `DATA.infer_path`. The public samples below demonstrate the workflow.

## Training

Use `examples/mosaic/mosaic.py` with `examples/mosaic/conf/mosaic.yaml`.

### Full-parameter training

For training from scratch, set `MODEL.pretrained_model_path=null TRAIN.lora_rank=0`.
The model is randomly initialized; configure its architecture through
`MODEL.config_path` and provide matching static fields and normalization statistics.

Set `TRAIN.lora_rank=0` to update all parameters. The following command continues training from the downloaded ERA5 base and enables recomputation to reduce memory use:

```bash
python examples/mosaic/mosaic.py mode=train \
  DATA.train_path=data/mosaic/era5_samples.npz \
  TRAIN.lora_rank=0 TRAIN.learning_rate=0.001 TRAIN.epochs=1 \
  TRAIN.recompute=true output_dir=output/mosaic_train
```

Training reuses `NamedArrayDataset`, `SupervisedConstraint`, the optimizer and `Solver`. The default loss is latitude- and variable-weighted MSE. Choose `TRAIN.loss=mae` for MAE or `TRAIN.loss=crps TRAIN.members=2` for fair-CRPS. Training uses single-step targets.

Full weights and configuration are exported as `model.pdparams` and `config.json`. Load them for evaluation or inference with `MODEL.pretrained_model_path=output/mosaic_train/model.pdparams MODEL.config_path=output/mosaic_train/config.json`.

### LoRA fine-tuning

The default rank-8 LoRA updates 1,837,056 adapter parameters:

```bash
python examples/mosaic/mosaic.py mode=train \
  DATA.train_path=data/mosaic/era5_samples.npz \
  TRAIN.lora_rank=8 TRAIN.lora_alpha=16 TRAIN.epochs=1 \
  output_dir=output/mosaic_lora
```

The output includes `adapter.pdparams` and `adapter_config.json`. Add `MODEL.adapter_path=output/mosaic_lora` to an evaluation or inference command to load them. Resume training with `TRAIN.checkpoint_path=OUTPUT/checkpoints/latest`, keeping the same LoRA configuration.

## Evaluation and prediction

```bash
python examples/mosaic/mosaic.py mode=eval \
  DATA.eval_path=data/mosaic/era5_samples.npz output_dir=output/mosaic_eval
python examples/mosaic/mosaic.py mode=infer DATA.num_samples=1 \
  DATA.infer_path=data/mosaic/era5_samples.npz output_dir=output/mosaic
```

Evaluation writes per-variable latitude-weighted RMSE in physical units to `evaluation.json`. Setting `EVAL.members>1` evaluates the ensemble mean. Inference saves `forecast`, `normalized`, `longitude` and `latitude` in `prediction.npz`, and per-variable errors in `inference.json`.

For a 72-hour autoregressive forecast, prepare consecutive target dates and run:

```bash
python examples/mosaic/mosaic.py mode=infer DATA.num_samples=1 \
  INFER.rollout_steps=3 output_dir=output/mosaic_72h
```

### Forecast results

The table compares 24-hour Paddle and reference forecasts with matching inputs and noise. Each row reports the largest latitude-weighted RMSE increase across the listed dates and all variables. Positive values mean a slightly higher Paddle error.

| Initialization dates | Largest RMSE increase |
| --- | ---: |
| 2020-01-02 / 03 / 04 | 0.5462% |
| 2020-04-02 | 1.5526% |
| 2020-07-02 | 1.0420% |
| 2020-10-02 | 0.0179% |

Across the three winter dates, Paddle RMSE is approximately 0.745 K for 2 m temperature and 51.18 m²/s² for 500 hPa geopotential. Use the evaluation command to inspect all variables.

## CINN inference benchmark

`benchmark.py` compares dynamic and CINN execution using the same weights and inputs. It reports compilation/first-run time separately from steady inference time, normalized output differences and physical RMSE:

```bash
python examples/mosaic/benchmark.py \
  --model data/mosaic/model --static data/mosaic/static_vars.npz \
  --stats data/mosaic/norm_stats_era5.npz --data data/mosaic/era5_samples.npz \
  --samples 3 --warmup 3 --steps 10 --atol 0.01 \
  --output output/mosaic_benchmark.json
```

`--atol` specifies the pointwise absolute tolerance on normalized outputs; adjust it for the required precision. Existing RTX 3090 measurements give 1465.53 ms dynamic and 1191.44 ms CINN inference, approximately 23.01% higher throughput. The largest per-variable RMSE increase across three winter inputs is 0.001085%. Compilation is excluded from steady timing.

## References

- [(Sparse) Attention to the Details: Preserving Spectral Fidelity in ML-based Weather Forecasting Models](https://arxiv.org/abs/2604.16429), ICML 2026.
- [Official implementation](https://github.com/maxxxzdn/mosaic), Apache-2.0.
- [WeatherBench2 data](https://weatherbench2.readthedocs.io/en/latest/data-guide.html).
