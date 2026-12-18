# Weather RF

[简体中文](./README.md)

Weather RF combines a frame-wise FREUD encoder/generative decoder with a latent Rectified Flow Transformer for precipitation nowcasting. The example observes 12 radar frames and predicts the following 13 at 384×384 resolution.

- Paper: [Probabilistic Precipitation Nowcasting with Rectified Flow Transformers](https://arxiv.org/abs/2605.31204).
- Reference: [CompVis/weather-rf](https://github.com/CompVis/weather-rf), revision `0d81a468299aa631d10feb55a52d170cf5881290`, `original_model` implementation.
- Weights: [CompVis/weather-rf](https://huggingface.co/CompVis/weather-rf), `original_lsm.pt` and `original_freud.pt`.

The source is limited to personal/scientific non-commercial research under the [original license](https://github.com/CompVis/weather-rf/blob/0d81a468299aa631d10feb55a52d170cf5881290/LICENSE), preserved in the header of `ppsci/arch/weather_rf.py`. Weights use [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Read and accept the applicable terms before downloading or using them.

Originally developed by Johannes Schusterbauer, Jannik Wiese, Nick Stracke,
Timy Phan, Björn Ommer / Ludwig-Maximilians-Universität München (CompVis).
Based on the methods described in: Probabilistic Precipitation Nowcasting with
Rectified Flow Transformers, CVPR 2026 (https://arxiv.org/abs/2605.31204).

## Application

Precipitation nowcasting uses recent radar observations to forecast rain evolution for severe-weather warning and short-term planning. Storm motion, growth and decay are uncertain; averaging plausible outcomes can blur intense local precipitation. Weather RF samples multiple possible futures so an ensemble can describe this uncertainty. SEVIR VIL frames are five minutes apart; the default 12→13 setup forecasts the next 65 minutes.

## Architecture

1. FREUD encodes each frame independently, avoiding future-to-past leakage. A joint generative rectified-flow decoder reconstructs the sequence with temporal consistency.
2. The latent RF Transformer predicts flow velocity conditioned on observed frames, using factorized spatial/temporal attention, 3D RoPE and conditional normalization. Euler integration generates future latents, which FREUD decodes into radar frames.

Stage one trains FREUD reconstruction; stage two freezes FREUD and trains the latent forecaster. Both sampling stages use noise, and changing the seed yields different ensemble members.

### Inputs and outputs

| Name | Shape | Meaning |
| --- | --- | --- |
| `video` | `[N,1,25,384,384]` | VIL sequence in `[-1,1]`; only the first 12 frames are observed, future inputs are zero |
| Latent | `[N,4,25,48,48]` | Spatially compressed FREUD representation |
| `prediction` | `[N,1,25,384,384]` | Full generated sequence; forecast evaluation scores the last 13 frames |
| `target` | `[N,1,13,384,384]` | Forecast target; FREUD reconstruction evaluation retains all 25 frames |

`N` is batch size. The 13→12 full-evaluation setting is described below.

## Environment

Install PaddlePaddle and PaddleScience following the repository instructions. Data preparation also requires `h5py`. Run all commands from the repository root.

With PaddlePaddle installed, install PaddleScience from this branch:

```bash
python -m pip install -e .
python -m pip install h5py
```

Training, evaluation and inference reuse PaddleScience's `NPZDataset`, `SupervisedConstraint`, `SupervisedValidator`, `FunctionalLoss`, `RMSE`, `Adam` and `Solver`.

## Weights

Download the Paddle-native checkpoints from [AI Studio](https://aistudio.baidu.com/modelsdetail/56661).
No PyTorch installation or weight conversion is needed.

```bash
mkdir -p weights/weather_rf
curl -fL https://git.aistudio.baidu.com/api/v1/repos/beluga/WeatherRF-PaddleScience/media/weights%2Fweather_rf.pdparams -o weights/weather_rf/weather_rf.pdparams
curl -fL https://git.aistudio.baidu.com/api/v1/repos/beluga/WeatherRF-PaddleScience/media/weights%2Ffreud.pdparams -o weights/weather_rf/freud.pdparams
```

| Checkpoint | Use | SHA256 |
| --- | --- | --- |
| `weather_rf.pdparams` | Full forecast model, including FREUD | `b7660c69b2c62167013e5133b2afb86af82e611b060f9d4f732d5e6ba6c8e3d5` |
| `freud.pdparams` | First-stage evaluation or stage-two initialization | `8fd43193acb04c5e52d5b0a0efe3cbf91cfdd55d9599e8a6a9705b76c58e340b` |

## Data

[SEVIR](https://registry.opendata.aws/sevir/) is publicly downloadable without an application. Download VIL HDF5 files, `CATALOG.csv`, and the published [test index](https://github.com/CompVis/weather-rf/blob/0d81a468299aa631d10feb55a52d170cf5881290/data/test_data.txt). The reference repository does not publish a separate `train_data.txt`. Following its dataset implementation, training excludes all test-event IDs from the catalog and uses 25-frame sliding windows from the remaining VIL events.

```bash
mkdir -p data/weather_rf
curl -fL https://raw.githubusercontent.com/CompVis/weather-rf/0d81a468299aa631d10feb55a52d170cf5881290/data/test_data.txt -o data/weather_rf/test_data.txt
curl -fL https://sevir.s3.amazonaws.com/CATALOG.csv -o data/weather_rf/CATALOG.csv

python examples/weather_rf/prepare_data.py \
  --data-dir /path/to/sevir --index data/weather_rf/test_data.txt \
  --output data/weather_rf_eval.npz --mode eval --limit 1
python examples/weather_rf/prepare_data.py \
  --data-dir /path/to/sevir --catalog data/weather_rf/CATALOG.csv \
  --test-index data/weather_rf/test_data.txt \
  --output data/weather_rf_train.npz --mode train --limit 32
```

Use `--offset` and `--limit` to select samples. The converter checks event IDs and normalizes uint8 VIL values to FP32 `[-1,1]`. Training retains all 25 frames. Forecast evaluation zeros future input frames and stores only the 13 future frames in `target`. For FREUD reconstruction evaluation, add `--stage freud` to retain all frames in the target.

Training sorts events by ID and enumerates start frames 0–24; `--limit 32` prepares a training example. `--data-dir` must contain the HDF5 files needed by the selected events. A custom training `--index` is also supported: each line is `filename,event_index,event_id,window_type`, where types 0/1/2 start at frames 0/12/24. Keep training events separate from test events.

## Inference and evaluation

```bash
python examples/weather_rf/weather_rf.py mode=infer \
  DATA.infer_path=data/weather_rf_eval.npz \
  INFER.pretrained_model_path=weights/weather_rf/weather_rf.pdparams
python examples/weather_rf/weather_rf.py mode=eval \
  DATA.eval_path=data/weather_rf_eval.npz \
  EVAL.pretrained_model_path=weights/weather_rf/weather_rf.pdparams
```

Predictions are written to `${output_dir}/prediction.npz` and contain all 25 frames. Evaluation scores future frames with RMSE, CRPS, SSIM, PSNR, CSI and HSS. RMSE/CRPS use the 0–1 scale. CRPS follows the reference's Gaussian ensemble definition and reduces to absolute error for a single member. CSI/HSS aggregate global contingency counts over six VIL thresholds. Forecasts use stochastic sampling controlled by `seed`. Add `use_cinn=true` to compile the RF network for inference or evaluation; the first call includes compilation time.

The default example uses 12→13 frames. For the original full-evaluation setting of 13→12 frames, prepare data with `--context-frames 13` and run with `MODEL.context_frames=13`. Both settings must agree. Cover every official test-index entry for a full test; the commands above prepare a small example.

For ten-member evaluation, save an ensemble and score all members together:

```bash
python examples/weather_rf/weather_rf.py mode=infer \
  output_dir=outputs_weather_rf/ensemble INFER.ensemble_size=10 \
  DATA.infer_path=data/weather_rf_eval.npz \
  INFER.pretrained_model_path=weights/weather_rf/weather_rf.pdparams

python examples/weather_rf/metrics.py \
  --prediction outputs_weather_rf/ensemble/prediction.npz \
  --target data/weather_rf_eval.npz --context-frames 12 \
  --batch-size 4 --device gpu --output outputs_weather_rf/ensemble/metrics.json
```

Ensemble outputs have shape `[N,E,1,25,384,384]`. The metric entry shuffles samples with seed 42 and scores image metrics in groups of four, matching the reference, while CSI/HSS use counts from the entire dataset. For 13→12, also set `--context-frames 13` in the metric command.

## Two-stage training

```bash
python examples/weather_rf/weather_rf.py --config-name freud_sevir mode=train \
  DATA.train_path=data/weather_rf_train.npz
python examples/weather_rf/weather_rf.py mode=train \
  DATA.train_path=data/weather_rf_train.npz \
  TRAIN.first_stage_path=weights/weather_rf/freud.pdparams
```

Stage two freezes FREUD and trains latent RF with randomly sampled time, Gaussian noise and conditioning frames. Set `TRAIN.epochs`, `TRAIN.iters_per_epoch`, `TRAIN.batch_size` and `TRAIN.learning_rate` for your training plan. Use `TRAIN.pretrained_model_path` to load parameters or `TRAIN.checkpoint_path` to resume training state.

## Forecast results

The complete Paddle SEVIR evaluation uses 12,159 sequences, ten ensemble members, 384×384 resolution, 13→12 frames, BF16 + CINN, 25 RF steps and 10 decoder steps.

| RMSE ↓ | CRPS ↓ | SSIM ↑ | PSNR ↑ | CSI ↑ | HSS ↑ |
| --- | --- | --- | --- | --- | --- |
| 0.059970 | 0.018665 | 0.783028 | 28.420345 | 0.386147 | 0.501124 |

RMSE/CRPS use the 0–1 scale; CSI/HSS aggregate the reference's six thresholds. The ten-member results use the ensemble metric protocol described above.

The figure compares observations with a single-member Paddle forecast using native Paddle weights on a real SEVIR test sequence, at forecast leads of 15, 30, 45 and 60 minutes:

![Paddle Weather RF forecast and observations](https://raw.githubusercontent.com/Belugaaaa/PaddleScience/feat/weather-rf/examples/weather_rf/images/paddle_forecast.png)

### Numerical alignment and CINN

On official weights, a real SEVIR event at 384×384, FP32 and shared explicit noise, complete forecast output relative L2 error against the reference is `6.54e-7`. Both stages' losses and selected parameter gradients, standard Solver training, and save/reload have been checked.

On RTX 3090 with input `[1,1,25,384,384]`, 25 RF steps and 10 decoder steps, compiling only the RF network gives dynamic/CINN output relative L2 error `2.84e-7`. Excluding compilation, after two warmup calls and three measured calls, mean end-to-end FP32 forecast time changes from 29.82 s to 25.66 s, approximately `1.16×`. These measurements use the single-event setup above.

Run the shared compiler regression with:

```bash
python test/cinn/run_cinn_test.py --cases weather_rf --devices 0 --iters 500 --warmup 5 --window 400,500
```

This case tests one RF Transformer block at the official channel sizes on a small synthetic grid, comparing dynamic/CINN inference and training. Use `use_cinn=true` above for complete forecasts.
