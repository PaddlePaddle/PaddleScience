# Weather RF

[简体中文](https://github.com/Belugaaaa/PaddleScience/blob/feat/weather-rf/examples/weather_rf/README.md)

Weather RF combines a frame-wise FREUD encoder/generative decoder with a latent Rectified Flow Transformer for precipitation nowcasting. The example observes 12 radar frames and predicts the following 13 at 384×384 resolution.

- Paper: [Probabilistic Precipitation Nowcasting with Rectified Flow Transformers](https://arxiv.org/abs/2605.31204).
- Reference: [CompVis/weather-rf](https://github.com/CompVis/weather-rf), revision `0d81a468299aa631d10feb55a52d170cf5881290`, `original_model` implementation.
- Weights: [CompVis/weather-rf](https://huggingface.co/CompVis/weather-rf), `original_lsm.pt` and `original_freud.pt`.

The source is limited to personal/scientific non-commercial research under the [original license](https://github.com/CompVis/weather-rf/blob/0d81a468299aa631d10feb55a52d170cf5881290/LICENSE), preserved in `ppsci/arch/weather_rf.LICENSE`. Weights use [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Read and accept the applicable terms before downloading or using them.

Originally developed by Johannes Schusterbauer, Jannik Wiese, Nick Stracke,
Timy Phan, Björn Ommer / Ludwig-Maximilians-Universität München (CompVis).
Based on the methods described in: Probabilistic Precipitation Nowcasting with
Rectified Flow Transformers, CVPR 2026 (https://arxiv.org/abs/2605.31204).

## Architecture and environment

Install PaddlePaddle and PaddleScience following the repository instructions. Data preparation also requires `h5py`. Run all commands from the repository root.

With PaddlePaddle installed, install PaddleScience from this branch:

```bash
python -m pip install -e .
python -m pip install h5py
```

FREUD encodes radar frames into spatially compressed latents. The RF Transformer completes future latents conditioned on observations, and a generative decoder reconstructs the radar sequence. The input `video` has shape `[N,1,25,384,384]`, the latent shape is `[N,4,25,48,48]`, and `prediction` has the same shape as the input with values in `[-1,1]`.

Training, evaluation and inference reuse PaddleScience's `NPZDataset`, `SupervisedConstraint`, `SupervisedValidator`, `FunctionalLoss`, `RMSE`, `Adam` and `Solver`.

## Weights

Download the two official checkpoint files into `weights/weather_rf/`. Export them in a PyTorch environment, then convert them in a PaddleScience environment. The two commands may use separate Python environments; model execution only requires PaddleScience.

```bash
# PyTorch environment
python examples/weather_rf/convert_weights.py export \
  --source weights/weather_rf/original_lsm.pt \
  --output weights/weather_rf/weather_rf.npz
python examples/weather_rf/convert_weights.py export \
  --source weights/weather_rf/original_freud.pt \
  --output weights/weather_rf/freud.npz

# PaddleScience environment
python examples/weather_rf/convert_weights.py convert \
  --source weights/weather_rf/weather_rf.npz \
  --output weights/weather_rf/weather_rf.pdparams
python examples/weather_rf/convert_weights.py convert --model freud \
  --source weights/weather_rf/freud.npz \
  --output weights/weather_rf/freud.pdparams
```

The LSM checkpoint already includes the first-stage weights. The separate FREUD checkpoint can initialize stage-two training or run first-stage evaluation. Conversion checks every key, shape, finite value and shared tensor, transposing only linear weights.

## Data

[SEVIR](https://registry.opendata.aws/sevir/) is publicly downloadable without an application. Obtain the VIL HDF5 files referenced by the original [training](https://github.com/CompVis/weather-rf/blob/0d81a468299aa631d10feb55a52d170cf5881290/data/train_data.txt) and [test](https://github.com/CompVis/weather-rf/blob/0d81a468299aa631d10feb55a52d170cf5881290/data/test_data.txt) indices.

```bash
python examples/weather_rf/prepare_data.py \
  --data-dir /path/to/sevir --index /path/to/test_data.txt \
  --output data/weather_rf_eval.npz --mode eval --limit 1
python examples/weather_rf/prepare_data.py \
  --data-dir /path/to/sevir --index /path/to/train_data.txt \
  --output data/weather_rf_train.npz --mode train --limit 32
```

Use `--offset` and `--limit` to select samples. The converter checks event IDs and normalizes uint8 VIL values to FP32 `[-1,1]`. Training retains all 25 frames. Forecast evaluation zeros future input frames and stores only the 13 future frames in `target`. For FREUD reconstruction evaluation, add `--stage freud` to retain all frames in the target.

## Inference and evaluation

```bash
python examples/weather_rf/weather_rf.py mode=infer \
  DATA.infer_path=data/weather_rf_eval.npz \
  INFER.pretrained_model_path=weights/weather_rf/weather_rf.pdparams
python examples/weather_rf/weather_rf.py mode=eval \
  DATA.eval_path=data/weather_rf_eval.npz \
  EVAL.pretrained_model_path=weights/weather_rf/weather_rf.pdparams
```

Predictions are written to `${output_dir}/prediction.npz` and contain all 25 frames. RMSE scores the future frames in normalized units; multiply by 127.5 to obtain the 0–255 VIL scale. Forecasts use stochastic sampling controlled by `seed`. Add `use_cinn=true` to compile the RF network for inference or evaluation; the first call includes compilation time.

The default example uses 12→13 frames. For the original full-evaluation setting of 13→12 frames, prepare data with `--context-frames 13` and run with `MODEL.context_frames=13`. Both settings must agree. Cover every official test-index entry for a full test; the commands above prepare a small example.

## Two-stage training

```bash
python examples/weather_rf/weather_rf.py --config-name freud_sevir mode=train \
  DATA.train_path=data/weather_rf_train.npz
python examples/weather_rf/weather_rf.py mode=train \
  DATA.train_path=data/weather_rf_train.npz \
  TRAIN.first_stage_path=weights/weather_rf/freud.pdparams
```

Stage two freezes FREUD and trains latent RF with randomly sampled time, Gaussian noise and conditioning frames. Set `TRAIN.epochs`, `TRAIN.iters_per_epoch`, `TRAIN.batch_size` and `TRAIN.learning_rate` for your training plan. Use `TRAIN.pretrained_model_path` to load parameters or `TRAIN.checkpoint_path` to resume training state.

## Validation

On official weights, a real SEVIR event at 384×384, FP32 and shared explicit noise, complete forecast output relative L2 error against the reference is `6.54e-7`. Both stages' losses and selected parameter gradients, standard Solver training, and save/reload have been checked.

On RTX 3090 with input `[1,1,25,384,384]`, 25 RF steps and 10 decoder steps, compiling only the RF network gives dynamic/CINN output relative L2 error `2.84e-7`. Excluding compilation, after two warmup calls and three measured calls, mean end-to-end FP32 forecast time changes from 29.82 s to 25.66 s, approximately `1.16×`. These measurements use the single-event setup above.
