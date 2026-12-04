# Mosaic global probabilistic weather forecasting

[Mosaic](https://github.com/maxxxzdn/mosaic) combines a HEALPix U-Net with local,
compressed and selected-block attention. The Paddle implementation is registered
as `ppsci.arch.Mosaic` and supports GQA, RoPE, interpolation and noise conditioning.

## Setup and data

Install PaddleScience and a CUDA-compatible Paddle build, then run:

```bash
python -m pip install -r examples/mosaic/requirements.txt
export PYTHONPATH="$PWD:$PYTHONPATH"
```

The ERA5 model uses two history frames with 82 variables on a 240-by-121 grid
and predicts the next 24 hours. The
[Paddle ERA5 package](https://github.com/Belugaaaa/PaddleScience/releases/download/mosaic-era5-v1.0.0/mosaic_era5_paddle.tar.gz)
contains the model configuration, Paddle weights with geometry buffers,
static fields and normalization statistics. Download it and extract selected
dates from public WeatherBench2 ERA5:

```bash
mkdir -p data/mosaic
curl -fL https://github.com/Belugaaaa/PaddleScience/releases/download/mosaic-era5-v1.0.0/mosaic_era5_paddle.tar.gz \
  -o data/mosaic/mosaic_era5_paddle.tar.gz
tar -xzf data/mosaic/mosaic_era5_paddle.tar.gz -C data/mosaic
(cd data/mosaic && sha256sum -c SHA256SUMS)
python examples/mosaic/prepare_data.py --samples 3 \
  --init-time 2020-01-02T00:00 --output data/mosaic/era5_samples.npz
```

## Train, evaluate and infer

The unified entry point is `examples/mosaic/mosaic.py`, configured through
`conf/mosaic.yaml`. Run from the repository root:

```bash
python examples/mosaic/mosaic.py mode=infer DATA.num_samples=1 output_dir=output/mosaic
python examples/mosaic/mosaic.py mode=eval output_dir=output/mosaic_eval
python examples/mosaic/mosaic.py mode=train output_dir=output/mosaic_lora \
  TRAIN.lora_rank=8 TRAIN.lora_alpha=16 TRAIN.epochs=1
```

The output includes physical and normalized forecasts, coordinates and per-variable
area-weighted RMSE. Add `INFER.rollout_steps=3 DATA.num_samples=1` for a 72-hour
autoregressive forecast. Evaluation uses all selected samples and writes
per-variable physical RMSE to `evaluation.json`.

The [example README](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/mosaic/README.md)
provides data path options, LoRA training instructions and results for selected dates.
The ERA5 base model has 214,184,448 parameters; rank-8 LoRA adds 1,837,056
trainable parameters. Training reuses PaddleScience's dataset, constraint and
Solver and supports weighted MSE, MAE and fair-CRPS. Set `DATA.train_path` to the
training samples and `MODEL.adapter_path` to load exported LoRA weights for inference.

Paper: *(Sparse) Attention to the Details: Preserving Spectral Fidelity in
ML-based Weather Forecasting Models*, ICML 2026. Original code: Apache-2.0.
