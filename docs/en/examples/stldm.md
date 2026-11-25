# STLDM

[STLDM](https://openreview.net/forum?id=f4oJwXn3qg) combines a convolutional variational autoencoder, a video prediction backbone, and spatio-temporal latent diffusion for precipitation nowcasting. The default HKO configuration predicts 20 future radar frames from 5 historical frames at a resolution of 128×128.

## Environment

Install GPU PaddlePaddle and the PaddleScience dependencies. Run the commands below from the repository root. Set `NVIDIA_TF32_OVERRIDE=0` for FP32 numerical comparisons.

## Data

Radar arrays use layout `[N, T, C, H, W]`, with `C=1` for the default model. Follow the official HKO preprocessing to normalize pixels to `[0, 1]`. Do not rescale already normalized data.

Download the two examples provided by the authors:

```sh
mkdir -p dataset/stldm
curl -L --fail 'https://huggingface.co/sqfoo/STLDM_official/resolve/cdb543e4f42ee754cb88f2c15abb74f0f987c98b/data/sample_data.npy' \
  -o dataset/stldm/sample_data.npy
python examples/stldm/prepare_data.py \
  --source dataset/stldm/sample_data.npy --output dataset/stldm/sample.npz
```

The script resizes 480×480 images to 128×128 using bilinear interpolation with `align_corners=False`, matching the reference. The resulting NPZ file contains `input` (`[N,5,1,128,128]`) and `target` (`[N,20,1,128,128]`) arrays, read by the existing `NPZDataset`.

For training and evaluation, prepare separate training, validation, and test splits with the same normalization and resolution. The two examples demonstrate the workflow; use a complete independent test set for task metrics.

## Prediction

Place the accompanying Paddle checkpoint `stldm_hko.pdparams` in `dataset/stldm/`:

```sh
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 python examples/stldm/stldm.py \
  mode=infer DATA.infer_path=dataset/stldm/sample.npz \
  INFER.pretrained_model_path=dataset/stldm/stldm_hko.pdparams \
  output_dir=outputs_stldm/predict
```

Predictions are saved in `outputs_stldm/predict/prediction.npz`. The `prediction` array has shape `[N,20,1,128,128]`. Sampling is stochastic; `seed` controls reproducibility within the same runtime environment.

Network parameters belong to `MODEL`, sampling parameters to `SAMPLING`, and data paths and runtime settings to `DATA` and `INFER`. Defaults use a 50-step diffusion schedule, 20 DDIM steps, and CFG. The coefficient `guidance_strength=1.0` follows the reference definition `(1+s) conditional - s unconditional`.

## Training

Prepare training data in the NPZ format above. Training uses the existing `SupervisedConstraint`, `FunctionalLoss`, Adam, and `Solver`, jointly optimizing VAE reconstruction, backbone prediction, diffusion, and prior losses:

```sh
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 python examples/stldm/stldm.py \
  mode=train DATA.train_path=dataset/stldm/train.npz \
  TRAIN.epochs=50 TRAIN.iters_per_epoch=2500 \
  output_dir=outputs_stldm/train
```

Set `TRAIN.pretrained_model_path=dataset/stldm/stldm_hko.pdparams` to initialize from pretrained weights. Resume with `TRAIN.checkpoint_path=outputs_stldm/train/checkpoints/latest`, without a file extension. Batch size, learning rate, and iteration count are configured under `TRAIN`.

## Evaluation

```sh
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 python examples/stldm/stldm.py \
  mode=eval DATA.eval_path=dataset/stldm/test.npz \
  EVAL.pretrained_model_path=outputs_stldm/train/checkpoints/latest.pdparams \
  output_dir=outputs_stldm/eval
```

The existing `SupervisedValidator` reports MSE on normalized radar pixels.

## References

- [STLDM paper](https://openreview.net/forum?id=f4oJwXn3qg)
- [Official code and data instructions](https://github.com/sqfoo/stldm_official)
- [Official weights and sample data](https://huggingface.co/sqfoo/STLDM_official)

The original MIT license is retained in `ppsci/arch/stldm_LICENSE`.
