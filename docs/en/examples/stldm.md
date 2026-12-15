# STLDM precipitation nowcasting

[STLDM](https://openreview.net/forum?id=f4oJwXn3qg) combines a convolutional variational autoencoder, a video prediction backbone, and spatio-temporal latent diffusion for precipitation nowcasting. The default HKO configuration predicts 20 future radar frames from 5 historical frames at a resolution of 128×128.

## Background

Precipitation nowcasting uses recent radar observations to forecast the location, intensity and evolution of precipitation for short-term monitoring and warnings. STLDM generates future sequences in a compressed latent space to reduce the cost of pixel-space diffusion. A prediction backbone provides large-scale temporal conditioning, while spatial and temporal attention model radar structure and motion.

## Architecture, inputs and outputs

The model is registered as `ppsci.arch.STLDM` and combines three components:

| Component | Role | Default HKO configuration |
| --- | --- | --- |
| Convolutional VAE | Encode radar images and decode latent variables | 128×128 images to 32-channel 32×32 latents |
| SimVP prediction backbone | Predict future conditioning and a baseline from historical latents | 5 input / 20 output frames, temporal width 512 |
| Spatio-temporal U-Net | Generate future latents with spatial/temporal attention | Base width 64, channel multipliers `[1,2,4,8]` |

Inference uses a 50-step diffusion schedule, 20 DDIM steps and classifier-free guidance (CFG), followed by VAE decoding. Joint training optimizes VAE reconstruction and KL, backbone MSE, diffusion and prior objectives; the default diffusion target is `pred_v`. The model has approximately 80.98M trainable parameters.

| Array | Shape | Meaning |
| --- | --- | --- |
| `input` | `[N,5,1,128,128]` | Normalized historical radar sequence |
| `target` | `[N,20,1,128,128]` | Future reference sequence for training/evaluation |
| `prediction` | `[N,20,1,128,128]` | Forecast radar sequence |

Pixels are normalized to `[0,1]`. Arrays use batch, time, channel, height, width order. Outputs represent normalized radar intensity, not precipitation in millimeters.

## Environment

Install GPU PaddlePaddle and the PaddleScience dependencies. Run the commands below from the repository root. Set `NVIDIA_TF32_OVERRIDE=0` for FP32 numerical comparisons.

```sh
export PYTHONPATH="$PWD:$PYTHONPATH"
```

## Data

The complete HKO-7 dataset requires an application following the [official instructions](https://github.com/sxjscience/HKO-7#download-the-hko-7-dataset-and-use-the-iterator) and has not yet been obtained. Use the authors' public examples to run the workflow.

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

For training and evaluation, save separate training, validation, and test splits as normalized NumPy sequences with shape `[N,25,1,H,W]`, then use the script above to create separate NPZ files.

## Prediction

Download the Paddle checkpoint converted from the authors' official HKO weights from [AI Studio](https://aistudio.baidu.com/modelsdetail/56660). Its SHA256 is `0bfcae09f0f980c4a248612dc63b6afa64a0d282ab425d0be7e2d39a2c7ca0dc`:

```sh
curl -L --fail 'https://git.aistudio.baidu.com/api/v1/repos/beluga/STLDM-PaddleScience/media/weights%2Fstldm_hko.pdparams' \
  -o dataset/stldm/stldm_hko.pdparams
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

The existing `SupervisedValidator` reports MSE on normalized radar pixels. Migration precision comparisons currently use the authors' public radar examples.

## Forecast results

With the public checkpoint, default configuration and `seed=2026`, the two public examples give the following pixel MSE over 20 future frames. Metrics use normalized radar intensity in `[0,1]`.

| Public example | 20-frame MSE |
| --- | ---: |
| First sequence | 0.007806 |
| Second sequence | 0.009208 |

The figure shows future frames 1, 5, 10 and 20 of the first sequence. Reference radar images are on the top row and Paddle predictions on the bottom. Colors show normalized radar intensity.

![STLDM public example forecast](https://paddle-org.bj.bcebos.com/paddlescience/docs/stldm/prediction.png)

With matching explicit sampling noise, the full Paddle forecast differs from the reference implementation by approximately `2.1e-6` relative L2 error. These results use the public examples; the full HKO-7 test set requires an application.

## References

- [STLDM paper](https://openreview.net/forum?id=f4oJwXn3qg)
- [Official code and data instructions](https://github.com/sqfoo/stldm_official)
- [Official weights and sample data](https://huggingface.co/sqfoo/STLDM_official)

The original MIT license is retained in the module docstring of `ppsci/arch/stldm.py`.
