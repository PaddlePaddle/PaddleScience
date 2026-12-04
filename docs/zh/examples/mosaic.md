# Mosaic 全球概率天气预报

[Mosaic](https://github.com/maxxxzdn/mosaic) 使用 HEALPix U-Net 和局部、压缩、
选块注意力进行全球概率天气预报。本实现注册为 `ppsci.arch.Mosaic`，
提供 GQA、RoPE、网格插值、条件噪声及 LoRA 微调。

## 安装和数据

先安装 PaddleScience 和适合本机 CUDA 的 Paddle，再执行：

```bash
python -m pip install -r examples/mosaic/requirements.txt
export PYTHONPATH="$PWD:$PYTHONPATH"
```

ERA5 模型使用两帧历史和 82 个变量，网格为 240×121，单步预报为 24 小时。
[Paddle ERA5 权重包](https://github.com/Belugaaaa/PaddleScience/releases/download/mosaic-era5-v1.0.0/mosaic_era5_paddle.tar.gz)
包含模型配置、Paddle 权重（含几何缓冲区）、静态场和归一化统计。
下载后，数据脚本从公开 WeatherBench2 ERA5 中按日期读取样本：

```bash
mkdir -p data/mosaic
curl -fL https://github.com/Belugaaaa/PaddleScience/releases/download/mosaic-era5-v1.0.0/mosaic_era5_paddle.tar.gz \
  -o data/mosaic/mosaic_era5_paddle.tar.gz
tar -xzf data/mosaic/mosaic_era5_paddle.tar.gz -C data/mosaic
(cd data/mosaic && sha256sum -c SHA256SUMS)
python examples/mosaic/prepare_data.py --samples 3 \
  --init-time 2020-01-02T00:00 --output data/mosaic/era5_samples.npz
```

## 运行

统一入口为 `examples/mosaic/mosaic.py`，配置为 `conf/mosaic.yaml`。
在仓库根目录运行：

```bash
python examples/mosaic/mosaic.py mode=infer DATA.num_samples=1 output_dir=output/mosaic
python examples/mosaic/mosaic.py mode=eval output_dir=output/mosaic_eval
python examples/mosaic/mosaic.py mode=train output_dir=output/mosaic_lora \
  TRAIN.lora_rank=8 TRAIN.lora_alpha=16 TRAIN.epochs=1
```

输出包含物理单位及归一化的预报、经纬度和逐变量纬度加权 RMSE。
推理时增加 `INFER.rollout_steps=3 DATA.num_samples=1` 可运行 72 小时滚动预报。
评估读取全部样本，结果保存在 `evaluation.json`。

数据路径、LoRA 训练及参考结果见
[案例 README](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/mosaic/README.md)。
ERA5 基座有 214,184,448 个参数，rank-8 LoRA 增加 1,837,056 个可训练参数。
训练复用 PaddleScience 的数据加载、约束和 Solver，支持加权 MSE、MAE 和 fair-CRPS。
通过 `DATA.train_path` 指定训练集，推理时通过 `MODEL.adapter_path` 加载 LoRA 适配权重。

论文：*(Sparse) Attention to the Details: Preserving Spectral Fidelity in
ML-based Weather Forecasting Models*, ICML 2026。原始代码采用 Apache-2.0 许可。
