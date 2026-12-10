# Mosaic

[Mosaic](https://github.com/maxxxzdn/mosaic) 使用 HEALPix U-Net 和局部、压缩、
选块注意力进行全球概率天气预报。本实现注册为 `ppsci.arch.Mosaic`，
包含 GQA、RoPE、网格插值和条件噪声，支持 Paddle 格式权重推理及 LoRA 微调。

## 安装

先安装 PaddleScience 和适合本机 CUDA 的 Paddle，再在仓库根目录执行：

```bash
python -m pip install -r examples/mosaic/requirements.txt
export PYTHONPATH="$PWD:$PYTHONPATH"
```

## 数据和权重

ERA5 模型使用两帧历史、82 个变量，输入网格为 240×121，单步预报时效为 24 小时。
[星河 Paddle ERA5 权重包](https://aistudio.baidu.com/modelsdetail/56659)
包含 `model/config.json`、`model/model.pdparams`、静态场和归一化统计。
权重保留原模型的几何缓冲区。下载并解压后准备 ERA5 样本：

```bash
mkdir -p data/mosaic
curl -fL 'https://git.aistudio.baidu.com/api/v1/repos/beluga/Mosaic-PaddleScience/media/weights%2Fmosaic_era5_paddle.tar.gz' \
  -o data/mosaic/mosaic_era5_paddle.tar.gz
tar -xzf data/mosaic/mosaic_era5_paddle.tar.gz -C data/mosaic
(cd data/mosaic && sha256sum -c SHA256SUMS)

python examples/mosaic/prepare_data.py --samples 3 \
  --init-time 2020-01-02T00:00 --output data/mosaic/era5_samples.npz
```

数据脚本按日期从公开 WeatherBench2 ERA5 中读取历史场和预报目标，
输出物理单位的数据、经纬度和时间条件，无需下载完整数据集。

## 训练、评估与推理

统一入口为 `mosaic.py`，配置位于 `conf/mosaic.yaml`。
以下命令均在仓库根目录执行，可通过 `DATA.file_path`、
`DATA.train_path`、`DATA.eval_path`、`DATA.infer_path` 指定样本文件。

### 推理

```bash
python examples/mosaic/mosaic.py mode=infer DATA.num_samples=1 \
  output_dir=output/mosaic
```

输出 `prediction.npz` 包含归一化结果、反归一化预报和经纬度；
`inference.json` 记录逐变量的纬度加权 RMSE。增加 `INFER.rollout_steps=3`
可运行 72 小时滚动预报，期间只将模型输出作为后续历史场。

### 评估

```bash
python examples/mosaic/mosaic.py mode=eval output_dir=output/mosaic_eval
```

评估读取指定文件中的全部样本，在 `evaluation.json` 中保存物理单位下
逐变量的纬度加权 RMSE。`EVAL.members` 控制集合成员数，多个成员时评估集合平均预报。

### 全参数训练

从随机初始化开始训练时，设置 `MODEL.pretrained_model_path=null TRAIN.lora_rank=0`；
模型结构由 `MODEL.config_path` 指定，静态场由 `DATA.static_path` 指定。

以下命令从下载的 ERA5 权重继续训练，更新全部参数：

```bash
python examples/mosaic/mosaic.py mode=train output_dir=output/mosaic_train \
  DATA.train_path=data/mosaic/era5_samples.npz \
  TRAIN.lora_rank=0 TRAIN.recompute=true TRAIN.epochs=1
```

完整权重导出为 `output/mosaic_train/model.pdparams` 和 `config.json`。
评估或推理时设置 `MODEL.pretrained_model_path=output/mosaic_train/model.pdparams`
和 `MODEL.config_path=output/mosaic_train/config.json` 即可加载。

### LoRA 微调

```bash
python examples/mosaic/mosaic.py mode=train output_dir=output/mosaic_lora \
  TRAIN.epochs=1 TRAIN.lora_rank=8 TRAIN.lora_alpha=16 \
  TRAIN.learning_rate=0.001
```

训练使用 PaddleScience 的 `NamedArrayDataset`、`SupervisedConstraint` 和 `Solver`，
按批次遍历训练样本。支持加权 MSE、MAE 和 fair-CRPS
（`TRAIN.loss=crps TRAIN.members=2`），正式训练时用 `DATA.train_path` 指定训练集。
检查点保存在 `checkpoints/`，可通过 `TRAIN.checkpoint_path` 恢复训练。
加载导出的适配权重时，向推理命令增加
`MODEL.adapter_path=output/mosaic_lora`；适配权重需与同一基座配套使用。

## 参考结果

ERA5 基座有 214,184,448 个参数。rank=8、alpha=16 的 LoRA 适配有
1,837,056 个可训练参数。下表是相同输入和随机种子下，与原版参考在有限日期上的
24 小时预报对比；指标为各日期、各变量中最大的 RMSE 相对增幅。

| 初始日期 | 最大 RMSE 相对增幅 |
| --- | ---: |
| 2020-01-02 / 03 / 04 | 0.5462% |
| 2020-04-02 | 1.5526% |
| 2020-07-02 | 1.0420% |
| 2020-10-02 | 0.0179% |

## CINN 推理测试

```bash
python examples/mosaic/benchmark.py \
  --model data/mosaic/model --static data/mosaic/static_vars.npz \
  --stats data/mosaic/norm_stats_era5.npz --data data/mosaic/era5_samples.npz \
  --samples 3 --warmup 3 --steps 10 --atol 0.01 \
  --output output/mosaic_benchmark.json
```

脚本比较动态图和 CINN 的完整推理，记录首次编译耗时、稳定推理耗时、
归一化输出差异和物理单位 RMSE。`--atol` 是归一化输出逐点绝对差阈值，
可按所需精度调整。RTX 3090 的既有测量为 1465.53 / 1191.44 ms，
吞吐提升约 23.01%。

完整的应用背景、结构、输入输出和运行说明见
[中文案例文档](../../docs/zh/examples/mosaic.md)。

论文：*(Sparse) Attention to the Details: Preserving Spectral Fidelity in
ML-based Weather Forecasting Models*, ICML 2026。原始代码采用 Apache-2.0 许可。
