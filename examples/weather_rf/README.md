# Weather RF

[English](https://github.com/Belugaaaa/PaddleScience/blob/feat/weather-rf/examples/weather_rf/README_en.md)

Weather RF 使用 FREUD 编码器/生成解码器和潜空间 Rectified Flow Transformer，完成降水临近预报。
默认使用前 12 帧预测后 13 帧，SEVIR VIL 分辨率为 384×384。

- 论文：[Probabilistic Precipitation Nowcasting with Rectified Flow Transformers](https://arxiv.org/abs/2605.31204)
- 原实现：[CompVis/weather-rf](https://github.com/CompVis/weather-rf)，本实现对应 `original_model`。
- 原始权重：[CompVis/weather-rf](https://huggingface.co/CompVis/weather-rf)，文件 `original_freud.pt`、`original_lsm.pt`。

原代码限个人/科研非商业用途，详见[原项目许可证](https://github.com/CompVis/weather-rf/blob/0d81a468299aa631d10feb55a52d170cf5881290/LICENSE)，本仓库在 `ppsci/arch/weather_rf.LICENSE` 保留全文；
原始权重为 [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。下载和使用前请阅读并接受相应许可。

Originally developed by Johannes Schusterbauer, Jannik Wiese, Nick Stracke,
Timy Phan, Björn Ommer / Ludwig-Maximilians-Universität München (CompVis).
Based on the methods described in: Probabilistic Precipitation Nowcasting with
Rectified Flow Transformers, CVPR 2026 (https://arxiv.org/abs/2605.31204).

## 环境与模型结构

按照仓库首页安装 PaddlePaddle 和 PaddleScience，数据准备另需 `h5py`。以下命令均在仓库根目录执行。

在已安装 PaddlePaddle 的环境中，安装本分支的 PaddleScience：

```bash
python -m pip install -e .
python -m pip install h5py
```

FREUD 逐帧将雷达图像编码为低分辨率潜变量，潜空间 RF Transformer 根据已观测帧补全未来潜变量，生成解码器再重建雷达序列。输入 `video` 为 `[N,1,25,384,384]`，潜变量为 `[N,4,25,48,48]`，输出 `prediction` 与输入形状一致、范围为 `[-1,1]`。

本例复用 PaddleScience 的 `NPZDataset`、`SupervisedConstraint`、`SupervisedValidator`、`FunctionalLoss`、`RMSE`、`Adam` 和 `Solver`，分别通过配置运行训练、评估和推理。

## 权重准备

从上述官方模型页面下载 `original_lsm.pt` 和 `original_freud.pt` 到 `weights/weather_rf/`。
在安装 PyTorch 的环境中导出权重，再在 PaddleScience 环境中转换。两步可以使用不同的 Python 环境，模型运行不依赖 PyTorch。

```bash
# PyTorch 环境：导出官方权重
python examples/weather_rf/convert_weights.py export \
  --source weights/weather_rf/original_lsm.pt \
  --output weights/weather_rf/weather_rf.npz
python examples/weather_rf/convert_weights.py export \
  --source weights/weather_rf/original_freud.pt \
  --output weights/weather_rf/freud.npz

# PaddleScience 环境：生成 Paddle 原生参数
python examples/weather_rf/convert_weights.py convert \
  --source weights/weather_rf/weather_rf.npz \
  --output weights/weather_rf/weather_rf.pdparams
python examples/weather_rf/convert_weights.py convert --model freud \
  --source weights/weather_rf/freud.npz \
  --output weights/weather_rf/freud.pdparams
```

`original_lsm.pt` 已包含预报网络和第一阶段参数；单独转换的 FREUD 参数用于第一阶段评估或第二阶段训练初始化。转换会检查全部参数名、形状、有限值和共享参数一致性，仅转置线性层权重。

## 数据

SEVIR 可从 [官方公开数据源](https://registry.opendata.aws/sevir/) 下载，无需申请。
下载 VIL HDF5 文件和原实现的 [train_data.txt](https://github.com/CompVis/weather-rf/blob/0d81a468299aa631d10feb55a52d170cf5881290/data/train_data.txt)、[test_data.txt](https://github.com/CompVis/weather-rf/blob/0d81a468299aa631d10feb55a52d170cf5881290/data/test_data.txt)。
按官方列表中的文件名获取对应文件，然后转换为现有 `NPZDataset` 可读取的格式：

```bash
python examples/weather_rf/prepare_data.py \
  --data-dir /path/to/sevir --index /path/to/test_data.txt \
  --output data/weather_rf_eval.npz --mode eval --limit 1

python examples/weather_rf/prepare_data.py \
  --data-dir /path/to/sevir --index /path/to/train_data.txt \
  --output data/weather_rf_train.npz --mode train --limit 32
```

`--limit` 和 `--offset` 指定本次转换的样本范围。完整测试需要覆盖官方测试列表全部条目。
`video` 为 FP32 `[N,1,25,384,384]`，归一化到 `[-1,1]`。
训练文件包含完整序列；预报评估文件将未来输入置零，`target` 仅包含后 13 帧。
FREUD 重建评估使用 `--stage freud`，其 `target` 包含完整序列。

## 预报与评估

使用转换后的 Paddle 原生权重（`.pdparams`）：

```bash
python examples/weather_rf/weather_rf.py mode=infer \
  DATA.infer_path=data/weather_rf_eval.npz \
  INFER.pretrained_model_path=weights/weather_rf/weather_rf.pdparams

python examples/weather_rf/weather_rf.py mode=eval \
  DATA.eval_path=data/weather_rf_eval.npz \
  EVAL.pretrained_model_path=weights/weather_rf/weather_rf.pdparams
```

预测结果保存为 `${output_dir}/prediction.npz`，包含全部 25 帧。
评估仅计算后 13 帧，RMSE 使用归一化尺度；乘以 127.5 可换算为 VIL 的 0–255 尺度。
预报包含随机采样，`seed` 控制随机种子。评估和推理可添加 `use_cinn=true` 编译 RF 网络；
首次运行包含编译时间。

默认示例为 12→13 帧。若采用原仓库完整评估的 13→12 帧设置，数据转换时添加 `--context-frames 13`，推理或评估时同时添加 `MODEL.context_frames=13`；两个设置应保持一致。

## 两阶段训练

```bash
python examples/weather_rf/weather_rf.py --config-name freud_sevir mode=train \
  DATA.train_path=data/weather_rf_train.npz

python examples/weather_rf/weather_rf.py mode=train \
  DATA.train_path=data/weather_rf_train.npz \
  TRAIN.first_stage_path=weights/weather_rf/freud.pdparams
```

第二阶段冻结 FREUD，训练潜空间 RF。训练期间按原实现抽取时间点、Gaussian 噪声及随机条件帧。
`TRAIN.epochs`、`TRAIN.iters_per_epoch`、`TRAIN.batch_size` 和 `TRAIN.learning_rate` 可按训练计划调整。
`TRAIN.pretrained_model_path` 加载相应阶段的 Paddle 参数，`TRAIN.checkpoint_path` 恢复训练状态。

## 验证结果

使用官方权重、真实 SEVIR 事件、FP32 和共享显式噪声，完整 `384×384` 预报输出相对原实现的 L2 误差为 `6.54e-7`。FREUD 和潜空间 RF 的损失、选定参数梯度，以及标准 Solver 训练和保存加载均已核验。

在 RTX 3090 上，输入 `[1,1,25,384,384]`、RF 25 步、解码器 10 步，仅编译 RF 网络，FP32 完整预报动态/CINN 输出相对 L2 为 `2.84e-7`。排除首次编译、预热 2 次后测量 3 次，平均耗时由 29.82 s 降为 25.66 s，加速约 `1.16×`。该结果对应上述单事件配置。
