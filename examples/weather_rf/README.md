# Weather RF

[English](./README_en.md)

Weather RF 使用 FREUD 编码器/生成解码器和潜空间 Rectified Flow Transformer，完成降水临近预报。
默认使用前 12 帧预测后 13 帧，SEVIR VIL 分辨率为 384×384。

- 论文：[Probabilistic Precipitation Nowcasting with Rectified Flow Transformers](https://arxiv.org/abs/2605.31204)
- 原实现：[CompVis/weather-rf](https://github.com/CompVis/weather-rf)，本实现对应 `original_model`。
- 原始权重：[CompVis/weather-rf](https://huggingface.co/CompVis/weather-rf)，文件 `original_freud.pt`、`original_lsm.pt`。

原代码限个人/科研非商业用途，详见[原项目许可证](https://github.com/CompVis/weather-rf/blob/0d81a468299aa631d10feb55a52d170cf5881290/LICENSE)，许可全文保留在 `ppsci/arch/weather_rf.py` 的文件头；
原始权重为 [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。下载和使用前请阅读并接受相应许可。

原作者为 Johannes Schusterbauer、Jannik Wiese、Nick Stracke、Timy Phan 和
Björn Ommer，来自慕尼黑大学 CompVis 团队；本实现基于上述 CVPR 2026 论文。

## 应用背景

降水临近预报根据近期雷达观测预测未来降水演变，可用于暴雨预警和短时调度。
降水的移动、增强和消散具有不确定性，单一预测容易将局地强降水平滑化。
Weather RF 通过多次采样生成不同的可能演变，既给出预报，也支持用集合结果评估不确定性。
SEVIR 的 VIL 帧间隔为 5 分钟，默认 12→13 帧设置预测未来 65 分钟。

## 模型结构

模型分为两个阶段：

1. FREUD 的逐帧编码器独立压缩每帧观测，避免未来信息泄漏；联合生成解码器通过 Rectified Flow 重建视频，保持时间连续性。
2. 潜空间 RF Transformer 使用已观测帧作为条件，通过空间/时间分解注意力、三维 RoPE 和条件归一化预测流速度；Euler 积分生成未来潜变量，再交给 FREUD 解码。

第一阶段训练 FREUD 重建，第二阶段冻结 FREUD 并训练潜空间预报模型。
推理时，两阶段分别从显式噪声采样；改变随机种子可生成不同集合成员。

### 输入输出

| 名称 | 形状 | 含义 |
| --- | --- | --- |
| `video` | `[N,1,25,384,384]` | VIL 序列，归一化到 `[-1,1]`；预报时仅前 12 帧为观测，未来输入置零 |
| 潜变量 | `[N,4,25,48,48]` | FREUD 空间压缩后的表示 |
| `prediction` | `[N,1,25,384,384]` | 完整生成序列，预报评估只取后 13 帧 |
| `target` | `[N,1,13,384,384]` | 预报评估目标；FREUD 重建评估时包含全部 25 帧 |

`N` 为批大小；完整评估采用的 13→12 帧设置见下方说明。

## 环境

按照仓库首页安装 PaddlePaddle 和 PaddleScience，数据准备另需 `h5py`。以下命令均在仓库根目录执行。

在已安装 PaddlePaddle 的环境中，安装本分支的 PaddleScience：

```bash
python -m pip install -e .
python -m pip install h5py
```

本例复用 PaddleScience 的 `NPZDataset`、`SupervisedConstraint`、`SupervisedValidator`、`FunctionalLoss`、`RMSE`、`Adam` 和 `Solver`，分别通过配置运行训练、评估和推理。

## 权重准备

从[星河模型库](https://aistudio.baidu.com/modelsdetail/56661)下载 Paddle 原生权重，无需安装 PyTorch 或自行转换：

```bash
mkdir -p weights/weather_rf
curl -fL https://git.aistudio.baidu.com/api/v1/repos/beluga/WeatherRF-PaddleScience/media/weights%2Fweather_rf.pdparams -o weights/weather_rf/weather_rf.pdparams
curl -fL https://git.aistudio.baidu.com/api/v1/repos/beluga/WeatherRF-PaddleScience/media/weights%2Ffreud.pdparams -o weights/weather_rf/freud.pdparams
```

| 权重 | 用途 | SHA256 |
| --- | --- | --- |
| `weather_rf.pdparams` | 完整预报模型，已包含 FREUD 参数 | `b7660c69b2c62167013e5133b2afb86af82e611b060f9d4f732d5e6ba6c8e3d5` |
| `freud.pdparams` | 第一阶段评估或第二阶段训练初始化 | `8fd43193acb04c5e52d5b0a0efe3cbf91cfdd55d9599e8a6a9705b76c58e340b` |

## 数据

SEVIR 可从 [官方公开数据源](https://registry.opendata.aws/sevir/) 下载，无需申请。
下载 VIL HDF5 文件、`CATALOG.csv` 和原实现公开的 [test_data.txt](https://github.com/CompVis/weather-rf/blob/0d81a468299aa631d10feb55a52d170cf5881290/data/test_data.txt)。
评估按该清单获取对应 HDF5 文件；原仓库未提供独立的 `train_data.txt`，训练按其数据集实现从目录表中排除测试事件，使用其余 VIL 事件的 25 帧滑动窗口。
转换为现有 `NPZDataset` 可读取的格式：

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

`--limit` 和 `--offset` 指定本次转换的样本范围。完整测试需要覆盖官方测试列表全部条目。
训练按事件 ID 排序，再按起始帧 0–24 排列；`--limit 32` 仅准备训练示例。
`--data-dir` 应包含所选事件的 HDF5 文件，准备更多样本时需下载相应文件。
已有自定义训练索引时也可使用 `--index`，每行格式为 `文件名,文件内序号,事件ID,窗口类型`，窗口类型 0/1/2 分别从第 0/12/24 帧开始；训练事件应与测试事件分离。
`video` 为 FP32 `[N,1,25,384,384]`，归一化到 `[-1,1]`。
训练文件包含完整序列；预报评估文件将未来输入置零，`target` 仅包含后 13 帧。
FREUD 重建评估使用 `--stage freud`，其 `target` 包含完整序列。

## 预报与评估

使用下载的 Paddle 原生权重（`.pdparams`）：

```bash
python examples/weather_rf/weather_rf.py mode=infer \
  DATA.infer_path=data/weather_rf_eval.npz \
  INFER.pretrained_model_path=weights/weather_rf/weather_rf.pdparams

python examples/weather_rf/weather_rf.py mode=eval \
  DATA.eval_path=data/weather_rf_eval.npz \
  EVAL.pretrained_model_path=weights/weather_rf/weather_rf.pdparams
```

预测结果保存为 `${output_dir}/prediction.npz`，包含全部 25 帧。
评估仅计算未来帧，输出 RMSE、CRPS、SSIM、PSNR、CSI 和 HSS；RMSE/CRPS 使用 0–1 尺度。
其中 CRPS 使用原实现的 Gaussian 集合分布定义，单成员时退化为绝对误差；CSI/HSS 汇总六个 VIL 阈值的全局计数。
预报包含随机采样，`seed` 控制随机种子。评估和推理可添加 `use_cinn=true` 编译 RF 网络；
首次运行包含编译时间。

默认示例为 12→13 帧。若采用原仓库完整评估的 13→12 帧设置，数据转换时添加 `--context-frames 13`，推理或评估时同时添加 `MODEL.context_frames=13`；两个设置应保持一致。

十成员集合评估先保存预报，再对全部成员统一计算指标：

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

集合输出形状为 `[N,E,1,25,384,384]`。指标入口按原实现以 seed=42 打乱样本、每批 4 条计算图像指标，并在全部样本上汇总 CSI/HSS 计数；13→12 设置需同时将指标命令的 `--context-frames` 改为 13。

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

## 预测效果

以下为 Paddle 端完整 SEVIR 测试的十成员集合结果：12,159 个序列、384×384、13→12 帧，BF16 + CINN，RF 25 步、解码器 10 步。

| RMSE ↓ | CRPS ↓ | SSIM ↑ | PSNR ↑ | CSI ↑ | HSS ↑ |
| --- | --- | --- | --- | --- | --- |
| 0.059970 | 0.018665 | 0.783028 | 28.420345 | 0.386147 | 0.501124 |

RMSE/CRPS 为 0–1 尺度，CSI/HSS 按原实现六个阈值汇总。十成员集合结果使用上述集合指标入口的口径。

下图为 Paddle 原生权重在真实 SEVIR 测试序列上的单成员预报，展示未来第 15、30、45 和 60 分钟的观测与预测：

![Paddle Weather RF 预报与观测](https://raw.githubusercontent.com/Belugaaaa/PaddleScience/feat/weather-rf/examples/weather_rf/images/paddle_forecast.png)

### 数值对齐与 CINN

使用官方权重、真实 SEVIR 事件、FP32 和共享显式噪声，完整 `384×384` 预报输出相对原实现的 L2 误差为 `6.54e-7`。FREUD 和潜空间 RF 的损失、选定参数梯度，以及标准 Solver 训练和保存加载均已核验。

在 RTX 3090 上，输入 `[1,1,25,384,384]`、RF 25 步、解码器 10 步，仅编译 RF 网络，FP32 完整预报动态/CINN 输出相对 L2 为 `2.84e-7`。排除首次编译、预热 2 次后测量 3 次，平均耗时由 29.82 s 降为 25.66 s，加速约 `1.16×`。该结果对应上述单事件配置。

仓库统一编译器回归用例可运行：

```bash
python test/cinn/run_cinn_test.py --cases weather_rf --devices 0 --iters 500 --warmup 5 --window 400,500
```

该用例使用官方尺寸的单个 RF Transformer block 和小网格合成输入，检查推理与训练的动态图/CINN 一致性；完整预报使用上文的 `use_cinn=true`。
