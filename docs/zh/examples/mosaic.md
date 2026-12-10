# Mosaic 全球概率天气预报

## 应用背景

[Mosaic](https://github.com/maxxxzdn/mosaic) 面向全球中期概率天气预报，根据历史大气状态预测未来的温度、风、气压和高空变量。天气场包含不同空间尺度的结构；模型通过稀疏注意力保留局地细节，同时建模远距离天气系统之间的联系。条件噪声用于生成多个集合成员，表达预报的不确定性。

本案例使用作者的 ERA5 基座，在 1.5° 经纬网格上根据两帧相隔 24 小时的历史场，预测下一帧 24 小时后的天气。重复将预测结果作为下一步输入，可以获得更长时效的滚动预报。

## 模型结构

模型注册为 `ppsci.arch.Mosaic`。首先将经纬网格上的气象场与静态条件插值到 HEALPix 球面网格，再经 Transformer U-Net 编码、降采样和解码，最后映射回原经纬网格。模型直接预测下一时刻状态。

每个注意力模块组合三种分支：局部注意力处理相邻区域；压缩注意力聚合大尺度信息；选块注意力按内容选择远处的细粒度区域。GQA 共享键值头，RoPE 编码空间位置，条件噪声注入前馈网络。ERA5 基座共有 214,184,448 个参数。

| 阶段 | HEALPix Nside | 隐藏维度 | 注意力头数 | 编码 / 解码层数 |
| --- | ---: | ---: | ---: | --- |
| 第一级 | 64 | 768 | 12 | 4 / 2 |
| 第二级 | 32 | 1024 | 16 | 4 / 2 |
| 瓶颈 | 16 | 1280 | 20 | 2 层 |

### 输入与输出

82 个气象变量包括 4 个地表变量，以及 13 个气压层上的位势、比湿、温度、水平风和垂直速度共 78 个变量。地表位势、海陆掩膜和土壤类型作为静态条件，变量顺序由权重包的 `model/config.json` 定义。

| 数据 | 形状 | 含义 |
| --- | --- | --- |
| NPZ `state` | `[N,2,240,121,82]` | 两帧历史场，物理单位 |
| NPZ `target` | `[N,240,121,82]` | 下一时刻的参考场 |
| NPZ `time` | `[N,2]` | 日内、年内时间条件 |
| 输出 `forecast` | `[N,E,240,121,82]` | 单步预报，E 为集合成员数 |

经度轴在纬度轴之前。数据加载时使用配套统计量归一化；推理输出同时保留归一化值与反归一化后的物理量。统一入口通过仓库已有的数据集和 Solver 完成批处理。

## 安装、数据和权重

先安装 PaddleScience 和适合本机 CUDA 的 Paddle，再在仓库根目录执行：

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

[星河 Paddle ERA5 权重包](https://aistudio.baidu.com/modelsdetail/56659) 包含模型配置、Paddle 权重及几何缓冲区、静态场和归一化统计。预报样本由 `prepare_data.py` 从公开 WeatherBench2 ERA5 按日期读取，权重包不包含完整 ERA5 数据集。

数据脚本输出 `state`、`target`、`time`、`longitude` 和 `latitude`。训练、验证和测试应分别选择日期并保存为独立 NPZ，通过 `DATA.train_path`、`DATA.eval_path` 和 `DATA.infer_path` 指定。下面的公开样本可用于体验流程。

## 训练

统一入口为 `examples/mosaic/mosaic.py`，配置为 `examples/mosaic/conf/mosaic.yaml`。

### 全参数训练

从头训练时设置 `MODEL.pretrained_model_path=null TRAIN.lora_rank=0`，模型将随机初始化。
可通过 `MODEL.config_path` 修改网络参数，并提供匹配的静态场和归一化统计。

设置 `TRAIN.lora_rank=0` 可以直接训练全部参数。以下命令从下载的 ERA5 基座继续训练，使用梯度重计算减少显存占用：

```bash
python examples/mosaic/mosaic.py mode=train \
  DATA.train_path=data/mosaic/era5_samples.npz \
  TRAIN.lora_rank=0 TRAIN.learning_rate=0.001 TRAIN.epochs=1 \
  TRAIN.recompute=true output_dir=output/mosaic_train
```

训练按批次遍历数据，复用 `NamedArrayDataset`、`SupervisedConstraint`、优化器和 `Solver`。默认使用纬度和变量加权 MSE；通过 `TRAIN.loss=mae` 使用 MAE，通过 `TRAIN.loss=crps TRAIN.members=2` 使用 fair-CRPS。模型以单步目标训练。

完整权重与配置导出到输出目录的 `model.pdparams` 和 `config.json`。推理或评估时设置 `MODEL.pretrained_model_path=output/mosaic_train/model.pdparams MODEL.config_path=output/mosaic_train/config.json` 加载。

### LoRA 微调

默认使用 rank-8 LoRA，只更新 1,837,056 个适配参数：

```bash
python examples/mosaic/mosaic.py mode=train \
  DATA.train_path=data/mosaic/era5_samples.npz \
  TRAIN.lora_rank=8 TRAIN.lora_alpha=16 TRAIN.epochs=1 \
  output_dir=output/mosaic_lora
```

适配权重保存为 `adapter.pdparams` 和 `adapter_config.json`；在推理或评估命令中增加 `MODEL.adapter_path=output/mosaic_lora` 即可加载。训练检查点位于 `checkpoints/`，恢复训练时设置 `TRAIN.checkpoint_path=输出目录/checkpoints/latest`，并保持相同的 LoRA 配置。

## 评估与预测

```bash
python examples/mosaic/mosaic.py mode=eval \
  DATA.eval_path=data/mosaic/era5_samples.npz output_dir=output/mosaic_eval
python examples/mosaic/mosaic.py mode=infer DATA.num_samples=1 \
  DATA.infer_path=data/mosaic/era5_samples.npz output_dir=output/mosaic
```

评估对指定样本计算逐变量、纬度加权的物理单位 RMSE，写入 `evaluation.json`。设置 `EVAL.members` 大于 1 时评估集合平均预报。预测写入 `prediction.npz`，包含 `forecast`、`normalized`、`longitude` 和 `latitude`；逐变量误差保存在 `inference.json`。

72 小时滚动预测使用连续日期的目标作为评估参考，并将每步预测反馈到下一步输入：

```bash
python examples/mosaic/mosaic.py mode=infer DATA.num_samples=1 \
  INFER.rollout_steps=3 output_dir=output/mosaic_72h
```

### 预测效果

下表给出同一输入和噪声下，Paddle 与原版的 24 小时预报对比，统计每组日期中各日期、各变量最大的纬度加权 RMSE 相对增幅。正值表示 Paddle 的误差略高；这些是所列日期的结果。

| 初始日期 | 最大 RMSE 相对增幅 |
| --- | ---: |
| 2020-01-02 / 03 / 04 | 0.5462% |
| 2020-04-02 | 1.5526% |
| 2020-07-02 | 1.0420% |
| 2020-10-02 | 0.0179% |

例如三个冬季日期的 Paddle 2 米温度 RMSE 为约 0.745 K，500 hPa 位势 RMSE 为约 51.18 m²/s²。可按上述评估命令查看所有变量的误差。

## CINN 推理测试

`benchmark.py` 使用同一权重和输入，比较动态图与 CINN 的完整模型推理，分别报告首次编译耗时、预热后的平均耗时、归一化输出差异和物理单位 RMSE：

```bash
python examples/mosaic/benchmark.py \
  --model data/mosaic/model --static data/mosaic/static_vars.npz \
  --stats data/mosaic/norm_stats_era5.npz --data data/mosaic/era5_samples.npz \
  --samples 3 --warmup 3 --steps 10 --atol 0.01 \
  --output output/mosaic_benchmark.json
```

`--atol` 指定归一化输出的逐点绝对差阈值，可按所需精度调整。已有 RTX 3090 测量中，动态图与 CINN 平均耗时分别为 1465.53 ms 和 1191.44 ms，吞吐提升约 23.01%；三个冬季输入的最差逐变量 RMSE 增幅为 0.001085%。首次编译耗时不计入稳定推理时间。

## 参考

- [(Sparse) Attention to the Details: Preserving Spectral Fidelity in ML-based Weather Forecasting Models](https://arxiv.org/abs/2604.16429)，ICML 2026。
- [作者代码与模型说明](https://github.com/maxxxzdn/mosaic)，Apache-2.0。
- [WeatherBench2 数据](https://weatherbench2.readthedocs.io/en/latest/data-guide.html)。
