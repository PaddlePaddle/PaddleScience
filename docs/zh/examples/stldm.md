# STLDM 降水临近预报

[STLDM](https://openreview.net/forum?id=f4oJwXn3qg) 使用卷积变分自编码器、时序预测网络和时空潜变量扩散网络进行降水临近预报。默认 HKO 配置将 5 帧历史雷达图像转换为 20 帧未来预测，空间分辨率为 128×128。

## 应用背景

降水临近预报根据近期雷达回波预测未来的降水位置、强度和演变，可用于短时强降水监测与预警。直接对所有像素建模的扩散网络计算量较大；STLDM 在压缩潜空间生成未来序列，并通过条件预测网络提供大尺度演变信息，同时建模空间结构和帧间变化。

## 模型结构与输入输出

模型注册为 `ppsci.arch.STLDM`，包含以下三个部分：

| 组件 | 功能 | 默认 HKO 配置 |
| --- | --- | --- |
| 卷积 VAE | 编码雷达图像并将潜变量解码为图像 | 128×128 图像编码为 32 通道的 32×32 潜变量 |
| SimVP 时序预测主干 | 根据历史潜变量生成未来条件与基线预测 | 5 帧输入，20 帧输出，时序隐藏维度 512 |
| 时空去噪 U-Net | 结合空间与时间注意力，在条件下生成未来潜变量 | 基础通道 64，通道倍率 `[1,2,4,8]` |

推理使用 50 步扩散噪声日程、20 步 DDIM 和无分类器引导（CFG），再由 VAE 解码。联合训练包含 VAE 重建与 KL、预测主干 MSE、扩散目标及先验四项损失；默认扩散目标为 `pred_v`。模型共有约 80.98M 个可训练参数。

| 数据 | 形状 | 含义 |
| --- | --- | --- |
| `input` | `[N,5,1,128,128]` | 归一化历史雷达序列 |
| `target` | `[N,20,1,128,128]` | 训练、评估时的未来参考序列 |
| `prediction` | `[N,20,1,128,128]` | 预测的未来雷达序列 |

像素归一化到 `[0,1]`。输入输出均按批次、时间、通道、高度、宽度排列；输出为归一化雷达强度，不直接作为毫米降水量解释。

## 环境

安装 GPU 版 PaddlePaddle 和 PaddleScience 的依赖，在 PaddleScience 仓库根目录运行以下命令。使用 FP32 对照结果时设置 `NVIDIA_TF32_OVERRIDE=0`。

```sh
export PYTHONPATH="$PWD:$PYTHONPATH"
```

## 数据

完整 HKO-7 数据集需按[官方说明](https://github.com/sxjscience/HKO-7#download-the-hko-7-dataset-and-use-the-iterator)申请，目前尚未取得；可先使用作者公开示例运行。

数据布局为 `[N, T, C, H, W]`，默认 `C=1`。HKO 雷达像素按官方预处理归一化到 `[0, 1]`；已有归一化数据无需再次缩放。

可使用作者提供的两个雷达示例体验预测：

```sh
mkdir -p dataset/stldm
curl -L --fail 'https://huggingface.co/sqfoo/STLDM_official/resolve/cdb543e4f42ee754cb88f2c15abb74f0f987c98b/data/sample_data.npy' \
  -o dataset/stldm/sample_data.npy
python examples/stldm/prepare_data.py \
  --source dataset/stldm/sample_data.npy --output dataset/stldm/sample.npz
```

转换脚本使用与原实现一致的双线性插值和 `align_corners=False`，将 480×480 图像调整到 128×128。输出 NPZ 包含 `input`（`[N,5,1,128,128]`）和 `target`（`[N,20,1,128,128]`），由仓库已有的 `NPZDataset` 加载。

训练和评估时，分别准备训练、验证和测试序列为 `[N,25,1,H,W]` 的归一化 NumPy 数组，再用上述脚本转换为各自的 NPZ 文件。

## 预测

从[星河模型库](https://aistudio.baidu.com/modelsdetail/56660)下载由作者官方 HKO 权重转换的 Paddle 权重，SHA256 为 `0bfcae09f0f980c4a248612dc63b6afa64a0d282ab425d0be7e2d39a2c7ca0dc`：

```sh
curl -L --fail 'https://git.aistudio.baidu.com/api/v1/repos/beluga/STLDM-PaddleScience/media/weights%2Fstldm_hko.pdparams' \
  -o dataset/stldm/stldm_hko.pdparams
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 python examples/stldm/stldm.py \
  mode=infer DATA.infer_path=dataset/stldm/sample.npz \
  INFER.pretrained_model_path=dataset/stldm/stldm_hko.pdparams \
  output_dir=outputs_stldm/predict
```

预测保存到 `outputs_stldm/predict/prediction.npz`，其中 `prediction` 形状为 `[N,20,1,128,128]`。模型使用随机采样，`seed` 控制同一运行环境中的可复现性。

网络结构参数位于 `MODEL`，采样参数位于 `SAMPLING`，输入文件和运行参数分别位于 `DATA`、`INFER`。默认使用 50 步噪声日程、20 步 DDIM 和 CFG；`guidance_strength=1.0` 遵循原实现的 `(1+s) conditional - s unconditional` 定义。

## 训练

将训练数据准备为上述 NPZ 格式。使用标准 `SupervisedConstraint`、`FunctionalLoss`、Adam 和 `Solver` 联合优化 VAE 重建、预测主干、扩散和先验四项损失：

```sh
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 python examples/stldm/stldm.py \
  mode=train DATA.train_path=dataset/stldm/train.npz \
  TRAIN.epochs=50 TRAIN.iters_per_epoch=2500 \
  output_dir=outputs_stldm/train
```

可设置 `TRAIN.pretrained_model_path=dataset/stldm/stldm_hko.pdparams` 从已有权重开始训练。恢复训练时设置 `TRAIN.checkpoint_path=outputs_stldm/train/checkpoints/latest`；该路径不带文件扩展名。批大小、学习率和迭代数由 `TRAIN` 配置。

## 评估

```sh
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 python examples/stldm/stldm.py \
  mode=eval DATA.eval_path=dataset/stldm/test.npz \
  EVAL.pretrained_model_path=outputs_stldm/train/checkpoints/latest.pdparams \
  output_dir=outputs_stldm/eval
```

评估使用标准 `SupervisedValidator` 计算归一化雷达像素的 MSE。当前迁移精度对照使用作者公开的雷达示例。

## 预测效果

使用上述公开权重、默认配置和 `seed=2026`，两个作者示例的 20 帧预测像素 MSE 如下。指标在 `[0,1]` 归一化雷达强度上计算。

| 公开示例 | 20 帧 MSE |
| --- | ---: |
| 第 1 个序列 | 0.007806 |
| 第 2 个序列 | 0.009208 |

下图展示第 1 个序列的第 1、5、10、20 个未来帧。上排为参考雷达图，下排为 Paddle 预测，颜色表示归一化雷达强度。

![STLDM 公开示例预测](https://paddle-org.bj.bcebos.com/paddlescience/docs/stldm/prediction.png)

固定相同采样噪声后，Paddle 完整预测与原实现的相对 L2 误差约为 `2.1e-6`。以上为公开示例结果，完整 HKO-7 测试集仍需申请。

## 参考

- [STLDM 论文](https://openreview.net/forum?id=f4oJwXn3qg)
- [作者代码与数据说明](https://github.com/sqfoo/stldm_official)
- [作者发布的权重与示例数据](https://huggingface.co/sqfoo/STLDM_official)

原代码的 MIT 许可保留在 `ppsci/arch/stldm.py` 的模块说明中。
