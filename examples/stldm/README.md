# STLDM

STLDM 通过卷积 VAE、时序预测网络和潜空间扩散网络，根据历史雷达序列预测未来降水。
默认配置使用 5 帧历史预测 20 帧未来，分辨率为 128×128。

## 数据获取

完整 HKO-7 数据集需按[官方说明](https://github.com/sxjscience/HKO-7#download-the-hko-7-dataset-and-use-the-iterator)申请，目前尚未取得；可先使用作者公开的两个雷达序列示例运行。

输入序列使用归一化到 `[0, 1]`、布局为 `[N,25,1,H,W]` 的 NumPy 数组，由 `prepare_data.py` 转为标准 `NPZDataset` 输入。

## 快速预测

安装 GPU 版 PaddlePaddle 和 PaddleScience 的依赖，在仓库根目录执行：

```sh
export PYTHONPATH="$PWD:$PYTHONPATH"
mkdir -p dataset/stldm
curl -L --fail 'https://huggingface.co/sqfoo/STLDM_official/resolve/cdb543e4f42ee754cb88f2c15abb74f0f987c98b/data/sample_data.npy' \
  -o dataset/stldm/sample_data.npy
curl -L --fail 'https://git.aistudio.baidu.com/api/v1/repos/beluga/STLDM-PaddleScience/media/weights%2Fstldm_hko.pdparams' \
  -o dataset/stldm/stldm_hko.pdparams
python examples/stldm/prepare_data.py \
  --source dataset/stldm/sample_data.npy --output dataset/stldm/sample.npz
CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 python examples/stldm/stldm.py \
  mode=infer DATA.infer_path=dataset/stldm/sample.npz \
  INFER.pretrained_model_path=dataset/stldm/stldm_hko.pdparams \
  output_dir=outputs_stldm/predict
```

Paddle 权重来自作者发布的 HKO 模型，SHA256 为 `0bfcae09f0f980c4a248612dc63b6afa64a0d282ab425d0be7e2d39a2c7ca0dc`。预测保存到 `outputs_stldm/predict/prediction.npz`，其中 `prediction` 形状为 `[2,20,1,128,128]`。

## 训练与评估

使用标准 Solver 训练及 Validator 评估，完整命令与配置说明见下面的中英文文档。评估入口报告归一化雷达像素 MSE，当前迁移精度对照使用作者公开示例。

- [中文使用说明](../../docs/zh/examples/stldm.md)
- [English guide](../../docs/en/examples/stldm.md)
- [论文](https://openreview.net/forum?id=f4oJwXn3qg)
- [原实现](https://github.com/sqfoo/stldm_official)
