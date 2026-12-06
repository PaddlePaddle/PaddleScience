# Aurora 动态图 / CINN 交付入口

从 PaddleScience 仓库根目录运行，依赖与 `examples/aurora` 一致，要求支持 CUDA/CINN 的 Paddle。`run.sh` 调用已有的 `examples/aurora/run_cinn.py`，两种后端在独立进程中执行。

完整模型、FP32、单卡训练基准（10 warmup + 3×50 timed + 1 diagnostic = **161 次实际优化器更新**）：

```bash
export PYTHON=python
export CUDA_VISIBLE_DEVICES=0
bash test/cinn/aurora/run.sh --mode benchmark --benchmark-task train \
  --checkpoint /path/to/aurora-pretrained.pdparams \
  --input /path/to/input.nc --target /path/to/truth_001.nc \
  --spatial-stride 20 --warmup 10 --iterations 50 --repeat 3 \
  --output outputs/aurora-cinn/train
```

完整预训练权重的独立推理对照：

```bash
bash test/cinn/aurora/run.sh --mode benchmark --benchmark-task inference \
  --checkpoint /path/to/aurora-pretrained.pdparams \
  --input /path/to/input.nc --spatial-stride 20 \
  --warmup 2 --iterations 5 --repeat 1 --output outputs/aurora-cinn/infer
```

`input.nc` 和 `truth_001.nc` 为相差六小时的匹配样本，准备方式见 `examples/aurora`。权重使用公开的完整 AuroraPretrained，本次无需缩层 checkpoint。`--spatial-stride 20` 是对输入空间网格采样，完整参数模型未缩层；实际网格和参数量写入 `result.json`。

每个后端保存 `run-0/{eager,cinn}/loss.jsonl`（每次更新一条）、`run.log`、`result.json`、`predictions.npz`；训练还保存梯度和参数抽样，CINN 保存执行 trace 并强制检查实际 `cinn_jit` 执行。外层 `cinn.json` 保存对照结果。逐步 loss 在计时结束后统一写盘；进程中途失败时不将未完成运行标为可交付。

模型的各 Swin stage 使用 `full_graph=True` 捕获及 CINN 子图，特征扩展、encoder/decoder 外层和 Batch 保持动态图。两种后端都设置串行 executor、TF32=0。该范围写入结果，不能表述成模型所有算子均由 CINN 执行。

AIStudio 归档时，将 eager 的 `loss.jsonl` 命名为 `scripts/train_log/dy.log`，cinn 的命名为 `scripts/train_log/cinn.log`；保留两边原始目录和 `cinn.json`。推理整个运行目录放入 `scripts/infer_log/`，本说明放入 `scripts/readme.md`。

## AIStudio log filenames

AIStudio rejects the `.log` suffix. As confirmed by the model publisher on 2026-12-06,
upload each log with an extra `.txt`: `scripts/train_log/dy.log.txt`,
`scripts/train_log/cinn.log.txt`, and `run.log.txt` for raw inference logs.
Locally generated logs retain their original names and contents.
The published `aistudio_file_mapping.json` records every renamed path.
