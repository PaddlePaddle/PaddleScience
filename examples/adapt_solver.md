# examples 中 `ppsci.solver.Solver` 配置适配与化简记录

## 1. 范围与实施结果

- 扫描范围：`PaddleScience/examples/**/*.py`
- 以 AST 统计的实际 `Solver(...)` 构造：**114 个文件、291 处调用**，包含 `from ppsci.solver import Solver` 后的直接调用；不计注释、字符串、Notebook 或类型注解。
- 参考写法：`examples/allen_cahn/allen_cahn_piratenet.py`
- 适配基准：2026-12-01 任务开始时的工作区代码，包括已有的 `Solver`、配置和 Euler beam 未提交改动；下表行号已更新为适配后的代码位置。
- **112 个文件的 289 处调用已使用 `cfg`，只保留运行时对象参数；两个纯 Python quick-start 保留原写法。**
- 固定参数按原代码实际生效值写回 YAML；输出目录按用户确认的规则统一到 `hydra.run.dir`，`output_dir` 引用 `${hydra:run.dir}`。同一流程中的阶段参数和加载隔离继续使用派生配置。
- 所有 136 份使用 `ppsci_default` 的源码 YAML 均已配置 `InitCallback`，其中本轮补入 57 份；46 个脚本中重复的 85 处种子初始化和 88 处日志初始化已删除。
- 本轮改动集中在示例脚本、YAML、本文和新增回归测试；`ppsci/solver/solver.py`、`ppsci/utils/config.py` 中任务开始前已有的修改保持原样。
- 主要代码依据：[Solver 初始化与配置解析](../ppsci/solver/solver.py)、[标准配置](../ppsci/utils/config.py)、[InitCallback](../ppsci/utils/callbacks.py)、[dataloader 构造](../ppsci/data/__init__.py)。

适配时核对训练轮数、每轮步数、优化器及学习率调度、评估和保存行为、梯度开关及权重加载。固定目录的默认值调整、初始化收敛到 callback，以及原先被硬编码盖掉的标准配置覆盖生效，是本轮明确实施的配置行为调整，不能笼统地称为所有覆盖参数下的严格等价。采用以下规则：

1. 若原调用已经传入有效、非空的 `DictConfig`，则 `_parse_params_from_cfg()` 读取的标准参数已经由 `cfg` 决定；删除对应的冗余参数可保持现有行为。
2. 若原调用没有传入 `cfg`，则要同时比较显式值和**省略参数实际使用的构造器默认值**。仅验证显式参数与 YAML 同值，不足以证明等价。
3. 固定值写入 YAML 时，以实际调用生效值为依据，包括构造器的隐式默认值。训练、评估、导出和推理共用 YAML 中的一个 `log_freq`；固定输出目录直接设置 `hydra.run.dir`。不再仅为保留未使用的 YAML 值而添加 `OmegaConf.merge`。
4. 运行时计算值、非标准字段迁到标准字段。使用 YAML 插值、`iters_per_epoch: -1` 或构造前的运行时赋值；数据量、batch size、环境变量可变化时，不写死当前计算结果。
5. 同一流程中的多个求解器需要不同参数或加载行为时，生成独立配置。传入 `cfg` 后继续保留冲突的显式参数不能覆盖配置值。
6. checkpoint、EMA/SWA、日志工具、AMP 和静态图开关也要核对。手动加载和后续训练阶段必须避免重复加载、重置已训练模型；评估和导出中不参与训练循环的 `epochs` 差异单独判断。

以下分组保留适配前的分类，便于对照原清单；第 3～7 节记录各类文件的最终处理：

| 结论 | 文件数 | 说明 |
|---|---:|---|
| 适配前已符合目标写法 | 16 | 保留运行时对象和 `cfg`；清理适用的重复初始化 |
| 常规参数迁移 | 44 | 已完成实际默认值核对、标准参数迁移和调用清理 |
| 显式或派生字段迁移 | 33 | 已调整 YAML 或运行时 `cfg`，保留 scheduler、采样和路径的实际计算 |
| 阶段或运行时流程 | 19 | 已适配；保留阶段参数、环境开关和自定义加载流程 |
| 无现成 `DictConfig` | 2 | 保留纯 Python quick-start |
| 合计 | **114** | |

另有两项全局规律：

- 当前 `Solver` **已经忽略显式 `lr_scheduler` 的取值**，只在传入非 `None` 值时打印弃用提示；调度器来自优化器的 `_learning_rate`，`OptimizerList` 则生成 `SchedulerList`。删除该参数保留现有调度行为，并消除提示；不会在删除后才开始推断。若未传优化器，单独传 `lr_scheduler` 本来就不会生效。
- `Solver.__init__` 保留了 `seed` 参数，但没有用它设置随机种子；本轮删除构造器中的 `seed=`，并由 `InitCallback` 在进入案例函数前初始化种子。纯 Python 入口和用于数据划分、重采样的特殊种子保留。

## 2. `cfg` 自动解析边界

当前 `Solver._parse_params_from_cfg()` 会读取以下字段：

| 配置字段 | 对应原显式参数 |
|---|---|
| `cfg.output_dir` | `output_dir` |
| `cfg.log_freq` | `log_freq` |
| `cfg.use_tbd` | `use_tbd` |
| `cfg.use_vdl` | `use_vdl` |
| `cfg.wandb_config` | `wandb_config` |
| `cfg.use_wandb` | `use_wandb` |
| `cfg.device` | `device` |
| `cfg.to_static` | `to_static` |
| `cfg.use_amp` | `use_amp` |
| `cfg.amp_level` | `amp_level` |
| `cfg.TRAIN.epochs` | `epochs` |
| `cfg.TRAIN.iters_per_epoch` | `iters_per_epoch` |
| `cfg.TRAIN.update_freq` | `update_freq` |
| `cfg.TRAIN.save_freq` | `save_freq` |
| `cfg.TRAIN.eval_during_train` | `eval_during_train` |
| `cfg.TRAIN.start_eval_epoch` | `start_eval_epoch` |
| `cfg.TRAIN.eval_freq` | `eval_freq` |
| `cfg.TRAIN.checkpoint_path` | `checkpoint_path` |
| `cfg.EVAL.compute_metric_by_batch` | `compute_metric_by_batch` |
| `cfg.EVAL.eval_with_no_grad` | `eval_with_no_grad` |
| `cfg.TRAIN.pretrained_model_path` | 训练模式下的 `pretrained_model_path` |
| `cfg.EVAL.pretrained_model_path` | 评估模式下的 `pretrained_model_path` |
| `cfg.INFER.pretrained_model_path` | 导出/推理模式下的 `pretrained_model_path` |

解析和初始化还有以下边界：

- `cfg.mode` 决定预训练路径来源，应按当前 Solver 的加载需求设置；预训练路径只在 `train`、`eval`、`export`、`infer` 四种模式下赋值。即使执行评估或导出，解析器仍会读取 `TRAIN` 和 `EVAL`；只要 `TRAIN.checkpoint_path` 不为 `None`，就会在预训练权重之后加载 checkpoint，可能覆盖前者。
- `Solver` 不会自动把缺失字段补成默认值。标准字段由 YAML 的 `ppsci_default`、`TRAIN: train_default`、`EVAL: eval_default` 等 defaults 合成；`InitCallback` 校验时生成的补全结果不会写回传给脚本的 `cfg`。手工创建配置时也要补齐相应字段。
- `train_default` 中 `ema` / `swa` 默认是 `null`，当前解析器对存在的键直接调用 `.get()`，因此仅合成 `train_default` 还不能保证初始化成功。本轮已为 Climax 等适配配置补齐 `TRAIN/ema: ema_default`、`TRAIN/swa: swa_default`；手工配置也应传入有效映射或省略不使用的空键。
- 当前工作区中，`cfg.full_graph` 在 `to_static=True` 的初始化分支传给 `paddle.jit.to_static`，且 `backend` 固定为 `"CINN"`；它不是 `Solver.__init__` 的显式参数。无 `cfg` 的兼容路径传入 `full_graph=None`，保留 Paddle 根据环境选择整图或符号图的默认行为；有 `cfg` 时则读取配置。导出图的选项由 `Solver.export(..., full_graph=...)` 单独控制。
- EMA/SWA 的启用、平均频率及相关训练行为也由 `cfg.TRAIN.ema` / `cfg.TRAIN.swa` 控制，不属于删除显式参数就能覆盖的迁移范围。
- `InitCallback` 还会按 `SolverConfig` 校验配置。标准 `EVAL.batch_size` 是整数或 `null`，不能填验证器名称到批量大小的字典。本轮已将 Control arm inverse、Darcy、GPINN 和两个 LDC Re10 案例改为标量；Control arm 的可视化批量另用 `EVAL.visualizer_batch_size`，具体数值保持不变。

以下对象不属于可自动解析的普通超参数，仍需显式构造并传给 `Solver`：

`model`、`constraint`、`optimizer`、`equation`、`geom`、`validator`、`visualizer`、`loss_aggregator`。

目标写法如下：

```python
solver = ppsci.solver.Solver(
    model,
    constraint,
    optimizer=optimizer,
    equation=equation,
    validator=validator,
    cfg=cfg,
)
```

原调用的第三、第四、第五个位置参数分别是 `output_dir`、`optimizer`、`lr_scheduler`。删除位置参数时，应把保留的优化器改成 `optimizer=optimizer`，避免它落到 `output_dir` 的位置。

### 2.1 新增 `cfg` 时容易遗漏的默认值

| 字段 | 不传 `cfg` 的构造器默认值 | 标准配置默认值或案例值 |
|---|---|---|
| `epochs` | `5` | `TrainConfig.epochs=1`，案例通常另有覆盖 |
| `log_freq` | `10` | `SolverConfig.log_freq=20`，部分案例设为 `50` / `100` |
| `output_dir` | `"./output/"` | 配置默认 `None`，案例通常使用 Hydra 输出目录 |
| `save_freq` | `0` | 标准默认也是 `0`；TADF 也保留实际值 `0` |
| `eval_with_no_grad` | `False` | 标准默认也是 `False`，但不少案例的 `EVAL` 设为 `True` |

本轮已按实际调用处理这些差异：Bubble、Laplace2D 的梯度开关保留实际的 `False`；需要共用的梯度开关直接写入 YAML，Control arm 等案例使用 `${TRAIN.eval_with_no_grad}` 保持联动。TADF 的保存频率保留原实际值 `0`，原训练默认目录 `./output/` 写入 `hydra.run.dir`。日志频率采用训练实际值 `10` 作为各入口共用的 YAML 值；非训练入口从 `20` 统一到 `10`，脚本不再合并该字段。

## 3. 适配前已符合目标写法的文件

这些文件适配前的构造形式已符合目标；显式传入 `equation`、`validator` 等运行时对象保留。个别文件同时清理了适用的冗余参数或重复初始化。该分类不表示已运行各案例的完整训练或静态图验证。

| 案例 | 文件 | 调用行 |
|---|---|---|
| adv_cvit | `adv/adv_cvit.py` | 128, 172, 190 |
| Allen-Cahn PirateNet | `allen_cahn/allen_cahn_piratenet.py` | 167, 225, 248 |
| CGCNN | `cgcnn/CGCNN.py` | 77, 125 |
| fractional Poisson | `fpde/fractional_poisson_2d.py` | 181, 242 |
| VIV | `fsi/viv.py` | 96, 162, 185 |
| FunDiff | `fundiff/main.py` | 179, 293 |
| heart forward | `heart/forward.py` | 185, 270 |
| heart inverse | `heart/inverse.py` | 223, 392 |
| LDC Re1000 plain | `ldc/ldc_2d_Re1000_plain.py` | 174, 232, 256 |
| LDC Re3200 PirateNet | `ldc/ldc_2d_Re3200_piratenet.py` | 188, 247, 271 |
| LDC Re3200 SOTA | `ldc/ldc_2d_Re3200_sota.py` | 184, 243, 267 |
| ns_cvit | `ns/ns_cvit.py` | 205, 268, 282 |
| PhyLSTM2 | `phylstm/phylstm2.py` | 167, 290 |
| SPINN Helmholtz3D | `spinn/helmholtz3d.py` | 198, 233, 264 |
| Transolver | `transolver/main.py` | 132, 283 |
| XPINN | `xpinn/xpinn.py` | 341, 413 |

## 4. 已完成的常规参数迁移

这些文件已按实际生效参数完成迁移。已有 `cfg` 的调用删除被覆盖的冗余参数；新增 `cfg` 的调用同时核对显式值、隐式默认值和加载行为，必要的 YAML 修改已落地。下表描述最终处理。

Allen-Cahn default、GraphCast、SMC reaction 原先已有配置的冗余字段已清理。其余调用按训练、评估、导出逐个迁移，运行时对象保持原表达式。

| 案例 | 文件 | 调用行 | 已实施 |
|---|---|---|---|
| LatentNO steady | `LatentNO/LatentNO-steady.py` | 89, 144 | train/evaluate 均直接使用 cfg；Darcy、Elasticity、Pipe 的 hydra.run.dir 统一为实际覆盖目录 ./output/ |
| LatentNO time | `LatentNO/LatentNO-time.py` | 98, 159 | train/evaluate 均直接使用 cfg；NS2d 的 hydra.run.dir 为 ./output/，删除固定目录合并，保留 loader 步数和 scheduler 的计算 |
| RegAE | `RegAE/RegAE.py` | 91, 132 | 完成 cfg 迁移；删除阻止合成的空 hydra.job.config，初始化交由 callback |
| Allen-Cahn causal | `allen_cahn/allen_cahn_causal.py` | 158, 210, 233 | train 删除冗余标准参数；evaluate/export 已使用 cfg |
| Allen-Cahn NTK | `allen_cahn/allen_cahn_defalut_ntk.py` | 159, 216, 239 | 完成三个入口的 cfg 清理，保留 loss_aggregator |
| Allen-Cahn default | `allen_cahn/allen_cahn_default.py` | 159, 217, 240 | 删除 evaluate 中冗余 log_freq，保留运行时对象 |
| Allen-Cahn plain | `allen_cahn/allen_cahn_plain.py` | 156, 208, 231 | 完成 train/evaluate/export 的 cfg 迁移和冗余参数清理 |
| Allen-Cahn SOTA | `allen_cahn/allen_cahn_sota.py` | 159, 216, 239 | 完成三个入口的 cfg 清理，保留 loss_aggregator |
| AMGNet airfoil | `amgnet/amgnet_airfoil.py` | 116, 171 | evaluate 已补 cfg，删除标准参数和重复初始化 |
| AMGNet cylinder | `amgnet/amgnet_cylinder.py` | 115, 170 | 两处均使用 cfg；YAML 的 log_freq=10 供训练和评估共用 |
| Aneurysm | `aneurysm/aneurysm.py` | 222, 309, 326 | 三个入口已使用 cfg，保留 equation/geom/validator/visualizer |
| Bracket | `bracket/bracket.py` | 325, 491, 511 | 训练、评估、导出已使用 cfg，保留运行时对象 |
| Brusselator3D | `brusselator3d/brusselator3d.py` | 190, 260, 293 | 清理 train/evaluate 的冗余参数；export 已补 cfg |
| Bubble | `bubble/bubble.py` | 184, 346, 410 | 完成三个入口迁移；YAML 保留实际 log_freq 和 eval_with_no_grad=False |
| CFD-GCN | `cfdgcn/cfdgcn.py` | 119, 210 | 两处使用 cfg；YAML 的 log_freq=10 供训练和评估共用，删除脚本中的合并 |
| Chip heat | `chip_heat/chip_heat.py` | 499, 705 | train/evaluate 已使用 cfg，保留约束、方程及验证器 |
| Cylinder Re100 | `cylinder/2d_unsteady/cylinder2d_unsteady_Re100.py` | 200, 281, 299 | 三个入口已使用 cfg，初始化交由 callback |
| DeepCFD | `deepcfd/deepcfd.py` | 311, 417, 436 | 完成 train/evaluate/export 的 cfg 迁移 |
| DeepHPMS burgers | `deephpms/burgers.py` | 157, 220, 320 | 三个求解器均使用 cfg；保留分阶段加载隔离 |
| DeepHPMS KdV | `deephpms/korteweg_de_vries.py` | 164, 227, 327 | 三个求解器均使用 cfg；保留分阶段加载隔离 |
| DeepHPMS Kuramoto-Sivashinsky | `deephpms/kuramoto_sivashinsky.py` | 167, 230, 327 | 三个求解器均使用 cfg；保留分阶段加载隔离 |
| DeepHPMS Navier-Stokes | `deephpms/navier_stokes.py` | 167, 250, 355 | 三个求解器均使用 cfg；保留分阶段加载隔离 |
| DeepHPMS Schrödinger | `deephpms/schrodinger.py` | 203, 286, 406 | 三个求解器均使用 cfg；保留分阶段加载隔离 |
| DGMR | `dgmr/dgmr.py` | 203 | 直接使用 cfg；将实际默认目录 ./output/ 写入 hydra.run.dir，删除固定目录合并 |
| EPNN | `epnn/epnn.py` | 98, 166 | 完成 cfg 迁移；functions.py 中数据划分专用 seed=10 保留 |
| Euler beam | `euler_beam/euler_beam.py` | 108, 173, 194 | 保留原有 train cfg 调用；evaluate/export 已补 cfg，各入口共用 YAML 的 log_freq |
| GPINN Poisson1D | `gpinn/poisson_1d.py` | 130, 248 | 两处使用 cfg；EVAL.batch_size 为 ${NPOINT_PDE_EVAL} 标量，保留插值关系 |
| GraphCast | `graphcast/graphcast.py` | 95 | 删除已有 cfg 调用中被覆盖的预训练路径和梯度标志 |
| Heat exchanger | `heat_exchanger/heat_exchanger.py` | 345, 509, 530 | 三个入口已使用 cfg，初始化交由 callback |
| Heat PINN | `heat_pinn/heat_pinn.py` | 181, 214, 235 | train/evaluate 已补 cfg；export 保留原有 cfg 调用 |
| Volterra IDE | `ide/volterra_ide.py` | 159, 216, 244 | 三个入口使用 cfg；TRAIN.save_freq 保留原实际值 0 |
| Laplace2D | `laplace/laplace2d.py` | 106, 175, 193 | 三个入口使用 cfg；保留实际 log_freq 和 eval_with_no_grad=False |
| LDC steady Re10 | `ldc/ldc2d_steady_Re10.py` | 139, 205, 223 | 三个入口使用 cfg；EVAL.batch_size 改为实际标量 8192 |
| LDC unsteady Re10 | `ldc/ldc2d_unsteady_Re10.py` | 182, 280, 298 | 三个入口使用 cfg；EVAL.batch_size 改为实际标量 8192 |
| DeepONet | `operator_learning/deeponet.py` | 65, 106, 125 | 训练直接使用 cfg；YAML 的 EVAL.eval_with_no_grad=False 取代脚本合并，各入口共用 YAML 的 log_freq |
| PhyCRNet | `phycrnet/main.py` | 116 | 使用 cfg；保留 TRAIN 梯度标志到 EVAL 的映射和加载隔离；三个 YAML 的 save_freq 为实际值 0 |
| PhyLSTM3 | `phylstm/phylstm3.py` | 181, 316 | 两处使用 cfg；各入口共用 YAML 的 log_freq |
| Shock wave | `shock_wave/shock_wave.py` | 396, 417, 501 | 三个入口均直接使用 cfg；两份 Ma YAML 的 TRAIN.eval_freq 为实际值 1，各入口共用 YAML 的 log_freq |
| SMC reaction | `smc_reac/smc_reac.py` | 95, 130 | 删除已有 cfg 调用中冗余的 epochs/eval/iters 参数 |
| Synthemol | `synthemol/main.py` | 259 | 完成 cfg 迁移；保留工具和数据流程的特殊随机种子 |
| TADF Est | `tadf/TADF_Est/Est_model.py` | 119, 176 | 两处直接使用 cfg；hydra.run.dir 为 ./output/，TRAIN.save_freq 为实际值 0 |
| TADF angle | `tadf/TADF_angle/angle_model.py` | 127, 184 | 两处直接使用 cfg；hydra.run.dir 为 ./output/，TRAIN.save_freq 为实际值 0 |
| TADF f | `tadf/TADF_f/f_model.py` | 118, 175 | 两处直接使用 cfg；hydra.run.dir 为 ./output/，TRAIN.save_freq 为实际值 0 |
| Transformer4SR | `transformer4sr/transformer4sr.py` | 119, 253 | 保留 train cfg 调用；export 已补 cfg，保留阶段加载隔离 |

## 5. 已完成的显式值和派生字段迁移

这些文件已补齐标准字段并使用 `cfg`。固定值写入 YAML；依赖数据或环境的值保留原计算，再写入运行时配置。模型、约束、优化器等运行时对象保持原表达式。

### 5.1 `iters_per_epoch` 来自 dataloader 长度

下列案例的 Solver 步数配置已改为：

```yaml
TRAIN:
  iters_per_epoch: -1
```

`Solver` 会从唯一 constraint 的 dataloader 自动推断长度。该路径要求训练 constraint 只有一个、dataloader 支持 `len()` 且长度为正；下列 21 个案例的原训练步数直接来自对应 dataloader 的长度，训练 constraint 也只有一个，满足这一迁移条件。

**`-1` 仅用于 `Solver` 的步数推断。** 推断结果只写入 `solver.iters_per_epoch`，不会写回 `cfg.TRAIN.iters_per_epoch`。scheduler 保留原实际使用的正整数步数：通常是 dataloader 长度；StafNet 原 scheduler 使用配置中的 `400`，本轮将它单独保留在 scheduler 配置中。原变量仍用于采样、数据构造或调度器时继续保留。

| 案例 | 文件 | 调用行 | 已实施 |
|---|---|---|---|
| ClimateFormer | `climateformer/main.py` | 108, 152 | Solver 使用 -1；scheduler 保留实际 loader 长度，save_freq 为实际值 0 |
| Cylinder ENN | `cylinder/2d_unsteady/transformer_physx/train_enn.py` | 147, 241 | Solver 使用 -1；eval_during_train=True、eval_freq=50 已写入 YAML，scheduler 保留正整数步数 |
| Cylinder transformer | `cylinder/2d_unsteady/transformer_physx/train_transformer.py` | 163, 245, 269 | Solver 使用 -1；保留 scheduler 的实际 loader 长度和手动加载流程 |
| Earthformer ENSO | `earthformer/earthformer_enso_train.py` | 129, 177, 193 | Solver 使用 -1；scheduler 保留实际 loader 长度，eval_freq=1、save_freq=0 写入 YAML |
| Earthformer SEVIR | `earthformer/earthformer_sevir_train.py` | 149, 229, 260 | Solver 使用 -1；scheduler 保留实际 loader 长度，eval_freq=1、save_freq=0 写入 YAML |
| ExtFormer MoE | `extformer_moe/extformer_moe_enso_train.py` | 122, 172 | Solver 使用 -1；scheduler 保留实际 loader 长度，eval_freq=1、save_freq=0 写入 YAML |
| FourCastNet finetune | `fourcastnet/train_finetune.py` | 169, 304, 320 | Solver 使用 -1；scheduler 保留实际 loader 长度，eval_freq=1、save_freq=0 写入 YAML |
| FourCastNet precip | `fourcastnet/train_precip.py` | 170, 308, 335 | Solver 使用 -1；保留 scheduler 正整数步数与自定义模型加载，eval_freq=1、save_freq=0 写入 YAML |
| FourCastNet pretrain | `fourcastnet/train_pretrain.py` | 159, 235, 249 | Solver 使用 -1；scheduler 保留实际 loader 长度，eval_freq=1、save_freq=0 写入 YAML |
| Lorenz ENN | `lorenz/train_enn.py` | 135, 227 | Solver 使用 -1；eval_during_train=True 写入 YAML，scheduler 保留实际 loader 长度 |
| Lorenz transformer | `lorenz/train_transformer.py` | 155, 229, 253 | Solver 使用 -1；保留 scheduler 的实际 loader 长度及模型加载流程 |
| MeteoFormer | `meteoformer/main.py` | 105, 148 | Solver 使用 -1；scheduler 保留实际 loader 长度，save_freq 为实际值 0 |
| MoFlow | `moflow/moflow_train.py` | 212 | Solver 使用 -1；保留训练流程的实际数据和调度配置，删除不再使用的步数变量 |
| NeuralOperator SFNO | `neuraloperator/train_sfno.py` | 134, 214, 230 | Solver 使用 -1；scheduler 保留实际 loader 长度，save_freq 为实际值 0 |
| NeuralOperator TFNO | `neuraloperator/train_tfno.py` | 160, 262, 278 | Solver 使用 -1；scheduler 保留实际 loader 长度，save_freq 为实际值 0 |
| NeuralOperator UNO | `neuraloperator/train_uno.py` | 160, 262, 278 | Solver 使用 -1；scheduler 保留实际 loader 长度，save_freq 为实际值 0 |
| PreFormer | `preformer/main.py` | 105, 148 | 两处直接使用 cfg；Solver 使用 -1，保留原指标聚合和梯度标志，评估直接使用 YAML 中的 device |
| Rossler ENN | `rossler/train_enn.py` | 136, 225 | Solver 使用 -1；eval_during_train=True 写入 YAML，scheduler 保留实际 loader 长度 |
| Rossler transformer | `rossler/train_transformer.py` | 151, 223, 247 | Solver 使用 -1；保留 scheduler 的实际 loader 长度及模型加载流程 |
| StafNet | `stafnet/stafnet.py` | 66, 101 | 两处直接使用 cfg；Solver 使用 -1，scheduler 步数保留 400；save_freq=0、eval_freq=1、各入口共用 log_freq=10 |
| TGCN | `tgcn/run.py` | 86, 146 | 训练和评估直接使用 cfg；Solver 使用 -1，eval_during_train=True、eval_with_no_grad=True 写入 YAML，设备沿用 callback 设置 |

### 5.2 其他固定值或派生值

| 案例 | 文件 | 调用行 | 标准字段迁移及等价性说明 |
|---|---|---|---|
| Aneurysm flow | `aneurysm/aneurysm_flow.py` | 197, 272 | 保留 int(x.shape[0] / cfg.TRAIN.batch_size) 用于采样和运行时 TRAIN.iters_per_epoch；TRAIN.save_freq 插值兼容顶层 save_freq |
| Catheter | `catheter/catheter.py` | 168, 246 | TRAIN.iters_per_epoch 由 ${TRAIN_DATA.n} 和 batch size 派生；保留 use_pretrained_model 加载门控，EVAL 梯度标志为实际值 True |
| DrivAerNet | `drivaernet/drivaernet.py` | 113, 170 | 样本数改为 TRAIN.dataset_size=2776；保留 fraction/world size/batch size/+1 公式，默认步数 2777，scheduler 同源；固定目录写入 hydra.run.dir |
| DrivAerNet++ | `drivaernetplusplus/drivaernetplusplus.py` | 111, 167 | TRAIN.dataset_size=5399；保留原整除后 +1 公式，默认单卡 batch size=32 时步数 169，scheduler 同源；固定目录写入 hydra.run.dir |
| IFM | `ifm/ifm.py` | 186, 317 | iters_per_epoch=-1；epochs 插值到所选 data_label 的 HYPER_OPT；评估空路径仍按 TRAIN.epochs/save_freq 向下取整回退，写入该实例 EVAL.pretrained_model_path |
| NowcastNet | `nowcastnet/nowcastnet.py` | 53, 95 | 保留基础 output_dir；将 <基础目录>/<CASE_TYPE> 写入派生配置，避免重复追加 normal/large |
| NSFNet2 | `nsfnet/VP_NSFNet2.py` | 272, 393 | 补齐 defaults；epochs=110000、iters=1、训练 log_freq=5000、eval_freq=100、梯度标志 False；hydra.run.dir=./output/，手动评估加载仅一次 |
| NSFNet3 | `nsfnet/VP_NSFNet3.py` | 332, 424 | 补齐 defaults；epochs=110000、iters=1、训练 log_freq=5000、eval_freq=5000、梯度标志 False；hydra.run.dir=./output/，手动评估加载仅一次 |
| NSFNet4 | `nsfnet/VP_NSFNet4.py` | 292, 458 | TRAIN.epochs 插值兼容原顶层 epochs=15250，步数 150；训练实际 log_freq=5000、eval_during_train=True；EVAL 梯度通过 YAML 跟随 TRAIN，保留加载隔离 |
| PhyGeoNet heat | `phygeonet/heat_equation.py` | 86, 105, 159 | TRAIN.epochs 插值兼容原 epochs=1500；运行时步数保留 coords.shape[0]，不改为批次数；hydra.run.dir=./output/，删除固定目录合并 |
| PhyGeoNet heat+BC | `phygeonet/heat_equation_with_bc.py` | 90, 109, 193 | TRAIN.epochs 插值兼容原 epochs=2000；运行时步数保留 coords.shape[0]，不改为批次数；hydra.run.dir=./output/，删除固定目录合并 |
| Poiseuille flow | `pipe/poiseuille_flow.py` | 146, 333, 471 | 保留由网格和 PDE batch size 计算的步数，同时用于采样和 TRAIN.iters_per_epoch；保留训练阶段的梯度标志 |

`floor(N / batch_size) + 1` 和 dataloader 的批次数并非普遍相等，尤其在恰好整除时会相差一步。把 DrivAerNet 改成按实际 loader 长度训练可以是单独的算法修正，但不应与本次等价适配混为一项修改。

NSFNet1/2/3 的手动评估加载已统一读取 `EVAL.pretrained_model_path`，YAML 用插值兼容原顶层 `pretrained_model_path`。加载后清除该 Solver 派生配置中的自动加载路径，保证只加载一次。

## 6. 已完成的阶段和运行时流程适配

以下文件已使用 `cfg`，并保留实际需要的阶段参数、环境开关和自定义权重加载。同一流程中的不同求解器使用独立配置，避免修改父配置或在后续阶段重复加载。

本轮采用以下处理：

1. 删除 Solver 的显式标准参数；保留模型、约束、优化器等运行时对象。
2. 固定公共参数写回 YAML；固定目录使用 `hydra.run.dir`，各入口共用 YAML 的 `log_freq`。
3. 对阶段轮数、步数、子目录、梯度来源和加载路径构造派生 `DictConfig`；环境开关在构造前同步到标准字段。

派生配置要覆盖该阶段实际不同的 epochs、iters、输出目录、评估标志、预训练路径和 checkpoint。手动加载权重后，应避免 `Solver` 再自动加载；继承训练配置中的非空路径，可能在第二阶段重置已经训练好的模型或优化器。

| 案例 | 文件 | 调用行 | 已实施的阶段处理 |
|---|---|---|---|
| NLS-MB soliton | `NLS-MB/NLS-MB_optical_soliton.py` | 214, 249, 329, 361 | Adam/L-BFGS 各自派生 cfg，保留不同轮数、步数和子目录；后续阶段禁止重复加载，保留子目录日志 |
| NLS-MB rogue wave | `NLS-MB/NLS-MB_optical_rogue_wave.py` | 237, 272, 352, 384 | Adam/L-BFGS 各自派生 cfg，保留不同轮数、步数和子目录；后续阶段禁止重复加载，保留子目录日志 |
| Biharmonic2D | `biharmonic2d/biharmonic2d.py` | 225, 241, 259, 342 | Adam 使用配置轮数；L-BFGS 保留独立 epochs=1、iters=1；固定目录移入 hydra.run.dir，各入口共用 log_freq |
| Climax | `climax/main.py` | 251, 291 | 补齐 EMA/SWA；_USE_CINN 同步到 cfg.to_static，步数保留实际 loader 长度；自定义包装权重加载保留，通用加载关闭 |
| Control arm forward | `control_arm/forward_analysis.py` | 182, 249, 270 | 训练和独立评估直接使用 cfg；EVAL 梯度通过 YAML 引用 TRAIN.eval_with_no_grad |
| Control arm inverse | `control_arm/inverse_parameter.py` | 137, 231, 257 | 训练和独立评估直接使用 cfg；EVAL 梯度通过 YAML 引用 TRAIN.eval_with_no_grad，EVAL.batch_size=1024，可视化批量为 100000 |
| Darcy2D | `darcy/darcy2d.py` | 148, 186, 284, 303 | Adam/L-BFGS 使用独立轮数、步数和子目录；后续阶段禁止重复加载，保留子目录日志；EVAL.batch_size=8192 |
| hPINNs holography | `hpinns/holography.py` | 181, 210, 264, 397, 427 | Adam 与多个 L-BFGS 阶段使用独立轮数配置，避免继承不适用的加载路径 |
| NSFNet1 | `nsfnet/VP_NSFNet1.py` | 193, 231, 318 | Adam epochs=110000，L-BFGS 默认 epochs=5000，独立 log/eval 频率；固定目录移入 hydra.run.dir；保留手动评估加载及 NumPy 数据重采样种子 |
| ntopo | `ntopo/ntopo.py` | 154, 176, 300 | displacement/density 使用独立 epochs、iters、输出目录和 checkpoint，保留外层循环配置 |
| Perovskite solar cells | `perovskite_solar_cells/psc_nn.py` | 222, 279, 351 | 搜索使用 search_epochs，最终训练使用 TRAIN.epochs；保留各实例实际步数和自定义包装权重加载，日志频率统一到 YAML |
| QNM | `qnm/main.py` | 567, 1018 | warmup/curriculum 各自派生 cfg；EVAL 梯度来自 YAML，curriculum 从 EVAL 读取训练预算、save_freq=0，清除加载路径并保留 a_<a> 子目录 |
| QNM DeepONet | `qnm/main_deeponet.py` | 627, 1092 | 保留已有 warmup deepcopy 和 epochs=5；EVAL 梯度来自 YAML，curriculum 从 EVAL 读取预算并清除加载路径，使用基础输出目录，不追加 a_<a> |
| tempoGAN | `tempoGAN/tempoGAN.py` | 256, 275, 294, 433 | 三个网络保留独立 epochs 和 AMP 来源，派生 cfg 隔离加载路径 |
| TopOpt | `topopt/topopt.py` | 104, 203, 337 | 保留按 case 的训练子目录和子目录日志、按模型字典选取权重；固定基础目录写入 hydra.run.dir，EVAL 梯度来自 YAML |
| VelocityGAN | `velocityGAN/velocityGAN.py` | 73, 181, 199 | generator/discriminator 保留独立 epochs、iters 和加载路径；固定基础目录写入 hydra.run.dir |
| WGANGP CIFAR10 | `wgangp/wgangp_cifar10.py` | 73, 180, 198 | generator/discriminator 保留独立 epochs、iters、子目录和加载来源，自定义 LOGGER 保留 |
| WGANGP MNIST | `wgangp/wgangp_mnist.py` | 65, 159, 177 | generator/discriminator 保留独立 epochs、iters、子目录和加载来源，自定义 LOGGER 保留 |
| WGANGP Toy | `wgangp/wgangp_toy.py` | 57, 147, 165 | generator/discriminator 保留独立 epochs、iters、子目录和加载来源，自定义 LOGGER 保留 |

## 7. 保留的纯 Python quick-start

| 案例 | 文件 | 调用行 | 原因 |
|---|---|---|---|
| Quick Start case1 | `quick_start/case1.py` | 69 | 模块级纯 Python 脚本，没有 Hydra `DictConfig`，也没有 YAML |
| Quick Start case2 | `quick_start/case2.py` | 92 | 同上 |

这两个文件没有名为 `cfg` 的现成配置，不能直接补 `cfg=cfg`。可以保留纯 Python 入口，手工构造包含标准字段和原有等价值的 `DictConfig`；不必强制引入 YAML 或 Hydra。当前保留现状符合 quick-start 的使用方式。

## 8. 配置和初始化的化简结果

### 8.1 固定值由 YAML 决定

对适配过程中使用的派生配置，已删除 **130 处 `OmegaConf.merge`**。当前 289 处 cfg 调用中，197 处直接传入口或已有配置，92 处保留阶段、运行时和加载隔离所需的派生配置。

固定输出目录采用以下引用方向，Hydra 是目录来源：

```yaml
hydra:
  run:
    dir: ./output/

output_dir: ${hydra:run.dir}
```

18 份 YAML 已采用这一写法，包括 LatentNO 的 NS2d、Darcy、Elasticity、Pipe 变体，以及其他原 Solver 实际覆盖 `./output/` 的案例。相应脚本中的固定目录覆盖全部删除。`hydra.run.dir=...` 的命令行覆盖现在可以传到 Solver，原先使用其他配置目录的同案例入口默认统一到 `./output/`。

各入口共用 YAML 中训练实际生效的日志频率。这些案例共整理了 29 份 YAML，其中 19 份相对任务开始时确有 `log_freq` 变化。例如 StafNet：

```yaml
log_freq: 10
```

脚本直接传 `cfg=cfg`，标准 `log_freq=...` 覆盖可以生效。StafNet 等原先为 `20` 的非训练入口共用为 `10`；其他案例共用的单一值来自训练实际频率。该调整只影响日志输出间隔，不改变计算、评估或模型结果。Shock Wave 的两份 Ma YAML 中 `TRAIN.eval_freq: 1` 也已取代脚本里的固定合并，`TRAIN.eval_freq=...` 可以覆盖默认值。

评估梯度开关也已从 11 处脚本覆盖迁入 YAML。Aneurysm flow、DeepONet、Poiseuille flow、QNM 和 TopOpt 直接使用 YAML 的 `EVAL.eval_with_no_grad: false`；Control arm、PhyCRNet 和 NSFNet4 使用 `${TRAIN.eval_with_no_grad}` 保持训练开关联动。同样的 `device: None` 覆盖已从 PreFormer 和 TGCN 删除。

仍需保留的派生配置用于：

- Adam/L-BFGS、GAN 子网络、Optuna 搜索和 curriculum 的独立训练预算。
- 根据 case、数据类别或运行时变量生成的子目录。
- 特定阶段需要独立于公共 YAML 的梯度开关，以及沿用运行时选定的设备。
- 手动加载后的自动加载关闭、后续阶段的 checkpoint/pretrain 隔离及特殊加载门控。

这些配置中清空加载路径的 `None` 不能仅因 YAML 默认也是 `null` 就删掉：提供预训练权重、恢复路径或在后续阶段继续训练时，它们决定是否再次加载并重置模型。

### 8.2 初始化交由 InitCallback

所有使用 `ppsci_default` 的源码 YAML 都已配置：

```yaml
hydra:
  callbacks:
    init_callback:
      _target_: ppsci.utils.callbacks.InitCallback
```

重复的 `ppsci.utils.misc.set_random_seed(cfg.seed)` 和根输出目录的 `logger.init_logger(...)` 已删除；callback 在进入案例函数、创建模型之前完成种子、日志和设备初始化。训练/评估日志写到 `cfg.output_dir/<mode>.log`，日志等级读取 `cfg.log_level`；导出和推理遵循 callback 的无文件日志行为。

保留以下实际用途：

- EPNN 数据划分的 seed=10、NSFNet 数据生成/重采样的 NumPy 重置，以及工具自己的特殊种子。
- NLS-MB、Darcy、TopOpt 的阶段或 case 子目录日志。
- WGANGP 的自定义 LOGGER。
- quick-start 和独立数据工具的纯 Python 初始化。

CNN_UTS、xrdmatch 的两份非标准 YAML 未强加 `InitCallback`。直接调用 `train(cfg)` 等函数不会触发 Hydra callback；正常案例入口仍是装饰后的 `main()`。

## 9. 验证结果和边界

本轮已完成：

- AST 核对全部 **114 个文件、291 处 Solver 调用**；289 处 cfg 调用只保留运行时对象参数，模型、约束、优化器等表达式保持一致。核心文件和两个 quick-start 与任务开始时的快照字节一致。
- 136 份标准源码 YAML 的 Hydra 合成和 `SolverConfig` 校验全部通过，共验证 136 组默认入口配置。RegAE 的空配置节点已修复，Climax 的 EMA/SWA 已补齐；QNM 的默认 joblib launcher 在本次环境中可用。
- 对 289 处调用比较有效构造参数，覆盖 137 处训练和 152 处评估/导出调用；未发现未声明的参数变化。显式记录了 16 处固定目录统一和非训练日志频率统一带来的参数变化，两者均按用户确认的规则处理。
- 新增 [配置回归测试](../test/solver/test_example_configs.py) **90 项通过**，覆盖 batch/world size/fraction、独立阶段、IFM 回退、NSFNet 加载次数、PhyGeoNet 样本数步数、QNM curriculum、CINN 开关、YAML 梯度联动，以及实际 Hydra 入口的初始化顺序和调用次数。LatentNO 的四份配置均验证了默认目录、`hydra.run.dir` 覆盖和标准 `output_dir` 覆盖；PreFormer 和 TGCN 验证设备直接来自 YAML。
- Euler beam 完成 CPU 小规模训练：2 epochs、每轮 2 iterations，随后评估和可视化成功，生成最新 checkpoint、训练日志和结果图。
- 修改后的 Python 已通过 isort、Black、Ruff。

最终运行 `test/solver` 和 `test/utils/test_config.py` 共得到 **112 项通过、0 项失败**。无 cfg 的 `to_static` 调用已通过 `full_graph=None` 保持 Paddle 原默认行为，有配置时仍可读取 `cfg.full_graph`。

本轮未运行全部案例的完整数据训练，也未验证完整静态图/CINN 编译兼容性。构造参数、关键配置覆盖和小规模 CPU 检查通过，不代表全部模型的收敛效果或所有加速器环境已验证。标准配置覆盖开始生效、批量字段标准化和固定目录统一属于明确的配置调整，不应描述为所有旧覆盖写法下严格等价。
