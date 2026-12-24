# 使用指南

本文档介绍如何使用 PaddleScience 中的常用基础功能和进阶功能，基础功能包括断点继续训练、迁移学习、模型评估、模型推理；进阶功能包括分布式训练(暂时只支持数据并行)、混合精度训练、梯度累加，以及实验性的训练加速方式（编译加速、jet 前向微分、CUDA Graph）。

## 1. 基础功能

### 1.1 使用 YAML + hydra

PaddleScience 推荐使用 [YAML](https://pyyaml.org/wiki/PyYAMLDocumentation) 文件控制程序训练、评估、推理等过程。其主要原理是利用 [hydra](https://hydra.cc/) 配置管理工具，从 `*.yaml` 格式的文件中解析配置参数，并传递给运行代码，以对程序运行时所使用的超参数等字段进行灵活配置，提高实验效率。本章节主要介绍 hydra 配置管理工具的基本使用方法。

在使用 hydra 配置运行参数前，请先执行以下命令检查是否已安装 `hydra`。

``` sh
pip show hydra-core
```

如未安装，则需执行以下命令安装 `hydra`。

``` sh
pip install hydra-core
```

=== "打印运行配置"

    !!! warning

        请注意，本教程中的打印运行配置方法**仅用于调试**，hydra 默认在打印完配置后会立即结束程序。因此，在正常运行程序时请勿加上 `-c job` 参数。

    以 bracket 案例为例，其正常运行命令为：`python bracket.py`。若在其运行命令末尾加上  `-c job`，则可以打印出从运行配置文件 `conf/bracket.yaml` 中解析出的配置参数，如下所示。

    ``` sh title="$ python bracket.py {++-c job++}"
    mode: train
    seed: 2023
    output_dir: ${hydra:run.dir}
    log_freq: 20
    NU: 0.3
    E: 100000000000.0
    ...
    ...
    EVAL:
      pretrained_model_path: null
      eval_during_train: true
      eval_with_no_grad: true
      batch_size:
        sup_validator: 128
    ```

=== "保存实验代码快照"

    尽管我们提供了以 hydra 和 Omegaconf 为基础的运行配置系统，但除了配置文件外还可能会涉及修改源代码，这同样会导致实验代码版本混乱，难以追踪。

    为了解决这一问题，PaddleScience 提供了代码差异跟踪功能，通过在运行命令的末尾加上：`trace=True`，就能够自动将当前代码快照保存到 `output_dir/code_snapshot/uncommitted.diff` 文件中，便于后续追踪和复现。

    以 `allen_cahn_piratenet.py` 为例，首先确认 Python 环境中安装了 GitPython 包

    ``` sh
    python -m pip install GitPython
    ```

    然后在运行命令的末尾加上 `trace=True` 参数

    ``` sh
    python allen_cahn_piratenet.py {++trace=True++}
    ```

    则其打印的日志如下

    ``` log hl_lines="1-9"
    ppsci MESSAGE: [Code Trace] Git Information:
    ppsci MESSAGE:   Branch : support_code_trace
    ppsci MESSAGE:   Commit : 5ea90ae584b7fff17ff5aa385ba5abb6c04c268c
    ppsci MESSAGE:   Date   : 2025-06-24T20:48:07+08:00
    ppsci MESSAGE:   Dirty  : True
    ppsci INFO: [Code Trace] Staged changes saved to: outputs_allen_cahn_piratenet/2025-07-02/20-13-46/code_snapshot/staged.diff
    ppsci INFO: [Code Trace] To restore your code to this staged version, run: git apply outputs_allen_cahn_piratenet/2025-07-02/20-13-46/code_snapshot/staged.diff
    ppsci INFO: [Code Trace] Unstaged changes saved to: outputs_allen_cahn_piratenet/2025-07-02/20-13-46/code_snapshot/unstaged.diff
    ppsci INFO: [Code Trace] To restore your code to this unstaged version, run: git apply outputs_allen_cahn_piratenet/2025-07-02/20-13-46/code_snapshot/unstaged.diff
    W0702 20:13:46.390472 37150 gpu_resources.cc:114] Please NOTE: device: 0, GPU Compute Capability: 7.0, Driver API Version: 12.0, Runtime API Version: 11.6
    ppsci MESSAGE: 'shuffle' and 'drop_last' are both set to False in default as sampler config is not specified.
    ppsci INFO: Auto collation is disabled and set num_workers to 0 to speed up batch sampling.
    ppsci INFO: Using paddlepaddle develop(f701bb1) on device Place(gpu:0)
    ppsci MESSAGE: Set to_static=False for computational optimization.
    ...
    ```

    启用该功能后，系统将在日志中记录更详细的代码版本信息，并自动将当前代码的修改差异快照保存至 `output_dir/code_snapshot/*.diff`。在有需要时可使用 `git apply` 命令，将代码恢复至对应快照时的状态。

    ???+ example "终端演示：代码快照（`trace=True`）"

        <div class="asciinema-cast" data-cast="hydra_trace.cast" data-poster="npt:0:17"></div>

    !!! warning "注意事项"

        - 如果需要跟踪新增文件，需先使用 `git add` 将新增文件添加到暂存区后才能被跟踪。
        - 使用本功能需确保当前开发的代码库为 git 仓库，且当前代码库中存在 `.git` 文件夹，否则无法跟踪。

=== "命令行方式配置参数"

    仍然以配置文件 `bracket.yaml` 为例，关于学习率部分的参数配置如下所示。

    ``` yaml title="bracket.yaml"
    ...
    TRAIN:
      epochs: 2000
      iters_per_epoch: 1000
      save_freq: 20
      eval_during_train: true
      eval_freq: 20
      lr_scheduler:
        epochs: ${TRAIN.epochs} # (1)
        iters_per_epoch: ${TRAIN.iters_per_epoch}
        learning_rate: 0.001
        gamma: 0.95
        decay_steps: 15000
        by_epoch: false
    ...
    ```

    1. `${...}$` 是 omegaconf 的引用语法，可以引用配置文件中其他位置上的参数，避免同时维护多个相同语义的参数副本，其效果与 yaml 的 anchor 语法类似。

    可以看到上述配置文件中的学习率为 `0.001`，若需修改学习率为 `0.002` 以运行新的实验，则有以下两种方式：

    - 将上述配置文件中的 `learning_rate: 0.001` 改为 `learning_rate: 0.002`，然后再运行程序。这种方式虽然简单，但在实验较多时容易造成实验混乱，因此不推荐使用。
    - 通过命令行参数的方式进行修改，如下所示。

        ``` sh
        python bracket.py {++TRAIN.lr_scheduler.learning_rate=0.002++}
        ```

        这种方式通过命令行参数临时重载运行配置，而不会修改 bracket.yaml 文件本身，能够灵活地控制运行时的配置，确保不同实验之间互不干扰。

    !!! tip "设置含转义字符的参数值"

        以命令行方式设置参数时，若参数值中含有属于 [**omegaconf escaping characters**](https://omegaconf.readthedocs.io/en/2.3_branch/grammar.html#escaping-in-unquoted-strings) 的转义字符(`\\`, `[`, `]`, `{`, `}`, `(`, `)`, `:`, `=`, `\`)，则推荐使用 `{++\'++}` 将参数值包围起来，保证内部的字符不被转义，否则可能在 hydra 解析参数时引起报错，或以不正确的方式运行程序。假设我们在运行时需要指定 `PATH` 为 `/workspace/lr=0.1,s=[3]/best_model.pdparams`，该路径含有转义字符 `[`, `]` 和 `=`，因此则可以按照如下方式撰写参数。

        ``` sh
        # 正确的参数指定方式如下
        python example.py PATH={++\'++}/workspace/lr=0.1,s=[3]/best_model.pdparams{++\'++}

        # 错误的参数指定方式如下
        # python example.py PATH=/workspace/lr=0.1,s=[3]/best_model.pdparams
        # python example.py PATH='/workspace/lr=0.1,s=[3]/best_model.pdparams'
        # python example.py PATH="/workspace/lr=0.1,s=[3]/best_model.pdparams"
        ```

=== "自动化运行实验"

    如 "命令行方式配置参数" 标签页所述，可以通过在程序执行命令的末尾加上合适的参数来控制多组实验的运行配置，接下来以自动化执行四组实验为例，介绍如何利用 hydra 的 [multirun](https://hydra.cc/docs/1.0/tutorials/basic/running_your_app/multi-run/#internaldocs-banner) 功能，实现该目的。

    假设这四组实验围绕随机种子 `seed` 和训练轮数 `epochs` 进行配置，组合如下：

    | 实验编号 | seed | epochs |
    | :------- | :--- | :----- |
    | 1        | 42   | 10     |
    | 2        | 42   | 20     |
    | 3        | 1024 | 10     |
    | 4        | 1024 | 20     |

    === "串行实验"

        执行如下命令即可按顺序，以串行的方式自动运行这 4 组实验。

        ``` sh title="$ python bracket.py {++-m seed=42,1024 TRAIN.epochs=10,20++}"
        [HYDRA] Launching 4 jobs locally
        [HYDRA]        #0 : seed=42 TRAIN.epochs=10
        ...
        [HYDRA]        #1 : seed=42 TRAIN.epochs=20
        ...
        [HYDRA]        #2 : seed=1024 TRAIN.epochs=10
        ...
        [HYDRA]        #3 : seed=1024 TRAIN.epochs=20
        ...
        ```

        多组实验各自的参数文件、日志文件则保存在以不同参数组合为名称的子文件夹中，如下所示。

        ``` sh title="$ tree PaddleScience/examples/bracket/outputs_bracket/"
        PaddleScience/examples/bracket/outputs_bracket/
        └── 2023-10-14 # (1)
            └── 04-01-52 # (2)
                ├── TRAIN.epochs=10,20,seed=42,1024 # multirun 总配置保存目录
                │   └── multirun.yaml # multirun 配置文件 (3)
                ├── {==TRAIN.epochs=10,seed=1024==} # 实验编号3的保存目录
                │   ├── checkpoints
                │   │   ├── latest.pdeqn
                │   │   ├── latest.pdopt
                │   │   ├── latest.pdparams
                │   │   └── latest.pdstates
                │   ├── train.log
                │   └── visual
                │       └── epoch_0
                │           └── result_u_v_w_sigmas.vtu
                ├── {==TRAIN.epochs=10,seed=42==} # 实验编号1的保存目录
                │   ├── checkpoints
                │   │   ├── latest.pdeqn
                │   │   ├── latest.pdopt
                │   │   ├── latest.pdparams
                │   │   └── latest.pdstates
                │   ├── train.log
                │   └── visual
                │       └── epoch_0
                │           └── result_u_v_w_sigmas.vtu
                ├── {==TRAIN.epochs=20,seed=1024==} # 实验编号4的保存目录
                │   ├── checkpoints
                │   │   ├── latest.pdeqn
                │   │   ├── latest.pdopt
                │   │   ├── latest.pdparams
                │   │   └── latest.pdstates
                │   ├── train.log
                │   └── visual
                │       └── epoch_0
                │           └── result_u_v_w_sigmas.vtu
                └── {==TRAIN.epochs=20,seed=42==} # 实验编号2的保存目录
                    ├── checkpoints
                    │   ├── latest.pdeqn
                    │   ├── latest.pdopt
                    │   ├── latest.pdparams
                    │   └── latest.pdstates
                    ├── train.log
                    └── visual
                        └── epoch_0
                            └── result_u_v_w_sigmas.vtu
        ```

        1. 该文件夹是程序运行时根据日期自动创建得到，此处表示2023年10月14日
        2. 该文件夹是程序运行时根据运行时刻(世界标准时间,UTC)自动创建得到，此处表示04点01分52秒
        3. 该文件夹是 multirun 模式下额外产生一个总配置目录，主要用于保存 multirun.yaml，其内的 `hydra.overrides.task` 字段记录了用于组合出不同运行参数的原始配置。

        ???+ example "终端演示：multirun 串行实验（`-m`）"

            <div class="asciinema-cast" data-cast="hydra_multirun.cast" data-poster="npt:0:14"></div>

    === "并行实验"

        如果你的设备上有多个计算设备，则可以使用`hydra-joblib-launcher`插件实现并行实验，提高实验效率。

        首先确认是否安装了`hydra-joblib-launcher`

        ``` sh
        pip install hydra-joblib-launcher --upgrade
        ```

        其次在你的运行配置 yaml 文件的开头位置，加入如下字段

        ``` yaml title="xxx.yaml" hl_lines="3"
        defaults:
          - ...
          - override hydra/launcher: joblib
          - _self_
        ```

        最后执行如下命令即可在 3,4,5,6 这四个设备上，一次并行运行 4 个任务。

        ``` sh
        {++CUDA_VISIBLE_DEVICES=3,4,6,7++} \
            python main_parallel.py -cn main_parallel -m seed=42,1024 TRAIN.epochs=10,20 \
            {++hydra.launcher.n_jobs=4++}
        ```

        注：设备数和并行任务数可以不相等，但建议单次并行的任务数小于等于设备数。

    考虑到用户的阅读和学习成本，本章节只介绍了常用的实验方法，更多进阶用法请参考 [hydra官方教程](https://hydra.cc/docs/tutorials/basic/your_first_app/simple_cli/)。

### 1.2 断点续训

在模型的日常训练中，可能存在机器故障或者用户手动操作而中断训练的情况，针对这种情况 PaddleScience 提供了断点继续训练的功能，即在训练时默认会保存**最近一个训练完毕的 epoch** 对应的各种参数到以下 6 个文件中：

1. `latest.pdparams`，该文件保存了神经网络模型的所有权重参数。
2. `latest.pdopt`，该文件保存了优化器（如 Adam 等一些带有动量记录功能的优化器）的所有参数。
3. `latest.pdeqn`，该文件保存了所有方程的参数，在一些逆问题中如果方程本身含有待估计（可学习）的参数，那么该文件就会保存这些参数。
4. `latest.pdstates`，该文件保存了 latest 对应 epoch 的所有评估指标以及 epoch 数。
5. `latest.pdscaler`（可选），在开启自动混合精度（AMP）功能时，该文件保存了 `GradScaler` 梯度缩放器内部的参数。
6. `latest.pddata`，该文件保存了数据读取状态：各训练 dataloader 的 pass 位置、采样器状态，以及未实现 `state_dict` 的数据集使用的全局 NumPy、random 随机数状态。续训时会先恢复这些状态，再从对应的数据位置继续读取。

!!! Note "数据状态恢复范围"

    `latest.pddata` 让续训从与不中断训练相同的数据位置继续，包括使用 `np.random` 生成每个 batch 的 PINN 数据集。`shuffle=True` 的采样器使用独立的随机数生成器，其状态会被保存和恢复。

    若 checkpoint 落在某个 dataloader 的 pass 中途（`TRAIN.iters_per_epoch` 小于 dataloader 长度时会出现），续训会重放该 pass 并跳过已读的 batch，batch 顺序与不中断训练一致。跳过时不会真正读取 map-style 数据集的 batch，因此这些 batch 内 `Dataset.__getitem__` 或 transform 中的随机操作不会被重放。若 iterable 数据集需要恢复自身状态，可实现 `state_dict` 和 `load_state_dict`。

    `num_workers > 0` 时，worker 进程中的数据集状态和随机性不会被保存。若数据读取依赖这些状态，续训后可能不一致。

    旧版本保存的 checkpoint 没有 `latest.pddata`，此时续训只恢复模型和优化器，数据仍从第一个 epoch 开始读取，与旧行为一致。

=== "方式1: 命令行指定[推荐]"

    若在案例代码中，为 `Solver` 构建时传递了 `cfg` 参数，则可以在训练命令后指定 `TRAIN.checkpoint_path` 为 `latest.*` 的所在路径（建议用`\'`包裹），再执行即可，免去修改案例代码。也可以使用等价的短参数 `ckpt`。配置解析时会把 `ckpt` 插值到 `TRAIN.checkpoint_path`。

    ``` sh
    python example.py {++TRAIN.checkpoint_path=\'/path/to/latest\'++}
    # or
    python example.py {++ckpt=\'/path/to/latest\'++}
    ```

=== "方式2: 修改代码"

    只需要在 `Solver` 时指定 `checkpoint_path` 参数为 `latest.*` 的所在路径，即可自动载入上述的几个文件，并从 `latest` 中记录的 epoch 开始继续训练。

    ``` py hl_lines="7"
    import ppsci

    ...

    solver = ppsci.solver.Solver(
        ...,
        checkpoint_path="/path/to/latest"
    )
    ```

!!! Warning "路径填写注意事项"

    此处只需将路径填写到 "latest" 为止即可，不需要加上其后缀，程序会根据 "/path/to/latest"，自动补充不同文件对应的后缀名来加载 `latest.pdparams`、`latest.pdopt` 等文件。

### 1.3 迁移学习

迁移学习是一种广泛使用、低成本提高模型精度的训练方式。在 PaddleScience 中，可以通过在 `model` 实例化完毕之后，手动为其载入预训练模型权重后开始微调训练；也可以调用 `Solver.finetune` 接口并指定 `pretrained_model_path` 参数，自动载入预训练模型权重并开始微调训练。

=== "方式1: 命令行指定[推荐]"

    若在案例代码中，为 `Solver` 构建时传递了 `cfg` 参数，则可以在训练命令后指定 `TRAIN.pretrained_model_path` 为预训练权重的所在路径（建议用`\'`包裹），再执行即可，免去修改案例代码。也可以使用等价的短参数 `pretrain`。配置解析时会把 `pretrain` 插值到 `TRAIN/EVAL/INFER` 的 `pretrained_model_path`。

    ``` sh
    python example.py {++TRAIN.pretrained_model_path=\'/path/to/pretrain\'++}
    # or
    python example.py {++pretrain=\'/path/to/pretrain\'++}
    ```

=== "方式2: 手动载入预训练模型"

    ``` py hl_lines="8 12"
    import ppsci
    from ppsci.utils import save_load

    ...
    ...

    model = ...
    save_load.load_pretrain(model, "/path/to/pretrain")
    solver = ppsci.solver.Solver(
        ...,
    )
    solver.train()
    ```

=== "方式3: 调用 `Solver.finetune` 接口"

    ``` py hl_lines="11"
    import ppsci


    ...
    ...

    model = ...
    solver = ppsci.solver.Solver(
        ...,
    )
    solver.finetune(pretrained_model_path="/path/to/pretrain")
    ```

!!! tip "迁移学习建议"

    在迁移学习时，相对于完全随机初始化的参数而言，载入的预训练模型权重参数是一个较好的初始化状态，因此不需要使用太大的学习率，而可以将学习率适当调小 2~10 倍以获得更稳定的训练过程和更好的精度。

### 1.4 模型评估

当模型训练完毕之后，如果想手动对某一个模型权重文件，评估其在数据集上的精度，则可以选择下面的几种方式之一进行评估。

=== "方式1: 命令行指定[推荐]"

    若在案例代码中，为 `Solver` 构建时传递了 `cfg` 参数，则可以通过命令行指定 `EVAL.pretrained_model_path` 为待评估模型权重的所在路径（建议用`\'`包裹），并指定模式为`eval`后，执行评估命令即可，免去修改案例代码。也可以使用等价的短参数 `pretrain`，配置解析时会把 `pretrain` 插值到 `EVAL.pretrained_model_path`。

    ``` sh
    python example.py {++mode=eval EVAL.pretrained_model_path=\'/path/to/pretrain\'++}
    # or
    python example.py {++mode=eval pretrain=\'/path/to/pretrain\'++}
    ```

=== "方式2: 修改代码"

    在 `Solver` 实例化时指定参数 `pretrained_model_path` 为该权重文件的路径，然后调用 `Solver.eval()` 即可。

    ``` py hl_lines="10"
    import ppsci
    import ppsci.utils

    ...
    ...

    solver = ppsci.solver.Solver(
        ...,
        ...,
        pretrained_model_path="/path/to/model"
    )
    solver.eval()
    ```

### 1.5 实验可视化

=== "TensorBoardX"

    [TensorBoardX](https://github.com/lanpa/tensorboardX) 是基于 TensorBoard 编写可视化分析工具，以丰富的图表呈现训练参数变化趋势、数据样本、模型结构、PR曲线、ROC曲线、高维数据分布等。帮助用户清晰直观地理解深度学习模型训练过程及模型结构，进而实现高效的模型调优。

    PaddleScience 支持使用 TensorBoardX 记录训练过程中的基础实验数据，包括 train/eval loss，eval metric，learning rate 等基本信息，可按如下步骤使用该功能。

    1. 安装 Tensorboard 和 TensorBoardX

        ``` sh
        pip install tensorboard tensorboardX
        ```

    2. 在案例中启用 tensorboardX

        === "方式1: 命令行指定[推荐]"

            若在案例代码中，为 `Solver` 构建时传递了 `cfg` 参数，则可以在训练命令后指定 `use_tbd`，再执行即可，免去修改案例代码。

            ``` sh
            python example.py {++use_tbd=True++}
            ```

        === "方式2: 修改代码"

            ``` py hl_lines="3"
            solver = ppsci.solver.Solver(
                ...,
                use_tbd=True,
            )
            ```

    3. 可视化记录数据

        根据上述步骤，在训练时 TensorBoardX 会自动记录数据并保存到 `${solver.output_dir}/tensorboard` 目录下，具体所在路径在实例化 `Solver` 时，会自动打印在终端中，如下所示。

        ``` log hl_lines="3" hl_lines="2"
        ppsci MESSAGE: TensorboardX tool is enabled for logging, you can view it by running:
        tensorboard --logdir outputs_VIV/2024-01-01/08-00-00/tensorboard
        ```

        !!! tip

            也可以输入 `tensorboard --logdir ./outputs_VIV`，一次性在网页上展示 `outputs_VIV` 目录下所有训练记录，便于对比。

        在终端里输入上述可视化命令，并用浏览器进入 TensorBoardX 给出的可视化地址，即可在浏览器内查看记录的数据，如下图所示。

        ![tensorboardx_preview](https://paddle-org.bj.bcebos.com/paddlescience/docs/user_guide/tensorboardx_preview.JPG)

=== "VisualDL"

    [VisualDL](https://www.paddlepaddle.org.cn/paddle/visualdl) 是飞桨推出的可视化分析工具，以丰富的图表呈现训练参数变化趋势、数据样本、模型结构、PR曲线、ROC曲线、高维数据分布等。帮助用户清晰直观地理解深度学习模型训练过程及模型结构，进而实现高效的模型调优。

    PaddleScience 支持使用 VisualDL 记录训练过程中的基础实验数据，包括 train/eval loss，eval metric，learning rate 等基本信息，可按如下步骤使用该功能。

    1. 安装 VisualDL

        ``` sh
        pip install -U visualdl
        ```

    2. 在案例中启用 visualDL

        === "方式1: 命令行指定[推荐]"

            若在案例代码中，为 `Solver` 构建时传递了 `cfg` 参数，则可以在训练命令后指定 `use_vdl`，再执行即可，免去修改案例代码。

            ``` sh
            python example.py {++use_vdl=True++}
            ```

        === "方式2: 修改代码"

            ``` py hl_lines="3"
            solver = ppsci.solver.Solver(
                ...,
                use_vdl=True,
            )
            ```

    3. 可视化记录数据

        根据上述步骤，在训练时 VisualDL 会自动记录数据并保存到 `${solver.output_dir}/vdl` 目录下，具体所在路径在实例化 `Solver` 时，会自动打印在终端中，如下所示。

        ``` log hl_lines="4"
        Please NOTE: device: 0, GPU Compute Capability: 7.0, Driver API Version: 11.8, Runtime API Version: 11.6
        device: 0, cuDNN Version: 8.4.
        ppsci INFO: VisualDL tool enabled for logging, you can view it by running:
        visualdl --logdir outputs_darcy2d/2023-10-08/10-00-00/TRAIN.epochs=400/vdl --port 8080
        ```

        在终端里输入上述可视化命令，并用浏览器进入 VisualDL 给出的可视化地址，即可在浏览器内查看记录的数据，如下图所示。

        ![visualdl_record](https://paddle-org.bj.bcebos.com/paddlescience/docs/user_guide/VisualDL_preview.png)

=== "WandB"

    [WandB](https://wandb.ai/) 是一个第三方实验记录工具，能在记录实验数据的同时将数据上传到用户的私人账户上，防止实验记录丢失。

    PaddleScience 支持使用 WandB 记录基本的实验数据，包括 train/eval loss，eval metric，learning rate 等基本信息，可按如下步骤使用该功能

    1. 安装 wandb

        ``` sh
        pip install wandb
        ```

    2. 注册 wandb 并在终端登录

        ``` sh
        # 登录 wandb 获取 API key
        wandb login
        # 根据 login 提示，输入 API key 并回车确认
        ```

    3. 在案例中启用 wandb

        === "方式1: 命令行指定[推荐]"

            若在案例代码中，为 `Solver` 构建时传递了 `cfg` 参数，则可以在训练命令后指定 `use_wandb`，再执行即可，免去修改案例代码。

            ``` sh
            python example.py {++use_wandb=True++}
            ```

        === "方式2: 修改代码"

            ``` py hl_lines="3 4 5 6 7 8"
            solver = ppsci.solver.Solver(
                ...,
                use_wandb=True,
                wandb_config={
                    "project": "PaddleScience",
                    "name": "Laplace2D",
                    "dir": OUTPUT_DIR,
                },
                ...
            )
            solver.train()
            ```

        如上述代码所示，指定 `use_wandb=True`，并且设置 `wandb_config` 配置字典中的 `project`、`name`、`dir` 三个字段，然后启动训练即可。训练过程会实时上传记录数据至 wandb 服务器，训练结束后可以进入终端打印的预览地址在网页端查看完整训练记录曲线。

        !!! warning "注意"

            由于每次调用 `wandb.log` 会使得其自带的计数器 `Step` 自增 1，因此在 wandb 的网站上查看训练记录时，需要手动更改 x 轴的单位为 `step`(全小写)，如下所示。

            否则默认单位为 wandb 自带的 `Step` (S大写) 字段，会导致显示步数比实际步数多几倍。
            ![wandb_step settings](../images/overview/wandb_step.JPG)

### 1.6 模型导出

=== "Paddle"

    !!! warning

        少数案例尚未支持导出功能，因此对应文档中未给出导出命令。

    在训练完毕后，我们通常需要将模型导出为 `*.json`, `*.pdiparams`, `*.pdiparams.info` 三个文件，以便后续推理部署使用。以 [Aneurysm](./examples/aneurysm.md) 案例为例，导出模型的通用命令如下。

    ``` sh
    python aneurysm.py mode=export \
        INFER.pretrained_model_path="https://paddle-org.bj.bcebos.com/paddlescience/models/aneurysm/aneurysm_pretrained.pdparams"
    ```

    !!! tip

        由于支持模型导出的案例的 YAML 文件已经将 `INFER.pretrained_model_path` 的默认值设置为官方提供的预训练模型地址，因此导出官方提供的预训练模型时可以在命令行中省略 `INFER.pretrained_model_path=...` 参数。

    根据终端输出信息，导出的模型会被保存在执行导出命令所在目录的相对路径：`./inference/` 文件夹下，如下所示。

    ``` log
    ...
    ppsci MESSAGE: Inference model has been exported to: ./inference/aneurysm, including *.json, *.pdiparams files.
    ```

    ``` sh
    ./inference/
    ├── aneurysm.json
    ├── aneurysm.pdiparams.info
    ```

    !!! Warning

        在 Paddle 3.0 及之后的版本中，PIR 被设置为默认的静态图执行模式，因此 `*.pdmodel` 格式的文件被移除，改由 `*.json` 文件代替。
        为此 PaddleScience 进行了适配([deploy/python_infer/base.py](https://github.com/PaddlePaddle/PaddleScience/blob/develop/deploy/python_infer/base.py#L105-L107))，用户无需关心后缀格式，会根据 Paddle 版本是否支持 PIR，在加载上述文件时，自动替换为正确的后缀名。

=== "ONNX"

    在导出 ONNX 推理模型前，需要先完成 Paddle 推理模型导出的步骤，得到`inference/aneurysm.json`和`inference/aneurysm.pdiparams`。

    接着安装 `paddle2onnx>=2.0.0`。

    > 更多详细使用方式请参考 [**paddle2onnx 官方文档**](https://github.com/PaddlePaddle/Paddle2ONNX)。

    ``` sh
    pip install "paddle2onnx>=2.0.0"
    ```

    以 aneurysm 案例为例，介绍命令行直接导出和 PaddleScience 导出两种方式。

    === "命令行导出"

        ``` sh
        paddle2onnx \
            --model_dir=./inference/ \
            --model_filename=aneurysm.json \
            --params_filename=aneurysm.pdiparams \
            --save_file=./inference/aneurysm.onnx \
            --opset_version=19 \
            --enable_onnx_checker=True
        ```

        若导出成功，输出信息如下所示。

        ``` log
        [Paddle2ONNX] Start to parse PaddlePaddle model...
        [Paddle2ONNX] Model file path: ./inference/aneurysm.json
        [Paddle2ONNX] Parameters file path: ./inference/aneurysm.pdiparams
        [Paddle2ONNX] Start to parsing Paddle model saved in pir program format...
        [Paddle2ONNX] Start to parsing Paddle Pir model...
        [Paddle2ONNX] PIR Program:
        ...

        [Paddle2ONNX] Load PaddlePaddle pir model successfully
        [Paddle2ONNX] Start getting paramas value name from pir::program
        ...
        [Paddle2ONNX] Construct operation : builtin_split
        [Paddle2ONNX] PaddlePaddle model is exported as ONNX format now.
        ```

    === "PaddleScience 导出"

        在 aneurysm.py 中的`export`函数中，将`with_onnx`参数改为`True`，

        ``` py hl_lines="16"
        --8<--
        examples/aneurysm/aneurysm.py:321:335
        --8<--
            solver.export(input_spec, cfg.INFER.export_path, with_onnx=True)
        ```

        然后执行模型导出命令。

        ``` sh
        python aneurysm.py mode=export
        ```

        若导出成功，输出信息如下所示。

        ``` log
        ppsci MESSAGE: Found /root/.paddlesci/weights/aneurysm_pretrained.pdparams already in /root/.paddlesci/weights, skip downloading.
        ppsci MESSAGE: Finish loading pretrained model from: /root/.paddlesci/weights/aneurysm_pretrained.pdparams
        ppsci INFO: Using paddlepaddle 3.0.0 on device Place(gpu:0)
        ppsci MESSAGE: Set to_static=False for computational optimization.
        .venv/lib/python3.12/site-packages/paddle/jit/api.py:662: UserWarning: Found 'dict' in given outputs, the values will be returned in a sequence sorted in lexicographical order by their keys.
        warnings.warn(
        ppsci MESSAGE: Inference model has been exported to: ./inference/aneurysm, including *.json, *.pdiparams files.
        [Paddle2ONNX] Start to parse PaddlePaddle model...
        [Paddle2ONNX] Model file path: ./inference/aneurysm.json
        [Paddle2ONNX] Parameters file path: ./inference/aneurysm.pdiparams
        [Paddle2ONNX] Start to parsing Paddle model saved in pir program format...
        [Paddle2ONNX] Start to parsing Paddle Pir model...
        [Paddle2ONNX] PIR Program:
        ...

        [Paddle2ONNX] Load PaddlePaddle pir model successfully
        [Paddle2ONNX] Start getting paramas value name from pir::program
        [Paddle2ONNX] Getting paramas value name from pir::program successfully
        ...
        [Paddle2ONNX] PaddlePaddle model is exported as ONNX format now.
        ppsci MESSAGE: ONNX model has been exported to: ./inference/aneurysm.onnx
        ```

### 1.7 模型推理

=== "动态图推理"

    若需使用训练完毕保存或下载得到的模型文件 `*.pdparams` 直接进行推理（预测），可以参考以下代码示例。

    1. 加载 `*.pdparams` 文件内的参数到模型中

        ``` py hl_lines="9 10"
        import ppsci
        import numpy as np

        # 实例化一个输入为 (x,y,z) 三个维度上的坐标，输出为 (u,v,w) 三个维度上的速度的 model
        model = ppsci.arch.MLP(("x", "y", "z"), ("u", "v", "w"), 5, 64, "tanh")

        # 用该模型及其对应的预训练模型路径(或下载地址 url)两个参数初始化 solver
        solver = ppsci.solver.Solver(
            model=model,
            pretrained_model_path="/path/to/pretrained.pdparams",
        )
        # 在 Solver(...) 中会自动从给定的 pretrained_model_path 加载(下载)参数并赋值给 model 的对应参数
        ```

    2. 准备好用于预测的输入数据，并以字典 `dict` 的方式传递给 `solver.predict`。

        ``` py hl_lines="12 13 14 15 16"
        N = 100 # 假设要预测100个样本的结果
        x = np.random.randn(N, 1) # 输入数据x
        y = np.random.randn(N, 1) # 输入数据y
        z = np.random.randn(N, 1) # 输入数据z

        input_dict = {
            "x": x,
            "y": y,
            "z": z,
        }

        output_dict = solver.predict(
            input_dict,
            batch_size=32, # 推理时的 batch_size
            return_numpy=True, # 返回结果是否转换为 numpy
        )

        # output_dict 预测结果同样以字典的形式保存在 output_dict 中，其具体内容如下
        for k, v in output_dict.items():
            print(f"{k} {v.shape}")
        # "u": (100, 1)
        # "v": (100, 1)
        # "w": (100, 1)
        ```

=== "静态图推理"

    > Paddle Inference 是飞桨的静态图原生推理库，相比 "动态图推理" 标签页具有更快的推理速度，适合不同平台不同应用场景的快速部署，详细信息可参考: [Paddle Inference 文档](https://paddle-inference.readthedocs.io/en/latest/index.html)。

    !!! warning

        少数案例尚未支持导出、推理功能，因此对应文档中未给出导出、推理命令。

    首先需参考 [1.6 模型导出](#16) 章节，从 `*.pdparams` 文件导出 `*.json`, `*.pdiparams` 两个文件。

    以 [Aneurysm](./examples/aneurysm.md) 案例为例，假设导出后的模型文件以 `./inference/aneurysm.*` 的形式保存，则推理代码示例如下。

    ``` sh
    # linux
    wget -c https://paddle-org.bj.bcebos.com/paddlescience/datasets/aneurysm/aneurysm_dataset.tar
    # windows
    # curl https://paddle-org.bj.bcebos.com/paddlescience/datasets/aneurysm/aneurysm_dataset.tar -o aneurysm_dataset.tar
    # unzip it
    tar -xvf aneurysm_dataset.tar
    python aneurysm.py mode=infer
    ```

    输出信息如下：

    ``` log
    ...
    ...
    ppsci INFO: Predicting batch 2880/2894
    ppsci INFO: Predicting batch 2894/2894
    ppsci MESSAGE: Visualization result is saved to: ./aneurysm_pred.vtu
    ```

    ???+ example "终端演示：模型导出与静态图推理"

        <div class="asciinema-cast" data-cast="export_infer.cast" data-poster="npt:0:24"></div>

    ??? note "使用不同的推理配置"

        PaddleScience 提供了多种推理配置组合，可通过命令行进行组合，目前支持的推理配置如下：

        |  | Native | ONNX | TensorRT | macaRT | oneDNN |
        | :--- | :--- | :--- | :--- | :--- | :--- |
        | Intel(CPU) | ✅ | ✅ | / | / | ✅ |
        | NVIDIA | ✅ | ✅ | ✅ | / | / |
        | MetaX | ✅ | ✅ | / | ✅ | / |

        接下来以 aneurysm 案例和 Linux x86_64 + TensorRT 8.6 GA + CUDA 11.6 软硬件环境为例，介绍如何使用不同的推理配置。

        === "使用 Paddle 原生推理"

            Paddle 提供了原生推理功能，支持 CPU 和 GPU。

            运行以下命令进行推理：

            ``` sh
            # CPU
            python aneurysm.py mode=infer \
                INFER.device=cpu \
                INFER.engine=native

            # GPU
            python aneurysm.py mode=infer \
                INFER.device=gpu \
                INFER.engine=native
            ```

        === "使用 TensorRT 推理"

            TensorRT 是英伟达推出的高性能推理引擎，适用于 GPU 推理加速，PaddleScience 支持了 TensorRT 推理功能。

            1. 根据你的软硬件环境，下载并解压对应的 TensorRT 推理库压缩包(.tar 文件)：<https://developer.nvidia.com/tensorrt#>。
            **推荐使用 TensorRT 8.x、7.x 等较新的版本**。

            2. 在解压完毕的文件中，找到 `libnvinfer.so` 文件所在的目录，将其加入到 `LD_LIBRARY_PATH` 环境变量中。

                ``` sh
                TRT_PATH=/PATH/TO/TensorRT-8.6.1.6
                find $TRT_PATH -name libnvinfer.so

                # /PATH/TO/TensorRT-8.6.1.6/targets/x86_64-linux-gnu/lib/libnvinfer.so   <---- use this path
                export LD_LIBRARY_PATH=/PATH/TO/TensorRT-8.6.1.6/targets/x86_64-linux-gnu/lib/:$LD_LIBRARY_PATH
                ```

            3. [可选] 确保安装了带有 TensorRT 推理功能的 PaddlePaddle。

                === "pip 安装"

                    ``` sh
                    # cuda 11.8
                    pip install --pre paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/nightly/cu118/
                    # cuda 12.3
                    pip install --pre paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/nightly/cu123/
                    ```

                === "源码编译"

                    ``` sh hl_lines="11 12"
                    git clone https://github.com/PaddlePaddle/Paddle.git -b develop && cd Paddle/
                    mkdir build && cd build

                    cmake .. -DPY_VERSION=3.12 \
                        -DPYTHON_EXECUTABLE=$(which python3) \
                        -DWITH_GPU=ON \
                        -DWITH_DISTRIBUTE=ON \
                        -DWITH_TESTING=OFF \
                        -DCMAKE_BUILD_TYPE=Release \
                        -DPYTHON_INCLUDE_DIR=$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))") \
                        -DPYTHON_LIBRARY=$(python3 -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")/libpython3.so \
                        -DWITH_TENSORRT=ON \
                        -DTENSORRT_ROOT=$TRT_PATH

                    pip install python/dist/paddlepaddle_gpu-0.0.0-cp*
                    ```

            4. 运行 `aneurysm.py` 的推理功能，同时指定推理引擎为 TensorRT。

                ``` sh
                # 运行前需设置指定GPU，否则可能无法启动 TensorRT
                export CUDA_VISIBLE_DEVICES=0

                python aneurysm.py mode=infer \
                    INFER.device=gpu \
                    INFER.engine=tensorrt \
                    INFER.min_subgraph_size=5
                ```

        === "使用 ONNX 推理"

            ONNX 是微软开源的深度学习推理框架，PaddleScience 支持了 ONNX 推理功能。

            首先按照 [1.6 模型导出](#16) 中的 "ONNX" 标签页将 `*.json` 和 `*.pdiparams` 转换为 `*.onnx` 文件，
            然后根据硬件环境，安装 CPU 或 GPU 版的 onnxruntime：

            ``` sh
            pip install onnxruntime  # CPU
            pip install onnxruntime-gpu  # GPU
            ```

            最后运行以下命令进行推理：

            ``` sh
            # CPU
            python aneurysm.py mode=infer \
                INFER.device=cpu \
                INFER.engine=onnx

            # GPU
            python aneurysm.py mode=infer \
                INFER.device=gpu \
                INFER.engine=onnx
            ```

        === "使用 oneDNN 推理"

            oneDNN 是英特尔推出的高性能推理引擎，适用于 CPU 推理加速，PaddleScience 支持了 oneDNN 推理功能。

            运行以下命令进行推理：

            ``` sh
            python aneurysm.py mode=infer \
                INFER.device=cpu \
                INFER.engine=onednn
            ```

        !!! info "完整推理配置参数"

            | 参数 | 默认值 | 说明 |
            | :--- | :--- | :--- |
            | `INFER.device` | `cpu` | 推理设备，目前支持 `cpu` 和 `gpu` |
            | `INFER.engine` | `native` | 推理引擎，目前支持 `native`, `tensorrt`, `onnx` 和 `onednn` |
            | `INFER.precision` | `fp32` | 推理精度，目前支持 `fp32`, `fp16` |
            | `INFER.ir_optim` | `True` | 是否启用 IR 优化 |
            | `INFER.min_subgraph_size` | `30` | TensorRT 中最小子图 size，当子图的 size 大于该值时，才会尝试对该子图使用 TensorRT 计算 |
            | `INFER.gpu_mem` | `2000` | 初始显存大小 |
            | `INFER.gpu_id` | `0` | GPU 逻辑设备号 |
            | `INFER.max_batch_size` | `1024` | 推理时的最大 batch_size |
            | `INFER.num_cpu_threads` | `10` | oneDNN 和 ONNX 在 CPU 推理时的线程数 |
            | `INFER.batch_size` | `256` | 推理时的 batch_size |

## 2. 进阶功能

### 2.1 超参搜索

hydra 的自动化实验功能可以与 [optuna](https://optuna.readthedocs.io/en/stable/index.html) 超参数调优工具一起使用。在 yaml 文件中设置好需要调整的参数和最大实验次数后，可以调用 Tree-structured Parzen Estimator(TPE) 算法进行自动化调参工具，效率高于网格调参法。

下面以 viv 案例为例，介绍如何在 PaddleScience 中使用该方法。

1. 安装 1.1.0 以上版本的 `hydra-core` 以及 `hydra-optuna` 插件

    ``` sh
    pip install 'hydra-core>=1.1.0' hydra-optuna-sweeper
    ```

2. 修改 `viv.yaml` 文件，在 `defaults:` 和 `hydra:` 字段下分别添加如下配置（高亮部分所示）

    ``` yaml title="viv.yaml" hl_lines="8 26-34"
    defaults:
      - ppsci_default
      - TRAIN: train_default
      - TRAIN/ema: ema_default
      - TRAIN/swa: swa_default
      - EVAL: eval_default
      - INFER: infer_default
      - override hydra/sweeper: optuna # (1)
      - _self_

    hydra:
      run:
        # dynamic output directory according to running time and override name
        dir: outputs_VIV/${now:%Y-%m-%d}/${now:%H-%M-%S}/${hydra.job.override_dirname}
      job:
        name: ${mode} # name of logfile
        chdir: false # keep current working directory unchanged
      callbacks:
        init_callback:
          _target_: ppsci.utils.callbacks.InitCallback
      sweep:
        # output directory for multirun
        dir: ${hydra.run.dir}
        subdir: ./

      sweeper: # (2)
        direction: minimize # (3)
        study_name: viv_optuna # (4)
        n_trials: 20 # (5)
        n_jobs: 1 # (6)
        params: # (7)
          MODEL.num_layers: choice(2, 3, 4, 5, 6, 7) # (8)
          TRAIN.lr_scheduler.learning_rate: interval(0.0001, 0.005) # (9)
    ```

    1. 指定了使用 `optuna` 进行超参数优化。
    2. `sweeper:`：这一行指定了 Hydra 使用的 sweeper 插件，用于进行参数扫描。在这个例子中，它将使用 Optuna 进行超参数优化。
    3. `direction: minimize`：这指定了优化的目标方向。minimize 表示我们希望最小化目标函数（例如模型的验证损失）。如果我们希望最大化某个指标（例如准确率），则可以设置为 maximize。
    4. `study_name: viv_optuna`：这设置了 Optuna 研究（Study）的名称。这个名称用于标识和引用特定的研究，有助于在以后的分析或继续优化时跟踪结果。
    5. `n_trials: 20`：这指定了要运行的总试验次数。在这个例子中，Optuna 将执行 20 次独立的试验来寻找最佳的超参数组合。
    6. `n_jobs: 1`：这设置了可并行运行的试验数量。值为 1 表示试验将顺序执行，而不是并行。如果你的系统有多个 CPU 核心，并且希望并行化以加速搜索过程，可以将这个值设置为更高的数字或 -1（表示使用所有可用的 CPU 核心）。
    7. `params:`： 这一节定义了要优化的超参数以及它们的搜索空间。
    8. `MODEL.num_layers: choice(2, 3, 4, 5, 6, 7)`：这指定了模型层数的可选值。choice 函数表示 Optuna 在 2, 3, 4, 5, 6, 和 7 中随机选择一个值。
    9. `TRAIN.lr_scheduler.learning_rate: interval(0.0001, 0.005)`：这指定了学习率的搜索范围。interval 表示学习率的值将在 0.0001 和 0.005 之间均匀分布地选择。

    如上所示，在 `hydra.sweeper` 节点下添加了 `optuna` 插件的配置，并在 `params` 节点下指定了要调优的参数及其范围：
    1. 模型层数 `MODEL.num_layers`，在 [2, 3, 4, 5, 6, 7] 共 6 种层数间进行调优。
    2. 学习率 `TRAIN.lr_scheduler.learning_rate`，在 0.0001 ~ 0.005 之间进行调优。

    !!! info "注意"

        1. 调优的参数需要与 yaml 文件中配置的参数名一致，如 `MODEL.num_layers`、`TRAIN.lr_scheduler.learning_rate`。
        2. 调优的参数范围根据不同语义进行指定，比如模型层数必须为整数，可以使用 `choice(...)` 设置有限范围，而学习率一般为浮点数，可以使用 `interval(...)` 设置其上下界。

3. 修改 viv.py，使得被 `@hydra.main` 装饰的 `main` 函数返回实验指标结果（高亮部分所示）

    ``` py title="viv.py" hl_lines="13 14 20 21"
    def train(cfg: DictConfig):
        ...
        # initialize solver
        solver = ppsci.solver.Solver(
            model,
            equation=equation,
            validator=validator,
            visualizer=visualizer,
            cfg=cfg,
        )

        # evaluate
        l2_err_eval, _ = solver.eval()
        return l2_err_eval

    ...

    @hydra.main(version_base=None, config_path="./conf", config_name="viv.yaml")
    def main(cfg: DictConfig):
        if cfg.mode == "train":
            return train(cfg)
        elif cfg.mode == "eval":
            evaluate(cfg)
    ```

4. 运行以下命令，开始自动化调优

    ``` sh
    python viv.py --multirun
    ```

在 20 次调优实验运行完毕后，在模型保存目录下，会生成 `optimization_results.yaml` 文件，其中包含了最佳的调优结果，如下所示：

``` yaml
name: optuna
best_params:
  MODEL.num_layers: 7
  TRAIN.lr_scheduler.learning_rate: 0.003982453338298202
best_value: 0.02460772916674614
```

更多详细信息以及多目标自动调优方法，可参考：[Optuna Sweeper plugin](https://hydra.cc/docs/plugins/optuna_sweeper/) 和 [Optuna](https://optuna.readthedocs.io/en/stable/)。

### 2.2 训练加速⚡

PaddleScience 提供多种可单独开启也可叠加使用的训练加速方式：

| 方式 | 开关 | 作用对象 | 典型收益 |
| :--- | :--- | :--- | :--- |
| 数据并行 | `fleetrun` | 多卡并行：自动切分数据到多张卡 | 多卡近似线性加速 |
| 编译加速 | `cinn=1` | 计算图：静态图转换 + CINN 编译 | 单步提速数倍，首次有编译耗时 |
| jet 前向微分 | `jet=1` | 求导方式：Taylor-mode 前向微分替代嵌套反向 | 高阶方程与 SPINN 单步提速 1.6～2.1 倍，显存下降 |
| CUDA Graph | `cuda_graph=1` | 调度开销：捕获并重放整个训练步 | 单步再提速 2.8～8.8 倍，无精度损失 |

=== "数据并行"

    数据并行通过多进程在多张卡上并行训练，可与编译加速、jet 前向微分、CUDA Graph 同时使用。

    接下来以 `examples/pipe/poiseuille_flow.py` 为例，介绍如何正确使用 PaddleScience 的数据并行功能进行训练。分布式训练细节可以参考：[Paddle-使用指南-分布式训练-快速开始-数据并行](https://www.paddlepaddle.org.cn/documentation/docs/zh/develop/guides/06_distributed_training/cluster_quick_start_collective_cn.html)。

    1. 在 constraint 实例化完毕后，将 `ITERS_PER_EPOCH` 重新赋值为经过自动多卡数据切分后的 `dataloader` 的长度，再作为参数传递给 `Solver`（一般情况下其长度等于单卡 dataloader 的长度除以卡数，向上取整），如代码中高亮行所示。

        ``` py linenums="146" title="examples/pipe/poiseuille_flow.py" hl_lines="28 37"
        # set constraint
        ITERS_PER_EPOCH = int(
            (cfg.N_x * cfg.N_y * cfg.N_p) / cfg.TRAIN.batch_size.pde_constraint
        )

        pde_constraint = ppsci.constraint.InteriorConstraint(
            equation["NavierStokes"].equations,
            {"continuity": 0, "momentum_x": 0, "momentum_y": 0},
            geom=interior_geom,
            dataloader_cfg={
                "dataset": "NamedArrayDataset",
                "num_workers": 1,
                "batch_size": cfg.TRAIN.batch_size.pde_constraint,
                "iters_per_epoch": ITERS_PER_EPOCH,
                "sampler": {
                    "name": "BatchSampler",
                    "shuffle": False,
                    "drop_last": False,
                },
            },
            loss=ppsci.loss.MSELoss("mean"),
            evenly=True,
            name="EQ",
        )
        # wrap constraints together
        constraint = {pde_constraint.name: pde_constraint}

        ITERS_PER_EPOCH = len(pde_constraint.data_loader) # re-assign to ITERS_PER_EPOCH

        # initialize solver
        solver = ppsci.solver.Solver(
            model,
            constraint,
            cfg.output_dir,
            optimizer,
            epochs=cfg.TRAIN.epochs,
            iters_per_epoch=ITERS_PER_EPOCH,
            eval_during_train=cfg.TRAIN.eval_during_train,
            save_freq=cfg.TRAIN.save_freq,
            equation=equation,
        )
        solver.train()
        ```

    2. 使用分布式训练命令启动训练，以 4 卡数据并行训练为例

        ``` sh
        # 指定 0,1,2,3 张卡启动分布式数据并行训练
        CUDA_VISIBLE_DEVICES=0,1,2,3 fleetrun poiseuille_flow.py # (1)
        ```

        1. `fleetrun` 可以代替 `python -m paddle.distributed.launch` 启动分布式训练，详见 [Paddle/setup.py](https://github.com/PaddlePaddle/Paddle/blob/9396014e1c811a2ed23eac70df471d024a95939f/setup.py#L2753)。


=== "编译加速"

    !!! warning "实验性功能"

        `cinn` 仍属于实验性功能。开启 `cinn` 后，实际执行的算子会因图转换和融合而变化，可能影响最终收敛精度。请先与动态图对比 loss 和评估指标，按可接受的精度差异决定是否开启。不同模型、算子和 Paddle 版本的可编译能力并不一致；若模型编译报错导致无法运行，请不要使用 `cinn`。

    PaddleScience 的 `Solver` 支持通过配置开启 Paddle JIT 静态图和 CINN 整图编译：

    ``` sh
    python example.py {++cinn=1++}
    ```

    也可以在 YAML 中固定配置：

    ``` yaml
    cinn: true
    ```

    开启 `cinn` 后，`Solver` 会自动启用 Primitive 算子分解，因此不需要再额外设置 `prim=True`；同时会解除 Paddle 对 `matmul_grad` Prim VJP 分解的默认跳过，以支持部分高阶导数模型。

    `cinn` 同时也会让 `InitCallback` 关闭 DataLoader 的 pinned memory，避免 PIR FastGC 在异步 H2D 拷贝期间对 CUDAPinned Tensor 的生命周期检查产生重复警告。

    该功能主要适用于：

    - 输入 shape、dtype 和控制流在运行期间基本稳定；
    - 模型以逐元素、广播、reduction 和高阶自动微分等可融合算子为主；
    - 训练迭代数较多，可以摊薄首次编译耗时；
    - 已确认模型不需要依赖任意 Python 对象或数据相关控制流。

    首次运行需要执行图转换和 CINN 编译，耗时可能显著高于一次普通迭代；后续相同配置和 shape 通常可以复用编译结果。若日志出现大量 pattern rewrite、shape 推断警告或 CINN fallback，应先确认结果正确，再评估实际加速效果。

    以 [SPINN](./examples/spinn.md) 案例（Helmholtz3D）为例，在原有训练命令后追加两个参数即可开启：

    ``` sh
    cd examples/spinn
    python helmholtz3d.py {++cinn=1++}
    ```

    下表是该案例按默认配置（50 个 epoch，共 50000 个 iter）训练时，两种模式的对比。测试环境为单卡 NVIDIA A100 40GB、PaddlePaddle 3.5.0.dev20260914：

    | 对比项 | 动态图（默认） | `cinn=1` |
    | :--- | :--- | :--- |
    | 第 1 个 iter 耗时 | 0.78 s | 128.0 s（含图转换和 CINN 编译） |
    | 稳定后单步耗时（日志中的 `batch_cost`） | 约 0.161 s | 0.017～0.023 s |
    | 从启动到完成第 1000 个 iter 的累计耗时 | 161 s | 147 s |
    | 完整训练总耗时 | 2 小时 15 分 51 秒（实测） | 18 分 48 秒（实测，含编译） |
    | 最终精度 | l2_err = 0.0179，rmse = 0.0062（实测） | l2_err = 0.0182，rmse = 0.0063（实测） |

    <figure markdown>
      ![SPINN validation error vs. training time](../images/overview/spinn_to_static_speedup.png){ loading=lazy }
      <figcaption>SPINN（Helmholtz3D）验证误差随训练时间变化对比（每 10 个 epoch 评估一次检查点，横轴含编译耗时）</figcaption>
    </figure>

    从中可以看到：

    - **单步训练提速约 7～9 倍**，完整 50 个 epoch 训练总耗时（含编译）从 2 小时 15 分 51 秒缩短至 18 分 48 秒，整体提速 **7.2 倍**。
    - **编译开销很快被摊薄**：第 1 个 iter 要多花约 2 分钟做图转换和编译，但在第 1 个 epoch 结束前，累计耗时就已经低于动态图，之后差距持续拉大。
    - **结果与动态图一致**：两种模式下第 1 个 iter 的 loss 完全相同，第 1000 个 iter 的 loss 相对偏差约为 2e-4，各阶段检查点及最终验证精度均基本一致（`l2_err = 0.0182` 对 `0.0179`）。

    加速幅度与模型结构和算子组成密切相关，其它案例的提升可能明显不同，应以实测为准。

    对 3 阶及以上导数方程或 SPINN 模型，你可同时开启编译加速与 jet 前向微分。这两种加速方式相互独立，可自由组合。

    建议按以下顺序排查和回退：

    ``` sh
    # 1. 开启编译加速
    python example.py cinn=1

    # 2. 若遇到图打断、不支持算子或编译器错误，先回退到动态图
    python example.py cinn=0
    ```
    !!! warning

        已知限制包括：

        - `mtl.GradNorm` 和 `mtl.NTK` 与 `cinn=1` 不兼容，应改用 `mtl.Sum()` 或关闭编译加速；
        - 数据相关控制流、动态 Python 对象和部分第三方算子可能无法进入 PIR；
        - 整图静态转换禁用了自动图打断，遇到不支持的 API 时会直接失败；
        - 当前 Paddle/CINN 的个别算子组合仍可能存在编译器缺陷，需要回退到 `cinn=0` 并向 Paddle 反馈；
        - 自定义多阶段训练脚本可能自行修改编译或 optimizer 配置，应以对应案例文档和代码为准。

=== "jet 前向微分"

    !!! warning "实验性功能"

        `jet` 是实验性功能，默认关闭。MLP、ModifiedMLP 和 PirateNet 仅在 3 阶及以上导数启用 `jet`。低于 3 阶时，运行时自动回退为反向微分。该阶数指输出对输入坐标的求导阶数，不含参数梯度。开启 `jet` 时，SPINN 从 1 阶导数起生效。长时间训练前，对比少量步数与反向微分的 loss 和评估指标。

    PINN 的高阶导数默认通过多次嵌套 `paddle.grad` 计算，每求一阶都要在上一阶的反向图上再做一次反向，阶数越高，计算图越大。PaddleScience 实验性地支持了基于 jet（Taylor-mode）的前向微分：模型输出对输入坐标的各阶导数，包括纯导数（如 `u__x__x__x__x`）和混合偏导（如 `u__x__x__y__y`），可以在一次前向中全部算出，对参数的梯度仍走反向。

    它和 "编译加速" 标签页中的方式相互独立，单独开启即可：

    ``` sh
    python example.py {++jet=1++}
    ```

    两者也可以同时开启：

    ``` sh
    python example.py {++cinn=1 jet=1++}
    ```

    `jet` 的作用范围：

    - 只对写成 sympy 表达式的方程生效，用 Python 函数写的约束（如 `lambda` 里直接调用 `jacobian`、`hessian`）仍走反向。
    - 目前 `MLP`、`ModifiedMLP`、`PirateNet` 和 `SPINN` 支持 `jet`。支持的激活函数限于 tanh、sigmoid、silu、sin、cos、siren 和 identity。模型不支持时，PaddleScience 打印提示并自动回退为反向微分。
    - 常规模型仅在最高导数 >= 3 阶时启用 `jet`。1 阶和 2 阶导数使用反向微分通常更快。SPINN 从 1 阶导数起启用 `jet`，避免嵌套反向图。原因是 SPINN 沿各坐标轴独立执行一维前向 `jet`。
    - 混合偏导无需额外处理。`lambdify` 选取求导方向并组合 Taylor 系数，算出 $u_{xxyy}$ 等混合偏导。

    下表是 [Euler Beam](./examples/euler_beam.md)（四阶）、[Biharmonic2D](./examples/biharmonic2d.md)（二维四阶）和 [gPINN 1D Poisson](./examples/gpinn.md)（三阶）三个案例在三种模式下的对比。

    | 案例 | 模式 | 单步耗时 | 相对动态图加速 | 峰值显存 | 相对动态图变化 | 首个 iter 耗时（含编译） |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | Euler Beam | 动态图（默认） | 24.85 ms | 1.00x | 1.64 MiB | — | 0.7 s |
    | Euler Beam | `cinn=1` | 4.54 ms | 5.47x | 1.57 MiB | -4% | 73 s |
    | Euler Beam | `cinn=1 jet=1` | 3.24 ms | **7.67x** | 0.56 MiB | **-66%** | 63 s |
    | Biharmonic2D | 动态图（默认） | 147.3 ms | 1.00x | 561 MiB | — | 1.0 s |
    | Biharmonic2D | `cinn=1` | 33.9 ms | 4.35x | 540 MiB | -4% | 176 s |
    | Biharmonic2D | `cinn=1 jet=1` | 22.1 ms | **6.66x** | 248 MiB | **-56%** | 93 s |
    | gPINN 1D Poisson | 动态图（默认） | 11.90 ms | 1.00x | N/A | — | 0.57 s |
    | gPINN 1D Poisson | `cinn=1` | 2.48 ms | 4.80x | N/A | N/A | 50.54 s |
    | gPINN 1D Poisson | `cinn=1 jet=1` | 1.65 ms | **7.21x** | N/A | N/A | 26.18 s |

    其中 gPINN 的单步耗时取首个 iter 之后 2000 条训练日志（epoch 10–20000）的 `batch_cost` 中位数，首个 iter 耗时取日志中的第一条 `batch_cost`。这些日志未记录峰值显存，因此相应单元格标为 N/A。

    从中可以看到：

    - **jet 与编译优化叠加后，提速进一步扩大。** Euler Beam 从仅编译时的 5.47 倍提高到 7.67 倍，Biharmonic2D 从 4.35 倍提高到 6.66 倍，gPINN 从 4.80 倍提高到 7.21 倍。gPINN 的首个 iter 耗时也从 50.54 秒降到 26.18 秒。即使在动态图下，Biharmonic2D 开启 jet 也能把单步耗时从 147.3 ms 降到 72.2 ms。
    - **显存的变化与方程形式有关。** Euler Beam 只有一个方向的四阶纯导数，jet 省去了嵌套反向保存的多层计算图，峰值显存降低 66%。Biharmonic2D 需要 x、y 两个方向上的四阶导数和混合偏导 $u_{xxyy}$，jet 每层要同时携带 5 个求导方向、4 阶 Taylor 系数的多路数据，但这些导数在同一次前向里算完，不再需要反向模式在 jet 输出上再求导，峰值显存因此降低了 56%。
    - **编译耗时与模式有关。** Euler Beam 开启 jet 后编译更快（63 s 对 73 s）；Biharmonic2D 的混合偏导改由 jet 一次算完后，计算图变小，编译从 176 s 缩短到 93 s。Biharmonic2D 的 Adam 阶段只有 1000 个 iter，按总耗时计，动态图为 156 s，仅编译为 215 s（其中编译 176 s），编译加 jet 为 120 s（其中编译 93 s）——即使编译耗时还没有被完全摊薄，编译加 jet 也已经是三者中最快的。迭代数越多，单步提速带来的收益越大。
    - **训练结果一致。** 在相同初始化下，Biharmonic2D 三种模式 1000 个 iter 后的 loss 完全相同（0.01913），每 100 个 epoch 保存一次的检查点验证误差也几乎重合（第 1000 个 epoch 的 L2Rel 分别为 1.189611、1.189591、1.189596）。Euler Beam 按默认配置完整训练 10000 个 epoch（每种模式 1 次，每 1000 个 epoch 评估一次），动态图、仅编译、编译加 jet 的最佳 L2Rel 分别为 0.00084、0.00142、0.00031，最终 L2Rel 分别为 0.00182、0.00200、0.00593。训练过程中 L2Rel 波动较大（例如动态图在第 4000 个 epoch 为 0.106，第 6000 个 epoch 为 0.00084），三种模式的差别在这个波动范围之内。

    下面两张图把验证误差画在了从第一个 iter 结束算起的训练时间上，即不含编译耗时，三条曲线因此从同一时间原点出发，斜率可以直接比较训练速度；各模式的编译耗时标注在图中。Euler Beam 画的是"到当前为止的最佳验证误差"，三种模式完成 10000 个 epoch 的训练阶段分别用时 4 分 55 秒、1 分 20 秒和 1 分 03 秒，训练本身快 4.7 倍；把编译耗时算进去，端到端则快 2.3 倍。Biharmonic2D 三种模式在每个 epoch 的验证误差完全相同，三条曲线只是沿时间轴被压缩或拉伸；这一阶段的编译耗时还没有被摊薄。

    <figure markdown>
      ![Euler Beam validation error vs. training time](../images/overview/euler_beam_jet_speedup.png){ loading=lazy }
      <figcaption>Euler Beam 到当前为止的最佳验证误差随训练时间的变化（默认配置 10000 个 epoch，每 1000 个 epoch 评估一次，横轴不含编译耗时）</figcaption>
    </figure>

    <figure markdown>
      ![Biharmonic2D validation error vs. training time](../images/overview/biharmonic2d_jet_speedup.png){ loading=lazy }
      <figcaption>Biharmonic2D 在 Adam 阶段（1000 个 epoch）的验证误差随训练时间的变化（每 100 个 epoch 保存一次检查点并评估，横轴不含编译耗时）</figcaption>
    </figure>

    `examples/gpinn/poisson_1d.py`（三阶）同样受益。这个案例把试探解 $u = x + \tanh(x)\tanh(\pi - x)N(x)$ 写成 sympy 表达式传给方程，方程对整个表达式求导，网络输出 $N$ 的导数最高为 3 阶，因此可以用 jet 计算。

    <figure markdown>
      ![gPINN validation error vs. training time](../images/overview/gpinn_jet_speedup.png){ loading=lazy }
      <figcaption>gPINN 1D Poisson 的验证误差随训练时间的变化（默认配置 20000 个 epoch，每 1000 个 epoch 评估一次，横轴不含编译耗时）</figcaption>
    </figure>

=== "CUDA Graph"

    !!! warning "实验性功能"

        `cuda_graph` 属于实验性功能，默认关闭，只能通过配置字典或命令行设置，不能传入 `Solver.__init__`。在几种加速方式中，`cuda_graph` 的稳定性与可用性最高；只要运行不报错，就建议开启。开启后可先对比少量步数的 loss 和评估指标，确认一致后再长时间训练。

    PINN 的单步训练通常由大量小算子组成，每个算子都要单独启动 kernel，一次迭代的 CPU 侧调度开销常常与 GPU 实际计算时间相当。CUDA Graph 把一次训练步（所有约束的前向、损失聚合、反向）捕获成一张图，之后每次迭代只重放这张图，从而消除这部分调度开销。

    编译加速、jet 和 CUDA Graph 作用在不同层面：编译加速减少算子数量，jet 减少求导次数，CUDA Graph 减少每次迭代的 kernel 启动和调度开销。因此它们可以单独开启，也可以任意组合：

    ``` sh
    # 单独开启
    python example.py {++cuda_graph=1++}

    # 与编译加速、jet 叠加
    python example.py {++cinn=1 jet=1 cuda_graph=1++}
    ```

    使用限制：

    - CUDA Graph 支持 AMP `O1` 和 `O2` 级别（`use_amp=True`）和动态损失缩放。`L-BFGS`、`mtl.AGDA()` 和 `mtl.PCGrad()` 不支持 AMP；
    - CUDA Graph 支持 `mtl.Sum()`、`mtl.NTK()` 和 `mtl.GradNorm()`。对 `mtl.NTK()` 和 `mtl.GradNorm()`，权重更新步（`step % update_freq == 0`）回退为动态图并原地更新权重。其余步继续重放已捕获的图。`mtl.NTK()` 和 `mtl.GradNorm()` 不能与 `cinn=1`（`to_static=True`）同时使用。CUDA Graph 不支持 `mtl.Relobralo()`、`mtl.AGDA()` 和 `mtl.PCGrad()`，`Solver` 会在构造时报错；
    - CUDA Graph 只捕获并重放与首步 shape 一致的 batch。某步 shape 变化时（如 `drop_last=False` 的尾 batch），该步回退为动态图执行。后续 shape 一致的 batch 继续重放已捕获的图。

    开启后，`Solver` 会把各训练约束的 DataLoader 构造为 CPU 输出，使其后台 GPU 预取不与图捕获并发，再在捕获区间之外把每个 batch 搬回 GPU；验证用的 DataLoader 不受影响，仍直接输出到 GPU。因此 `cuda_graph` 会让训练 DataLoader 额外多做一次 H2D 拷贝，但这一开销远小于省下的调度时间。

    下表是 [gPINN 1D Poisson](./examples/gpinn.md) 案例按默认配置（20000 个 epoch，每 1000 个 epoch 评估一次）完整训练一次的实测结果。测试环境为单卡 NVIDIA A100 40GB、PaddlePaddle 3.5.0.dev20260914：

    | 模式 | 单步耗时（中位数） | 相对动态图加速 | 首个 iter 耗时 | 训练阶段总耗时 | 最终 loss | 最佳 L2Rel |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | 动态图（默认） | 12.12 ms | 1.00x | 0.59 s | 248 s | 0.00985 | 0.00345 |
    | `cuda_graph=1` | 1.58 ms | **7.67x** | 0.62 s | 32 s | 0.00985 | 0.00345 |
    | `cinn=1 jet=1` | 1.66 ms | 7.30x | 34.48 s（含编译） | 43 s | 0.00029 | 0.00339 |
    | `cinn=1 jet=1 cuda_graph=1` | 0.47 ms | **25.79x** | 25.67 s（含编译） | 10 s | 0.00029 | 0.00339 |

    单步耗时取首个 iter 之后全部训练日志的 `batch_cost` 中位数，训练阶段总耗时为从第一条到最后一条训练日志的墙钟时间。

    ???+ example "终端演示：动态图与 cinn + jet + CUDA Graph 对比"

        <div class="asciinema-cast" data-cast="train_accel_gpinn.cast" data-speed="1.5" data-poster="npt:0:39"></div>

    从中可以看到：

    - **CUDA Graph 在两种模式下都带来显著提速。** 在动态图上叠加后单步提速 7.67 倍，在 `cinn + jet` 上叠加后仍有 3.53 倍，三者同时开启时相对动态图累计提速 25.79 倍。
    - **叠加收益递减。** 动态图的单步耗时（12.12 ms）中调度开销占比较大，CUDA Graph 消除这部分后收益最明显；`cinn + jet` 已经把单步压到 1.66 ms，剩余的调度占比变小，因此叠加收益从 7.67 倍降到 3.53 倍。
    - **没有精度损失。** 两种模式下叠加 CUDA Graph 前后的最终 loss 与最佳 L2Rel 完全相同（0.00985 / 0.00345 与 0.00029 / 0.00339），21 次评估的指标逐位一致。
    - **对编译耗时也有帮助。** 叠加 CUDA Graph 后首个 iter 耗时从 34.48 s 降到 25.67 s，因为捕获阶段会复用 warmup 建立的静态缓冲区。

    训练阶段总耗时（248 s → 32 s，43 s → 10 s）的改善与单步提速一致；编译耗时（34.48 s）只在首个 iter 出现一次，迭代数越多越容易被摊薄。

    [Biharmonic2D](./examples/biharmonic2d.md)（二维四阶）案例的 Adam 阶段（1000 个 epoch）同样受益，测试环境同上：

    | 模式 | 单步耗时（中位数） | 相对动态图加速 | 首个 iter 耗时 | Adam 阶段总耗时 | 最终 loss |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | 动态图（默认） | 149.97 ms | 1.00x | 1.01 s | 179 s | 0.01913 |
    | `cuda_graph=1` | 34.96 ms | **4.29x** | 0.85 s | 36 s | 0.01913 |
    | `cinn=1 jet=1` | 23.10 ms | 6.49x | 97.82 s（含编译） | 24 s | 0.01913 |
    | `cinn=1 jet=1 cuda_graph=1` | 16.62 ms | **9.02x** | 91.44 s（含编译） | 17 s | 0.01913 |

    四组模式的最终 loss 完全相同（0.01913），与 "jet 前向微分" 标签页的表格中未开启 `cuda_graph` 时的数值一致；叠加 `cuda_graph` 后单步再提速 1.39 倍。

    [SPINN](./examples/spinn.md)（Helmholtz3D）支持一维前向 `jet`，可叠加三项加速方式。测试环境同上，按默认配置训练 50 个 epoch（共 50000 个 iter）。各行均记录稳态单步中位数与首个 iter 耗时。末尾两列记录完整训练模式（首条日志至末条训练日志，含编译）：

    | 模式 | 单步耗时（中位数） | 相对动态图加速 | 首个 iter 耗时 | 完整 50 epoch 总耗时 | 最终精度（`l2_err` / `rmse`） |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | 动态图（默认） | 160.16 ms | 1.00x | 0.81 s | — | — |
    | `cuda_graph=1` | 19.65 ms | 8.15x | 0.50 s | — | — |
    | `cinn=1 jet=1` | 13.98 ms | 11.46x | 90.62 s（含编译） | — | — |
    | `jet=1 cuda_graph=1` | 10.46 ms | 15.31x | 0.52 s | 8 分 48 秒 | 0.0301 / 0.0105 |
    | `cinn=1 cuda_graph=1` | 6.28 ms | 25.50x | 135.41 s（含编译） | 7 分 33 秒（含编译） | 0.0303 / 0.0105 |
    | `cinn=1 jet=1 cuda_graph=1` | **4.95 ms** | **32.36x** | **90.16 s**（含编译） | **6 分 23 秒**（含编译） | **0.0301 / 0.0105** |

    相比 `cinn=1 cuda_graph=1`，叠加 `jet=1` 使编译耗时缩短 33%（135.41 s 降至 90.16 s）。叠加 `jet=1` 后，单步耗时再降 21%（6.28 ms 降至 4.95 ms）。三项加速方式叠加后，单步相对动态图提速 **32.36 倍**。三组完整训练模式的最终精度一致（`l2_err` 为 `0.0301～0.0303`，`rmse` 均为 `0.0105`）。在 `cinn=1 jet=1` 上叠加 `cuda_graph=1` 后，单步再提速 2.82 倍。

    含时四维案例 SPINN（Klein-Gordon 4D，`examples/spinn/klein_gordon4d.py`）同样受益。测试环境同上，按默认配置训练 20 个 epoch（共 20000 个 iter）：

    | 模式 | 单步耗时（中位数） | 相对动态图加速 | 首个 iter 耗时 | 完整 20 epoch 总耗时 | 最终精度（`l2_err` / `rmse`） |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | 动态图（默认） | 213.64 ms | 1.00x | 0.63 s | — | — |
    | `cuda_graph=1` | 24.19 ms | 8.83x | 0.91 s | 8 分 08 秒 | 3.2491e-03 / 2.4652e-03 |
    | `cinn=1 jet=1` | 20.40 ms | 10.47x | 134.86 s（含编译） | — | — |
    | `cinn=1 jet=1 cuda_graph=1` | **6.46 ms** | **33.07x** | 140.44 s（含编译） | **4 分 38 秒**（含编译） | **3.2004e-03 / 2.4283e-03** |

    不开启 `jet` 时，四维方程的二阶反向图在 `cinn=1 cuda_graph=1` 下报 `CUDA error(905)`。开启 `jet=1` 后，三项加速方式稳定叠加，单步相对动态图提速 **33.07 倍**。完整训练总耗时从 8 分 08 秒（仅 `cuda_graph=1`）缩短至 4 分 38 秒。最终精度与仅 `cuda_graph=1` 一致（`l2_err` 为 `3.2004e-03` 对 `3.2491e-03`）。

    [Euler Beam](./examples/euler_beam.md)（一维四阶）同样支持三项加速方式叠加。测试环境同上，按默认配置训练 10000 个 epoch，每 1000 个 epoch 评估一次。CUDA Graph 两组运行均关闭每步写盘（`TRAIN.save_latest=false`）；动态图与 `cinn=1 jet=1` 单步耗时引自 "jet 前向微分" 标签页：

    | 模式 | 单步耗时（中位数） | 相对动态图加速 | 首个 iter 耗时 | 训练阶段总耗时 | 最终 loss | 最佳 L2Rel |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | 动态图（默认） | 24.85 ms | 1.00x | 0.70 s | — | — | 0.00084 |
    | `cuda_graph=1` | 3.49 ms | **7.12x** | 0.70 s | 39 s | 0.00002 | 0.00084 |
    | `cinn=1 jet=1` | 3.24 ms | 7.67x | 63 s（含编译） | — | — | 0.00031 |
    | `cinn=1 jet=1 cuda_graph=1` | **0.78 ms** | **31.86x** | 64.53 s（含编译） | **11 s** | 0.00002 | **0.00031** |

    叠加 `cuda_graph=1` 后，单步耗时相对动态图提速 **31.86 倍**，10000 个 epoch 的纯训练耗时缩短至 11 秒。两种模式下叠加 `cuda_graph=1` 前后的最佳 L2Rel（0.00084 与 0.00031）与最终 L2Rel（0.00182 与 0.00593）均完全一致。

    下面是各案例在最优开关组合下，相对动态图的单步耗时加速比（测试环境为单卡 NVIDIA A100 40GB、PaddlePaddle 3.5.0.dev20260914，详见对应标签页）：

    | 案例 | 最优开关组合 | 单步加速比 | 详见 |
    | :--- | :--- | :--- | :--- |
    | SPINN（Klein-Gordon 4D） | `cinn=1 jet=1 cuda_graph=1` | **33.07x** | CUDA Graph |
    | SPINN（Helmholtz3D） | `cinn=1 jet=1 cuda_graph=1` | **32.36x** | CUDA Graph |
    | Euler Beam | `cinn=1 jet=1 cuda_graph=1` | **31.86x** | CUDA Graph |
    | gPINN 1D Poisson | `cinn=1 jet=1 cuda_graph=1` | **25.79x** | CUDA Graph |
    | Biharmonic2D | `cinn=1 jet=1 cuda_graph=1` | **9.02x** | CUDA Graph |

    编译加速、jet 和 CUDA Graph 均为实验性功能，建议先在小规模上对比 loss 和最终指标，确认与动态图一致后再长时间训练。

    !!! warning "已知不支持的写法"

        动态图下开启 `cuda_graph=1` 时，以下写法会在图捕获期间触发 `CUDA error(901) cudaErrorStreamCaptureInvalidated`：

        - **高阶导数切片或 1-D 张量循环索引**（如 `lambda d: d["u"][0:1]`、`for w in weights`）：动态图下改用 `paddle.index_select` 或 `paddle.split` 即可正常捕获。[Euler Beam](./examples/euler_beam.md) 已用 `paddle.in_dynamic_mode()` 结合 `paddle.index_select` 适配，`HEDeepONets` 与 `SuzukiMiyauraModel` 已改用 `paddle.split`。
        - **带梯度张量的原地切片赋值或 `ExpandGradNode`**（如 `output_v[:, 0, 0, 0] = ...`）：改为非原地 `paddle.nn.functional.pad` 或 `paddle.concat`（如 [PhyGeoNet](./examples/phygeonet.md)）即可正常捕获。

        如暂不便改写对应代码，请先回退到 `cuda_graph=0`。


### 2.3 混合精度

接下来介绍如何正确使用 PaddleScience 的自动混合精度功能。自动混合精度的原理可以参考：[Paddle-使用指南-性能调优-自动混合精度训练（AMP）](https://www.paddlepaddle.org.cn/documentation/docs/zh/develop/guides/performance_improving/amp_cn.html#amp)。

若想在训练中启用自动混合精度，则可以选择下面的几种方式之一。`O1` 为自动混合精度，`O2` 为更激进的纯 fp16 训练模式，一般推荐使用 `O1`。

=== "方式1: 命令行指定[推荐]"

    若在案例代码中，为 `Solver` 构建时传递了 `cfg` 参数，则可以通过命令行指定 `use_amp`、`amp_level` 再执行训练/评估命令即可，免去修改案例代码。

    ``` sh
    python example.py {++use_amp=True amp_level=O1++}
    ```

=== "方式2: 修改代码"

    实例化 `Solver` 时加上 2 个参数: `use_amp=True`, `amp_level="O1"`(或`amp_level="O2"`)。如代码中高亮行所示，通过指定 `use_amp=True`，开启自动混合精度功能，接着再设置 `amp_level="O1"`，指定混合精度所用的模式。

    ``` py hl_lines="5 6"
    # initialize solver
    solver = ppsci.solver.Solver(
        ...,
        ...,
        use_amp=True,
        amp_level="O1", # or amp_level="O2"
    )
    ```

### 2.4 梯度累加

接下来介绍如何正确使用 PaddleScience 的梯度累加功能。梯度累加的原理可以参考：[Paddle-使用指南-性能调优-自动混合精度训练（AMP）-动态图下使用梯度累加](https://www.paddlepaddle.org.cn/documentation/docs/zh/develop/guides/performance_improving/amp_cn.html#dongtaituxiashiyongtiduleijia)。

实例化 `Solver` 时指定 `update_freq` 参数为大于 1 的正整数即可。如代码中高亮行所示，`update_freq` 可以设置为 2 或者更大的整数，推荐使用 2、4、8，此时对于训练任务来说，全局 `batch size` 等价于 `update_freq * batch size`。梯度累加方法在大多数场景中能够让间接地扩大每个 batch 内的样本数量，从而让每个 batch 分布更接近真实数据分布，提升训练任务的性能。

=== "方式1: 命令行指定[推荐]"

    若在案例代码中，为 `Solver` 构建时传递了 `cfg` 参数，则可以在训练命令后指定 `TRAIN.update_freq` 再执行即可，免去修改案例代码。

    ``` sh
    python example.py {++TRAIN.update_freq=2++}
    ```

=== "方式2: 修改代码"

    ``` py hl_lines="5"
    # initialize solver
    solver = ppsci.solver.Solver(
        ...,
        ...,
        update_freq=2, # or 4, 8
    )
    ```

### 2.5 多任务学习

在机理驱动、数理融合场景中，往往会同时优化多个损失项，如控制方程残差损失、（初）边值条件损失等。在训练过程中这些损失项对参数的梯度方向可能会互相冲突，阻碍训练精度收敛，而这正是多任务学习方法能解决的问题。因此 PaddleScience 在多任务学习模块中引入了几种常见的算法，其主要通过对不同任务的权重或产生的梯度进行调整，从而缓解该问题，最终提升模型收敛精度。下面以 [`Relobralo`](./api/loss/mtl.md#ppsci.loss.mtl.Relobralo) 算法进行举例，使用方式如下：

1. 实例化一个多任务学习方法的对象

    ``` py hl_lines="3"
    from ppsci.loss import mtl
    model = ...
    num_losses = 2 # number of losses to be optimized
    loss_aggregator = mtl.Relobralo(num_losses)
    ```

2. 将该对象作为 `Solver` 的实例化参数之一传入

    ``` py hl_lines="4"
    solver = ppsci.solver.Solver(
        ...,
        ...,
        loss_aggregator=loss_aggregator,
    )
    ```

3. 启动训练，训练过程中 `loss_aggregator` 会自动对获取到的多个损失项应用对应的多任务学习方法进行优化

    ``` py
    solver.train()
    ```

    !!! info "影响说明"

        个别多任务学习方法（如weight based method）可能会改变**训练过程**中损失函数的计算方式，但仅限于影响训练过程，模型**评估过程**的损失计算方式保持不变。

### 2.6 模型平均

模型平均是一种成本较低的模型集成方法，主要原理是将训练过程中的多个模型权重快照进行加权平均，这一“平均模型”相比单个 epoch 训练得到的模型可能具有更好的泛化性。

PaddleScience 内置了两种模型平均方法：[Stochastic weight averaging(SWA)](./api/utils/ema.md#ppsci.utils.ema.StochasticWeightAverage) 和 [Exponential moving average(EMA)](./api/utils/ema.md#ppsci.utils.ema.ExponentialMovingAverage)，若在案例代码中，为 `Solver` 构建时传递了 `cfg` 参数，则可以在训练命令后指定 `TRAIN.swa` 或 `TRAIN.ema` 相关的几个必要参数，再执行即可。

=== "EMA"

    ``` sh
    python example.py TRAIN.epochs=100 \  # (1)
       TRAIN.ema.use_ema=True \  # (2)
       TRAIN.ema.decay=0.99 \  # (3)
       TRAIN.ema.avg_freq=1  # (4)
    ```

    1. 假设训练轮数为 100
    2. 开启 EMA 功能
    3. 设置指数平均衰减系数为 0.99
    4. 设置平均间隔为 1 个 epoch

=== "SWA"

    ``` sh
    python example.py TRAIN.epochs=100 \  # (1)
       TRAIN.swa.use_swa=True \  # (2)
       TRAIN.swa.avg_freq=1 \  # (3)
       TRAIN.swa.avg_range=[75,100]  # (4)
    ```

    1. 假设训练轮数为 100
    2. 开启 SWA 功能
    3. 设置平均间隔为 1 个 epoch
    4. 设置平均的起始和终止 epoch 为 75 至 100

### 2.7 回调函数(callback)

在深度学习模型的训练过程中，能够在特定的时机执行自定义逻辑是非常有用的。PaddleScience 的 `Solver` 类提供了一种相对灵活的机制，允许用户在**训练的不同阶段**注册和调用回调函数。

具体地，我们提供了如下四种注册回调函数的接口：

``` py
Solver.register_callback_on_epoch_begin # 在每个 epoch 开始时调用
Solver.register_callback_on_epoch_end # 在每个 epoch 结束时调用
Solver.register_callback_on_iter_begin # 在每个 iteration 开始时调用
Solver.register_callback_on_iter_end # 在每个 iteration 结束时调用
```

它们在训练过程中的调用时机如下示例所示：

``` py hl_lines="3 6 8 10"
for epoch_id in range(1, num_epochs + 1):
    # train one epoch...
    _invoke_callbacks_on_epoch_begin() # 此处按注册顺序, 自动调用通过 register_callback_on_epoch_begin 注册的回调函数

    for iter_id in range(1, num_iters + 1):
        _invoke_callbacks_on_iter_begin() # 此处按注册顺序, 自动调用通过 register_callback_on_iter_begin 注册的回调函数
        # train one iteration...
        _invoke_callbacks_on_iter_end() # 此处按注册顺序, 自动调用通过 register_callback_on_iter_end 注册的回调函数

    _invoke_callbacks_on_epoch_end() # 此处按注册顺序, 自动调用通过 register_callback_on_epoch_end 注册的回调函数
```

以 `examples/fsi/viv.py` 为例，假设希望在训练时，每隔 100 个 epoch 打印出方程中的可学习参数 `k1`, `k2`，那么可以按照如下示例代码，添加回调函数：

``` py hl_lines="11 12 13 14 15"
# initialize solver
solver = ppsci.solver.Solver(
    model,
    constraint,
    optimizer=optimizer,
    equation=equation,
    validator=validator,
    visualizer=visualizer,
    cfg=cfg,
)
def show_learnable_params(slv):
    if slv.global_step % 100 == 0:
        ppsci.utils.logger.message(f"{equation['VIV'].k1.item():.5f}, {equation['VIV'].k2.item():.5f}")
solver.register_callback_on_iter_begin(show_learnable_params)
```

## 3. 性能分析

=== "Nsight"

    Nsight是NVIDIA面向开发者提供的开发工具套件，能提供深入的跟踪、调试、评测和分析，以优化跨 NVIDIA GPU和CPU的复杂计算应用程序。详细文档可参考：[Nsight Systems Document](https://docs.nvidia.com/nsight-systems/index.html)

    PaddleScience 初步支持使用 Nsight 进行性能分析，以 linux 开发环境 + laplace2d 案例为例，按照如下步骤使用 nsight 工具生成性能分析报告并查看分析结果。

    1. 安装 nsight-system

        开发机上下载 linux nsight-system 软件：nsight-systems/2023.4.1，并将 nsight 添加到环境变量 `PATH` 中：

        执行：`PATH=/path/to/nsight-systems/2023.4.1/bin:$PATH`，同时在 windows 机器上安装**相同版本**的 nsight-system 软件。

    2. 用 nsys 命令运行程序，生成性能分析文件

        ``` sh
        {==NVTX=1 nsys profile -t cuda,nvtx --stats=true -o==} {++laplace2d++} python laplace2d.py
        ```

    3. 查看分析结果

        程序结束后，在终端内会打印出性能分析数据（如下所示），同时在上述 `-o` 参数指定的相对文件路径生成 `{++laplace2d++}.nsys-rep` 和 `{++laplace2d++}.sqlite` 两个文件。

        在 windows 上使用 NVIDIA Nsight Systems 软件打开 `laplace2d.nsys-rep`，即可在图形化的界面上查看性能分析数据。

        ``` log
        ...
        ...
        Only run 25 steps when 'NVTX' is set in environment for nsight analysis. Exit now ......

        Generating '/tmp/nsys-report-18e4.qdstrm'
        [1/7] [========================100%] laplace2d.nsys-rep
        [2/7] [========================100%] laplace2d.sqlite
        [3/7] Executing 'nvtx_sum' stats report

        Time (%)  Total Time (ns)  Instances    Avg (ns)       Med (ns)      Min (ns)     Max (ns)     StdDev (ns)    Style                  Range
        --------  ---------------  ---------  -------------  -------------  -----------  -----------  -------------  -------  ------------------------------------
            15.1      794,212,341         25   31,768,493.6    5,446,410.0    5,328,471  661,841,104  131,265,333.9  PushPop  Loss computation
            14.5      766,452,142         25   30,658,085.7    4,369,873.0    4,281,927  659,795,434  131,070,475.4  PushPop  Constraint EQ
            13.0      687,324,359      1,300      528,711.0       32,567.5       21,218  641,625,892   17,794,532.4  PushPop  matmul dygraph
            12.9      678,475,194          1  678,475,194.0  678,475,194.0  678,475,194  678,475,194            0.0  PushPop  Training iteration 1
            12.8      673,614,062      1,300      518,164.7       19,802.5       14,499  641,525,121   17,792,027.2  PushPop  matmul compute
            3.9      203,945,648         25    8,157,825.9    8,029,819.0    7,797,185    9,119,496      359,173.3  PushPop  Loss backward
            ...
            ...
        ```

        ???+ example "终端演示：Nsight Systems 性能分析"

            <div class="asciinema-cast" data-cast="nsys_profile.cast" data-poster="npt:0:11"></div>

=== "Paddle Profiler"

    1. 设置环境变量 `PROFILER=1` 并运行程序

        ``` sh
        PROFILER=1 python train.py
        ```

    2. 获取导出的 trace 文件

        Solver 在第一个 epoch 内记录第 3～7 个 step（共 5 个）的 Python 阶段、C++ 算子和 CUDA kernel 事件，并导出至 `<output_dir>/profiler_log/*_time_*.paddle_trace.json`。

    3. 查看分析结果

        使用 Perfetto 打开 trace 文件：访问 <https://ui.perfetto.dev/>，点击 Open trace file 选择导出的 `.paddle_trace.json` 文件。

    ???+ example "终端演示：Paddle Profiler 性能分析"

        <div class="asciinema-cast" data-cast="paddle_profiler.cast" data-poster="npt:0:12"></div>
