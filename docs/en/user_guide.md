# User Guide

This document describes how to use common basic and advanced features in PaddleScience. Basic features include resuming training from breakpoints, transfer learning, model evaluation, and model inference; advanced features include distributed training (currently only supports data parallelism), mixed precision training, gradient accumulation, and experimental training acceleration methods (graph compilation, jet forward-mode differentiation, and CUDA Graph).

## 1. Basic Features

### 1.1 Use YAML + hydra

PaddleScience recommends using [YAML](https://pyyaml.org/wiki/PyYAMLDocumentation) files to control processes such as program training, evaluation, and inference. Its main principle is to use the [hydra](https://hydra.cc/) configuration management tool to parse configuration parameters from files in `*.yaml` format and pass them to the running code, so as to flexibly configure fields such as hyperparameters used during program runtime and improve experimental efficiency. This chapter mainly introduces the basic usage of the hydra configuration management tool.

Before using hydra to configure running parameters, please execute the following command to check if `hydra` is installed.

``` sh
pip show hydra-core
```

If not installed, you need to execute the following command to install `hydra`.

``` sh
pip install hydra-core
```

=== "Print Running Configuration"

    !!! warning

        Please note that the method of printing running configuration in this tutorial is **only for debugging**. Hydra will terminate the program immediately after printing the configuration by default. Therefore, do not add the `-c job` parameter when running the program normally.

    Taking the bracket case as an example, its normal running command is: `python bracket.py`. If `-c job` is added to the end of its running command, the configuration parameters parsed from the running configuration file `conf/bracket.yaml` can be printed, as shown below.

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

=== "Save Experiment Code Snapshot⭐"

    Although we provide a running configuration system based on hydra and Omegaconf, modifying source code may still be involved in addition to configuration files, which will also lead to confusion in experimental code versions and difficulty in tracking.

    To solve this problem, PaddleScience provides a code difference tracking function. By adding `trace=True` to the end of the running command, the current code snapshot can be automatically saved to the `output_dir/code_snapshot/uncommitted.diff` file, facilitating subsequent tracking and reproduction.

    Taking `allen_cahn_piratenet.py` as an example, first confirm that the GitPython package is installed in the Python environment.

    ``` sh
    python -m pip install GitPython
    ```

    Then add the `trace=True` parameter to the end of the running command.

    ``` sh
    python allen_cahn_piratenet.py {++trace=True++}
    ```

    Its printed log is as follows:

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

    After enabling this function, the system will record more detailed code version information in the log and automatically save the snapshot of the current code modification difference to `output_dir/code_snapshot/*.diff`. When needed, you can use the `git apply` command to restore the code to the state at the time of the corresponding snapshot.

    ???+ example "Terminal Demo: Code Snapshot (`trace=True`)"

        <div class="asciinema-cast" data-cast="hydra_trace.cast" data-poster="npt:0:17"></div>

    !!! warning "Precautions"

        - If you need to track new files, you need to use `git add` to add the new files to the staging area before they can be tracked.
        - To use this function, ensure that the currently developed code base is a git repository and that there is a `.git` folder in the current code base, otherwise it cannot be tracked.

=== "Configure Parameters via Command Line"

    Still taking the configuration file `bracket.yaml` as an example, the parameter configuration related to the learning rate is as follows.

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

    1. `${...}$` is the reference syntax of omegaconf, which can reference parameters in other positions in the configuration file, avoiding maintaining multiple parameter copies with the same semantics at the same time. Its effect is similar to the anchor syntax of yaml.

    It can be seen that the learning rate in the above configuration file is `0.001`. If you need to modify the learning rate to `0.002` to run a new experiment, there are two ways:

    - Change `learning_rate: 0.001` in the above configuration file to `learning_rate: 0.002`, and then run the program. Although this method is simple, it is easy to cause experimental confusion when there are many experiments, so it is not recommended.
    - Modify it through command line parameters, as shown below.

        ``` sh
        python bracket.py {++TRAIN.lr_scheduler.learning_rate=0.002++}
        ```

        This method temporarily reloads the running configuration through command line parameters without modifying the bracket.yaml file itself, enabling flexible control of runtime configuration and ensuring that different experiments do not interfere with each other.

    !!! tip "Set Parameter Values Containing Escape Characters"

        When setting parameters via command line, if the parameter value contains escape characters belonging to [**omegaconf escaping characters**](https://omegaconf.readthedocs.io/en/2.3_branch/grammar.html#escaping-in-unquoted-strings) (`\\`, `[`, `]`, `{`, `}`, `(`, `)`, `:`, `=`, `\`), it is recommended to use `{++\'++}` to surround the parameter value to ensure that the internal characters are not escaped, otherwise it may cause errors when hydra parses parameters, or run the program in an incorrect way. Assuming we need to specify `PATH` as `/workspace/lr=0.1,s=[3]/best_model.pdparams` at runtime, this path contains escape characters `[`, `]` and `=`, so we can write parameters as follows.

        ``` sh
        # Correct way to specify parameters
        python example.py PATH={++\'++}/workspace/lr=0.1,s=[3]/best_model.pdparams{++\'++}

        # Incorrect way to specify parameters
        # python example.py PATH=/workspace/lr=0.1,s=[3]/best_model.pdparams
        # python example.py PATH='/workspace/lr=0.1,s=[3]/best_model.pdparams'
        # python example.py PATH="/workspace/lr=0.1,s=[3]/best_model.pdparams"
        ```

=== "Automate Experiments⭐"

    As mentioned in the "Configure Parameters via Command Line" tab, you can control the running configuration of multiple groups of experiments by adding appropriate parameters to the end of the program execution command. Next, taking the automatic execution of four groups of experiments as an example, we introduce how to use the [multirun](https://hydra.cc/docs/1.0/tutorials/basic/running_your_app/multi-run/#internaldocs-banner) function of hydra to achieve this goal.

    Assume that these four groups of experiments are configured around random seed `seed` and training rounds `epochs`, and the combinations are as follows:

    | Experiment ID | seed | epochs |
    | :------- | :--- | :----- |
    | 1        | 42   | 10     |
    | 2        | 42   | 20     |
    | 3        | 1024 | 10     |
    | 4        | 1024 | 20     |

    === "Serial Experiments"

        Execute the following command to automatically run these 4 groups of experiments sequentially in serial mode.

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

        The parameter files and log files of multiple groups of experiments are saved in subfolders named after different parameter combinations, as shown below.

        ``` sh title="$ tree PaddleScience/examples/bracket/outputs_bracket/"
        PaddleScience/examples/bracket/outputs_bracket/
        └── 2023-10-14 # (1)
            └── 04-01-52 # (2)
                ├── TRAIN.epochs=10,20,seed=42,1024 # multirun total configuration saving directory
                │   └── multirun.yaml # multirun configuration file (3)
                ├── {==TRAIN.epochs=10,seed=1024==} # Saving directory for Experiment ID 3
                │   ├── checkpoints
                │   │   ├── latest.pdeqn
                │   │   ├── latest.pdopt
                │   │   ├── latest.pdparams
                │   │   └── latest.pdstates
                │   ├── train.log
                │   └── visual
                │       └── epoch_0
                │           └── result_u_v_w_sigmas.vtu
                ├── {==TRAIN.epochs=10,seed=42==} # Saving directory for Experiment ID 1
                │   ├── checkpoints
                │   │   ├── latest.pdeqn
                │   │   ├── latest.pdopt
                │   │   ├── latest.pdparams
                │   │   └── latest.pdstates
                │   ├── train.log
                │   └── visual
                │       └── epoch_0
                │           └── result_u_v_w_sigmas.vtu
                ├── {==TRAIN.epochs=20,seed=1024==} # Saving directory for Experiment ID 4
                │   ├── checkpoints
                │   │   ├── latest.pdeqn
                │   │   ├── latest.pdopt
                │   │   ├── latest.pdparams
                │   │   └── latest.pdstates
                │   ├── train.log
                │   └── visual
                │       └── epoch_0
                │           └── result_u_v_w_sigmas.vtu
                └── {==TRAIN.epochs=20,seed=42==} # Saving directory for Experiment ID 2
                    ├── checkpoints
                    │   ├── latest.pdeqn
                    │   ├── latest.pdopt
                    │   ├── latest.pdparams
                    │   ├── latest.pdstates
                    ├── train.log
                    └── visual
                        └── epoch_0
                            └── result_u_v_w_sigmas.vtu
        ```

        1. This folder is automatically created by the program at runtime according to the date, here indicating October 14, 2023
        2. This folder is automatically created by the program at runtime according to the running time (Coordinated Universal Time, UTC), here indicating 04:01:52
        3. This folder is a total configuration directory additionally generated in multirun mode, mainly used to save multirun.yaml, in which the `hydra.overrides.task` field records the original configuration used to combine different running parameters.

        ???+ example "Terminal Demo: Multirun Serial Experiments (`-m`)"

            <div class="asciinema-cast" data-cast="hydra_multirun.cast" data-poster="npt:0:14"></div>

    === "Parallel Experiments"

        If you have multiple computing devices on your machine, you can use the `hydra-joblib-launcher` plugin to implement parallel experiments and improve experimental efficiency.

        First check if `hydra-joblib-launcher` is installed.

        ``` sh
        pip install hydra-joblib-launcher --upgrade
        ```

        Secondly, add the following fields at the beginning of your running configuration yaml file.

        ``` yaml title="xxx.yaml" hl_lines="3"
        defaults:
          - ...
          - override hydra/launcher: joblib
          - _self_
        ```

        Finally, execute the following command to run 4 tasks in parallel on devices 3, 4, 5, and 6 at once.

        ``` sh
        {++CUDA_VISIBLE_DEVICES=3,4,6,7++} \
            python main_parallel.py -cn main_parallel -m seed=42,1024 TRAIN.epochs=10,20 \
            {++hydra.launcher.n_jobs=4++}
        ```

        Note: The number of devices and the number of parallel tasks do not need to be equal, but it is recommended that the number of single parallel tasks be less than or equal to the number of devices.

    Considering user reading and learning costs, this chapter only introduces commonly used experimental methods. For more advanced usage, please refer to [Hydra Official Tutorial](https://hydra.cc/docs/tutorials/basic/your_first_app/simple_cli/).

### 1.2 Resume Training from Breakpoint

In the daily training of models, there may be cases where training is interrupted due to machine failure or user manual operation. For this situation, PaddleScience provides the function of resuming training from a breakpoint, that is, various parameters corresponding to the **last trained epoch** will be saved to the following 6 files by default during training:

1. `latest.pdparams`, this file saves all weight parameters of the neural network model.
2. `latest.pdopt`, this file saves all parameters of the optimizer (such as Adam and other optimizers with momentum recording functions).
3. `latest.pdeqn`, this file saves the parameters of all equations. In some inverse problems, if the equation itself contains parameters to be estimated (learnable), then this file will save these parameters.
4. `latest.pdstates`, this file saves all evaluation metrics and epoch numbers corresponding to latest.
5. `latest.pdscaler` (optional), when the Automatic Mixed Precision (AMP) function is enabled, this file saves the parameters inside the `GradScaler` gradient scaler.
6. `latest.pddata`, this file saves the data-reading state: the pass position and sampler state of each training dataloader, and the global NumPy and random RNG states used by datasets that do not implement `state_dict`. A resumed run restores these states and continues from the corresponding data position.

!!! Note "Scope of the data state"

    `latest.pddata` makes a resumed run continue from the same data position as an uninterrupted run. This includes PINN datasets that generate each batch from `np.random`. A `shuffle=True` sampler uses its own random number generator, whose state is saved and restored.

    If the checkpoint falls in the middle of a dataloader pass, which happens when `TRAIN.iters_per_epoch` is smaller than the dataloader length, the resumed run replays that pass and skips the batches already read, so the batch order matches an uninterrupted run. Skipped batches are not fetched for map-style datasets, so random operations inside their `Dataset.__getitem__` or transforms are not replayed. An iterable dataset can implement `state_dict` and `load_state_dict` to restore its own state.

    When `num_workers > 0`, dataset state and randomness inside worker processes are not saved. If data reading depends on them, a resumed run may differ.

    Checkpoints from older versions have no `latest.pddata`. Resuming then restores only the model and optimizer, and data restarts from the first epoch, as before.

=== "Method 1: Command Line Specification [Recommended]"

    If the `cfg` parameter is passed for `Solver` construction in the case code, you can specify `TRAIN.checkpoint_path` as the path where `latest.*` is located (recommended to wrap with `\'`) after the training command, and then execute it, avoiding modifying the case code. The shorter alias `ckpt` is equivalent and is interpolated into `TRAIN.checkpoint_path` during config parsing.

    ``` sh
    python example.py {++TRAIN.checkpoint_path=\'/path/to/latest\'++}
    # or
    python example.py {++ckpt=\'/path/to/latest\'++}
    ```

=== "Method 2: Modify Code"

    Just specify the `checkpoint_path` parameter as the path where `latest.*` is located when instantiating `Solver`, and the above files can be automatically loaded, and training can be continued from the epoch recorded in `latest`.

    ``` py hl_lines="7"
    import ppsci

    ...

    solver = ppsci.solver.Solver(
        ...,
        checkpoint_path="/path/to/latest"
    )
    ```

!!! Warning "Path Filling Precautions"

    Here you only need to fill in the path up to "latest", without adding its suffix. The program will automatically supplement the suffixes corresponding to different files according to "/path/to/latest" to load `latest.pdparams`, `latest.pdopt` and other files.

### 1.3 Transfer Learning

Transfer learning is a widely used and low-cost training method to improve model accuracy. In PaddleScience, you can manually load pre-trained model weights after `model` instantiation and start fine-tuning training; you can also call the `Solver.finetune` interface and specify the `pretrained_model_path` parameter to automatically load pre-trained model weights and start fine-tuning training.

=== "Method 1: Command Line Specification [Recommended]"

    If the `cfg` parameter is passed for `Solver` construction in the case code, you can specify `TRAIN.pretrained_model_path` as the path where pre-trained weights are located (recommended to wrap with `\'`) after the training command, and then execute it, avoiding modifying the case code. The shorter alias `pretrain` is equivalent and is interpolated into the `pretrained_model_path` field during config parsing.

    ``` sh
    python example.py {++TRAIN.pretrained_model_path=\'/path/to/pretrain\'++}
    # or
    python example.py {++pretrain=\'/path/to/pretrain\'++}
    ```

=== "Method 2: Manually Load Pre-trained Model"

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

=== "Method 3: Call `Solver.finetune` Interface"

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

!!! tip "Transfer Learning Suggestions"

    In transfer learning, compared with completely randomly initialized parameters, the loaded pre-trained model weight parameters are a better initialization state, so there is no need to use a too large learning rate. Instead, the learning rate can be appropriately reduced by 2~10 times to obtain a more stable training process and better accuracy.

### 1.4 Model Evaluation

After the model training is completed, if you want to manually evaluate the accuracy of a model weight file on the dataset, you can choose one of the following methods for evaluation.

=== "Method 1: Command Line Specification [Recommended]"

    If the `cfg` parameter is passed for `Solver` construction in the case code, you can specify `EVAL.pretrained_model_path` as the path where the model weights to be evaluated are located (recommended to wrap with `\'`) through the command line, and specify the mode as `eval`, then execute the evaluation command, avoiding modifying the case code. The shorter alias `pretrain` is equivalent and is interpolated into `EVAL.pretrained_model_path` during config parsing.

    ``` sh
    python example.py {++mode=eval EVAL.pretrained_model_path=\'/path/to/pretrain\'++}
    # or
    python example.py {++mode=eval pretrain=\'/path/to/pretrain\'++}
    ```

=== "Method 2: Modify Code"

    Specify the parameter `pretrained_model_path` as the path of the weight file when instantiating `Solver`, and then call `Solver.eval()`.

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

### 1.5 Experiment Visualization⭐

=== "TensorBoardX"

    [TensorBoardX](https://github.com/lanpa/tensorboardX) is a visualization analysis tool written based on TensorBoard. It presents training parameter trends, data samples, model structures, PR curves, ROC curves, high-dimensional data distribution, etc., with rich charts. It helps users clearly and intuitively understand the deep learning model training process and model structure, thereby achieving efficient model tuning.

    PaddleScience supports using TensorBoardX to record basic experimental data during training, including train/eval loss, eval metric, learning rate and other basic information. You can use this function as follows.

    1. Install Tensorboard and TensorBoardX

        ``` sh
        pip install tensorboard tensorboardX
        ```

    2. Enable tensorboardX in the case

        === "Method 1: Command Line Specification [Recommended]"

            If the `cfg` parameter is passed for `Solver` construction in the case code, you can specify `use_tbd` after the training command, and then execute it, avoiding modifying the case code.

            ``` sh
            python example.py {++use_tbd=True++}
            ```

        === "Method 2: Modify Code"

            ``` py hl_lines="3"
            solver = ppsci.solver.Solver(
                ...,
                use_tbd=True,
            )
            ```

    3. Visualize Recorded Data

        According to the above steps, during training, TensorBoardX will automatically record data and save it to the `${solver.output_dir}/tensorboard` directory. The specific path will be automatically printed in the terminal when instantiating `Solver`, as shown below.

        ``` log hl_lines="3" hl_lines="2"
        ppsci MESSAGE: TensorboardX tool is enabled for logging, you can view it by running:
        tensorboard --logdir outputs_VIV/2024-01-01/08-00-00/tensorboard
        ```

        !!! tip

            You can also enter `tensorboard --logdir ./outputs_VIV` to display all training records under the `outputs_VIV` directory on the webpage at once, facilitating comparison.

        Enter the above visualization command in the terminal, and use a browser to enter the visualization address given by TensorBoardX, then you can view the recorded data in the browser, as shown in the figure below.

        ![tensorboardx_preview](https://paddle-org.bj.bcebos.com/paddlescience/docs/user_guide/tensorboardx_preview.JPG)

=== "VisualDL"

    [VisualDL](https://www.paddlepaddle.org.cn/paddle/visualdl) is a visualization analysis tool launched by PaddlePaddle. It presents training parameter trends, data samples, model structures, PR curves, ROC curves, high-dimensional data distribution, etc., with rich charts. It helps users clearly and intuitively understand the deep learning model training process and model structure, thereby achieving efficient model tuning.

    PaddleScience supports using VisualDL to record basic experimental data during training, including train/eval loss, eval metric, learning rate and other basic information. You can use this function as follows.

    1. Install VisualDL

        ``` sh
        pip install -U visualdl
        ```

    2. Enable visualDL in the case

        === "Method 1: Command Line Specification [Recommended]"

            If the `cfg` parameter is passed for `Solver` construction in the case code, you can specify `use_vdl` after the training command, and then execute it, avoiding modifying the case code.

            ``` sh
            python example.py {++use_vdl=True++}
            ```

        === "Method 2: Modify Code"

            ``` py hl_lines="3"
            solver = ppsci.solver.Solver(
                ...,
                use_vdl=True,
            )
            ```

    3. Visualize Recorded Data

        According to the above steps, during training, VisualDL will automatically record data and save it to the `${solver.output_dir}/vdl` directory. The specific path will be automatically printed in the terminal when instantiating `Solver`, as shown below.

        ``` log hl_lines="4"
        Please NOTE: device: 0, GPU Compute Capability: 7.0, Driver API Version: 11.8, Runtime API Version: 11.6
        device: 0, cuDNN Version: 8.4.
        ppsci INFO: VisualDL tool enabled for logging, you can view it by running:
        visualdl --logdir outputs_darcy2d/2023-10-08/10-00-00/TRAIN.epochs=400/vdl --port 8080
        ```

        Enter the above visualization command in the terminal, and use a browser to enter the visualization address given by VisualDL, then you can view the recorded data in the browser, as shown in the figure below.

        ![visualdl_record](https://paddle-org.bj.bcebos.com/paddlescience/docs/user_guide/VisualDL_preview.png)

=== "WandB"

    [WandB](https://wandb.ai/) is a third-party experiment recording tool that can upload data to the user's private account while recording experimental data to prevent loss of experimental records.

    PaddleScience supports using WandB to record basic experimental data, including train/eval loss, eval metric, learning rate and other basic information. You can use this function as follows.

    1. Install wandb

        ``` sh
        pip install wandb
        ```

    2. Register wandb and log in at the terminal

        ``` sh
        # Log in to wandb to get API key
        wandb login
        # Follow the login prompt, enter the API key and press Enter to confirm
        ```

    3. Enable wandb in the case

        === "Method 1: Command Line Specification [Recommended]"

            If the `cfg` parameter is passed for `Solver` construction in the case code, you can specify `use_wandb` after the training command, and then execute it, avoiding modifying the case code.

            ``` sh
            python example.py {++use_wandb=True++}
            ```

        === "Method 2: Modify Code"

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

        As shown in the code above, specify `use_wandb=True`, set the `project`, `name`, and `dir` fields in the `wandb_config` configuration dictionary, and then start training. The training process will upload recorded data to the wandb server in real time. After training, you can enter the preview address printed in the terminal to view the complete training record curve on the web page.

        !!! warning "Note"

            Since each call to `wandb.log` increments its built-in counter `Step` by 1, when viewing training records on the wandb website, you need to manually change the unit of the x-axis to `step` (all lowercase), as shown below.

            Otherwise, the default unit is the `Step` (uppercase S) field built into wandb, which will cause the displayed steps to be several times more than the actual steps.
            ![wandb_step settings](../images/overview/wandb_step.JPG)

### 1.6 Model Export

=== "Paddle"

    !!! warning

        A few cases do not support the export function yet, so the export command is not given in the corresponding document.

    After training, we usually need to export the model into three files: `*.json`, `*.pdiparams`, and `*.pdiparams.info` for subsequent inference and deployment. Taking the [Aneurysm](./examples/aneurysm.md) case as an example, the general command for exporting the model is as follows.

    ``` sh
    python aneurysm.py mode=export \
        INFER.pretrained_model_path="https://paddle-org.bj.bcebos.com/paddlescience/models/aneurysm/aneurysm_pretrained.pdparams"
    ```

    !!! tip

        Since the YAML files of cases supporting model export have set the default value of `INFER.pretrained_model_path` to the officially provided pre-trained model address, the `INFER.pretrained_model_path=...` parameter can be omitted in the command line when exporting the officially provided pre-trained model.

    According to the terminal output information, the exported model will be saved in the relative path of the directory where the export command is executed: `./inference/` folder, as shown below.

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

        In Paddle 3.0 and later versions, PIR is set as the default static graph execution mode, so files in `*.pdmodel` format are removed and replaced by `*.json` files.
        For this purpose, PaddleScience has been adapted ([deploy/python_infer/base.py](https://github.com/PaddlePaddle/PaddleScience/blob/develop/deploy/python_infer/base.py#L105-L107)). Users do not need to care about the suffix format. When loading the above files, it will be automatically replaced with the correct suffix name according to whether the Paddle version supports PIR.

=== "ONNX"

    Before exporting the ONNX inference model, you need to complete the Paddle Inference Model Export steps above to obtain `inference/aneurysm.json` and `inference/aneurysm.pdiparams`.

    Then install `paddle2onnx>=2.0.0`.

    > For more detailed usage, please refer to [**paddle2onnx Official Documentation**](https://github.com/PaddlePaddle/Paddle2ONNX).

    ``` sh
    pip install "paddle2onnx>=2.0.0"
    ```

    Taking the aneurysm case as an example, we introduce two methods: command line direct export and PaddleScience export.

    === "Command Line Export"

        ``` sh
        paddle2onnx \
            --model_dir=./inference/ \
            --model_filename=aneurysm.json \
            --params_filename=aneurysm.pdiparams \
            --save_file=./inference/aneurysm.onnx \
            --opset_version=19 \
            --enable_onnx_checker=True
        ```

        If the export is successful, the output information is as follows.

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

    === "PaddleScience Export"

        In the `export` function in aneurysm.py, change the `with_onnx` parameter to `True`,

        ``` py hl_lines="16"
        --8<--
        examples/aneurysm/aneurysm.py:321:335
        --8<--
            solver.export(input_spec, cfg.INFER.export_path, with_onnx=True)
        ```

        Then execute the model export command.

        ``` sh
        python aneurysm.py mode=export
        ```

        If the export is successful, the output information is as follows.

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

### 1.7 Model Inference

=== "Dynamic Graph Inference"

    If you need to use the model file `*.pdparams` saved or downloaded after training to perform inference (prediction) directly, you can refer to the following code example.

    1. Load parameters in the `*.pdparams` file into the model

        ``` py hl_lines="9 10"
        import ppsci
        import numpy as np

        # Instantiate a model with input as coordinates in three dimensions (x, y, z) and output as velocities in three dimensions (u, v, w)
        model = ppsci.arch.MLP(("x", "y", "z"), ("u", "v", "w"), 5, 64, "tanh")

        # Initialize solver with the model and its corresponding pretrained model path (or download address url)
        solver = ppsci.solver.Solver(
            model=model,
            pretrained_model_path="/path/to/pretrained.pdparams",
        )
        # In Solver(...), parameters will be automatically loaded (downloaded) from the given pretrained_model_path and assigned to the corresponding parameters of the model
        ```

    2. Prepare input data for prediction and pass it to `solver.predict` as a dictionary `dict`.

        ``` py hl_lines="12 13 14 15 16"
        N = 100 # Assume predicting the results of 100 samples
        x = np.random.randn(N, 1) # Input data x
        y = np.random.randn(N, 1) # Input data y
        z = np.random.randn(N, 1) # Input data z

        input_dict = {
            "x": x,
            "y": y,
            "z": z,
        }

        output_dict = solver.predict(
            input_dict,
            batch_size=32, # batch_size during inference
            return_numpy=True, # Whether to convert the result to numpy
        )

        # output_dict prediction results are also saved in output_dict in the form of a dictionary, the specific content is as follows
        for k, v in output_dict.items():
            print(f"{k} {v.shape}")
        # "u": (100, 1)
        # "v": (100, 1)
        # "w": (100, 1)
        ```

=== "Static Graph Inference"

    > Paddle Inference is PaddlePaddle's native static graph inference library. Compared with the "Dynamic Graph Inference" tab, it has faster inference speed and is suitable for rapid deployment on different platforms and different application scenarios. For detailed information, please refer to: [Paddle Inference Documentation](https://paddle-inference.readthedocs.io/en/latest/index.html).

    !!! warning

        A few cases do not support export and inference functions yet, so export and inference commands are not given in the corresponding documents.

    First, refer to the [1.6 Model Export](#16-model-export) chapter to export `*.json` and `*.pdiparams` files from the `*.pdparams` file.

    Taking the [Aneurysm](./examples/aneurysm.md) case as an example, assuming the exported model file is saved in the form of `./inference/aneurysm.*`, the inference code example is as follows.

    ``` sh
    # linux
    wget -c https://paddle-org.bj.bcebos.com/paddlescience/datasets/aneurysm/aneurysm_dataset.tar
    # windows
    # curl https://paddle-org.bj.bcebos.com/paddlescience/datasets/aneurysm/aneurysm_dataset.tar -o aneurysm_dataset.tar
    # unzip it
    tar -xvf aneurysm_dataset.tar
    python aneurysm.py mode=infer
    ```

    The output information is as follows:

    ``` log
    ...
    ...
    ppsci INFO: Predicting batch 2880/2894
    ppsci INFO: Predicting batch 2894/2894
    ppsci MESSAGE: Visualization result is saved to: ./aneurysm_pred.vtu
    ```

    ???+ example "Terminal Demo: Model Export and Static Graph Inference"

        <div class="asciinema-cast" data-cast="export_infer.cast" data-poster="npt:0:24"></div>

    ??? note "Use Different Inference Configurations"

        PaddleScience provides a variety of inference configuration combinations, which can be combined via command line. Currently supported inference configurations are as follows:

        |  | Native | ONNX | TensorRT | macaRT | oneDNN |
        | :--- | :--- | :--- | :--- | :--- | :--- |
        | Intel(CPU) | ✅ | ✅ | / | / | ✅ |
        | NVIDIA | ✅ | ✅ | ✅ | / | / |
        | MetaX | ✅ | ✅ | / | ✅ | / |

        Next, taking the aneurysm case and Linux x86_64 + TensorRT 8.6 GA + CUDA 11.6 software and hardware environment as an example, we introduce how to use different inference configurations.

        === "Use Paddle Native Inference"

            Paddle provides native inference functionality, supporting CPU and GPU.

            Run the following command to perform inference:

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

        === "Use TensorRT Inference"

            TensorRT is a high-performance inference engine launched by NVIDIA, suitable for GPU inference acceleration. PaddleScience supports TensorRT inference function.

            1. Download and unzip the corresponding TensorRT inference library compression package (.tar file) according to your software and hardware environment: <https://developer.nvidia.com/tensorrt#>.
            **It is recommended to use newer versions such as TensorRT 8.x, 7.x**.

            2. In the unzipped files, find the directory where the `libnvinfer.so` file is located and add it to the `LD_LIBRARY_PATH` environment variable.

                ``` sh
                TRT_PATH=/PATH/TO/TensorRT-8.6.1.6
                find $TRT_PATH -name libnvinfer.so

                # /PATH/TO/TensorRT-8.6.1.6/targets/x86_64-linux-gnu/lib/libnvinfer.so   <---- use this path
                export LD_LIBRARY_PATH=/PATH/TO/TensorRT-8.6.1.6/targets/x86_64-linux-gnu/lib/:$LD_LIBRARY_PATH
                ```

            3. [Optional] Ensure that PaddlePaddle with TensorRT inference function is installed.

                === "Pip Installation"

                    ``` sh
                    # cuda 11.8
                    pip install --pre paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/nightly/cu118/
                    # cuda 12.3
                    pip install --pre paddlepaddle-gpu -i https://www.paddlepaddle.org.cn/packages/nightly/cu123/
                    ```

                === "Source Compilation"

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

            4. Run the inference function of `aneurysm.py` while specifying the inference engine as TensorRT.

                ``` sh
                # Specify GPU before running, otherwise TensorRT may not start
                export CUDA_VISIBLE_DEVICES=0

                python aneurysm.py mode=infer \
                    INFER.device=gpu \
                    INFER.engine=tensorrt \
                    INFER.min_subgraph_size=5
                ```

        === "Use ONNX Inference"

            ONNX is an open source deep learning inference framework by Microsoft. PaddleScience supports ONNX inference function.

            First, convert `*.json` and `*.pdiparams` to `*.onnx` files according to the "ONNX" tab in [1.6 Model Export](#16-model-export),
            then install the CPU or GPU version of onnxruntime according to the hardware environment:

            ``` sh
            pip install onnxruntime  # CPU
            pip install onnxruntime-gpu  # GPU
            ```

            Finally run the following command to perform inference:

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

        === "Use oneDNN Inference"

            oneDNN is a high-performance inference engine launched by Intel, suitable for CPU inference acceleration. PaddleScience supports oneDNN inference function.

            Run the following command to perform inference:

            ``` sh
            python aneurysm.py mode=infer \
                INFER.device=cpu \
                INFER.engine=onednn
            ```

        !!! info "Complete Inference Configuration Parameters"

            | Parameter | Default Value | Description |
            | :--- | :--- | :--- |
            | `INFER.device` | `cpu` | Inference device, currently supports `cpu` and `gpu` |
            | `INFER.engine` | `native` | Inference engine, currently supports `native`, `tensorrt`, `onnx` and `onednn` |
            | `INFER.precision` | `fp32` | Inference precision, currently supports `fp32`, `fp16` |
            | `INFER.ir_optim` | `True` | Whether to enable IR optimization |
            | `INFER.min_subgraph_size` | `30` | Minimum subgraph size in TensorRT. TensorRT calculation is attempted for the subgraph only when its size is greater than this value |
            | `INFER.gpu_mem` | `2000` | Initial GPU memory size |
            | `INFER.gpu_id` | `0` | GPU logical device ID |
            | `INFER.max_batch_size` | `1024` | Maximum batch_size during inference |
            | `INFER.num_cpu_threads` | `10` | Number of threads for oneDNN and ONNX during CPU inference |
            | `INFER.batch_size` | `256` | batch_size during inference |

## 2. Advanced Features

### 2.1 Bayesian Hyperparameter Search

Hydra's automated experiment function can be used with the [optuna](https://optuna.readthedocs.io/en/stable/index.html) hyperparameter tuning tool. After setting the parameters to be adjusted and the maximum number of experiments in the yaml file, the Tree-structured Parzen Estimator (TPE) algorithm can be called for automated parameter tuning, which is more efficient than grid search.

The following takes the viv case as an example to introduce how to use this method in PaddleScience.

1. Install `hydra-core` version 1.1.0 or above and `hydra-optuna` plugin

    ``` sh
    pip install 'hydra-core>=1.1.0' hydra-optuna-sweeper
    ```

2. Modify the `viv.yaml` file, and add the following configuration (highlighted part) under the `defaults:` and `hydra:` fields respectively.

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

    1. Specifies using `optuna` for hyperparameter optimization.
    2. `sweeper:`: This line specifies the sweeper plugin used by Hydra for parameter scanning. In this example, it uses Optuna for hyperparameter optimization.
    3. `direction: minimize`: This specifies the target direction of optimization. Minimize means we want to minimize the objective function (e.g., validation loss of the model). If we want to maximize a metric (e.g., accuracy), we can set it to maximize.
    4. `study_name: viv_optuna`: This sets the name of the Optuna Study. This name is used to identify and reference specific studies, helping to track results in future analysis or continued optimization.
    5. `n_trials: 20`: This specifies the total number of trials to run. In this example, Optuna will execute 20 independent trials to find the best hyperparameter combination.
    6. `n_jobs: 1`: This sets the number of trials that can run in parallel. A value of 1 means trials will run sequentially, not in parallel. If your system has multiple CPU cores and you want to parallelize to speed up the search process, you can set this value to a higher number or -1 (meaning use all available CPU cores).
    7. `params:`: This section defines the hyperparameters to be optimized and their search space.
    8. `MODEL.num_layers: choice(2, 3, 4, 5, 6, 7)`: This specifies the optional values for the number of model layers. The choice function indicates that Optuna randomly selects a value from 2, 3, 4, 5, 6, and 7.
    9. `TRAIN.lr_scheduler.learning_rate: interval(0.0001, 0.005)`: This specifies the search range for the learning rate. Interval indicates that the learning rate value will be uniformly selected between 0.0001 and 0.005.

    As shown above, the configuration of the `optuna` plugin is added under the `hydra.sweeper` node, and the parameters to be tuned and their ranges are specified under the `params` node:
    1. Model layers `MODEL.num_layers`, tuned among 6 layer numbers [2, 3, 4, 5, 6, 7].
    2. Learning rate `TRAIN.lr_scheduler.learning_rate`, tuned between 0.0001 ~ 0.005.

    !!! info "Note"

        1. The tuned parameters need to be consistent with the parameter names configured in the yaml file, such as `MODEL.num_layers`, `TRAIN.lr_scheduler.learning_rate`.
        2. The range of tuned parameters is specified according to different semantics. For example, the number of model layers must be an integer, and `choice(...)` can be used to set a finite range; while the learning rate is generally a floating-point number, and `interval(...)` can be used to set its upper and lower bounds.

3. Modify viv.py so that the `main` function decorated by `@hydra.main` returns the experimental indicator result (highlighted part).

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

4. Run the following command to start automated tuning.

    ``` sh
    python viv.py --multirun
    ```

After 20 tuning experiments are completed, an `optimization_results.yaml` file will be generated in the model saving directory, containing the best tuning results, as shown below:

``` yaml
name: optuna
best_params:
  MODEL.num_layers: 7
  TRAIN.lr_scheduler.learning_rate: 0.003982453338298202
best_value: 0.02460772916674614
```

For more detailed information and multi-objective automatic tuning methods, please refer to: [Optuna Sweeper plugin](https://hydra.cc/docs/plugins/optuna_sweeper/) and [Optuna](https://optuna.readthedocs.io/en/stable/).

### 2.2 Training Acceleration⚡

PaddleScience provides several training acceleration methods that can be enabled separately or combined:

| Method | Switch | What it targets | Typical gain |
| :--- | :--- | :--- | :--- |
| Graph Compilation | `cinn=1` | Computation graph: static conversion + CINN compilation | Several times per step, with a one-off compilation cost |
| jet Forward-Mode Differentiation | `jet=1` | Differentiation: Taylor-mode forward mode instead of nested reverse mode | 1.6-2.1x per step on high-order equations and SPINN, lower memory |
| CUDA Graph | `cuda_graph=1` | Dispatch overhead: capture and replay the whole training step | A further 2.8-8.8x per step, no accuracy loss |
| Data Parallelism⭐ | `fleetrun` | Multi-card parallelism: automatically split data across GPUs | Near-linear speedup on multiple GPUs |

=== "Data Parallelism⭐"

    Data parallelism trains in multiple processes in parallel across GPUs and can be combined with Graph Compilation, jet Forward-Mode Differentiation, and CUDA Graph.

    Next, taking `examples/pipe/poiseuille_flow.py` as an example, we introduce how to correctly use PaddleScience's data parallelism function for training. Distributed training details can be found in: [Paddle - User Guide - Distributed Training - Quick Start - Data Parallelism](https://www.paddlepaddle.org.cn/documentation/docs/en/develop/guides/06_distributed_training/cluster_quick_start_collective_en.html).

    1. After constraint instantiation, reassign `ITERS_PER_EPOCH` to the length of the automatically multi-card data split `dataloader`, and then pass it as a parameter to `Solver` (generally, its length is equal to the length of the single-card dataloader divided by the number of cards, rounded up), as shown in the highlighted line in the code.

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

    2. Use distributed training command to start training, taking 4-card data parallel training as an example.

        ``` sh
        # Specify cards 0, 1, 2, 3 to start distributed data parallel training
        CUDA_VISIBLE_DEVICES=0,1,2,3 fleetrun poiseuille_flow.py # (1)
        ```

        1. `fleetrun` can replace `python -m paddle.distributed.launch` to start distributed training. See [Paddle/setup.py](https://github.com/PaddlePaddle/Paddle/blob/9396014e1c811a2ed23eac70df471d024a95939f/setup.py#L2753).


    <!-- Model Parallelism

    TODO -->

=== "Graph Compilation"

    !!! warning "Experimental feature"

        `cinn` is still experimental. When `cinn` is enabled, graph conversion and operator fusion change the executed operators, which can affect final convergence accuracy. Compare loss and evaluation metrics against eager execution first, and decide whether to enable `cinn` based on the acceptable accuracy difference. Compilability varies across models, operators, and Paddle versions; if a model fails with compilation errors, do not use `cinn`.

    PaddleScience can enable Paddle JIT static graph conversion and CINN full-graph compilation through configuration:

    ``` sh
    python example.py {++cinn=1++}
    ```

    The same setting can be fixed in YAML:

    ``` yaml
    cinn: true
    ```

    When `cinn` is enabled, `Solver` automatically enables primitive operator decomposition, so `prim=True` is not required, and Paddle's default skip for `matmul_grad` Prim VJP decomposition is cleared to support some higher-order derivative models.

    `cinn` also makes `InitCallback` disable DataLoader pinned memory to avoid repeated PIR FastGC warnings caused by checking CUDAPinned tensor lifetimes during asynchronous H2D copies.

    This feature is most suitable when:

    - input shapes, dtypes, and control flow remain stable during execution;
    - the model contains many fusible elementwise, broadcast, reduction, or higher-order automatic differentiation operations;
    - training runs enough iterations to amortize compilation;
    - the model does not depend on arbitrary Python objects or data-dependent control flow.

    The first run includes graph conversion and CINN compilation, which can take much longer than a regular iteration. Later runs with the same configuration and shapes can usually reuse the compiled result. If the log contains repeated pattern-rewrite or shape-inference warnings, or CINN fallback messages, verify correctness and measured performance before enabling the feature broadly.

    Taking the [SPINN](./examples/spinn.md) case (Helmholtz3D) as an example, append two arguments to the original training command to enable it:

    ``` sh
    cd examples/spinn
    python helmholtz3d.py {++cinn=1++}
    ```

    The table below compares the two modes when training this case with its default configuration (50 epochs, 50000 iterations in total) on a single NVIDIA A100 40GB GPU with PaddlePaddle 3.5.0.dev20260914:

    | Item | Eager (default) | `cinn=1` |
    | :--- | :--- | :--- |
    | Time of the 1st iteration | 0.78 s | 128.0 s (including graph conversion and CINN compilation) |
    | Steady time per iteration (`batch_cost` in the log) | about 0.161 s | 0.017-0.023 s |
    | Elapsed time from launch to the 1000th iteration | 161 s | 147 s |
    | Total training time | 2 h 15 min 51 s (measured) | 18 min 48 s (measured, including compilation) |
    | Final accuracy | l2_err = 0.0179, rmse = 0.0062 (measured) | l2_err = 0.0182, rmse = 0.0063 (measured) |

    <figure markdown>
      ![SPINN validation error vs. training time](../images/overview/spinn_to_static_speedup.png){ loading=lazy }
      <figcaption>Validation error vs. wall-clock training time on SPINN (Helmholtz3D), evaluated on checkpoints every 10 epochs (compilation time included)</figcaption>
    </figure>

    This shows that:

    - **Each training iteration is about 7-9x faster**, and total wall-clock time for all 50 epochs (including compilation) drops from 2 h 15 min 51 s to 18 min 48 s (**7.2x** faster end-to-end).
    - **The compilation cost is amortized quickly**: the 1st iteration spends about 2 extra minutes on graph conversion and compilation, but the elapsed time already falls below eager execution before the end of the 1st epoch, and the gap keeps growing afterwards.
    - **The result is consistent with eager execution**: the loss of the 1st iteration is identical in both modes, the relative difference of the loss at the 1000th iteration is about 2e-4, and both intermediate checkpoints and final validation accuracy match closely (`l2_err = 0.0182` vs. `0.0179`).

    The speedup depends heavily on the model structure and its operators. Other cases may see a noticeably different improvement, so always measure it yourself.

    For equations with third- or higher-order derivatives, or SPINN models, you can combine graph compilation with jet forward-mode differentiation. Both methods are independent and work together (see the "jet Forward-Mode Differentiation" tab).

    Use the following sequence when troubleshooting:

    ``` sh
    # 1. Enable graph compilation
    python example.py cinn=1

    # 2. If a graph break or unsupported operator is reported, fall back to eager execution
    python example.py cinn=0
    ```

    Known limitations include:

    - `mtl.GradNorm` and `mtl.NTK` are incompatible with `cinn=1`; use `mtl.Sum()` or disable graph compilation;
    - data-dependent control flow, dynamic Python objects, and some third-party operators may not be representable in PIR;
    - full static conversion disables automatic graph breaks, so unsupported APIs fail directly;
    - some operator combinations may expose compiler defects in the current Paddle/CINN version; fall back to `cinn=0` and report the failure upstream;
    - custom multi-stage scripts may modify compilation or optimizer configuration themselves, so the corresponding example documentation and source code take precedence.

=== "jet Forward-Mode Differentiation"


    !!! warning "Experimental feature"

        `jet` is experimental and disabled by default. Standard models (`MLP`, `ModifiedMLP`, and `PirateNet`) activate `jet` only when the highest derivative order is at least 3. Below order 3, runtime falls back to reverse mode. This order counts derivatives of model outputs with respect to input coordinates, excluding parameter gradients. When `jet` is enabled, separable SPINN models activate `jet` from order 1. Before a long training job, compare loss and evaluation metrics against reverse mode over a short run.

    Higher-order derivatives in PINNs are computed by nested `paddle.grad` calls by default, each order running another backward pass on the graph of the previous one, so the graph grows with the order. PaddleScience experimentally supports Taylor-mode (jet) forward differentiation: every derivative of the model outputs w.r.t. the input coordinates, both pure ones (e.g. `u__x__x__x__x`) and mixed partials (e.g. `u__x__x__y__y`), is computed in a single forward pass, while gradients w.r.t. parameters still use reverse mode.

    It is independent of graph compilation in the "Graph Compilation" tab and can be enabled on its own:

    ``` sh
    python example.py {++jet=1++}
    ```

    The two can also be enabled together:

    ``` sh
    python example.py {++cinn=1 jet=1++}
    ```

    Scope of `jet`:

    - It only applies to equations written as sympy expressions; constraints written as Python functions (e.g. a `lambda` calling `jacobian` or `hessian` directly) keep using reverse mode.
    - `MLP`, `ModifiedMLP`, `PirateNet`, and `SPINN` support `jet`. Supported activations are tanh, sigmoid, silu, sin, cos, siren, and identity. When a model does not support `jet`, PaddleScience prints a notice and falls back to reverse mode.
    - Standard models activate `jet` only when the highest derivative order is at least 3, because reverse mode is usually faster for orders 1 and 2. Separable SPINN activates `jet` from order 1 and avoids nested reverse graphs. It runs 1D forward `jet` independently along each coordinate axis.
    - Mixed partials need no extra handling. `lambdify` selects differentiation directions and combines Taylor coefficients to compute mixed partials such as $u_{xxyy}$.

    The table below compares three modes on [Euler Beam](./examples/euler_beam.md) (fourth order), [Biharmonic2D](./examples/biharmonic2d.md) (2D fourth order), and [gPINN 1D Poisson](./examples/gpinn.md) (third order).

    | Case | Mode | Time per step | Speedup vs. eager | Peak memory | Change vs. eager | 1st iteration (incl. compilation) |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | Euler Beam | Eager (default) | 24.85 ms | 1.00x | 1.64 MiB | — | 0.7 s |
    | Euler Beam | `cinn=1` | 4.54 ms | 5.47x | 1.57 MiB | -4% | 73 s |
    | Euler Beam | `cinn=1 jet=1` | 3.24 ms | **7.67x** | 0.56 MiB | **-66%** | 63 s |
    | Biharmonic2D | Eager (default) | 147.3 ms | 1.00x | 561 MiB | — | 1.0 s |
    | Biharmonic2D | `cinn=1` | 33.9 ms | 4.35x | 540 MiB | -4% | 176 s |
    | Biharmonic2D | `cinn=1 jet=1` | 22.1 ms | **6.66x** | 248 MiB | **-56%** | 93 s |
    | gPINN 1D Poisson | Eager (default) | 11.90 ms | 1.00x | N/A | — | 0.57 s |
    | gPINN 1D Poisson | `cinn=1` | 2.48 ms | 4.80x | N/A | N/A | 50.54 s |
    | gPINN 1D Poisson | `cinn=1 jet=1` | 1.65 ms | **7.21x** | N/A | N/A | 26.18 s |

    For the gPINN rows, Time per step is the median `batch_cost` over the 2,000 training log entries after the first iteration (epochs 10–20000), and 1st iteration is the first logged `batch_cost`. These logs do not record peak memory, so those cells are marked N/A.

    This shows that:

    - **Stacking jet on compilation widens the speedup further.** Euler Beam goes from 5.47x with compilation alone to 7.67x, Biharmonic2D from 4.35x to 6.66x, and gPINN from 4.80x to 7.21x. gPINN's first iteration also drops from 50.54 s to 26.18 s. Even in eager mode, enabling jet on Biharmonic2D brings the step time from 147.3 ms down to 72.2 ms.
    - **Memory depends on the form of the equation.** Euler Beam has a single fourth-order pure derivative along one direction, so jet drops the multi-layer graphs saved by nested reverse mode and peak memory falls by 66%. Biharmonic2D needs fourth-order derivatives along both x and y plus the mixed partial $u_{xxyy}$, so each layer carries data for 5 directions and 4 orders of Taylor coefficients, but those derivatives are done in one forward pass and reverse mode no longer has to differentiate the jet outputs again, so peak memory still falls by 56%.
    - **Compilation time depends on the mode.** Euler Beam compiles faster with jet (63 s vs. 73 s); for Biharmonic2D the mixed partials are computed by jet in one pass, so the graph is smaller and compilation drops from 176 s to 93 s. The Adam stage of Biharmonic2D is only 1000 iterations, and by total time eager takes 156 s, compilation alone 215 s (176 s of it compilation) and compilation plus jet 120 s (93 s of it compilation) — even with compilation not yet fully amortized, compilation plus jet is already the fastest of the three. The more iterations, the larger the gain from the per-step speedup.
    - **Training results agree.** With the same initialization, the loss after 1000 iterations is identical in all three modes on Biharmonic2D (0.01913), and the validation errors of the checkpoints saved every 100 epochs nearly coincide (L2Rel at epoch 1000 is 1.189611, 1.189591 and 1.189596). Euler Beam trained for the full 10000 epochs of the default configuration gives best L2Rel of 0.00084, 0.00142 and 0.00031 for eager, compilation alone and compilation plus jet, and final L2Rel of 0.00182, 0.00200 and 0.00593. L2Rel fluctuates during training (e.g. 0.106 at epoch 4000 and 0.00084 at epoch 6000 in eager mode), and the differences between the three modes are within that fluctuation.

    The two figures below plot validation error against training time counted from the end of the first iteration, so compilation time is excluded and the three curves share one time origin, which makes the slopes directly comparable; the compilation time of each mode is annotated in the figure. Euler Beam plots the best validation error reached so far.

    <figure markdown>
      ![Euler Beam validation error vs. training time](../images/overview/euler_beam_jet_speedup.png){ loading=lazy }
      <figcaption>Best validation error so far vs. training time on Euler Beam (default configuration, 10000 epochs, evaluated every 1000 epochs, compilation excluded from the x-axis)</figcaption>
    </figure>

    <figure markdown>
      ![Biharmonic2D validation error vs. training time](../images/overview/biharmonic2d_jet_speedup.png){ loading=lazy }
      <figcaption>Validation error vs. training time on Biharmonic2D during the Adam stage (1000 epochs, checkpoint saved and evaluated every 100 epochs, compilation excluded from the x-axis)</figcaption>
    </figure>

    `examples/gpinn/poisson_1d.py` (third order) benefits as well. The case passes the trial solution $u = x + \tanh(x)\tanh(\pi - x)N(x)$ to the equation as a sympy expression, and the equation differentiates that whole expression, so the highest derivative of the network output $N$ is third order and jet applies.

    <figure markdown>
      ![gPINN validation error vs. training time](../images/overview/gpinn_jet_speedup.png){ loading=lazy }
      <figcaption>Validation error vs. training time on gPINN 1D Poisson (default configuration, 20000 epochs, evaluated every 1000 epochs, compilation excluded from the x-axis)</figcaption>
    </figure>

=== "CUDA Graph"


    !!! warning "Experimental feature"

        `cuda_graph` is experimental and disabled by default. It can only be set through the config dict or the command line, not as an argument to `Solver.__init__`. Among the acceleration methods, `cuda_graph` has the highest stability and usability, and is recommended whenever it runs without errors. Compare loss and evaluation metrics over a short run before starting long training jobs.

    A single PINN training step usually consists of many small operators, each launching its own kernel, so the CPU-side dispatch overhead per iteration is often comparable to the actual GPU compute time. CUDA Graph captures one training step (the forward pass of every constraint, loss aggregation, and backward) into a single graph and replays that graph on each iteration, removing this dispatch overhead.

    Graph compilation, jet, and CUDA Graph act on different layers: compilation reduces the number of operators, jet reduces the number of differentiation passes, and CUDA Graph removes the per-iteration kernel launch and dispatch overhead. They can therefore be enabled alone or combined freely:

    ``` sh
    # enabled alone
    python example.py {++cuda_graph=1++}

    # combined with compilation and jet
    python example.py {++cinn=1 jet=1 cuda_graph=1++}
    ```

    Limitations:

    - CUDA Graph supports AMP `O1` and `O2` (`use_amp=True`) and dynamic loss scaling. `L-BFGS`, `mtl.AGDA()`, and `mtl.PCGrad()` do not support AMP;
    - CUDA Graph supports `mtl.Sum()`, `mtl.NTK()`, and `mtl.GradNorm()`. For `mtl.NTK()` and `mtl.GradNorm()`, weight-update steps (`step % update_freq == 0`) fall back to eager execution and update weights in place. Other steps replay the captured graph. `mtl.NTK()` and `mtl.GradNorm()` do not work with `cinn=1` (`to_static=True`). `Solver` raises an error during initialization for `mtl.Relobralo()`, `mtl.AGDA()`, and `mtl.PCGrad()`;
    - CUDA Graph captures and replays batches matching the first batch shape. Steps with a different shape (for example, a shorter tail batch when `drop_last=False`) fall back to eager execution for that step. Subsequent matching batches continue to replay the captured graph.

    When enabled, `Solver` builds every training constraint's DataLoader with a CPU output so that its background GPU prefetch does not run concurrently with graph capture, then moves each batch back to the GPU outside of the capture region; DataLoaders used for evaluation are unaffected and still output directly to the GPU. `cuda_graph` therefore adds one extra H2D copy per training batch, but that cost is far smaller than the dispatch time it saves.

    The table below shows one full training run of the [gPINN 1D Poisson](./examples/gpinn.md) case with the default configuration (20000 epochs, evaluated every 1000 epochs). Test environment: single NVIDIA A100 40GB, PaddlePaddle 3.5.0.dev20260914:

    | Mode | Per-step time (median) | Speedup vs. eager | First iter time | Total training time | Final loss | Best L2Rel |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | Eager (default) | 12.12 ms | 1.00x | 0.59 s | 248 s | 0.00985 | 0.00345 |
    | `cuda_graph=1` | 1.58 ms | **7.67x** | 0.62 s | 32 s | 0.00985 | 0.00345 |
    | `cinn=1 jet=1` | 1.66 ms | 7.30x | 34.48 s (incl. compilation) | 43 s | 0.00029 | 0.00339 |
    | `cinn=1 jet=1 cuda_graph=1` | 0.47 ms | **25.79x** | 25.67 s (incl. compilation) | 10 s | 0.00029 | 0.00339 |

    Per-step time is the median `batch_cost` over all training log lines after the first iteration; total training time is the wall-clock time from the first to the last training log line.

    ???+ example "Terminal Demo: Eager and cinn + jet + CUDA Graph"

        <div class="asciinema-cast" data-cast="train_accel_gpinn.cast" data-speed="1.5" data-poster="npt:0:39"></div>

    From the table:

    - **CUDA Graph gives a significant speedup in both modes.** Adding it on top of eager mode speeds up each step by 7.67x, and on top of `cinn + jet` it still gives 3.53x, for a cumulative 25.79x over eager when all three are enabled.
    - **The gain diminishes as other optimizations are added.** Dispatch overhead accounts for a large share of the eager per-step time (12.12 ms), so removing it pays off most there; `cinn + jet` already brings the step down to 1.66 ms, leaving a smaller dispatch share, so the additional gain drops from 7.67x to 3.53x.
    - **No accuracy loss.** In both modes the final loss and best L2Rel are identical with and without CUDA Graph (0.00985 / 0.00345 and 0.00029 / 0.00339), and all 21 evaluations match bit for bit.
    - **Compilation time also improves.** With CUDA Graph enabled the first iteration drops from 34.48 s to 25.67 s, because the capture phase reuses the static buffers built during warmup.

    The improvement in total training time (248 s to 32 s, 43 s to 10 s) is consistent with the per-step speedup; compilation time (34.48 s) occurs only in the first iteration and is amortized over more iterations.

    The Adam stage (1000 epochs) of the [Biharmonic2D](./examples/biharmonic2d.md) case (2D fourth order) benefits as well, same test environment:

    | Mode | Per-step time (median) | Speedup vs. eager | First iter time | Adam stage total time | Final loss |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | Eager (default) | 149.97 ms | 1.00x | 1.01 s | 179 s | 0.01913 |
    | `cuda_graph=1` | 34.96 ms | **4.29x** | 0.85 s | 36 s | 0.01913 |
    | `cinn=1 jet=1` | 23.10 ms | 6.49x | 97.82 s (incl. compilation) | 24 s | 0.01913 |
    | `cinn=1 jet=1 cuda_graph=1` | 16.62 ms | **9.02x** | 91.44 s (incl. compilation) | 17 s | 0.01913 |

    The final loss is identical in all four modes (0.01913), matching the value reported in the "jet Forward-Mode Differentiation" tab without `cuda_graph`; adding `cuda_graph` gives a further 1.39x per-step speedup.

    With per-axis 1D `jet` support on [SPINN](./examples/spinn.md) (Helmholtz3D), you can combine all three acceleration methods. This benchmark uses the same test environment and the default 50 epochs (50000 iterations). Every row reports steady-state median per-step time and first-iteration time. The last two columns cover full 50-epoch runs (measured from the first log line to the last training log line, including compilation):

    | Mode | Per-step time (median) | Speedup vs. eager | First iter time | Full 50-epoch total time | Final accuracy (`l2_err` / `rmse`) |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | Eager (default) | 160.16 ms | 1.00x | 0.81 s | — | — |
    | `cuda_graph=1` | 19.65 ms | 8.15x | 0.50 s | — | — |
    | `cinn=1 jet=1` | 13.98 ms | 11.46x | 90.62 s (incl. compilation) | — | — |
    | `jet=1 cuda_graph=1` | 10.46 ms | 15.31x | 0.52 s | 8 min 48 s | 0.0301 / 0.0105 |
    | `cinn=1 cuda_graph=1` | 6.28 ms | 25.50x | 135.41 s (incl. compilation) | 7 min 33 s (incl. compilation) | 0.0303 / 0.0105 |
    | `cinn=1 jet=1 cuda_graph=1` | **4.95 ms** | **32.36x** | **90.16 s** (incl. compilation) | **6 min 23 s** (incl. compilation) | **0.0301 / 0.0105** |

    Compared with `cinn=1 cuda_graph=1`, adding `jet=1` reduces compilation time by 33% (135.41 s to 90.16 s). Adding `jet=1` also reduces per-step time by 21% (6.28 ms to 4.95 ms). With all three methods combined, per-step training runs **32.36x** faster than eager execution. All three full-run modes achieve consistent final accuracy (`l2_err` 0.0301 to 0.0303, `rmse` 0.0105). Adding `cuda_graph=1` on top of `cinn=1 jet=1` gives a further 2.82x per-step speedup.

    The time-dependent 4D case SPINN (Klein-Gordon 4D, `examples/spinn/klein_gordon4d.py`) also benefits. This benchmark uses the same test environment and the default 20 epochs (20000 iterations):

    | Mode | Per-step time (median) | Speedup vs. eager | First iter time | Full 20-epoch total time | Final accuracy (`l2_err` / `rmse`) |
    | :--- | :--- | :--- | :--- | :--- | :--- |
    | Eager (default) | 213.64 ms | 1.00x | 0.63 s | — | — |
    | `cuda_graph=1` | 24.19 ms | 8.83x | 0.91 s | 8 min 08 s | 3.2491e-03 / 2.4652e-03 |
    | `cinn=1 jet=1` | 20.40 ms | 10.47x | 134.86 s (incl. compilation) | — | — |
    | `cinn=1 jet=1 cuda_graph=1` | **6.46 ms** | **33.07x** | 140.44 s (incl. compilation) | **4 min 38 s** (incl. compilation) | **3.2004e-03 / 2.4283e-03** |

    Without `jet`, the 4D double-backward graph fails under `cinn=1 cuda_graph=1` with `CUDA error(905)`. With `jet=1`, all three acceleration methods run together stably and reach **33.07x** per-step speedup over eager execution. Full 20-epoch total time decreases from 8 min 08 s (`cuda_graph=1` alone) to 4 min 38 s. Final accuracy matches `cuda_graph=1` (`l2_err = 3.2004e-03` vs. `3.2491e-03`).

    [Euler Beam](./examples/euler_beam.md) (1D fourth order) also supports all three acceleration methods together. This benchmark uses the same test environment and the default 10000 epochs, evaluated every 1000 epochs. Both CUDA Graph runs set `TRAIN.save_latest=false` to avoid per-epoch checkpoint I/O; eager and `cinn=1 jet=1` per-step times are taken from the "jet Forward-Mode Differentiation" tab:

    | Mode | Per-step time (median) | Speedup vs. eager | First iter time | Total training time | Final loss | Best L2Rel |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | Eager (default) | 24.85 ms | 1.00x | 0.70 s | — | — | 0.00084 |
    | `cuda_graph=1` | 3.49 ms | **7.12x** | 0.70 s | 39 s | 0.00002 | 0.00084 |
    | `cinn=1 jet=1` | 3.24 ms | 7.67x | 63 s (incl. compilation) | — | — | 0.00031 |
    | `cinn=1 jet=1 cuda_graph=1` | **0.78 ms** | **31.86x** | 64.53 s (incl. compilation) | **11 s** | 0.00002 | **0.00031** |

    With `cuda_graph=1` enabled, per-step training runs **31.86x** faster than eager execution, and total training time for 10000 epochs drops to 11 s. In both modes, best L2Rel (`0.00084` and `0.00031`) and final L2Rel (`0.00182` and `0.00593`) match the runs without `cuda_graph=1` exactly.

    The table below shows the per-step speedup over eager execution that each case achieves with its best switch combination (measured on a single NVIDIA A100 40GB GPU with PaddlePaddle 3.5.0.dev20260914; see the corresponding tab for details):

    | Case | Best switch combination | Per-step speedup | Details |
    | :--- | :--- | :--- | :--- |
    | SPINN (Klein-Gordon 4D) | `cinn=1 jet=1 cuda_graph=1` | **33.07x** | CUDA Graph |
    | SPINN (Helmholtz3D) | `cinn=1 jet=1 cuda_graph=1` | **32.36x** | CUDA Graph |
    | Euler Beam | `cinn=1 jet=1 cuda_graph=1` | **31.86x** | CUDA Graph |
    | gPINN 1D Poisson | `cinn=1 jet=1 cuda_graph=1` | **25.79x** | CUDA Graph |
    | Biharmonic2D | `cinn=1 jet=1 cuda_graph=1` | **9.02x** | CUDA Graph |

    Graph compilation, jet, and CUDA Graph are experimental. Compare the loss and final metrics on a small scale first, and confirm they agree with eager execution before training for a long time.

    !!! warning "Known unsupported patterns"

        When `cuda_graph=1` runs in dynamic mode, the following patterns trigger `CUDA error(901) cudaErrorStreamCaptureInvalidated` during graph capture:

        - **Slicing higher-order derivatives or iterating over a 1-D tensor** (for example, `lambda d: d["u"][0:1]` or `for w in weights`): replace the slice or iteration with `paddle.index_select` or `paddle.split` in dynamic mode ([Euler Beam](./examples/euler_beam.md) uses `paddle.in_dynamic_mode()` with `paddle.index_select`; `HEDeepONets` and `SuzukiMiyauraModel` use `paddle.split`).
        - **In-place slice assignment on tensors with gradients or `ExpandGradNode`** (for example, `output_v[:, 0, 0, 0] = ...`): rewrite the update out-of-place with `paddle.nn.functional.pad` or `paddle.concat` (as in [PhyGeoNet](./examples/phygeonet.md)).

        If you cannot rewrite the affected code yet, fall back to `cuda_graph=0`.

### 2.3 Automatic Mixed Precision Training

Next, we introduce how to correctly use PaddleScience's automatic mixed precision function. The principle of automatic mixed precision can be found in: [Paddle - User Guide - Performance Tuning - Automatic Mixed Precision Training (AMP)](https://www.paddlepaddle.org.cn/documentation/docs/en/develop/guides/performance_improving/amp_en.html#amp).

If you want to enable automatic mixed precision in training, you can choose one of the following methods. `O1` is automatic mixed precision, and `O2` is a more aggressive pure fp16 training mode. `O1` is generally recommended.

=== "Method 1: Command Line Specification [Recommended]"

    If the `cfg` parameter is passed for `Solver` construction in the case code, you can specify `use_amp`, `amp_level` through the command line and then execute the training/evaluation command, avoiding modifying the case code.

    ``` sh
    python example.py {++use_amp=True amp_level=O1++}
    ```

=== "Method 2: Modify Code"

    Add 2 parameters when instantiating `Solver`: `use_amp=True`, `amp_level="O1"` (or `amp_level="O2"`). As shown in the highlighted line in the code, enable the automatic mixed precision function by specifying `use_amp=True`, and then set `amp_level="O1"` to specify the mode used for mixed precision.

    ``` py hl_lines="5 6"
    # initialize solver
    solver = ppsci.solver.Solver(
        ...,
        ...,
        use_amp=True,
        amp_level="O1", # or amp_level="O2"
    )
    ```

### 2.4 Gradient Accumulation

Next, we introduce how to correctly use PaddleScience's gradient accumulation function. The principle of gradient accumulation can be found in: [Paddle - User Guide - Performance Tuning - Automatic Mixed Precision Training (AMP) - Using Gradient Accumulation under Dynamic Graph](https://www.paddlepaddle.org.cn/documentation/docs/en/develop/guides/performance_improving/amp_en.html).

When instantiating `Solver`, specify the `update_freq` parameter as a positive integer greater than 1. As shown in the highlighted line in the code, `update_freq` can be set to 2 or a larger integer. It is recommended to use 2, 4, 8. At this time, for the training task, the global `batch size` is equivalent to `update_freq * batch size`. Gradient accumulation method can indirectly expand the number of samples in each batch in most scenarios, thereby making each batch distribution closer to the real data distribution and improving the performance of the training task.

=== "Method 1: Command Line Specification [Recommended]"

    If the `cfg` parameter is passed for `Solver` construction in the case code, you can specify `TRAIN.update_freq` after the training command and then execute it, avoiding modifying the case code.

    ``` sh
    python example.py {++TRAIN.update_freq=2++}
    ```

=== "Method 2: Modify Code"

    ``` py hl_lines="5"
    # initialize solver
    solver = ppsci.solver.Solver(
        ...,
        ...,
        update_freq=2, # or 4, 8
    )
    ```

### 2.5 Multi-task Learning

In mechanism-driven and mathematical-physical fusion scenarios, it is often necessary to optimize multiple loss terms at the same time, such as governing equation residual loss, (initial) boundary value condition loss, etc. During the training process, the gradient directions of these loss terms on the parameters may conflict with each other, hindering the convergence of training accuracy, which is exactly the problem that multi-task learning methods can solve. Therefore, PaddleScience introduces several common algorithms in the multi-task learning module, which mainly alleviate this problem by adjusting the weights or generated gradients of different tasks, and ultimately improve model convergence accuracy. Taking the [`Relobralo`](./api/loss/mtl.md#ppsci.loss.mtl.Relobralo) algorithm as an example, the usage is as follows:

1. Instantiate an object of a multi-task learning method

    ``` py hl_lines="3"
    from ppsci.loss import mtl
    model = ...
    num_losses = 2 # number of losses to be optimized
    loss_aggregator = mtl.Relobralo(num_losses)
    ```

2. Pass this object as one of the instantiation parameters of `Solver`

    ``` py hl_lines="4"
    solver = ppsci.solver.Solver(
        ...,
        ...,
        loss_aggregator=loss_aggregator,
    )
    ```

3. Start training. During the training process, `loss_aggregator` will automatically apply the corresponding multi-task learning method to optimize the multiple loss terms obtained.

    ``` py
    solver.train()
    ```

    !!! info "Impact Description"

        Individual multi-task learning methods (such as weight based method) may change the calculation method of the loss function during the **training process**, but are limited to affecting the training process, and the loss calculation method of the model **evaluation process** remains unchanged.

### 2.6 Model Averaging

Model averaging is a low-cost model ensemble method. The main principle is to perform weighted averaging of multiple model weight snapshots during the training process. This "average model" may have better generalization than a model trained in a single epoch.

PaddleScience has built-in two model averaging methods: [Stochastic weight averaging(SWA)](./api/utils/ema.md#ppsci.utils.ema.StochasticWeightAverage) and [Exponential moving average(EMA)](./api/utils/ema.md#ppsci.utils.ema.ExponentialMovingAverage). If the `cfg` parameter is passed for `Solver` construction in the case code, you can specify several necessary parameters related to `TRAIN.swa` or `TRAIN.ema` after the training command, and then execute it.

=== "EMA"

    ``` sh
    python example.py TRAIN.epochs=100 \  # (1)
       TRAIN.ema.use_ema=True \  # (2)
       TRAIN.ema.decay=0.99 \  # (3)
       TRAIN.ema.avg_freq=1  # (4)
    ```

    1. Assuming training rounds is 100
    2. Enable EMA function
    3. Set exponential average decay coefficient to 0.99
    4. Set average interval to 1 epoch

=== "SWA"

    ``` sh
    python example.py TRAIN.epochs=100 \  # (1)
       TRAIN.swa.use_swa=True \  # (2)
       TRAIN.swa.avg_freq=1 \  # (3)
       TRAIN.swa.avg_range=[75,100]  # (4)
    ```

    1. Assuming training rounds is 100
    2. Enable SWA function
    3. Set average interval to 1 epoch
    4. Set the start and end epoch of averaging to 75 to 100

### 2.7 Callback Function

During the training of deep learning models, it is very useful to execute custom logic at specific times. PaddleScience's `Solver` class provides a relatively flexible mechanism allowing users to register and call callback functions at **different stages of training**.

Specifically, we provide the following four interfaces for registering callback functions:

``` py
Solver.register_callback_on_epoch_begin # Called at the beginning of each epoch
Solver.register_callback_on_epoch_end # Called at the end of each epoch
Solver.register_callback_on_iter_begin # Called at the beginning of each iteration
Solver.register_callback_on_iter_end # Called at the end of each iteration
```

Their calling timing in the training process is shown in the following example:

``` py hl_lines="3 6 8 10"
for epoch_id in range(1, num_epochs + 1):
    # train one epoch...
    _invoke_callbacks_on_epoch_begin() # Automatically call callback functions registered via register_callback_on_epoch_begin in registration order here

    for iter_id in range(1, num_iters + 1):
        _invoke_callbacks_on_iter_begin() # Automatically call callback functions registered via register_callback_on_iter_begin in registration order here
        # train one iteration...
        _invoke_callbacks_on_iter_end() # Automatically call callback functions registered via register_callback_on_iter_end in registration order here

    _invoke_callbacks_on_epoch_end() # Automatically call callback functions registered via register_callback_on_epoch_end in registration order here
```

Taking `examples/fsi/viv.py` as an example, assuming we want to print the learnable parameters `k1`, `k2` in the equation every 100 epochs during training, we can add a callback function according to the following example code:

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


## 3. Performance Analysis

=== "Nsight"

    Nsight is a development tool suite provided by NVIDIA for developers, providing in-depth tracking, debugging, evaluation and analysis to optimize complex computing applications across NVIDIA GPU and CPU. Detailed documentation can be found in: [Nsight Systems Document](https://docs.nvidia.com/nsight-systems/index.html)

    PaddleScience initially supports using Nsight for performance analysis. Taking Linux development environment + laplace2d case as an example, follow the steps below to use the nsight tool to generate a performance analysis report and view the analysis results.

    1. Install nsight-system

        Download linux nsight-system software on the development machine: nsight-systems/2023.4.1, and add nsight to the environment variable `PATH`:

        Execute: `PATH=/path/to/nsight-systems/2023.4.1/bin:$PATH`, and install the **same version** of nsight-system software on the windows machine.

    2. Run the program with the nsys command to generate a performance analysis file

        ``` sh
        {==NVTX=1 nsys profile -t cuda,nvtx --stats=true -o==} {++laplace2d++} python laplace2d.py
        ```

    3. View Analysis Results

        After the program ends, performance analysis data will be printed in the terminal (as shown below), and two files `{++laplace2d++}.nsys-rep` and `{++laplace2d++}.sqlite` will be generated at the relative file path specified by the `-o` parameter above.

        Use NVIDIA Nsight Systems software on windows to open `laplace2d.nsys-rep` to view performance analysis data on a graphical interface.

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

        ???+ example "Terminal Demo: Nsight Systems Performance Analysis"

            <div class="asciinema-cast" data-cast="nsys_profile.cast" data-poster="npt:0:11"></div>

=== "Paddle Profiler"

    1. Set `PROFILER=1` and run the program

        ``` sh
        PROFILER=1 python train.py
        ```

    2. Locate the exported trace file

        Solver records the Python stages, C++ operators, and CUDA kernels of steps 3-7 (five steps) in the first epoch. The trace file is written to `<output_dir>/profiler_log/*_time_*.paddle_trace.json`.

    3. View Analysis Results

        Open the trace file with Perfetto: go to <https://ui.perfetto.dev/>, click Open trace file and select the exported `.paddle_trace.json` file.

    ???+ example "Terminal Demo: Paddle Profiler Performance Analysis"

        <div class="asciinema-cast" data-cast="paddle_profiler.cast" data-poster="npt:0:12"></div>
