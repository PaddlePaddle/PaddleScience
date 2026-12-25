<!-- --8<-- [start:status] -->
<div align="center" markdown="1">

<a href="https://github.com/PaddlePaddle/PaddleScience"><img class="off-glb" src="https://paddle-org.bj.bcebos.com/paddlescience/docs/paddlescience_logo.svg" alt="PaddleScience" width="460"></a>

*基于 [PaddlePaddle](https://www.paddlepaddle.org.cn/) 开发*

[![PyPI Version](https://img.shields.io/pypi/v/paddlesci?style=flat-square)](https://pypi.org/project/paddlesci/)
[![Python Version](https://img.shields.io/pypi/pyversions/paddlesci?style=flat-square)](https://pypi.org/project/paddlesci/)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue?style=flat-square)](https://paddlepaddle.github.io/PaddleScience/zh/latest/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json&style=flat-square)](https://github.com/astral-sh/uv)
[![Code Style: Black](https://img.shields.io/badge/code_style-black-000000?style=flat-square)](https://github.com/psf/black)
[![Hydra](https://img.shields.io/badge/config-hydra-89b8cd?style=flat-square)](https://hydra.cc/)
[![License](https://img.shields.io/github/license/PaddlePaddle/PaddleScience?style=flat-square)](https://github.com/PaddlePaddle/PaddleScience/blob/develop/LICENSE)

</div>
<!-- --8<-- [end:status] -->

<p align="center">
  <a href="./README_en.md">English</a> ·
  <a href="https://paddlepaddle.github.io/PaddleScience/zh/latest/">使用文档</a> ·
  <a href="https://paddlepaddle.github.io/PaddleScience/zh/latest/install_setup/">安装指南</a> ·
  <a href="https://paddlepaddle.github.io/PaddleScience/zh/latest/quickstart/">快速开始</a> ·
  <a href="#最近更新">最近更新</a> ·
  <a href="#案例列表">案例列表</a> ·
  <a href="https://github.com/PaddlePaddle/PaddleScience/issues/new/choose">问题反馈</a>
</p>

<!-- --8<-- [start:announcement] -->
<!-- --8<-- [end:announcement] -->

## 简介

<!-- --8<-- [start:description] -->
PaddleScience 是基于 [PaddlePaddle](https://www.paddlepaddle.org.cn/) 的科学计算深度学习套件。PaddleScience 结合神经网络与高阶自动微分，面向数学、技术科学、材料科学、地球科学与化学科学。PaddleScience 统一支持物理机理驱动、数据驱动与数理融合，提供模块化 API 与完整文档。
<!-- --8<-- [end:description] -->

## 核心特性

<!-- --8<-- [start:feature] -->
- **多范式求解**：统一支持物理机理驱动、数据驱动与数理融合，覆盖五大领域 90+ 案例。
- **训练加速**：一行配置开启 [编译加速](https://paddlepaddle.github.io/PaddleScience/zh/latest/user_guide/#__tabbed_15_2)、[jet 前向微分](https://paddlepaddle.github.io/PaddleScience/zh/latest/user_guide/#__tabbed_15_3) 或 [CUDA Graph](https://paddlepaddle.github.io/PaddleScience/zh/latest/user_guide/#__tabbed_15_4)（[实验性](https://paddlepaddle.github.io/PaddleScience/zh/latest/user_guide/#22)），可独立组合。
- **几何与方程建模**：提供基础几何与 STL 网格采样及布尔运算，内置常见与自定义边界条件。支持用 SymPy 定义符号方程与联立方程组。
- **科研工作流**：内置 [实验源码跟踪](https://paddlepaddle.github.io/PaddleScience/zh/latest/user_guide/#__tabbed_1_2)、[并行实验启动](https://paddlepaddle.github.io/PaddleScience/zh/latest/user_guide/#__tabbed_2_2)、结构化日志与结果可视化。
- **开发与硬件支持**：提供完整类型标注（type hints）、中英文使用与开发文档及 [多硬件支持](https://paddlepaddle.github.io/PaddleScience/zh/latest/multi_device/)。
<!-- --8<-- [end:feature] -->

## 安装与快速开始

### 1. 创建 Python 3.12 环境

PaddleScience 2.0 要求 Python >= 3.11（不再支持 Python 3.10）。官方 whl 包默认仅提供 Python 3.11 / 3.12 版本，推荐使用 Python 3.12。使用 [uv](https://docs.astral.sh/uv/) 创建并激活 Python 3.12 虚拟环境：

``` shell
python3 -m pip install --user uv  # Windows PowerShell: py -m pip install --user uv
uv venv --python 3.12 .venv
source .venv/bin/activate         # Windows PowerShell: .venv\Scripts\Activate.ps1
```

### 2. 安装 PaddlePaddle

<!-- --8<-- [start:paddle_install] -->
访问 [PaddlePaddle 安装页面](https://www.paddlepaddle.org.cn/install/quick?docurl=/documentation/docs/zh/develop/install/pip/linux-pip.html)，按环境安装 PaddlePaddle。推荐安装 **3.0 及以上稳定版或最新 develop 开发版**。

安装后运行以下命令验证：

``` shell
python -c "import paddle; paddle.utils.run_check()"
```

如果终端输出 `PaddlePaddle is installed successfully! Let's start deep learning with PaddlePaddle now.`，说明安装成功。
<!-- --8<-- [end:paddle_install] -->

### 3. 安装 PaddleScience

任选以下一种方式安装基础功能：

<details open>
<summary><b>方式一：Git 源码安装（推荐）</b></summary>

<!-- --8<-- [start:git_install] -->
``` shell
git clone -b develop https://github.com/PaddlePaddle/PaddleScience.git
# 如果 GitHub 访问较慢，使用 Gitee 镜像
# git clone -b develop https://gitee.com/paddlepaddle/PaddleScience.git

cd PaddleScience
uv pip install -e . --default-index https://pypi.tuna.tsinghua.edu.cn/simple
```
<!-- --8<-- [end:git_install] -->

</details>

<details>
<summary><b>方式二：PyPI 安装（uv）</b></summary>

<!-- --8<-- [start:pip_install] -->
``` shell
# 稳定版
uv pip install -U paddlesci --default-index https://pypi.tuna.tsinghua.edu.cn/simple
# 每日构建版（nightly build）
# uv pip install https://paddle-qa.bj.bcebos.com/PaddleScience/whl/latest/dist/paddlesci-0.0.0-py3-none-any.whl --default-index https://pypi.tuna.tsinghua.edu.cn/simple
```
<!-- --8<-- [end:pip_install] -->

</details>

<details>
<summary><b>方式三：配置 PYTHONPATH 并安装依赖</b></summary>

如果上述方式不可用，将仓库路径加入当前终端的 `PYTHONPATH`，再安装依赖。新开终端后，重新设置 `PYTHONPATH`：

``` shell
cd PaddleScience
export PYTHONPATH=$PYTHONPATH:$PWD          # Linux / macOS
# $env:PYTHONPATH="$env:PYTHONPATH;$PWD"    # Windows PowerShell
uv pip install -r requirements.txt --default-index https://pypi.tuna.tsinghua.edu.cn/simple
```

</details>

### 4. 验证安装与运行示例

``` shell
# 验证基础功能
python -c "import ppsci; ppsci.run_check()"

# 运行快速开始示例（需源码目录）
python examples/quick_start/case1.py
```

- 查看 [快速开始](https://paddlepaddle.github.io/PaddleScience/zh/latest/quickstart/)，学习基础工作流。
- 如需 Docker 镜像、复杂几何（`*.stl`、`*.mesh`、`*.obj`）或可选第三方库，查看 [安装指南](https://paddlepaddle.github.io/PaddleScience/zh/latest/install_setup/)。

## 最近更新

<!-- --8<-- [start:update] -->
- **训练加速（实验性）**：`Solver` 新增 [编译加速](https://paddlepaddle.github.io/PaddleScience/zh/latest/user_guide/#__tabbed_15_2)（`cinn=True`）、[jet 前向微分](https://paddlepaddle.github.io/PaddleScience/zh/latest/user_guide/#__tabbed_15_3)（`jet=True`）与 [CUDA Graph](https://paddlepaddle.github.io/PaddleScience/zh/latest/user_guide/#__tabbed_15_4)（`cuda_graph=True`）。在 SPINN 案例上，单步训练相对动态图最高提速 **33.1 倍**（Klein-Gordon 4D）。Helmholtz3D 单步提速 **32.4 倍**。
- **前沿科学计算案例**：新增 [Aurora](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/aurora/)、[ClimaX](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/climax/)、[KMCast](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/kmcast/)、[Transolver](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/transolver/)、[MeteoFormer](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/meteoformer/)、[ClimateFormer](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/climateformer/)、[Preformer](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/preformer/)、[UTAE](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/UTAE/)、[xrdmatch](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/xrdmatch/)、[CNN_UTS](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/CNN_UTS/)、[TADF](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/tadf/) 等。
- **文档升级**：新增完整英文文档，支持配合 [DeepWiki](https://deepwiki.com/PaddlePaddle/PaddleScience) 阅读源码。
- **多硬件支持**：PaddleScience 完成 [沐曦 MetaX](https://www.metax-tech.com/) 与 [太初元碁 Tecorigin](http://www.tecorigin.com/cn/index.html) 第一阶段适配，详见 [多硬件支持](https://paddlepaddle.github.io/PaddleScience/zh/latest/multi_device/)。
<!-- --8<-- [end:update] -->

## 案例列表

下表汇总五大科学领域 90+ 案例。如需详细教程，查看 [经典案例文档](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/allen_cahn/)。

<details>
<summary><b>数学</b></summary>

<!-- --8<-- [start:cases_math] -->

| 问题类型 | 案例名称 | 优化算法 | 模型类型 | 训练方式 | 数据集 | 参考资料 |
|-----|---------|-----|---------|----|---------|---------|
| 亥姆霍兹方程 | [SPINN(Helmholtz3D)](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/spinn/) | 机理驱动 | SPINN | 无监督学习 | - | [Paper](https://arxiv.org/pdf/2306.15969) |
| 相场方程 | [Allen-Cahn](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/allen_cahn/) | 机理驱动 | MLP | 无监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/AllenCahn/allen_cahn.mat) | [Paper](https://arxiv.org/pdf/2402.00326) |
| 微分方程 | [拉普拉斯方程](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/laplace2d/) | 机理驱动 | MLP | 无监督学习 | -        | - |
| 微分方程 | [伯格斯方程](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/deephpms/) | 机理驱动 | MLP | 无监督学习 | [Data](https://github.com/maziarraissi/DeepHPMs/tree/master/Data) | [Paper](https://arxiv.org/pdf/1801.06637.pdf) |
| 微分方程 | [非线性偏微分方程](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/pirbn/) | 机理驱动 | PIRBN | 无监督学习 | - | [Paper](https://arxiv.org/abs/2304.06234) |
| 微分方程 | [洛伦兹方程](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/lorenz/) | 数据驱动 | Transformer-Physx | 监督学习 | [Data](https://github.com/zabaras/transformer-physx) | [Paper](https://arxiv.org/abs/2010.03957) |
| 微分方程 | [若斯叻方程](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/rossler/) | 数据驱动 | Transformer-Physx | 监督学习 | [Data](https://github.com/zabaras/transformer-physx) | [Paper](https://arxiv.org/abs/2010.03957) |
| 算子学习 | [DeepONet](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/deeponet/) | 数据驱动 | MLP | 监督学习 | [Data](https://deepxde.readthedocs.io/en/latest/demos/operator/antiderivative_unaligned.html) | [Paper](https://export.arxiv.org/pdf/1910.03193.pdf) |
| 微分方程 | [梯度增强的物理知识融合 PDE 求解](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/gpinn/) | 机理驱动 | gPINN | 无监督学习 | - |  [Paper](https://doi.org/10.1016/j.cma.2022.114823) |
| 积分方程 | [沃尔泰拉积分方程](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/volterra_ide/) | 机理驱动 | MLP | 无监督学习 | - | [Project](https://github.com/lululxvi/deepxde/blob/master/examples/pinn_forward/Volterra_IDE.py) |
| 微分方程 | [分数阶微分方程](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/fpde/fractional_poisson_2d.py) | 机理驱动 | MLP | 无监督学习 | - | - |
| 光孤子 | [Optical soliton](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/nlsmb/) | 机理驱动 | MLP | 无监督学习 | - | [Paper](https://doi.org/10.1007/s11071-023-08824-w)|
| 光纤怪波 | [Optical rogue wave](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/nlsmb/) | 机理驱动 | MLP | 无监督学习 | - | [Paper](https://doi.org/10.1007/s11071-023-08824-w)|
| 域分解 | [XPINN](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/xpinns/) | 机理驱动 | MLP | 无监督学习 | - | [Paper](https://doi.org/10.4208/cicp.OA-2020-0164)|
| 布鲁塞尔扩散系统 | [3D-Brusselator](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/brusselator3d/) | 数据驱动 | LNO | 监督学习 | - | [Paper](https://arxiv.org/abs/2303.10528)|
| 符号回归 | [Transformer4SR](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/transformer4sr/) | 数据驱动 | Transformer | 监督学习 | - | [Paper](https://arxiv.org/abs/2312.04070)|
| 算子学习 | [隐空间神经算子LNO](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/latent_no/) | 数据驱动 | Transformer | 监督学习 | - | [Paper](https://arxiv.org/abs/2406.03923)|
| 算子学习 | [NeuralOperator](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/neuraloperator/) | 数据驱动 | TFNO / UNO / SFNO | 监督学习 | [Darcy Train](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/darcy_flow/darcy_train_16.npy)<br>[Darcy Test 16](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/darcy_flow/darcy_test_16.npy)<br>[Darcy Test 32](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/darcy_flow/darcy_test_32.npy)<br>[SWE Train](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/SWE_data/train_SWE_32x64.npy)<br>[SWE Test 32](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/SWE_data/test_SWE_32x64.npy)<br>[SWE Test 64](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/SWE_data/test_SWE_64x128.npy) | [Paper](https://arxiv.org/abs/2010.08895) |
| 生成模型 | [图像生成中的梯度惩罚应用](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/wgan_gp/) | 数据驱动 | WGAN GP | 监督学习 | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz)<br>[MNIST](http://www.iro.umontreal.ca/~lisa/deep/data/mnist/mnist.pkl.gz) | [Paper](https://arxiv.org/abs/1704.00028) |

<!-- --8<-- [end:cases_math] -->

</details>

<details>
<summary><b>技术科学</b></summary>

<!-- --8<-- [start:cases_engineering] -->

| 问题类型 | 案例名称 | 优化算法 | 模型类型 | 训练方式 | 数据集 | 参考资料 |
|-----|---------|-----|---------|----|---------|---------|
| 汽车表面阻力预测 | [Transolver](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/transolver/) | 数据驱动 | Transolver | 监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlecfd/datasets/pptransformer/mlcfd_data.zip) | [Paper](https://arxiv.org/abs/2402.02366) |
| 汽车表面阻力预测 | [DrivAerNet](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/drivaernet/) | 数据驱动 | RegDGCNN | 监督学习 | [Data](https://dataset.bj.bcebos.com/PaddleScience/DNNFluid-Car/DrivAer%2B%2B/data.tar) | [Paper](https://www.researchgate.net/publication/378937154_DrivAerNet_A_Parametric_Car_Dataset_for_Data-Driven_Aerodynamic_Design_and_Graph-Based_Drag_Prediction) |
| 汽车表面阻力预测 | [DrivAerNet++](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/drivaernetplusplus/) | 数据驱动 | RegPointNet | 监督学习 | [Data](https://dataset.bj.bcebos.com/PaddleScience/DNNFluid-Car/DrivAer%2B%2B/DrivAer%2B%2B_Points.tar)<br>[Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OYU2FG) | [Project](https://github.com/Mohamedelrefaie/DrivAerNet/tree/main/DeepSurrogates) |
| 一维线性对流问题 | [1D 线性对流](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/adv_cvit/) | 数据驱动 | ViT | 监督学习 | [Data](https://github.com/Zhengyu-Huang/Operator-Learning/tree/main/data) | [Paper](https://arxiv.org/abs/2405.13998) |
| 非定常不可压流体 | [2D 方腔浮力驱动流](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/ns_cvit/) | 数据驱动 | ViT | 监督学习 | [Data](https://huggingface.co/datasets/pdearena/NavierStokes-2D) | [Paper](https://arxiv.org/abs/2405.13998) |
| 定常不可压流体 | [Re3200 2D 定常方腔流](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/ldc2d_steady/) | 机理驱动 | MLP | 无监督学习 | - |  |
| 定常不可压流体 | [2D 达西流](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/darcy2d/) | 机理驱动 | MLP | 无监督学习 | - |   |
| 定常不可压流体 | [2D 管道流](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/labelfree_DNN_surrogate/) | 机理驱动 | MLP | 无监督学习 | - | [Paper](https://arxiv.org/abs/1906.02382) |
| 定常不可压流体 | [3D 颅内动脉瘤](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/aneurysm/) | 机理驱动 | MLP | 无监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/aneurysm/aneurysm_dataset.tar) | [Project](https://docs.nvidia.com/deeplearning/modulus/modulus-v2209/user_guide/intermediate/adding_stl_files.html)|
| 定常不可压流体 | [任意 2D 几何体绕流](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/deepcfd/) | 数据驱动 | DeepCFD | 监督学习 | - | [Paper](https://arxiv.org/abs/2004.08826)|
| 非定常不可压流体 | [2D 非定常方腔流](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/ldc2d_unsteady/) | 机理驱动 | MLP | 无监督学习 | - | -|
| 非定常不可压流体 | [Re100 2D 圆柱绕流](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/cylinder2d_unsteady/) | 机理驱动 | MLP | 半监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/cylinder2d_unsteady_Re100/cylinder2d_unsteady_Re100_dataset.tar) | - |
| 非定常不可压流体 | [Re100~750 2D 圆柱绕流](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/cylinder2d_unsteady_transformer_physx/) | 数据驱动 | Transformer-Physx | 监督学习 | [Data](https://github.com/zabaras/transformer-physx) | [Paper](https://arxiv.org/abs/2010.03957)|
| 不可压流体 | [NSFNets](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/nsfnet/) | 机理驱动 | MLP | 无监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/NSFNet/cylinder_nektar_wake.mat) | [Paper](https://arxiv.org/abs/2003.06496) |
| 非定常不可压流体 | [NSFNet4](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/nsfnet4/) | 机理驱动 | MLP | 无监督学习 | [JHTDB](https://paddle-org.bj.bcebos.com/paddlescience/datasets/NSFNet/NSF4_data.zip) | [Paper](https://arxiv.org/abs/2003.06496) |
| 时空偏微分方程 | [PhyCRNet](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/phycrnet/) | 机理驱动 | PhyCRNet | 无监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyCRNet/burgers_1501x2x128x128.mat) | [Paper](https://arxiv.org/abs/2106.14103) |
| 可压缩流体 | [2D 空气激波](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/shock_wave/) | 机理驱动 | PINN-WE | 无监督学习 | - | [Paper](https://arxiv.org/abs/2206.03864)|
| 飞行器设计 | [MeshGraphNets](https://aistudio.baidu.com/projectdetail/5322713) | 数据驱动 | GNN | 监督学习 | [Data](https://aistudio.baidu.com/datasetdetail/184320) | [Paper](https://arxiv.org/abs/2010.03409)|
| 飞行器设计 | [火箭发动机真空羽流](https://aistudio.baidu.com/projectdetail/4486133) | 数据驱动 | CNN | 监督学习 | [Data](https://aistudio.baidu.com/datasetdetail/167250) | - |
| 飞行器设计 | [Deep-Flow-Prediction](https://aistudio.baidu.com/projectdetail/5671596) | 数据驱动 | TurbNetG | 监督学习 | [Data](https://aistudio.baidu.com/datasetdetail/197778) | [Paper](https://arxiv.org/abs/1810.08217) |
| 通用流场模拟 | [气动外形设计](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/amgnet/) | 数据驱动 | AMGNet | 监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/AMGNet/data.zip) | [Paper](https://doi.org/10.1080/09540091.2022.2131737) |
| 流固耦合 | [涡激振动](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/viv/) | 机理驱动 | MLP | 半监督学习 | [Data](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/fsi/VIV_Training_Neta100.mat) | - |
| 多相流 | [气液两相流](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/bubble/) | 机理驱动 | BubbleNet | 半监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/BubbleNet/bubble.mat) | [Paper](https://pubs.aip.org/aip/adv/article/12/3/035153/2819394/Predicting-micro-bubble-dynamics-with-semi-physics)|
| 多相流 | [twophasePINN](https://aistudio.baidu.com/projectdetail/5379212) | 机理驱动 | MLP | 无监督学习 | - | [Paper](https://doi.org/10.1016/j.mlwa.2021.100029)|
| 流场高分辨率重构 | [2D 湍流流场重构](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/tempoGAN/) | 数据驱动 | tempoGAN | 监督学习 | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_train.mat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_valid.mat) | [Paper](https://dl.acm.org/doi/10.1145/3197517.3201304)|
| 流场高分辨率重构 | [2D 湍流流场重构](https://aistudio.baidu.com/projectdetail/4493261?contributionType=1) | 数据驱动 | cycleGAN | 监督学习 | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_train.mat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_valid.mat) | [Paper](https://arxiv.org/abs/2007.15324)|
| 流场高分辨率重构 | [基于Voronoi嵌入辅助深度学习的稀疏传感器全局场重建](https://aistudio.baidu.com/projectdetail/5807904) | 数据驱动 | CNN | 监督学习 | [Data1](https://drive.google.com/drive/folders/1K7upSyHAIVtsyNAqe6P8TY1nS5WpxJ2c)<br>[Data2](https://drive.google.com/drive/folders/1pVW4epkeHkT2WHZB7Dym5IURcfOP4cXu)<br>[Data3](https://drive.google.com/drive/folders/1xIY_jIu-hNcRY-TTf4oYX1Xg4_fx8ZvD) | [Paper](https://doi.org/10.1038/s42256-021-00402-2) |
| 流场预测 | [Catheter](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/catheter/) | 数据驱动 | FNO | 监督学习 | [Data](https://aistudio.baidu.com/datasetdetail/291940) | [Paper](https://www.science.org/doi/pdf/10.1126/sciadv.adj1741) |
| 流场预测 | [FunDiff](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/fundiff/) | 数据驱动 | FAE + DiT | 监督学习 | [Data](https://drive.google.com/drive/folders/1GX5uG_3R-yfuP9nMIk0v7ChuEytYwYPW?usp=drive_link) | [Paper](https://arxiv.org/abs/2506.07902v1) |
| 求解器耦合 | [CFD-GCN](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/cfdgcn/) | 数据驱动 | GCN | 监督学习 | [Data](https://aistudio.baidu.com/aistudio/datasetdetail/184778)<br>[Mesh](https://paddle-org.bj.bcebos.com/paddlescience/datasets/CFDGCN/meshes.tar) | [Paper](https://arxiv.org/abs/2007.04439)|
| 受力分析 | [1D 欧拉梁变形](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/euler_beam/) | 机理驱动 | MLP | 无监督学习 | - | - |
| 受力分析 | [2D 平板变形](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/biharmonic2d/) | 机理驱动 | MLP | 无监督学习 | - | [Paper](https://arxiv.org/abs/2108.07243) |
| 受力分析 | [3D 连接件变形](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/bracket/) | 机理驱动 | MLP | 无监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/bracket/bracket_dataset.tar) | [Tutorial](https://docs.nvidia.com/deeplearning/modulus/modulus-v2209/user_guide/foundational/linear_elasticity.html) |
| 受力分析 | [结构震动模拟](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/phylstm/) | 机理驱动 | PhyLSTM | 监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyLSTM/data_boucwen.mat) | [Paper](https://arxiv.org/abs/2002.10253) |
| 受力分析 | [2D 弹塑性结构](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/epnn/) | 机理驱动 | EPNN | 无监督学习 | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/epnn/dstate-16-plas.dat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/epnn/dstress-16-plas.dat) | [Paper](https://arxiv.org/abs/2204.12088) |
| 受力分析和逆问题 | [3D 汽车控制臂变形](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/control_arm/) | 机理驱动 | MLP | 无监督学习 | - | - |
| 受力分析和逆问题 | [3D 心脏仿真](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/heart/) | 数理融合 | PINN | 监督学习 | - | - |
| 拓扑优化 | [2D 拓扑优化](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/topopt/) | 数据驱动 | TopOptNN | 监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/topopt/top_dataset.h5) | [Paper](https://arxiv.org/pdf/1709.09578) |
| 拓扑优化 | [2/3D 拓扑优化](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/ntopo/) | 机理驱动 | DenseSIRENModel | 无监督学习 | - | [Paper](https://arxiv.org/abs/2102.10782) |
| 热仿真 | [1D 换热器热仿真](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/heat_exchanger/) | 机理驱动 | PI-DeepONet | 无监督学习 | - | - |
| 热仿真 | [2D 热仿真](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/heat_pinn/) | 机理驱动 | PINN | 无监督学习 | - | [Paper](https://arxiv.org/abs/1711.10561)|
| 热仿真 | [2D 芯片热仿真](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/chip_heat/) | 机理驱动 | PI-DeepONet | 无监督学习 | - | [Paper](https://doi.org/10.1063/5.0194245)|
| 热仿真 | [PhyGeoNet](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/phygeonet/) | 机理驱动 | USCNN | 无监督学习 | [Heat](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyGeoNet/heat_equation.npz)<br>[Heat BC](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyGeoNet/heat_equation_bc.npz)<br>[Heat BC Test](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyGeoNet/heat_equation_bc_test.npz) | [Paper](https://www.sciencedirect.com/science/article/pii/S0021999120308536?via%3Dihub) |

<!-- --8<-- [end:cases_engineering] -->

</details>

<details>
<summary><b>材料科学</b></summary>

<!-- --8<-- [start:cases_materials] -->

| 问题类型 | 案例名称 | 优化算法 | 模型类型 | 训练方式 | 数据集 | 参考资料 |
|-----|---------|-----|---------|----|---------|---------|
| 材料设计 | [散射板设计(反问题)](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/hpinns/) | 机理驱动 | MLP | 无监督学习 | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/hPINNs/hpinns_holo_train.mat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/hPINNs/hpinns_holo_valid.mat) | [Paper](https://arxiv.org/pdf/2102.04626.pdf) |
| 晶体材料属性预测 | [CGCNN](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/cgcnn/) | 数据驱动 | GNN | 监督学习 | [MP](https://next-gen.materialsproject.org/) / [Perovskite](https://cmr.fysik.dtu.dk/cubic_perovskites/cubic_perovskites.html) / [C2DB](https://cmr.fysik.dtu.dk/c2db/c2db.html) / [test](https://paddle-org.bj.bcebos.com/paddlescience/datasets/cgcnn/cgcnn-test.zip) | [Paper](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.120.145301) |
| 二维材料生成与数据库 | [ML2DDB](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/ml2ddb/) | 数据驱动 | GNN/Diffusion | 监督学习 | Coming Soon | [Paper](https://arxiv.org/pdf/2507.00584) |
| 太阳能电池性能预测 | [钙钛矿太阳能电池性能预测 (psc_NN)](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/perovskite_solar_cells_nn/) | 数据驱动 | MLP | 监督学习 | [PDP](https://paddle-org.bj.bcebos.com/paddlescience/datasets/psc/data.zip) | [Paper](https://onlinelibrary.wiley.com/doi/10.1002/apxr.202400060) |
| 电池材料性能预测 | [锂离子电池电极材料性能预测 (Battery_LI)](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/MLP_LI/) | 数据驱动 | MLP | 监督学习 | [Train / Val](<https://paddle-org.bj.bcebos.com/paddlescience/docs/MP_data_down_loading(train+validate).csv>)<br>[Full Data](<https://paddle-org.bj.bcebos.com/paddlescience/docs/MP_data_down_loading(train+validate+test).csv>) | [Paper](https://doi.org/10.1016/j.gee.2022.10.002) |
| 材料分类 | [XRDMatch](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/xrdmatch/) | 数据驱动 | VGG | 半监督学习 | [Labeled](https://paddle-org.bj.bcebos.com/paddlescience/datasets/xrdmatch/lbs.csv)<br>[Unlabeled](https://paddle-org.bj.bcebos.com/paddlescience/datasets/xrdmatch/ulbs.csv) | [Paper](https://pubs.rsc.org/en/content/articlelanding/2024/ee/d4ee02970d) |
| 复合材料强度预测 | [复合材料极限抗拉强度预测 (CNN_UTS)](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/CNN_UTS/) | 数据驱动 | ResNet-18 | 监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/CNN_UTS/Dataset.zip) | [Paper](https://pubs.acs.org/doi/10.1021/acsmaterialslett.4c02424) |

<!-- --8<-- [end:cases_materials] -->

</details>

<details>
<summary><b>地球科学</b></summary>

<!-- --8<-- [start:cases_earth] -->

| 问题类型 | 案例名称 | 优化算法 | 模型类型 | 训练方式 | 数据集 | 参考资料 |
|-----|---------|-----|---------|----|---------|---------|
| 气象降尺度 | [KMCast](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/kmcast/) | 数据驱动 | Diffusion | 监督学习 | [GFS](https://rda.ucar.edu/datasets/d084006/) | - |
| 天气预报 | [Extformer-MoE 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/extformer_moe/) | 数据驱动 | Transformer | 监督学习 | [enso](https://tianchi.aliyun.com/dataset/98942) | - |
| 天气预报 | [FourCastNet 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/fourcastnet/) | 数据驱动 | AFNO | 监督学习 | [ERA5](https://app.globus.org/file-manager?origin_id=945b3c9e-0f8c-11ed-8daf-9f359c660fbd&origin_path=%2F~%2Fdata%2F) | [Paper](https://arxiv.org/pdf/2202.11214.pdf) |
| 天气预报 | [NowCastNet 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/nowcastnet/) | 数据驱动 | GAN | 监督学习 | [MRMS](https://paddle-org.bj.bcebos.com/paddlescience/datasets/nowcastnet/mrms.tar) | [Paper](https://www.nature.com/articles/s41586-023-06184-4) |
| 天气预报 | [GraphCast 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/graphcast/) | 数据驱动 | GNN | 监督学习 | - | [Paper](https://arxiv.org/abs/2212.12794) |
| 天气预报 | [GenCast 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/gencast/) | 数据驱动 | Diffusion+Graph transformer | 监督学习 | [Gencast](https://console.cloud.google.com/storage/browser/dm_graphcast) | [Paper](https://arxiv.org/abs/2312.15796) |
| 天气预报 | [Fuxi 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/fuxi/) | 数据驱动 | Transformer | 监督学习 | - | [Paper](https://arxiv.org/abs/2306.12873) |
| 天气预报 | [FengWu 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/fengwu/) | 数据驱动 | Transformer | 监督学习 | - | [Paper](https://arxiv.org/pdf/2304.02948) |
| 天气预报 | [Pangu-Weather 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/pangu_weather/) | 数据驱动 | Transformer | 监督学习 | - | [Paper](https://arxiv.org/pdf/2211.02556) |
| 大气污染物 | [UNet 污染物扩散](https://aistudio.baidu.com/projectdetail/5663515?channel=0&channelType=0&sUid=438690&shared=1&ts=1698221963752) | 数据驱动 | UNet | 监督学习 | [Data](https://aistudio.baidu.com/datasetdetail/198102) | - |
| 大气污染物 | [STAFNet 污染物浓度预测](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/stafnet/) | 数据驱动 | STAFNet | 监督学习 | [Data](https://quotsoft.net/air) | [Paper](https://link.springer.com/chapter/10.1007/978-3-031-78186-5_22) |
| 天气预报 | [DGMR 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/dgmr/) | 数据驱动 | GAN | 监督学习 | [UK dataset](https://huggingface.co/datasets/openclimatefix/nimrod-uk-1km) | [Paper](https://arxiv.org/pdf/2104.00954.pdf) |
| 地震波形反演 | [VelocityGAN 地震波形反演](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/velocity_gan/) | 数据驱动 | VelocityGAN | 监督学习 | [OpenFWI](https://openfwi-lanl.github.io/docs/data.html#vel) | [Paper](https://arxiv.org/abs/1809.10262v6) |
| 遥感图像分割 | [UNetFormer 遥感图像分割](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/unetformer/) | 数据驱动 | UNetFormer | 监督学习 | [Vaihingen](https://paperswithcode.com/dataset/isprs-vaihingen) | [Paper](https://github.com/WangLibo1995/GeoSeg) |
| 交通预测 | [TGCN 交通流量预测](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/tgcn/) | 数据驱动 | GCN & CNN | 监督学习 | [PEMSD4 & PEMSD8](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tgcn/tgcn_data.zip) | - |
| 天气预报 | [Meteoformer 多气象要素预测](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/meteoformer/) | 数据驱动 | Transformer | 监督学习 | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download) | - |
| 天气预报 | [Preformer 短时降水预测](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/preformer/) | 数据驱动 | Transformer | 监督学习 | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download) | [Paper](https://ieeexplore.ieee.org/document/10288072) |
| 天气预报 | [Climateformer 气候预测](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/climateformer/) | 数据驱动 | Transformer | 监督学习 | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download) | - |
| 天气预报 | [ClimaX 气候预测](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/climax/) | 数据驱动 | Transformer | 监督学习 | [ClimateBench](https://zenodo.org/record/7064308) | [Paper](https://arxiv.org/abs/2301.10343) |
| 遥感图像分割 | [UTAE 遥感时序语义/全景分割](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/UTAE/) | 数据驱动 | UTAE | 监督学习 | [PASTIS](https://zenodo.org/records/5012942) | [Paper](https://arxiv.org/abs/2107.07933) |
| 天气预报 | [Weather RF 降水临近预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/weather_rf/) | 数据驱动 | Rectified Flow | 监督学习 | [SEVIR](https://registry.opendata.aws/sevir/) | [Paper](https://arxiv.org/abs/2605.31204) |
| 天气预报 | [Aurora 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/aurora/) | 数据驱动 | Perceiver + 3D Swin | 监督学习 | [ERA5](https://weatherbench2.readthedocs.io/en/latest/data-guide.html) | [Project](https://github.com/microsoft/aurora) |
| 天气预报 | [STLDM 降水临近预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/stldm/) | 数据驱动 | Latent Diffusion | 监督学习 | [HKO-7](https://github.com/sxjscience/HKO-7#download-the-hko-7-dataset-and-use-the-iterator)<br>[Sample](https://huggingface.co/sqfoo/STLDM_official) | [Paper](https://openreview.net/forum?id=f4oJwXn3qg) |
| 天气预报 | [EarthFormer 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/earthformer/) | 数据驱动 | Cuboid Transformer | 监督学习 | [ICAR-ENSO](https://tianchi.aliyun.com/dataset/98942)<br>[SEVIR](https://nbviewer.org/github/MIT-AI-Accelerator/eie-sevir/blob/master/examples/SEVIR_Tutorial.ipynb#download) | [Paper](https://arxiv.org/abs/2207.05833) |
| 天气预报 | [Mosaic 全球概率天气预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/mosaic/) | 数据驱动 | Transformer UNet | 监督学习 | [ERA5](https://weatherbench2.readthedocs.io/en/latest/data-guide.html) | [Paper](https://arxiv.org/abs/2604.16429) |
| 天气预报 | [U-Cast 气象预报](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/ucast/) | 数据驱动 | UNet | 监督学习 | [ERA5](https://github.com/google-research/weatherbench2) | [Paper](https://arxiv.org/abs/2604.09041) |
| 大气污染物 | [IOPS 污染源识别](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/iops/) | 数据驱动 | MLP | 监督学习 | [Data](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/iops/trainData.xlsx) | - |

<!-- --8<-- [end:cases_earth] -->

</details>

<details>
<summary><b>化学科学</b></summary>

<!-- --8<-- [start:cases_chemistry] -->

| 问题类型 | 案例名称 | 优化算法 | 模型类型 | 训练方式 | 数据集 | 参考资料 |
|-----|---------|-----|---------|----|---------|---------|
| 产率预测 | [Suzuki-Miyaura 交叉偶联反应产率预测](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/smc_reac/) | 数据驱动 | MLP | 监督学习 | [data_set.xlsx](https://paddle-org.bj.bcebos.com/paddlescience/datasets/SMCReac/data_set.xlsx) | [Paper](https://doi.org/10.1126/science.aap9112) |
| 分子图生成 | [MoFlow](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/moflow/) | 数据驱动 | Flow Model | 监督学习 | [qm9/ zinc250k](https://aistudio.baidu.com/datasetdetail/282687) | [Paper](https://arxiv.org/abs/2006.10137v1) |
| 分子特性预测 | [IFM-MLP](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/ifm/) | 数据驱动 | MLP | 监督学习 | [IFM](https://github.com/junxia97/IFM) | [Paper](https://openreview.net/pdf?id=NLFqlDeuzt) |
| 分子生成 | [SyntheMol](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/synthemol/) | 数据驱动 | Chemprop + MCTS | 监督学习 | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/synthemol/Data.zip)<br>[Resources](https://paddle-org.bj.bcebos.com/paddlescience/datasets/synthemol/resources.zip) | [Paper](https://www.nature.com/articles/s42256-024-00809-7) |
| 分子特性预测 | [TADF 特性预测](https://paddlepaddle.github.io/PaddleScience/zh/latest/examples/tadf/) | 数据驱动 | MLP | 监督学习 | [Est](https://paddle-org.bj.bcebos.com/paddlescience/datasets/TADF/Est/Est.dat) / [f](https://paddle-org.bj.bcebos.com/paddlescience/datasets/TADF/f/f.dat)<br>[angle](https://paddle-org.bj.bcebos.com/paddlescience/datasets/TADF/angle/angle.dat) / [smis](https://paddle-org.bj.bcebos.com/paddlescience/datasets/TADF/smis.txt) | [Paper](https://doi.org/10.1021/acs.jpcc.3c05337) |

<!-- --8<-- [end:cases_chemistry] -->

</details>

## 生态工具

<!-- --8<-- [start:adaptation] -->
除 PaddleScience 外，PaddlePaddle 同时支持以下科学计算套件与基础库：

| 工具 | 简介 | 支持情况 |
| -- | -- | -- |
| [DeepXDE](https://github.com/lululxvi/deepxde/tree/master?tab=readme-ov-file#deepxde) | 方程求解套件 | 全量支持 |
| [DeepMD-kit](https://docs.deepmodeling.com/projects/deepmd/en/latest/index.html) | 分子动力学套件 | 部分支持 |
| [Modulus-sym](https://github.com/PaddlePaddle/modulus-sym/tree/paddle?tab=readme-ov-file#modulus-symbolic-betapaddle-backend) | AI仿真套件 | 全量支持 |
| [NVIDIA/warp](https://github.com/NVIDIA/warp) | 基于 Python 的 GPU 高性能仿真和图形库 | 全量支持 |
| [tensorly](https://github.com/tensorly/tensorly) | 张量运算库 | 全量支持 |
| [Open3D](https://github.com/PFCCLab/Open3D.git) | 三维图形库 | 全量支持 |
| [neuraloperator](https://github.com/PFCCLab/neuraloperator) | 神经算子库 | 全量支持 |
| [paddle_scatter](https://github.com/PFCCLab/paddle_scatter) | 张量稀疏聚合库 | 全量支持 |
| [paddle_cluster](https://github.com/PFCCLab/paddle_cluster) | 几何采样聚合库 | 全量支持 |
| [paddle_sparse](https://github.com/PFCCLab/paddle_sparse) | 张量稀疏计算库 | 全量支持 |
| [paddle_harmonics](https://github.com/PFCCLab/paddle_harmonics.git) | 球面谐波变换库 | 全量支持 |
| [deepali](https://github.com/PFCCLab/deepali) | 图像、点云配准库 | 全量支持 |
| [DLPACK(v0.8)](https://dmlc.github.io/dlpack/latest/index.html) | 跨框架张量内存共享协议 | 全量支持 |
<!-- --8<-- [end:adaptation] -->

## 支持与建议

<!-- --8<-- [start:support] -->
欢迎通过 [Discussions](https://github.com/PaddlePaddle/PaddleScience/discussions/new?category=general) 交流问题，或提交 [Issue](https://github.com/PaddlePaddle/PaddleScience/issues/new/choose) 反馈缺陷与需求。
<!-- --8<-- [end:support] -->

## 致谢

<!-- --8<-- [start:thanks] -->
- PaddleScience 参考了 [NVIDIA-Modulus](https://github.com/NVIDIA/modulus/tree/main)、[DeepXDE](https://github.com/lululxvi/deepxde/tree/master)、[PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP/tree/develop) 与 [PaddleClas](https://github.com/PaddlePaddle/PaddleClas/tree/develop) 的部分模块和案例设计。
<!-- --8<-- [end:thanks] -->
- 感谢社区开发者对代码与案例的贡献（完整名单见 [Contributors](https://github.com/PaddlePaddle/PaddleScience/graphs/contributors)）：
  [Asthestarsfalll](https://github.com/Asthestarsfalll)，
  [co63oc](https://github.com/co63oc)，
  [MayYouBeProsperous](https://github.com/MayYouBeProsperous)，
  [AndPuQing](https://github.com/AndPuQing)，
  [lknt](https://github.com/lknt)，
  [mrcangye](https://github.com/mrcangye)，
  [yangguohao](https://github.com/yangguohao)，
  [ooooo-create](https://github.com/ooooo-create)，
  [megemini](https://github.com/megemini)，
  [DUCH714](https://github.com/DUCH714)，
  [zlynna](https://github.com/zlynna)，
  [jjyaoao](https://github.com/jjyaoao)，
  [jiamingkong](https://github.com/jiamingkong)，
  [Liyulingyue](https://github.com/Liyulingyue)，
  [DrRyanHuang](https://github.com/DrRyanHuang)，
  [zbt78](https://github.com/zbt78)，
  [Gxinhu](https://github.com/Gxinhu)，
  [XYM](https://github.com/XYM)，
  [xusuyong](https://github.com/xusuyong)，
  [DrownFish19](https://github.com/DrownFish19)，
  [NKNaN](https://github.com/NKNaN)，
  [ruoyunbai](https://github.com/ruoyunbai)，
  [sanbuphy](https://github.com/sanbuphy)，
  [ccsuzzh](https://github.com/ccsuzzh)，
  [enkilee](https://github.com/enkilee)，
  [GreatV](https://github.com/GreatV) 等。

## 合作单位

![cooperation](./docs/images/overview/cooperation.png)

## 开源协议

<!-- --8<-- [start:license] -->
[Apache License 2.0](https://github.com/PaddlePaddle/PaddleScience/blob/develop/LICENSE)
<!-- --8<-- [end:license] -->
