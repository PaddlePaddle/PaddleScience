<!-- --8<-- [start:status] -->
<div align="center" markdown="1">

<a href="https://github.com/PaddlePaddle/PaddleScience"><img class="off-glb" src="https://paddle-org.bj.bcebos.com/paddlescience/docs/paddlescience_logo.svg" alt="PaddleScience" width="760"></a>

*Developed with [PaddlePaddle](https://www.paddlepaddle.org.cn/en)*

[![PyPI Version](https://img.shields.io/pypi/v/paddlesci?style=flat-square)](https://pypi.org/project/paddlesci/)
[![Python Version](https://img.shields.io/pypi/pyversions/paddlesci?style=flat-square)](https://pypi.org/project/paddlesci/)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue?style=flat-square)](https://paddlepaddle.github.io/PaddleScience/en/latest/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json&style=flat-square)](https://github.com/astral-sh/uv)
[![Code Style: Black](https://img.shields.io/badge/code_style-black-000000?style=flat-square)](https://github.com/psf/black)
[![Hydra](https://img.shields.io/badge/config-hydra-89b8cd?style=flat-square)](https://hydra.cc/)
[![License](https://img.shields.io/github/license/PaddlePaddle/PaddleScience?style=flat-square)](https://github.com/PaddlePaddle/PaddleScience/blob/develop/LICENSE)

</div>
<!-- --8<-- [end:status] -->

<p align="center">
  <a href="./README.md">简体中文</a> ·
  <a href="https://paddlepaddle.github.io/PaddleScience/en/latest/">Documentation</a> ·
  <a href="https://paddlepaddle.github.io/PaddleScience/en/latest/install_setup/">Installation &amp; Setup</a> ·
  <a href="https://paddlepaddle.github.io/PaddleScience/en/latest/quickstart/">Quick Start</a> ·
  <a href="#recent-updates">Recent Updates</a> ·
  <a href="#case-list">Case List</a> ·
  <a href="https://github.com/PaddlePaddle/PaddleScience/issues/new/choose">Feedback</a>
</p>

<!-- --8<-- [start:announcement] -->
<!-- --8<-- [end:announcement] -->

## Overview

<!-- --8<-- [start:description] -->
PaddleScience is a deep-learning toolkit for scientific computing built on [PaddlePaddle](https://www.paddlepaddle.org.cn/en). It combines neural networks with higher-order automatic differentiation to solve problems across mathematics, engineering science, materials science, earth sciences, and chemical sciences. It unifies physics-driven, data-driven, and hybrid solving paradigms with modular APIs and complete documentation.
<!-- --8<-- [end:description] -->

## Key Features

<!-- --8<-- [start:feature] -->
- **Unified Solving Paradigms**: Supports physics-driven, data-driven, and hybrid solving across 90+ cases in five scientific domains.
- **Training Acceleration**: Enables [graph compilation](https://paddlepaddle.github.io/PaddleScience/en/latest/user_guide/#__tabbed_15_2), [jet forward-mode differentiation](https://paddlepaddle.github.io/PaddleScience/en/latest/user_guide/#__tabbed_15_3), or [CUDA Graph](https://paddlepaddle.github.io/PaddleScience/en/latest/user_guide/#__tabbed_15_4) with one configuration line ([experimental](https://paddlepaddle.github.io/PaddleScience/en/latest/user_guide/#22-training-acceleration)); all three combine independently.
- **Geometry & Symbolic Equations**: Models primitive geometries, STL mesh sampling and Boolean operations, and standard or custom boundary conditions. Defines symbolic equations and coupled systems with SymPy.
- **Research Workflow**: Integrates [experiment source tracking](https://paddlepaddle.github.io/PaddleScience/en/latest/user_guide/#__tabbed_1_2), [parallel experiment launching](https://paddlepaddle.github.io/PaddleScience/en/latest/user_guide/#__tabbed_2_2), structured logging, and visualization output.
- **Developer & Hardware Support**: Provides full type hints, bilingual user and developer documentation, and [multi-hardware support](https://paddlepaddle.github.io/PaddleScience/en/latest/multi_device/).
<!-- --8<-- [end:feature] -->

## Installation & Quick Start

### 1. Create a Python 3.12 Environment

PaddleScience 2.0 requires Python >= 3.11 (Python 3.10 is no longer supported). Official wheels are provided for Python 3.11 and 3.12 by default, and Python 3.12 is recommended. Use [uv](https://docs.astral.sh/uv/) to create and activate a Python 3.12 virtual environment:

``` shell
python3 -m pip install --user uv  # Windows PowerShell: py -m pip install --user uv
uv venv --python 3.12 .venv
source .venv/bin/activate         # Windows PowerShell: .venv\Scripts\Activate.ps1
```

### 2. Install PaddlePaddle

<!-- --8<-- [start:paddle_install] -->
Visit the [PaddlePaddle installation page](https://www.paddlepaddle.org.cn/install/quick?docurl=/documentation/docs/en/develop/install/pip/linux-pip.html) and install **PaddlePaddle 3.0+ stable or the latest develop release**.

Run the command below to verify the installation:

``` shell
python -c "import paddle; paddle.utils.run_check()"
```

If the terminal prints `PaddlePaddle is installed successfully! Let's start deep learning with PaddlePaddle now.`, PaddlePaddle is installed.
<!-- --8<-- [end:paddle_install] -->

### 3. Install PaddleScience

Choose one of the following installation methods:

<details open>
<summary><b>Option 1: Git Source Installation (Recommended)</b></summary>

<!-- --8<-- [start:git_install] -->
``` shell
git clone -b develop https://github.com/PaddlePaddle/PaddleScience.git
# If cloning from GitHub is slow, use the Gitee mirror:
# git clone -b develop https://gitee.com/paddlepaddle/PaddleScience.git

cd PaddleScience
uv pip install -e . --default-index https://pypi.tuna.tsinghua.edu.cn/simple
```
<!-- --8<-- [end:git_install] -->

</details>

<details>
<summary><b>Option 2: PyPI Installation (uv)</b></summary>

<!-- --8<-- [start:pip_install] -->
``` shell
# release
uv pip install -U paddlesci --default-index https://pypi.tuna.tsinghua.edu.cn/simple
# nightly build
# uv pip install https://paddle-qa.bj.bcebos.com/PaddleScience/whl/latest/dist/paddlesci-0.0.0-py3-none-any.whl --default-index https://pypi.tuna.tsinghua.edu.cn/simple
```
<!-- --8<-- [end:pip_install] -->

</details>

<details>
<summary><b>Option 3: Set PYTHONPATH and Install Dependencies</b></summary>

If the options above fail, add the repository path to `PYTHONPATH` and install dependencies. Set `PYTHONPATH` again in each new terminal:

``` shell
cd PaddleScience
export PYTHONPATH=$PYTHONPATH:$PWD          # Linux / macOS
# $env:PYTHONPATH="$env:PYTHONPATH;$PWD"    # Windows PowerShell
uv pip install -r requirements.txt --default-index https://pypi.tuna.tsinghua.edu.cn/simple
```

</details>

### 4. Verify and Run an Example

``` shell
# Verify basic installation
python -c "import ppsci; ppsci.run_check()"

# Run the quick-start example (from repository root)
python examples/quick_start/case1.py
```

- Follow [Quick Start](https://paddlepaddle.github.io/PaddleScience/en/latest/quickstart/) to build your first workflow.
- See [Installation & Setup](https://paddlepaddle.github.io/PaddleScience/en/latest/install_setup/) for Docker, complex mesh geometry (`*.stl`, `*.mesh`, `*.obj`), and optional third-party libraries.

## Recent Updates

<!-- --8<-- [start:update] -->
- **Training Acceleration (Experimental)**: `Solver` adds [graph compilation](https://paddlepaddle.github.io/PaddleScience/en/latest/user_guide/#__tabbed_15_2) (`cinn=True`), [jet forward-mode differentiation](https://paddlepaddle.github.io/PaddleScience/en/latest/user_guide/#__tabbed_15_3) (`jet=True`), and [CUDA Graph](https://paddlepaddle.github.io/PaddleScience/en/latest/user_guide/#__tabbed_15_4) (`cuda_graph=True`). On SPINN cases, per-step training runs up to **33.1x** faster than eager execution (Klein-Gordon 4D) and **32.4x** faster on Helmholtz3D.
- **New Frontier Cases**: Added [Aurora](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/aurora/), [ClimaX](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/climax/), [KMCast](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/kmcast/), [Transolver](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/transolver/), [MeteoFormer](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/meteoformer/), [ClimateFormer](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/climateformer/), [Preformer](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/preformer/), [UTAE](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/UTAE/), [xrdmatch](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/xrdmatch/), [CNN_UTS](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/CNN_UTS/), [TADF](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/tadf/), and more.
- **Documentation Upgrade**: Added full English documentation and [DeepWiki](https://deepwiki.com/PaddlePaddle/PaddleScience) codebase exploration.
- **Multi-Hardware Support**: PaddleScience completed phase-1 adaptation for [MetaX](https://www.metax-tech.com/) and [Tecorigin](http://www.tecorigin.com/cn/index.html); see [Multi-Hardware Support](https://paddlepaddle.github.io/PaddleScience/en/latest/multi_device/).
<!-- --8<-- [end:update] -->

## Case List

The tables below list 90+ cases across five scientific domains. See [Case Studies](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/allen_cahn/) for full tutorials.

<details>
<summary><b>Mathematics</b></summary>

<!-- --8<-- [start:cases_math] -->

| Problem Type | Case Name | Optimization Method | Model Type | Training Method | Dataset | References |
|-----|---------|-----|---------|----|---------|---------|
| Helmholtz Equation | [SPINN(Helmholtz3D)](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/spinn/) | Physics-driven | SPINN | Unsupervised Learning | - | [Paper](https://arxiv.org/pdf/2306.15969) |
| Phase Field Equation | [Allen-Cahn](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/allen_cahn/) | Physics-driven | MLP | Unsupervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/AllenCahn/allen_cahn.mat) | [Paper](https://arxiv.org/pdf/2402.00326) |
| Differential Equation | [Laplace Equation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/laplace2d/) | Physics-driven | MLP | Unsupervised Learning | -        | - |
| Differential Equation | [Burgers Equation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/deephpms/) | Physics-driven | MLP | Unsupervised Learning | [Data](https://github.com/maziarraissi/DeepHPMs/tree/master/Data) | [Paper](https://arxiv.org/pdf/1801.06637.pdf) |
| Differential Equation | [Nonlinear PDE](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/pirbn/) | Physics-driven | PIRBN | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/2304.06234) |
| Differential Equation | [Lorenz Equation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/lorenz/) | Data-driven | Transformer-Physx | Supervised Learning | [Data](https://github.com/zabaras/transformer-physx) | [Paper](https://arxiv.org/abs/2010.03957) |
| Differential Equation | [Rössler Equation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/rossler/) | Data-driven | Transformer-Physx | Supervised Learning | [Data](https://github.com/zabaras/transformer-physx) | [Paper](https://arxiv.org/abs/2010.03957) |
| Operator Learning | [DeepONet](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/deeponet/) | Data-driven | MLP | Supervised Learning | [Data](https://deepxde.readthedocs.io/en/latest/demos/operator/antiderivative_unaligned.html) | [Paper](https://export.arxiv.org/pdf/1910.03193.pdf) |
| Differential Equation | [Gradient-Enhanced Physics-Informed PDE Solving](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/gpinn/) | Physics-driven | gPINN | Unsupervised Learning | - |  [Paper](https://doi.org/10.1016/j.cma.2022.114823) |
| Integral Equation | [Volterra Integral Equation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/volterra_ide/) | Physics-driven | MLP | Unsupervised Learning | - | [Project](https://github.com/lululxvi/deepxde/blob/master/examples/pinn_forward/Volterra_IDE.py) |
| Differential Equation | [Fractional Differential Equation](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/fpde/fractional_poisson_2d.py) | Physics-driven | MLP | Unsupervised Learning | - | - |
| Optical Soliton | [Optical soliton](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/nlsmb/) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://doi.org/10.1007/s11071-023-08824-w)|
| Optical Rogue Wave | [Optical rogue wave](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/nlsmb/) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://doi.org/10.1007/s11071-023-08824-w)|
| Domain Decomposition | [XPINN](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/xpinns/) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://doi.org/10.4208/cicp.OA-2020-0164)|
| Brusselator Diffusion System | [3D-Brusselator](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/brusselator3d/) | Data-driven | LNO | Supervised Learning | - | [Paper](https://arxiv.org/abs/2303.10528)|
| Symbolic Regression | [Transformer4SR](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/transformer4sr/) | Data-driven | Transformer | Supervised Learning | - | [Paper](https://arxiv.org/abs/2312.04070)|
| Operator Learning | [Latent Neural Operator LNO](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/latent_no/) | Data-driven | Transformer | Supervised Learning | - | [Paper](https://arxiv.org/abs/2406.03923)|
| Operator Learning | [NeuralOperator](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/neuraloperator/) | Data-driven | TFNO / UNO / SFNO | Supervised Learning | [Darcy Train](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/darcy_flow/darcy_train_16.npy)<br>[Darcy Test 16](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/darcy_flow/darcy_test_16.npy)<br>[Darcy Test 32](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/darcy_flow/darcy_test_32.npy)<br>[SWE Train](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/SWE_data/train_SWE_32x64.npy)<br>[SWE Test 32](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/SWE_data/test_SWE_32x64.npy)<br>[SWE Test 64](https://paddle-org.bj.bcebos.com/paddlescience/datasets/neuraloperator/SWE_data/test_SWE_64x128.npy) | [Paper](https://arxiv.org/abs/2010.08895) |
| Generative Model | [Gradient Penalty Application in Image Generation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/wgan_gp/) | Data-driven | WGAN GP | Supervised Learning | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz)<br>[MNIST](http://www.iro.umontreal.ca/~lisa/deep/data/mnist/mnist.pkl.gz) | [Paper](https://arxiv.org/abs/1704.00028) |

<!-- --8<-- [end:cases_math] -->
</details>

<details>
<summary><b>Engineering Science</b></summary>

<!-- --8<-- [start:cases_engineering] -->

| Problem Type | Case Name | Optimization Method | Model Type | Training Method | Dataset | References |
|-----|---------|-----|---------|----|---------|---------|
| Vehicle Surface Drag Prediction | [Transolver](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/transolver/) | Data-driven | Transolver | Supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlecfd/datasets/pptransformer/mlcfd_data.zip) | [Paper](https://arxiv.org/abs/2402.02366) |
| Vehicle Surface Drag Prediction | [DrivAerNet](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/drivaernet/) | Data-driven | RegDGCNN | Supervised Learning | [Data](https://dataset.bj.bcebos.com/PaddleScience/DNNFluid-Car/DrivAer%2B%2B/data.tar) | [Paper](https://www.researchgate.net/publication/378937154_DrivAerNet_A_Parametric_Car_Dataset_for_Data-Driven_Aerodynamic_Design_and_Graph-Based_Drag_Prediction) |
| Vehicle Surface Drag Prediction | [DrivAerNet++](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/drivaernetplusplus/) | Data-driven | RegPointNet | Supervised Learning | [Data](https://dataset.bj.bcebos.com/PaddleScience/DNNFluid-Car/DrivAer%2B%2B/DrivAer%2B%2B_Points.tar)<br>[Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OYU2FG) | [Project](https://github.com/Mohamedelrefaie/DrivAerNet/tree/main/DeepSurrogates) |
| 1D Linear Convection Problem | [1D Linear Convection](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/adv_cvit/) | Data-driven | ViT | Supervised Learning | [Data](https://github.com/Zhengyu-Huang/Operator-Learning/tree/main/data) | [Paper](https://arxiv.org/abs/2405.13998) |
| Unsteady Incompressible Flow | [2D Buoyancy-Driven Cavity Flow](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/ns_cvit/) | Data-driven | ViT | Supervised Learning | [Data](https://huggingface.co/datasets/pdearena/NavierStokes-2D) | [Paper](https://arxiv.org/abs/2405.13998) |
| Steady Incompressible Flow | [Re3200 2D Steady Cavity Flow](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/ldc2d_steady/) | Physics-driven | MLP | Unsupervised Learning | - |  |
| Steady Incompressible Flow | [2D Darcy Flow](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/darcy2d/) | Physics-driven | MLP | Unsupervised Learning | - |   |
| Steady Incompressible Flow | [2D Pipe Flow](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/labelfree_DNN_surrogate/) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/1906.02382) |
| Steady Incompressible Flow | [3D Intracranial Aneurysm](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/aneurysm/) | Physics-driven | MLP | Unsupervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/aneurysm/aneurysm_dataset.tar) | [Project](https://docs.nvidia.com/deeplearning/modulus/modulus-v2209/user_guide/intermediate/adding_stl_files.html)|
| Steady Incompressible Flow | [Arbitrary 2D Geometry Flow](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/deepcfd/) | Data-driven | DeepCFD | Supervised Learning | - | [Paper](https://arxiv.org/abs/2004.08826)|
| Unsteady Incompressible Flow | [2D Unsteady Cavity Flow](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/ldc2d_unsteady/) | Physics-driven | MLP | Unsupervised Learning | - | -|
| Unsteady Incompressible Flow | [Re100 2D Cylinder Flow](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/cylinder2d_unsteady/) | Physics-driven | MLP | Semi-supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/cylinder2d_unsteady_Re100/cylinder2d_unsteady_Re100_dataset.tar) | - |
| Unsteady Incompressible Flow | [Re100~750 2D Cylinder Flow](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/cylinder2d_unsteady_transformer_physx/) | Data-driven | Transformer-Physx | Supervised Learning | [Data](https://github.com/zabaras/transformer-physx) | [Paper](https://arxiv.org/abs/2010.03957)|
| Incompressible Flow | [NSFNets](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/nsfnet/) | Physics-driven | MLP | Unsupervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/NSFNet/cylinder_nektar_wake.mat) | [Paper](https://arxiv.org/abs/2003.06496) |
| Unsteady Incompressible Flow | [NSFNet4](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/nsfnet4/) | Physics-driven | MLP | Unsupervised Learning | [JHTDB](https://paddle-org.bj.bcebos.com/paddlescience/datasets/NSFNet/NSF4_data.zip) | [Paper](https://arxiv.org/abs/2003.06496) |
| Spatiotemporal PDE | [PhyCRNet](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/phycrnet/) | Physics-driven | PhyCRNet | Unsupervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyCRNet/burgers_1501x2x128x128.mat) | [Paper](https://arxiv.org/abs/2106.14103) |
| Compressible Flow | [2D Air Shock Wave](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/shock_wave/) | Physics-driven | PINN-WE | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/2206.03864)|
| Aircraft Design | [MeshGraphNets](https://aistudio.baidu.com/projectdetail/5322713) | Data-driven | GNN | Supervised Learning | [Data](https://aistudio.baidu.com/datasetdetail/184320) | [Paper](https://arxiv.org/abs/2010.03409)|
| Aircraft Design | [Rocket Engine Vacuum Plume](https://aistudio.baidu.com/projectdetail/4486133) | Data-driven | CNN | Supervised Learning | [Data](https://aistudio.baidu.com/datasetdetail/167250) | - |
| Aircraft Design | [Deep-Flow-Prediction](https://aistudio.baidu.com/projectdetail/5671596) | Data-driven | TurbNetG | Supervised Learning | [Data](https://aistudio.baidu.com/datasetdetail/197778) | [Paper](https://arxiv.org/abs/1810.08217) |
| General Flow Simulation | [Aerodynamic Shape Design](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/amgnet/) | Data-driven | AMGNet | Supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/AMGNet/data.zip) | [Paper](https://doi.org/10.1080/09540091.2022.2131737) |
| Fluid-Structure Interaction | [Vortex-Induced Vibration](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/viv/) | Physics-driven | MLP | Semi-supervised Learning | [Data](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/fsi/VIV_Training_Neta100.mat) | - |
| Multiphase Flow | [Gas-Liquid Two-Phase Flow](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/bubble/) | Physics-driven | BubbleNet | Semi-supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/BubbleNet/bubble.mat) | [Paper](https://pubs.aip.org/aip/adv/article/12/3/035153/2819394/Predicting-micro-bubble-dynamics-with-semi-physics)|
| Multiphase Flow | [twophasePINN](https://aistudio.baidu.com/projectdetail/5379212) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://doi.org/10.1016/j.mlwa.2021.100029)|
| High-Resolution Flow Field Reconstruction | [2D Turbulent Flow Field Reconstruction](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/tempoGAN/) | Data-driven | tempoGAN | Supervised Learning | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_train.mat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_valid.mat) | [Paper](https://dl.acm.org/doi/10.1145/3197517.3201304)|
| High-Resolution Flow Field Reconstruction | [2D Turbulent Flow Field Reconstruction](https://aistudio.baidu.com/projectdetail/4493261?contributionType=1) | Data-driven | cycleGAN | Supervised Learning | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_train.mat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_valid.mat) | [Paper](https://arxiv.org/abs/2007.15324)|
| High-Resolution Flow Field Reconstruction | [Global Field Reconstruction from Sparse Sensors via Voronoi Embedding-Assisted Deep Learning](https://aistudio.baidu.com/projectdetail/5807904) | Data-driven | CNN | Supervised Learning | [Data1](https://drive.google.com/drive/folders/1K7upSyHAIVtsyNAqe6P8TY1nS5WpxJ2c)<br>[Data2](https://drive.google.com/drive/folders/1pVW4epkeHkT2WHZB7Dym5IURcfOP4cXu)<br>[Data3](https://drive.google.com/drive/folders/1xIY_jIu-hNcRY-TTf4oYX1Xg4_fx8ZvD) | [Paper](https://doi.org/10.1038/s42256-021-00402-2) |
| Flow Field Prediction | [Catheter](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/catheter/) | Data-driven | FNO | Supervised Learning | [Data](https://aistudio.baidu.com/datasetdetail/291940) | [Paper](https://www.science.org/doi/pdf/10.1126/sciadv.adj1741) |
| Flow Field Prediction | [FunDiff](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/fundiff/) | Data-driven | FAE + DiT | Supervised Learning | [Data](https://drive.google.com/drive/folders/1GX5uG_3R-yfuP9nMIk0v7ChuEytYwYPW?usp=drive_link) | [Paper](https://arxiv.org/abs/2506.07902v1) |
| Solver Coupling | [CFD-GCN](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/cfdgcn/) | Data-driven | GCN | Supervised Learning | [Data](https://aistudio.baidu.com/aistudio/datasetdetail/184778)<br>[Mesh](https://paddle-org.bj.bcebos.com/paddlescience/datasets/CFDGCN/meshes.tar) | [Paper](https://arxiv.org/abs/2007.04439)|
| Force Analysis | [1D Euler Beam Deformation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/euler_beam/) | Physics-driven | MLP | Unsupervised Learning | - | - |
| Force Analysis | [2D Plate Deformation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/biharmonic2d/) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/2108.07243) |
| Force Analysis | [3D Bracket Deformation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/bracket/) | Physics-driven | MLP | Unsupervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/bracket/bracket_dataset.tar) | [Tutorial](https://docs.nvidia.com/deeplearning/modulus/modulus-v2209/user_guide/foundational/linear_elasticity.html) |
| Force Analysis | [Structural Vibration Simulation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/phylstm/) | Physics-driven | PhyLSTM | Supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyLSTM/data_boucwen.mat) | [Paper](https://arxiv.org/abs/2002.10253) |
| Force Analysis | [2D Elastoplastic Structure](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/epnn/) | Physics-driven | EPNN | Unsupervised Learning | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/epnn/dstate-16-plas.dat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/epnn/dstress-16-plas.dat) | [Paper](https://arxiv.org/abs/2204.12088) |
| Force Analysis and Inverse Problem | [3D Vehicle Control Arm Deformation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/control_arm/) | Physics-driven | MLP | Unsupervised Learning | - | - |
| Force Analysis and Inverse Problem | [3D Heart Simulation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/heart/) | Physics-Data Fusion | PINN | Supervised Learning | - | - |
| Topology Optimization | [2D Topology Optimization](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/topopt/) | Data-driven | TopOptNN | Supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/topopt/top_dataset.h5) | [Paper](https://arxiv.org/pdf/1709.09578) |
| Topology Optimization | [2/3D Topology Optimization](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/ntopo/) | Physics-driven | DenseSIRENModel | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/2102.10782) |
| Thermal Simulation | [1D Heat Exchanger Thermal Simulation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/heat_exchanger/) | Physics-driven | PI-DeepONet | Unsupervised Learning | - | - |
| Thermal Simulation | [2D Thermal Simulation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/heat_pinn/) | Physics-driven | PINN | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/1711.10561)|
| Thermal Simulation | [2D Chip Thermal Simulation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/chip_heat/) | Physics-driven | PI-DeepONet | Unsupervised Learning | - | [Paper](https://doi.org/10.1063/5.0194245)|
| Thermal Simulation | [PhyGeoNet](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/phygeonet/) | Physics-driven | USCNN | Unsupervised Learning | [Heat](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyGeoNet/heat_equation.npz)<br>[Heat BC](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyGeoNet/heat_equation_bc.npz)<br>[Heat BC Test](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyGeoNet/heat_equation_bc_test.npz) | [Paper](https://www.sciencedirect.com/science/article/pii/S0021999120308536?via%3Dihub) |

<!-- --8<-- [end:cases_engineering] -->
</details>

<details>
<summary><b>Materials Science</b></summary>

<!-- --8<-- [start:cases_materials] -->

| Problem Type | Case Name | Optimization Method | Model Type | Training Method | Dataset | References |
|-----|---------|-----|---------|----|---------|---------|
| Material Design | [Diffuser Design (Inverse Problem)](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/hpinns/) | Physics-driven | MLP | Unsupervised Learning | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/hPINNs/hpinns_holo_train.mat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/hPINNs/hpinns_holo_valid.mat) | [Paper](https://arxiv.org/pdf/2102.04626.pdf) |
| Crystal Material Property Prediction | [CGCNN](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/cgcnn/) | Data-driven | GNN | Supervised Learning | [MP](https://next-gen.materialsproject.org/) / [Perovskite](https://cmr.fysik.dtu.dk/cubic_perovskites/cubic_perovskites.html) / [C2DB](https://cmr.fysik.dtu.dk/c2db/c2db.html) / [test](https://paddle-org.bj.bcebos.com/paddlescience/datasets/cgcnn/cgcnn-test.zip) | [Paper](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.120.145301) |
| 2D Material Generation and Database | [ML2DDB](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/ml2ddb/) | Data-driven | GNN/Diffusion | Supervised Learning | Coming Soon | [Paper](https://arxiv.org/pdf/2507.00584) |
| Solar Cell Performance Prediction | [Perovskite Solar Cell Performance Prediction (psc_NN)](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/perovskite_solar_cells_nn/) | Data-driven | MLP | Supervised Learning | [PDP](https://paddle-org.bj.bcebos.com/paddlescience/datasets/psc/data.zip) | [Paper](https://onlinelibrary.wiley.com/doi/10.1002/apxr.202400060) |
| Battery Material Performance Prediction | [Lithium-ion Battery Electrode Material Performance Prediction (Battery_LI)](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/MLP_LI/) | Data-driven | MLP | Supervised Learning | [Train / Val](<https://paddle-org.bj.bcebos.com/paddlescience/docs/MP_data_down_loading(train+validate).csv>)<br>[Full Data](<https://paddle-org.bj.bcebos.com/paddlescience/docs/MP_data_down_loading(train+validate+test).csv>) | [Paper](https://doi.org/10.1016/j.gee.2022.10.002) |
| Material Classification | [XRDMatch](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/xrdmatch/) | Data-driven | VGG | Semi-supervised Learning | [Labeled](https://paddle-org.bj.bcebos.com/paddlescience/datasets/xrdmatch/lbs.csv)<br>[Unlabeled](https://paddle-org.bj.bcebos.com/paddlescience/datasets/xrdmatch/ulbs.csv) | [Paper](https://pubs.rsc.org/en/content/articlelanding/2024/ee/d4ee02970d) |
| Composite Strength Prediction | [Composite Ultimate Tensile Strength Prediction (CNN_UTS)](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/CNN_UTS/) | Data-driven | ResNet-18 | Supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/CNN_UTS/Dataset.zip) | [Paper](https://pubs.acs.org/doi/10.1021/acsmaterialslett.4c02424) |

<!-- --8<-- [end:cases_materials] -->
</details>

<details>
<summary><b>Earth Sciences</b></summary>

<!-- --8<-- [start:cases_earth] -->

| Problem Type | Case Name | Optimization Method | Model Type | Training Method | Dataset | References |
|-----|---------|-----|---------|----|---------|---------|
| Meteorological Downscaling | [KMCast](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/kmcast/) | Data-driven | Diffusion | Supervised Learning | [GFS](https://rda.ucar.edu/datasets/d084006/) | - |
| Weather Forecasting | [Extformer-MoE Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/extformer_moe/) | Data-driven | Transformer | Supervised Learning | [enso](https://tianchi.aliyun.com/dataset/98942) | - |
| Weather Forecasting | [FourCastNet Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/fourcastnet/) | Data-driven | AFNO | Supervised Learning | [ERA5](https://app.globus.org/file-manager?origin_id=945b3c9e-0f8c-11ed-8daf-9f359c660fbd&origin_path=%2F~%2Fdata%2F) | [Paper](https://arxiv.org/pdf/2202.11214.pdf) |
| Weather Forecasting | [NowCastNet Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/nowcastnet/) | Data-driven | GAN | Supervised Learning | [MRMS](https://paddle-org.bj.bcebos.com/paddlescience/datasets/nowcastnet/mrms.tar) | [Paper](https://www.nature.com/articles/s41586-023-06184-4) |
| Weather Forecasting | [GraphCast Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/graphcast/) | Data-driven | GNN | Supervised Learning | - | [Paper](https://arxiv.org/abs/2212.12794) |
| Weather Forecasting | [GenCast Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/gencast/) | Data-driven | Diffusion+Graph transformer | Supervised Learning | [Gencast](https://console.cloud.google.com/storage/browser/dm_graphcast) | [Paper](https://arxiv.org/abs/2312.15796) |
| Weather Forecasting | [Fuxi Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/fuxi/) | Data-driven | Transformer | Supervised Learning | - | [Paper](https://arxiv.org/abs/2306.12873) |
| Weather Forecasting | [FengWu Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/fengwu/) | Data-driven | Transformer | Supervised Learning | - | [Paper](https://arxiv.org/pdf/2304.02948) |
| Weather Forecasting | [Pangu-Weather Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/pangu_weather/) | Data-driven | Transformer | Supervised Learning | - | [Paper](https://arxiv.org/pdf/2211.02556) |
| Atmospheric Pollutants | [UNet Pollutant Diffusion](https://aistudio.baidu.com/projectdetail/5663515?channel=0&channelType=0&sUid=438690&shared=1&ts=1698221963752) | Data-driven | UNet | Supervised Learning | [Data](https://aistudio.baidu.com/datasetdetail/198102) | - |
| Atmospheric Pollutants | [STAFNet Pollutant Concentration Prediction](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/stafnet/) | Data-driven | STAFNet | Supervised Learning | [Data](https://quotsoft.net/air) | [Paper](https://link.springer.com/chapter/10.1007/978-3-031-78186-5_22) |
| Weather Forecasting | [DGMR Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/dgmr/) | Data-driven | GAN | Supervised Learning | [UK dataset](https://huggingface.co/datasets/openclimatefix/nimrod-uk-1km) | [Paper](https://arxiv.org/pdf/2104.00954.pdf) |
| Seismic Waveform Inversion | [VelocityGAN Seismic Waveform Inversion](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/velocity_gan/) | Data-driven | VelocityGAN | Supervised Learning | [OpenFWI](https://openfwi-lanl.github.io/docs/data.html#vel) | [Paper](https://arxiv.org/abs/1809.10262v6) |
| Remote Sensing Image Segmentation | [UNetFormer Remote Sensing Image Segmentation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/unetformer/) | Data-driven | UNetFormer | Supervised Learning | [Vaihingen](https://paperswithcode.com/dataset/isprs-vaihingen) | [Paper](https://github.com/WangLibo1995/GeoSeg) |
| Traffic Prediction | [TGCN Traffic Flow Prediction](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/tgcn/) | Data-driven | GCN & CNN | Supervised Learning | [PEMSD4 & PEMSD8](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tgcn/tgcn_data.zip) | - |
| Weather Forecasting | [Meteoformer Multi-Meteorological Element Prediction](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/meteoformer/) | Data-driven | Transformer | Supervised Learning | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download) | - |
| Weather Forecasting | [Preformer Short-Term Precipitation Prediction](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/preformer/) | Data-driven | Transformer | Supervised Learning | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download) | [Paper](https://ieeexplore.ieee.org/document/10288072) |
| Weather Forecasting | [Climateformer Climate Prediction](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/climateformer/) | Data-driven | Transformer | Supervised Learning | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download) | - |
| Weather Forecasting | [ClimaX Climate Prediction](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/climax/) | Data-driven | Transformer | Supervised Learning | [ClimateBench](https://zenodo.org/record/7064308) | [Paper](https://arxiv.org/abs/2301.10343) |
| Remote Sensing Image Segmentation | [UTAE Remote Sensing Time Series Semantic/Panoptic Segmentation](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/UTAE/) | Data-driven | UTAE | Supervised Learning | [PASTIS](https://zenodo.org/records/5012942) | [Paper](https://arxiv.org/abs/2107.07933) |
| Weather Forecasting | [Weather RF Precipitation Nowcasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/weather_rf/) | Data-driven | Rectified Flow | Supervised Learning | [SEVIR](https://registry.opendata.aws/sevir/) | [Paper](https://arxiv.org/abs/2605.31204) |
| Weather Forecasting | [Aurora Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/aurora/) | Data-driven | Perceiver + 3D Swin | Supervised Learning | [ERA5](https://weatherbench2.readthedocs.io/en/latest/data-guide.html) | [Project](https://github.com/microsoft/aurora) |
| Weather Forecasting | [STLDM Precipitation Nowcasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/stldm/) | Data-driven | Latent Diffusion | Supervised Learning | [HKO-7](https://github.com/sxjscience/HKO-7#download-the-hko-7-dataset-and-use-the-iterator)<br>[Sample](https://huggingface.co/sqfoo/STLDM_official) | [Paper](https://openreview.net/forum?id=f4oJwXn3qg) |
| Weather Forecasting | [EarthFormer Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/earthformer/) | Data-driven | Cuboid Transformer | Supervised Learning | [ICAR-ENSO](https://tianchi.aliyun.com/dataset/98942)<br>[SEVIR](https://nbviewer.org/github/MIT-AI-Accelerator/eie-sevir/blob/master/examples/SEVIR_Tutorial.ipynb#download) | [Paper](https://arxiv.org/abs/2207.05833) |
| Weather Forecasting | [Mosaic Global Probabilistic Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/mosaic/) | Data-driven | Transformer UNet | Supervised Learning | [ERA5](https://weatherbench2.readthedocs.io/en/latest/data-guide.html) | [Paper](https://arxiv.org/abs/2604.16429) |
| Weather Forecasting | [U-Cast Weather Forecasting](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/ucast/) | Data-driven | UNet | Supervised Learning | [ERA5](https://github.com/google-research/weatherbench2) | [Paper](https://arxiv.org/abs/2604.09041) |
| Atmospheric Pollutants | [IOPS Pollution Source Identification](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/iops/) | Data-driven | MLP | Supervised Learning | [Data](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/iops/trainData.xlsx) | - |

<!-- --8<-- [end:cases_earth] -->
</details>

<details>
<summary><b>Chemical Sciences</b></summary>

<!-- --8<-- [start:cases_chemistry] -->

| Problem Type | Case Name | Optimization Method | Model Type | Training Method | Dataset | References |
|-----|---------|-----|---------|----|---------|---------|
| Yield Prediction | [Suzuki-Miyaura Cross-Coupling Reaction Yield Prediction](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/smc_reac/) | Data-driven | MLP | Supervised Learning | [data_set.xlsx](https://paddle-org.bj.bcebos.com/paddlescience/datasets/SMCReac/data_set.xlsx) | [Paper](https://doi.org/10.1126/science.aap9112) |
| Molecular Graph Generation | [MoFlow](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/moflow/) | Data-driven | Flow Model | Supervised Learning | [qm9/ zinc250k](https://aistudio.baidu.com/datasetdetail/282687) | [Paper](https://arxiv.org/abs/2006.10137v1) |
| Molecular Property Prediction | [IFM-MLP](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/ifm/) | Data-driven | MLP | Supervised Learning | [IFM](https://github.com/junxia97/IFM) | [Paper](https://openreview.net/pdf?id=NLFqlDeuzt) |
| Molecular Generation | [SyntheMol](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/synthemol/) | Data-driven | Chemprop + MCTS | Supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/synthemol/Data.zip)<br>[Resources](https://paddle-org.bj.bcebos.com/paddlescience/datasets/synthemol/resources.zip) | [Paper](https://www.nature.com/articles/s42256-024-00809-7) |
| Molecular Property Prediction | [TADF Property Prediction](https://paddlepaddle.github.io/PaddleScience/en/latest/examples/tadf/) | Data-driven | MLP | Supervised Learning | [Est](https://paddle-org.bj.bcebos.com/paddlescience/datasets/TADF/Est/Est.dat) / [f](https://paddle-org.bj.bcebos.com/paddlescience/datasets/TADF/f/f.dat)<br>[angle](https://paddle-org.bj.bcebos.com/paddlescience/datasets/TADF/angle/angle.dat) / [smis](https://paddle-org.bj.bcebos.com/paddlescience/datasets/TADF/smis.txt) | [Paper](https://doi.org/10.1021/acs.jpcc.3c05337) |

<!-- --8<-- [end:cases_chemistry] -->
</details>

## Ecosystem Tools

<!-- --8<-- [start:adaptation] -->
In addition to PaddleScience, PaddlePaddle supports the following scientific computing toolkits and libraries:

| Tool | Description | Support Status |
| -- | -- | -- |
| [DeepXDE](https://github.com/lululxvi/deepxde/tree/master?tab=readme-ov-file#deepxde) | Differential equation solving library | Full support |
| [DeepMD-kit](https://docs.deepmodeling.com/projects/deepmd/en/latest/index.html) | Molecular dynamics toolkit | Partial support |
| [Modulus-sym](https://github.com/PaddlePaddle/modulus-sym/tree/paddle?tab=readme-ov-file#modulus-symbolic-betapaddle-backend) | Physics-ML simulation toolkit | Full support |
| [NVIDIA/warp](https://github.com/NVIDIA/warp) | High-performance GPU simulation and graphics framework in Python | Full support |
| [tensorly](https://github.com/tensorly/tensorly) | Tensor learning library | Full support |
| [Open3D](https://github.com/PFCCLab/Open3D.git) | 3D data processing and geometry library | Full support |
| [neuraloperator](https://github.com/PFCCLab/neuraloperator) | Neural operator library | Full support |
| [paddle_scatter](https://github.com/PFCCLab/paddle_scatter) | Sparse tensor scatter operations | Full support |
| [paddle_cluster](https://github.com/PFCCLab/paddle_cluster) | Geometric sampling and clustering operations | Full support |
| [paddle_sparse](https://github.com/PFCCLab/paddle_sparse) | Sparse tensor computation library | Full support |
| [paddle_harmonics](https://github.com/PFCCLab/paddle_harmonics.git) | Differentiable spherical harmonics library | Full support |
| [deepali](https://github.com/PFCCLab/deepali) | Image and point-cloud registration library | Full support |
| [DLPACK (v0.8)](https://dmlc.github.io/dlpack/latest/index.html) | Cross-framework tensor memory sharing protocol | Full support |
<!-- --8<-- [end:adaptation] -->

## Support

<!-- --8<-- [start:support] -->
Ask questions in [Discussions](https://github.com/PaddlePaddle/PaddleScience/discussions/new?category=general) or report bugs and feature requests in [Issues](https://github.com/PaddlePaddle/PaddleScience/issues/new/choose).
<!-- --8<-- [end:support] -->

## Acknowledgements

<!-- --8<-- [start:thanks] -->
- PaddleScience adapts parts of its modules and examples from [NVIDIA-Modulus](https://github.com/NVIDIA/modulus/tree/main), [DeepXDE](https://github.com/lululxvi/deepxde/tree/master), [PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP/tree/develop), and [PaddleClas](https://github.com/PaddlePaddle/PaddleClas/tree/develop).
<!-- --8<-- [end:thanks] -->
- Thanks to our community developers for code and example contributions (see the full list in [Contributors](https://github.com/PaddlePaddle/PaddleScience/graphs/contributors)):
  [Asthestarsfalll](https://github.com/Asthestarsfalll),
  [co63oc](https://github.com/co63oc),
  [MayYouBeProsperous](https://github.com/MayYouBeProsperous),
  [AndPuQing](https://github.com/AndPuQing),
  [lknt](https://github.com/lknt),
  [mrcangye](https://github.com/mrcangye),
  [yangguohao](https://github.com/yangguohao),
  [ooooo-create](https://github.com/ooooo-create),
  [megemini](https://github.com/megemini),
  [DUCH714](https://github.com/DUCH714),
  [zlynna](https://github.com/zlynna),
  [jjyaoao](https://github.com/jjyaoao),
  [jiamingkong](https://github.com/jiamingkong),
  [Liyulingyue](https://github.com/Liyulingyue),
  [DrRyanHuang](https://github.com/DrRyanHuang),
  [zbt78](https://github.com/zbt78),
  [Gxinhu](https://github.com/Gxinhu),
  [XYM](https://github.com/XYM),
  [xusuyong](https://github.com/xusuyong),
  [DrownFish19](https://github.com/DrownFish19),
  [NKNaN](https://github.com/NKNaN),
  [ruoyunbai](https://github.com/ruoyunbai),
  [sanbuphy](https://github.com/sanbuphy),
  [ccsuzzh](https://github.com/ccsuzzh),
  [enkilee](https://github.com/enkilee),
  [GreatV](https://github.com/GreatV), and more.

## Partner Organizations

![cooperation](./docs/images/overview/cooperation.png)

## License

<!-- --8<-- [start:license] -->
[Apache License 2.0](https://github.com/PaddlePaddle/PaddleScience/blob/develop/LICENSE)
<!-- --8<-- [end:license] -->
