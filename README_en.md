# PaddleScience

<!-- --8<-- [start:status] -->
![paddlescience_icon](https://paddle-org.bj.bcebos.com/paddlescience/docs/paddlescience_logo.svg)
> *Developed with [PaddlePaddle](https://www.paddlepaddle.org.cn/en)*

[![Version](https://img.shields.io/pypi/v/paddlesci)](https://pypi.org/project/paddlesci/)
[![Python Version](https://img.shields.io/pypi/pyversions/paddlesci)](https://pypi.org/project/paddlesci/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Doc](https://img.shields.io/readthedocs/paddlescience-docs/latest)](https://paddlescience-docs.readthedocs.io/en/latest/)
[![Code Style](https://img.shields.io/badge/code_style-black-black)](https://github.com/psf/black)
[![Hydra](https://img.shields.io/badge/config-hydra-89b8cd)](https://hydra.cc/)
[![License](https://img.shields.io/github/license/PaddlePaddle/PaddleScience)](https://github.com/PaddlePaddle/PaddleScience/blob/develop/LICENSE)
<!-- --8<-- [end:status] -->

[🌐 简体中文](./README.md) |
[📘 Documentation](https://paddlescience-docs.readthedocs.io/en/latest/) |
[🛠️ Installation](https://paddlescience-docs.readthedocs.io/en/latest/install_setup/) |
[📘 Quick Start](https://paddlescience-docs.readthedocs.io/en/latest/quickstart/) |
[👀 Case Studies](https://paddlescience-docs.readthedocs.io/en/latest/examples/allen_cahn/) |
[🆕 Recent Updates](https://paddlescience-docs.readthedocs.io/en/latest/#recent-updates) |
[🤔 Feedback](https://github.com/PaddlePaddle/PaddleScience/issues/new/choose)

<!-- --8<-- [start:announcement] -->
<!-- --8<-- [end:announcement] -->

## 👀Description

<!-- --8<-- [start:description] -->
PaddleScience is a scientific computing toolkit built on the deep learning framework PaddlePaddle. Leveraging deep neural networks and PaddlePaddle's automatic (higher-order) differentiation engine, it addresses problems across physics, chemistry, meteorology, and engineering. It supports physics-driven, data-driven, and physics-data hybrid solving paradigms, and provides clean APIs and comprehensive documentation for both end users and secondary development.
<!-- --8<-- [end:description] -->

## ✨Feature

<!-- --8<-- [start:feature] -->
- Supports **[training acceleration](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#22-training-acceleration)** ⚡ (experimental): enable **[graph compilation](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#__tabbed_15_2)**, **[jet forward-mode differentiation](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#__tabbed_15_3)**, and **[CUDA Graph](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#__tabbed_15_4)** with a single line of configuration. The three are independent and can be combined to significantly speed up training.
- Supports **[experiment source tracking](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#__tabbed_1_2)** and **[one-click parallel experiment launching](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#__tabbed_2_2)** to boost research productivity.
- Supports sampling and Boolean operations on both primitive geometries and complex STL meshes.
- Supports Dirichlet, Neumann, Robin, and custom boundary conditions.
- Supports physics-driven, data-driven, and hybrid solving paradigms across 20+ cases in fluid dynamics, structural mechanics, meteorology, materials, and chemistry.
- Supports structured logging and visualization output.
- Provides full type hints, end-to-end user & contributor documentation, and quick-start AI Studio projects for classic cases.
- Supports SymPy-based symbolic equation definitions and coupled equation systems.
- More features are actively under development...
<!-- --8<-- [end:feature] -->

## 📝Case List

<details>
<summary><b>Mathematics</b></summary>

<!-- --8<-- [start:cases_math] -->

| Problem Type | Case Name | Optimization Method | Model Type | Training Method | Dataset | References |
|-----|---------|-----|---------|----|---------|---------|
| Helmholtz Equation | [SPINN(Helmholtz3D)](https://paddlescience-docs.readthedocs.io/en/latest/examples/spinn/) | Physics-driven | SPINN | Unsupervised Learning | - | [Paper](https://arxiv.org/pdf/2306.15969) |
| Phase Field Equation | [Allen-Cahn](https://paddlescience-docs.readthedocs.io/en/latest/examples/allen_cahn/) | Physics-driven | MLP | Unsupervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/AllenCahn/allen_cahn.mat) | [Paper](https://arxiv.org/pdf/2402.00326) |
| Differential Equation | [Laplace Equation](https://paddlescience-docs.readthedocs.io/en/latest/examples/laplace2d/) | Physics-driven | MLP | Unsupervised Learning | -        | - |
| Differential Equation | [Burgers Equation](https://paddlescience-docs.readthedocs.io/en/latest/examples/deephpms/) | Physics-driven | MLP | Unsupervised Learning | [Data](https://github.com/maziarraissi/DeepHPMs/tree/master/Data) | [Paper](https://arxiv.org/pdf/1801.06637.pdf) |
| Differential Equation | [Nonlinear PDE](https://paddlescience-docs.readthedocs.io/en/latest/examples/pirbn/) | Physics-driven | PIRBN | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/2304.06234) |
| Differential Equation | [Lorenz Equation](https://paddlescience-docs.readthedocs.io/en/latest/examples/lorenz/) | Data-driven | Transformer-Physx | Supervised Learning | [Data](https://github.com/zabaras/transformer-physx) | [Paper](https://arxiv.org/abs/2010.03957) |
| Differential Equation | [Rössler Equation](https://paddlescience-docs.readthedocs.io/en/latest/examples/rossler/) | Data-driven | Transformer-Physx | Supervised Learning | [Data](https://github.com/zabaras/transformer-physx) | [Paper](https://arxiv.org/abs/2010.03957) |
| Operator Learning | [DeepONet](https://paddlescience-docs.readthedocs.io/en/latest/examples/deeponet/) | Data-driven | MLP | Supervised Learning | [Data](https://deepxde.readthedocs.io/en/latest/demos/operator/antiderivative_unaligned.html) | [Paper](https://export.arxiv.org/pdf/1910.03193.pdf) |
| Differential Equation | [Gradient-Enhanced Physics-Informed PDE Solving](https://paddlescience-docs.readthedocs.io/en/latest/examples/gpinn/) | Physics-driven | gPINN | Unsupervised Learning | - |  [Paper](https://doi.org/10.1016/j.cma.2022.114823) |
| Integral Equation | [Volterra Integral Equation](https://paddlescience-docs.readthedocs.io/en/latest/examples/volterra_ide/) | Physics-driven | MLP | Unsupervised Learning | - | [Project](https://github.com/lululxvi/deepxde/blob/master/examples/pinn_forward/Volterra_IDE.py) |
| Differential Equation | [Fractional Differential Equation](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/fpde/fractional_poisson_2d.py) | Physics-driven | MLP | Unsupervised Learning | - | - |
| Optical Soliton | [Optical soliton](https://paddlescience-docs.readthedocs.io/en/latest/examples/nlsmb/) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://doi.org/10.1007/s11071-023-08824-w)|
| Optical Rogue Wave | [Optical rogue wave](https://paddlescience-docs.readthedocs.io/en/latest/examples/nlsmb/) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://doi.org/10.1007/s11071-023-08824-w)|
| Domain Decomposition | [XPINN](https://paddlescience-docs.readthedocs.io/en/latest/examples/xpinns/) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://doi.org/10.4208/cicp.OA-2020-0164)|
| Brusselator Diffusion System | [3D-Brusselator](https://paddlescience-docs.readthedocs.io/en/latest/examples/brusselator3d/) | Data-driven | LNO | Supervised Learning | - | [Paper](https://arxiv.org/abs/2303.10528)|
| Symbolic Regression | [Transformer4SR](https://paddlescience-docs.readthedocs.io/en/latest/examples/transformer4sr/) | Data-driven | Transformer | Supervised Learning | - | [Paper](https://arxiv.org/abs/2312.04070)|
| Operator Learning | [Latent Neural Operator LNO](https://paddlescience-docs.readthedocs.io/en/latest/examples/latent_no/) | Data-driven | Transformer | Supervised Learning | - | [Paper](https://arxiv.org/abs/2406.03923)|

<!-- --8<-- [end:cases_math] -->
</details>

<details>
<summary><b>Engineering Science</b></summary>

<!-- --8<-- [start:cases_engineering] -->

| Problem Type | Case Name | Optimization Method | Model Type | Training Method | Dataset | References |
|-----|---------|-----|---------|----|---------|---------|
| Vehicle Surface Drag Prediction | [Transolver](https://paddlescience-docs.readthedocs.io/en/latest/examples/transolver/) | Data-driven | Transolver | Supervised Learning | [Data](http://www.nobuyuki-umetani.com/publication/mlcfd_data.zip) | [Paper](https://arxiv.org/abs/2402.02366) |
| Vehicle Surface Drag Prediction | [DrivAerNet](https://paddlescience-docs.readthedocs.io/en/latest/examples/drivaernet/) | Data-driven | RegDGCNN | Supervised Learning | [Data](https://dataset.bj.bcebos.com/PaddleScience/DNNFluid-Car/DrivAer%2B%2B/data.tar) | [Paper](https://www.researchgate.net/publication/378937154_DrivAerNet_A_Parametric_Car_Dataset_for_Data-Driven_Aerodynamic_Design_and_Graph-Based_Drag_Prediction) |
| 1D Linear Convection Problem | [1D Linear Convection](https://paddlescience-docs.readthedocs.io/en/latest/examples/adv_cvit/) | Data-driven | ViT | Supervised Learning | [Data](https://github.com/Zhengyu-Huang/Operator-Learning/tree/main/data) | [Paper](https://arxiv.org/abs/2405.13998) |
| Unsteady Incompressible Flow | [2D Buoyancy-Driven Cavity Flow](https://paddlescience-docs.readthedocs.io/en/latest/examples/ns_cvit/) | Data-driven | ViT | Supervised Learning | [Data](https://huggingface.co/datasets/pdearena/NavierStokes-2D) | [Paper](https://arxiv.org/abs/2405.13998) |
| Steady Incompressible Flow | [Re3200 2D Steady Cavity Flow](https://paddlescience-docs.readthedocs.io/en/latest/examples/ldc2d_steady/) | Physics-driven | MLP | Unsupervised Learning | - |  |
| Steady Incompressible Flow | [2D Darcy Flow](https://paddlescience-docs.readthedocs.io/en/latest/examples/darcy2d/) | Physics-driven | MLP | Unsupervised Learning | - |   |
| Steady Incompressible Flow | [2D Pipe Flow](https://paddlescience-docs.readthedocs.io/en/latest/examples/labelfree_DNN_surrogate/) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/1906.02382) |
| Steady Incompressible Flow | [3D Intracranial Aneurysm](https://paddlescience-docs.readthedocs.io/en/latest/examples/aneurysm/) | Physics-driven | MLP | Unsupervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/aneurysm/aneurysm_dataset.tar) | [Project](https://docs.nvidia.com/deeplearning/modulus/modulus-v2209/user_guide/intermediate/adding_stl_files.html)|
| Steady Incompressible Flow | [Arbitrary 2D Geometry Flow](https://paddlescience-docs.readthedocs.io/en/latest/examples/deepcfd/) | Data-driven | DeepCFD | Supervised Learning | - | [Paper](https://arxiv.org/abs/2004.08826)|
| Unsteady Incompressible Flow | [2D Unsteady Cavity Flow](https://paddlescience-docs.readthedocs.io/en/latest/examples/ldc2d_unsteady/) | Physics-driven | MLP | Unsupervised Learning | - | -|
| Unsteady Incompressible Flow | [Re100 2D Cylinder Flow](https://paddlescience-docs.readthedocs.io/en/latest/examples/cylinder2d_unsteady/) | Physics-driven | MLP | Semi-supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/cylinder2d_unsteady_Re100/cylinder2d_unsteady_Re100_dataset.tar) | [Paper](https://arxiv.org/abs/2004.08826)|
| Unsteady Incompressible Flow | [Re100~750 2D Cylinder Flow](https://paddlescience-docs.readthedocs.io/en/latest/examples/cylinder2d_unsteady_transformer_physx/) | Data-driven | Transformer-Physx | Supervised Learning | [Data](https://github.com/zabaras/transformer-physx) | [Paper](https://arxiv.org/abs/2010.03957)|
| Compressible Flow | [2D Air Shock Wave](https://paddlescience-docs.readthedocs.io/en/latest/examples/shock_wave/) | Physics-driven | PINN-WE | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/2206.03864)|
| Aircraft Design | [MeshGraphNets](https://aistudio.baidu.com/projectdetail/5322713) | Data-driven | GNN | Supervised Learning | [Data](https://aistudio.baidu.com/datasetdetail/184320) | [Paper](https://arxiv.org/abs/2010.03409)|
| Aircraft Design | [Rocket Engine Vacuum Plume](https://aistudio.baidu.com/projectdetail/4486133) | Data-driven | CNN | Supervised Learning | [Data](https://aistudio.baidu.com/datasetdetail/167250) | - |
| Aircraft Design | [Deep-Flow-Prediction](https://aistudio.baidu.com/projectdetail/5671596) | Data-driven | TurbNetG | Supervised Learning | [Data](https://aistudio.baidu.com/datasetdetail/197778) | [Paper](https://arxiv.org/abs/1810.08217) |
| General Flow Simulation | [Aerodynamic Shape Design](https://paddlescience-docs.readthedocs.io/en/latest/examples/amgnet/) | Data-driven | AMGNet | Supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/AMGNet/data.zip) | [Paper](https://arxiv.org/abs/1810.08217) |
| Fluid-Structure Interaction | [Vortex-Induced Vibration](https://paddlescience-docs.readthedocs.io/en/latest/examples/viv/) | Physics-driven | MLP | Semi-supervised Learning | [Data](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/fsi/VIV_Training_Neta100.mat) | [Paper](https://arxiv.org/abs/2206.03864)|
| Multiphase Flow | [Gas-Liquid Two-Phase Flow](https://paddlescience-docs.readthedocs.io/en/latest/examples/bubble/) | Physics-driven | BubbleNet | Semi-supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/BubbleNet/bubble.mat) | [Paper](https://pubs.aip.org/aip/adv/article/12/3/035153/2819394/Predicting-micro-bubble-dynamics-with-semi-physics)|
| Multiphase Flow | [twophasePINN](https://aistudio.baidu.com/projectdetail/5379212) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://doi.org/10.1016/j.mlwa.2021.100029)|
| High-Resolution Flow Field Reconstruction | [2D Turbulent Flow Field Reconstruction](https://paddlescience-docs.readthedocs.io/en/latest/examples/tempoGAN/) | Data-driven | tempoGAN | Supervised Learning | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_train.mat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_valid.mat) | [Paper](https://dl.acm.org/doi/10.1145/3197517.3201304)|
| High-Resolution Flow Field Reconstruction | [2D Turbulent Flow Field Reconstruction](https://aistudio.baidu.com/projectdetail/4493261?contributionType=1) | Data-driven | cycleGAN | Supervised Learning | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_train.mat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tempoGAN/2d_valid.mat) | [Paper](https://arxiv.org/abs/2007.15324)|
| High-Resolution Flow Field Reconstruction | [Global Field Reconstruction from Sparse Sensors via Voronoi Embedding-Assisted Deep Learning](https://aistudio.baidu.com/projectdetail/5807904) | Data-driven | CNN | Supervised Learning | [Data1](https://drive.google.com/drive/folders/1K7upSyHAIVtsyNAqe6P8TY1nS5WpxJ2c)<br>[Data2](https://drive.google.com/drive/folders/1pVW4epkeHkT2WHZB7Dym5IURcfOP4cXu)<br>[Data3](https://drive.google.com/drive/folders/1xIY_jIu-hNcRY-TTf4oYX1Xg4_fx8ZvD) | [Paper](https://arxiv.org/pdf/2202.11214.pdf) |
| Flow Field Prediction | [Catheter](https://aistudio.baidu.com/projectdetail/5379212) | Data-driven | FNO | Supervised Learning | [Data](https://aistudio.baidu.com/datasetdetail/291940) | [Paper](https://www.science.org/doi/pdf/10.1126/sciadv.adj1741) |
| Solver Coupling | [CFD-GCN](https://paddlescience-docs.readthedocs.io/en/latest/examples/cfdgcn/) | Data-driven | GCN | Supervised Learning | [Data](https://aistudio.baidu.com/aistudio/datasetdetail/184778)<br>[Mesh](https://paddle-org.bj.bcebos.com/paddlescience/datasets/CFDGCN/meshes.tar) | [Paper](https://arxiv.org/abs/2007.04439)|
| Force Analysis | [1D Euler Beam Deformation](https://paddlescience-docs.readthedocs.io/en/latest/examples/euler_beam/) | Physics-driven | MLP | Unsupervised Learning | - | - |
| Force Analysis | [2D Plate Deformation](https://paddlescience-docs.readthedocs.io/en/latest/examples/biharmonic2d/) | Physics-driven | MLP | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/2108.07243) |
| Force Analysis | [3D Bracket Deformation](https://paddlescience-docs.readthedocs.io/en/latest/examples/bracket/) | Physics-driven | MLP | Unsupervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/bracket/bracket_dataset.tar) | [Tutorial](https://docs.nvidia.com/deeplearning/modulus/modulus-v2209/user_guide/foundational/linear_elasticity.html) |
| Force Analysis | [Structural Vibration Simulation](https://paddlescience-docs.readthedocs.io/en/latest/examples/phylstm/) | Physics-driven | PhyLSTM | Supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/PhyLSTM/data_boucwen.mat) | [Paper](https://arxiv.org/abs/2002.10253) |
| Force Analysis | [2D Elastoplastic Structure](https://paddlescience-docs.readthedocs.io/en/latest/examples/epnn/) | Physics-driven | EPNN | Unsupervised Learning | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/epnn/dstate-16-plas.dat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/epnn/dstress-16-plas.dat) | [Paper](https://arxiv.org/abs/2204.12088) |
| Force Analysis and Inverse Problem | [3D Vehicle Control Arm Deformation](https://paddlescience-docs.readthedocs.io/en/latest/examples/control_arm/) | Physics-driven | MLP | Unsupervised Learning | - | - |
| Force Analysis and Inverse Problem | [3D Heart Simulation](https://paddlescience-docs.readthedocs.io/en/latest/examples/heart/) | Physics-Data Fusion | PINN | Supervised Learning | - | - |
| Topology Optimization | [2D Topology Optimization](https://paddlescience-docs.readthedocs.io/en/latest/examples/topopt/) | Data-driven | TopOptNN | Supervised Learning | [Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/topopt/top_dataset.h5) | [Paper](https://arxiv.org/pdf/1709.09578) |
| Topology Optimization | [2/3D Topology Optimization](https://paddlescience-docs.readthedocs.io/en/latest/examples/ntopo/) | Physics-driven | DenseSIRENModel | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/2102.10782) |
| Thermal Simulation | [1D Heat Exchanger Thermal Simulation](https://paddlescience-docs.readthedocs.io/en/latest/examples/heat_exchanger/) | Physics-driven | PI-DeepONet | Unsupervised Learning | - | - |
| Thermal Simulation | [2D Thermal Simulation](https://paddlescience-docs.readthedocs.io/en/latest/examples/heat_pinn/) | Physics-driven | PINN | Unsupervised Learning | - | [Paper](https://arxiv.org/abs/1711.10561)|
| Thermal Simulation | [2D Chip Thermal Simulation](https://paddlescience-docs.readthedocs.io/en/latest/examples/chip_heat/) | Physics-driven | PI-DeepONet | Unsupervised Learning | - | [Paper](https://doi.org/10.1063/5.0194245)|

<!-- --8<-- [end:cases_engineering] -->
</details>

<details>
<summary><b>Materials Science</b></summary>

<!-- --8<-- [start:cases_materials] -->

| Problem Type | Case Name | Optimization Method | Model Type | Training Method | Dataset | References |
|-----|---------|-----|---------|----|---------|---------|
| Material Design | [Diffuser Design (Inverse Problem)](https://paddlescience-docs.readthedocs.io/en/latest/examples/hpinns/) | Physics-driven | MLP | Unsupervised Learning | [Train Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/hPINNs/hpinns_holo_train.mat)<br>[Eval Data](https://paddle-org.bj.bcebos.com/paddlescience/datasets/hPINNs/hpinns_holo_valid.mat) | [Paper](https://arxiv.org/pdf/2102.04626.pdf) |
| Crystal Material Property Prediction | [CGCNN](https://paddlescience-docs.readthedocs.io/en/latest/examples/cgcnn/) | Data-driven | GNN | Supervised Learning | [MP](https://next-gen.materialsproject.org/) / [Perovskite](https://cmr.fysik.dtu.dk/cubic_perovskites/cubic_perovskites.html) / [C2DB](https://cmr.fysik.dtu.dk/c2db/c2db.html) / [test](https://paddle-org.bj.bcebos.com/paddlescience/datasets/cgcnn/cgcnn-test.zip) | [Paper](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.120.145301) |
| 2D Material Generation and Database | [ML2DDB](https://paddlescience-docs.readthedocs.io/en/latest/examples/ml2ddb/) | Data-driven | GNN/Diffusion | Supervised Learning | Coming Soon | [Paper](https://arxiv.org/pdf/2507.00584) |

<!-- --8<-- [end:cases_materials] -->
</details>

<details>
<summary><b>Earth Sciences</b></summary>

<!-- --8<-- [start:cases_earth] -->

| Problem Type | Case Name | Optimization Method | Model Type | Training Method | Dataset | References |
|-----|---------|-----|---------|----|---------|---------|
| Meteorological Downscaling | [KMCast](https://paddlescience-docs.readthedocs.io/en/latest/examples/kmcast/) | Data-driven | Diffusion | Supervised Learning | [GFS](https://rda.ucar.edu/datasets/d084006/) | - |
| Weather Forecasting | [Extformer-MoE Weather Forecasting](https://paddlescience-docs.readthedocs.io/en/latest/examples/extformer_moe/) | Data-driven | Transformer | Supervised Learning | [enso](https://tianchi.aliyun.com/dataset/98942) | - |
| Weather Forecasting | [FourCastNet Weather Forecasting](https://paddlescience-docs.readthedocs.io/en/latest/examples/fourcastnet/) | Data-driven | AFNO | Supervised Learning | [ERA5](https://app.globus.org/file-manager?origin_id=945b3c9e-0f8c-11ed-8daf-9f359c660fbd&origin_path=%2F~%2Fdata%2F) | [Paper](https://arxiv.org/pdf/2202.11214.pdf) |
| Weather Forecasting | [NowCastNet Weather Forecasting](https://paddlescience-docs.readthedocs.io/en/latest/examples/nowcastnet/) | Data-driven | GAN | Supervised Learning | [MRMS](https://app.globus.org/file-manager?origin_id=945b3c9e-0f8c-11ed-8daf-9f359c660fbd&origin_path=%2F~%2Fdata%2F) | [Paper](https://www.nature.com/articles/s41586-023-06184-4) |
| Weather Forecasting | [GraphCast Weather Forecasting](https://paddlescience-docs.readthedocs.io/en/latest/examples/graphcast/) | Data-driven | GNN | Supervised Learning | - | [Paper](https://arxiv.org/abs/2212.12794) |
| Weather Forecasting | [GenCast Weather Forecasting](https://paddlescience-docs.readthedocs.io/en/latest/examples/gencast/) | Data-driven | Diffusion+Graph transformer | Supervised Learning | [Gencast](https://console.cloud.google.com/storage/browser/dm_graphcast) | [Paper](https://arxiv.org/abs/2312.15796) |
| Weather Forecasting | [Fuxi Weather Forecasting](https://paddlescience-docs.readthedocs.io/en/latest/examples/fuxi/) | Data-driven | Transformer | Supervised Learning | - | [Paper](https://arxiv.org/abs/2306.12873) |
| Weather Forecasting | [FengWu Weather Forecasting](https://paddlescience-docs.readthedocs.io/en/latest/examples/fengwu/) | Data-driven | Transformer | Supervised Learning | - | [Paper](https://arxiv.org/pdf/2304.02948) |
| Weather Forecasting | [Pangu-Weather Weather Forecasting](https://paddlescience-docs.readthedocs.io/en/latest/examples/pangu_weather/) | Data-driven | Transformer | Supervised Learning | - | [Paper](https://arxiv.org/pdf/2211.02556) |
| Atmospheric Pollutants | [UNet Pollutant Diffusion](https://aistudio.baidu.com/projectdetail/5663515?channel=0&channelType=0&sUid=438690&shared=1&ts=1698221963752) | Data-driven | UNet | Supervised Learning | [Data](https://aistudio.baidu.com/datasetdetail/198102) | - |
| Atmospheric Pollutants | [STAFNet Pollutant Concentration Prediction](https://paddlescience-docs.readthedocs.io/en/latest/examples/stafnet/) | Data-driven | STAFNet | Supervised Learning | [Data](https://quotsoft.net/air) | [Paper](https://link.springer.com/chapter/10.1007/978-3-031-78186-5_22) |
| Weather Forecasting | [DGMR Weather Forecasting](https://paddlescience-docs.readthedocs.io/en/latest/examples/dgmr/) | Data-driven | GAN | Supervised Learning | [UK dataset](https://huggingface.co/datasets/openclimatefix/nimrod-uk-1km) | [Paper](https://arxiv.org/pdf/2104.00954.pdf) |
| Seismic Waveform Inversion | [VelocityGAN Seismic Waveform Inversion](https://paddlescience-docs.readthedocs.io/en/latest/examples/velocity_gan/) | Data-driven | VelocityGAN | Supervised Learning | [OpenFWI](https://openfwi-lanl.github.io/docs/data.html#vel) | [Paper](https://arxiv.org/abs/1809.10262v6) |
| Remote Sensing Image Segmentation | [UNetFormer Remote Sensing Image Segmentation](https://paddlescience-docs.readthedocs.io/en/latest/examples/unetformer/) | Data-driven | UNetFormer | Supervised Learning | [Vaihingen](https://paperswithcode.com/dataset/isprs-vaihingen) | [Paper](https://github.com/WangLibo1995/GeoSeg) |
| Traffic Prediction | [TGCN Traffic Flow Prediction](https://paddlescience-docs.readthedocs.io/en/latest/examples/tgcn/) | Data-driven | GCN & CNN | Supervised Learning | [PEMSD4 & PEMSD8](https://paddle-org.bj.bcebos.com/paddlescience/datasets/tgcn/tgcn_data.zip) | - |
| Weather Forecasting | [Meteoformer Multi-Meteorological Element Prediction](https://paddlescience-docs.readthedocs.io/en/latest/examples/meteoformer/) | Data-driven | Transformer | Supervised Learning | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download) | - |
| Weather Forecasting | [Preformer Short-Term Precipitation Prediction](https://paddlescience-docs.readthedocs.io/en/latest/examples/preformer/) | Data-driven | Transformer | Supervised Learning | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download) | [Paper](https://ieeexplore.ieee.org/document/10288072) |
| Weather Forecasting | [Climateformer Climate Prediction](https://paddlescience-docs.readthedocs.io/en/latest/examples/climateformer/) | Data-driven | Transformer | Supervised Learning | [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download) | - |
| Weather Forecasting | [ClimaX Climate Prediction](https://paddlescience-docs.readthedocs.io/en/latest/examples/climax/) | Data-driven | Transformer | Supervised Learning | [ClimateBench](https://zenodo.org/record/7064308) | [Paper](https://arxiv.org/abs/2301.10343) |
| Generative Model | [Gradient Penalty Application in Image Generation](https://paddlescience-docs.readthedocs.io/en/latest/examples/wgan_gp/) | Data-driven | WGAN GP | Supervised Learning | [Data1](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz)<br>[Data2](http://www.iro.umontreal.ca/~lisa/deep/data/mnist/mnist.pkl.gz) | [Paper](https://github.com/igul222/improved_wgan_training) |
| Remote Sensing Image Segmentation | [UTAE Remote Sensing Time Series Semantic/Panoptic Segmentation](https://paddlescience-docs.readthedocs.io/en/latest/examples/UTAE/) | Data-driven | UTAE | Supervised Learning | [PASTIS](https://zenodo.org/records/5012942) | [Paper](https://arxiv.org/abs/2107.07933) |

<!-- --8<-- [end:cases_earth] -->
</details>

<details>
<summary><b>Chemical Sciences</b></summary>

<!-- --8<-- [start:cases_chemistry] -->

| Problem Type | Case Name | Optimization Method | Model Type | Training Method | Dataset | References |
|-----|---------|-----|---------|----|---------|---------|
| Yield Prediction | [Suzuki-Miyaura Cross-Coupling Reaction Yield Prediction](https://paddlescience-docs.readthedocs.io/en/latest/examples/smc_reac/) | Data-driven | MLP | Supervised Learning | [data_set.xlsx](https://paddle-org.bj.bcebos.com/paddlescience/datasets/SMCReac/data_set.xlsx) | [Paper](https://doi.org/10.1126/science.aap9112) |
| Molecular Graph Generation | [MoFlow](https://paddlescience-docs.readthedocs.io/en/latest/examples/moflow/) | Data-driven | Flow Model | Supervised Learning | [qm9/ zinc250k](https://aistudio.baidu.com/datasetdetail/282687) | [Paper](https://arxiv.org/abs/2006.10137v1) |
| Molecular Property Prediction | [IFM-MLP](https://paddlescience-docs.readthedocs.io/en/latest/examples/ifm/) | Data-driven | MLP | Supervised Learning | [IFM](https://github.com/junxia97/IFM) | [Paper](https://openreview.net/pdf?id=NLFqlDeuzt) |

<!-- --8<-- [end:cases_chemistry] -->
</details>

## 🕘Recent Updates

<details>
<summary><b>Click to expand</b></summary>

<!-- --8<-- [start:update] -->
- **Training Acceleration (Experimental)**: `Solver` supports [Graph Compilation](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#__tabbed_15_2) (`cinn=True`, static graph and CINN full-graph compilation), [jet Forward-Mode Differentiation](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#__tabbed_15_3) (`jet=True`, Taylor-mode forward differentiation) and [CUDA Graph](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#__tabbed_15_4) (`cuda_graph=True`, capturing and replaying the whole training step); up to **25.8x** speedup over eager execution.
- **New Frontier Scientific Computing Examples**: Added native PaddlePaddle [Aurora](https://paddlescience-docs.readthedocs.io/en/latest/examples/aurora/) foundation atmospheric model (ERA5 & Solver workflows), [ClimaX](https://paddlescience-docs.readthedocs.io/en/latest/examples/climax/), [KMCast](https://paddlescience-docs.readthedocs.io/en/latest/examples/kmcast/), [Transolver](https://paddlescience-docs.readthedocs.io/en/latest/examples/transolver/) (car aerodynamics), [MeteoFormer](https://paddlescience-docs.readthedocs.io/en/latest/examples/meteoformer/), [ClimateFormer](https://paddlescience-docs.readthedocs.io/en/latest/examples/climateformer/), [Preformer](https://paddlescience-docs.readthedocs.io/en/latest/examples/preformer/), [UTAE](https://paddlescience-docs.readthedocs.io/en/latest/examples/UTAE/), [xrdmatch](https://paddlescience-docs.readthedocs.io/en/latest/examples/xrdmatch/), [CNN_UTS](https://paddlescience-docs.readthedocs.io/en/latest/examples/CNN_UTS/), [TADF](https://paddlescience-docs.readthedocs.io/en/latest/examples/tadf/), and more.
- **Documentation Upgrade**: Added full English documentation support, and recommend using [DeepWiki](https://deepwiki.com/PaddlePaddle/PaddleScience) to help explore the codebase.
- [MetaX](https://www.metax-tech.com/) and [Tecorigin](http://www.tecorigin.com/cn/index.html) completed phase-1 adaptation with PaddleScience; see [Multi-Hardware Support](https://paddlescience-docs.readthedocs.io/en/latest/multi_device/).
<!-- --8<-- [end:update] -->
</details>

## 🚀Installation & Setup

### Install PaddlePaddle

<!-- --8<-- [start:paddle_install] -->
Please visit the [PaddlePaddle](https://www.paddlepaddle.org.cn/install/quick?docurl=/documentation/docs/en/develop/install/pip/linux-pip.html) website according to your environment. We recommend installing PaddlePaddle <font color="red"><b>3.0+ stable or the latest develop version</b></font>.

After installation, run the following command to verify that PaddlePaddle is installed properly:

``` shell
python -c "import paddle; paddle.utils.run_check()"
```

If you see `PaddlePaddle is installed successfully! Let's start deep learning with PaddlePaddle now.`, PaddlePaddle is ready and you can proceed to install PaddleScience.
<!-- --8<-- [end:paddle_install] -->

### Install PaddleScience

1. Basic installation

    We recommend installing `uv` with the system Python's pip, then creating and activating a project virtual environment. Run the installation commands below inside that environment:

    ``` shell
    python3 -m pip install --user uv # On Windows: py -m pip install --user uv
    uv venv --python 3.10 .venv
    source .venv/bin/activate # On Windows: .venv\Scripts\Activate.ps1
    ```

    **Choose any one of the following three installation methods.**

    - <details open>
      <summary>Git source installation <strong>[Recommended]</strong></summary>

      Clone the PaddleScience repository from GitHub and install it in editable mode:
      <!-- --8<-- [start:git_install] -->
      ``` shell
      git clone -b develop https://github.com/PaddlePaddle/PaddleScience.git
      # If cloning from GitHub is slow, you can use the Gitee mirror:
      # git clone -b develop https://gitee.com/paddlepaddle/PaddleScience.git

      cd PaddleScience

      # install paddlesci in editable mode
      uv pip install -e . --default-index https://pypi.tuna.tsinghua.edu.cn/simple
      ```
        <!-- --8<-- [end:git_install] -->
      </details>

    - <details>
      <summary>PyPI installation (uv)</summary>

        Install the release or nightly build of PaddleScience using `uv`:
        <!-- --8<-- [start:pip_install] -->
        ``` shell
        # release
        uv pip install -U paddlesci --default-index https://pypi.tuna.tsinghua.edu.cn/simple
        # nightly build
        # uv pip install https://paddle-qa.bj.bcebos.com/PaddleScience/whl/latest/dist/paddlesci-0.0.0-py3-none-any.whl --default-index https://pypi.tuna.tsinghua.edu.cn/simple
        ```
        <!-- --8<-- [end:pip_install] -->
      </details>

    - <details>
      <summary>Set PYTHONPATH and install requirements manually</summary>

        If neither method above works in your environment, temporarily add the absolute path of `PaddleScience` to `PYTHONPATH`:

        ``` shell
        cd PaddleScience
        export PYTHONPATH=$PYTHONPATH:$PWD # for Linux / macOS
        set PYTHONPATH=%cd% # for Windows
        uv pip install -r requirements.txt --default-index https://pypi.tuna.tsinghua.edu.cn/simple # manually install requirements
        ```

        Note: this requires no package installation, but `PYTHONPATH` must be re-exported whenever you open a new terminal session.
      </details>

2. Verify installation

    ``` py
    python -c "import ppsci; ppsci.utils.run_check()"
    ```

3. Start using

    ``` py
    import ppsci

    # write your code here...
    ```

For training and evaluation with complex mesh geometry files (`*.stl`, `*.mesh`, `*.obj`), please refer to the full guide: [**Installation & Setup**](https://paddlescience-docs.readthedocs.io/en/latest/install_setup/).

## ⚡️Quick Start

Please refer to [**Quick Start**](https://paddlescience-docs.readthedocs.io/en/latest/quickstart/).

## 🎈Ecosystem Tools

<!-- --8<-- [start:adaptation] -->
In addition to PaddleScience, PaddlePaddle supports a wide range of scientific computing toolkits and foundational libraries:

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

## 💬Support

<!-- --8<-- [start:support] -->
If you have questions or suggestions while using PaddleScience, please start a topic in [**Discussions**](https://github.com/PaddlePaddle/PaddleScience/discussions/new?category=general) or open an [**Issue**](https://github.com/PaddlePaddle/PaddleScience/issues/new/choose). Our maintainers will be glad to help.
<!-- --8<-- [end:support] -->

## ❤️Thanks

<!-- --8<-- [start:thanks] -->
- Parts of PaddleScience's modules and example designs are inspired by outstanding open-source toolkits including [NVIDIA-Modulus](https://github.com/NVIDIA/modulus/tree/main), [DeepXDE](https://github.com/lululxvi/deepxde/tree/master), [PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP/tree/develop), and [PaddleClas](https://github.com/PaddlePaddle/PaddleClas/tree/develop).
<!-- --8<-- [end:thanks] -->

- Part of PaddleScience's code and examples are contributed by the following outstanding community developers (see the full list in [Contributors](https://github.com/PaddlePaddle/PaddleScience/graphs/contributors)):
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
    [GreatV](https://github.com/GreatV)
    ...

## 🤝Partner Organizations

![cooperation](./docs/images/overview/cooperation.png)

## 📜License

<!-- --8<-- [start:license] -->
[Apache License 2.0](https://github.com/PaddlePaddle/PaddleScience/blob/develop/LICENSE)
<!-- --8<-- [end:license] -->
