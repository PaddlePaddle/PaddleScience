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
[🆕 Recent Updates](#recent-updates) |
[🤔 Feedback](https://github.com/PaddlePaddle/PaddleScience/issues/new/choose)

<!-- --8<-- [start:announcement] -->
<!-- --8<-- [end:announcement] -->

## 👀Description

<!-- --8<-- [start:description] -->
PaddleScience is a scientific computing toolkit built on the deep learning framework PaddlePaddle. Leveraging deep neural networks and PaddlePaddle's automatic (higher-order) differentiation engine, it addresses problems across physics, chemistry, meteorology, and engineering. It supports physics-driven, data-driven, and physics-data hybrid solving paradigms, and provides clean APIs and comprehensive documentation for both end users and secondary development.

> Recommended for exploring the codebase with AI 👉[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/PaddlePaddle/PaddleScience)
<!-- --8<-- [end:description] -->

## ✨Feature

<!-- --8<-- [start:feature] -->
- Supports **[training acceleration](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#28-training-acceleration)** ⚡ (experimental): enable **[graph compilation](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#281-graph-compilation)**, **[jet forward-mode differentiation](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#282-jet-forward-mode-differentiation)**, and **[CUDA Graph](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#283-cuda-graph)** with a single line of configuration. The three are independent and can be combined to significantly speed up training.
- Supports **[experiment source tracking](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#112-save-experiment-code-snapshot)** and **[one-click parallel experiment launching](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#114-automate-experiments)** to boost research productivity.
- Supports sampling and Boolean operations on both primitive geometries and complex STL meshes.
- Supports Dirichlet, Neumann, Robin, and custom boundary conditions.
- Supports physics-driven, data-driven, and hybrid solving paradigms across 20+ cases in fluid dynamics, structural mechanics, meteorology, materials, and chemistry.
- Supports structured logging and visualization output.
- Provides full type hints, end-to-end user & contributor documentation, and quick-start AI Studio projects for classic cases.
- Supports SymPy-based symbolic equation definitions and coupled equation systems.
- More features are actively under development...
<!-- --8<-- [end:feature] -->

## 📝Case List

See the full interactive case catalog in the [PaddleScience Documentation](https://paddlescience-docs.readthedocs.io/en/latest/).

## 🕘Recent Updates

<details>
<summary><b>Click to expand</b></summary>

<!-- --8<-- [start:update] -->
- **Graph Compilation Acceleration (Experimental)**: `Solver` supports `cinn=True` for static graph and CINN full-graph compilation, delivering a **7.2x** end-to-end speedup on [SPINN](https://paddlescience-docs.readthedocs.io/en/latest/examples/spinn/) (see [Graph Compilation](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#28-training-acceleration)).
- **jet Forward-Mode Differentiation (Experimental)**: `Solver` supports `jet=True` for Taylor-mode forward differentiation, speeding up each training step by 1.7-2.0x on high-order derivative equations such as [Euler Beam](https://paddlescience-docs.readthedocs.io/en/latest/examples/euler_beam/) and [Biharmonic2D](https://paddlescience-docs.readthedocs.io/en/latest/examples/biharmonic2d/), with further gains when combined with compilation (see [jet Forward-Mode Differentiation](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#282-jet-forward-mode-differentiation)).
- **CUDA Graph (Experimental)**: `Solver` supports `cuda_graph=True` to capture and replay the whole training step, giving a further 3.5-7.7x per-step speedup on [gPINN](https://paddlescience-docs.readthedocs.io/en/latest/examples/gpinn/) with identical accuracy; combined with compilation and jet, the overall speedup reaches **25.8x** over eager execution (see [CUDA Graph](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#283-cuda-graph)).
- **New Frontier Scientific Computing Examples**: Added native PaddlePaddle [Aurora](https://paddlescience-docs.readthedocs.io/en/latest/examples/aurora/) foundation atmospheric model (ERA5 & Solver workflows), [ClimaX](https://paddlescience-docs.readthedocs.io/en/latest/examples/climax/), [KMCast](https://paddlescience-docs.readthedocs.io/en/latest/examples/kmcast/), [Transolver](https://paddlescience-docs.readthedocs.io/en/latest/examples/transolver/) (car aerodynamics), [MeteoFormer](https://paddlescience-docs.readthedocs.io/en/latest/examples/meteoformer/), [ClimateFormer](https://paddlescience-docs.readthedocs.io/en/latest/examples/climateformer/), [Preformer](https://paddlescience-docs.readthedocs.io/en/latest/examples/preformer/), [UTAE](https://paddlescience-docs.readthedocs.io/en/latest/examples/UTAE/), [xrdmatch](https://paddlescience-docs.readthedocs.io/en/latest/examples/xrdmatch/), [CNN_UTS](https://paddlescience-docs.readthedocs.io/en/latest/examples/CNN_UTS/), [TADF](https://paddlescience-docs.readthedocs.io/en/latest/examples/tadf/), and more.
- **Documentation Upgrade**: Added full English documentation support and [DeepWiki](https://deepwiki.com/PaddlePaddle/PaddleScience) integration.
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

        Install the release or nightly build of PaddleScience from PyPI using `uv`:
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

- Part of PaddleScience's code and examples are contributed by community developers (see the full list in [Contributors](https://github.com/PaddlePaddle/PaddleScience/graphs/contributors)).

## 🤝Partner Organizations

![cooperation](./docs/images/overview/cooperation.png)

## 📜License

<!-- --8<-- [start:license] -->
[Apache License 2.0](https://github.com/PaddlePaddle/PaddleScience/blob/develop/LICENSE)
<!-- --8<-- [end:license] -->
