# 欢迎使用 PaddleScience

## 1. 开始安装

### 1.1 从 docker 镜像启动[可选]

=== "从 DockerHub 拉取镜像"

    ``` sh
    # pull image
    docker pull hydrogensulfate/paddlescience

    # create a container named 'paddlescience_container' using the pulled image
    ## docker version < 19.03
    nvidia-docker run --name paddlescience_container --network=host -it --shm-size 64g hydrogensulfate/paddlescience:latest /bin/bash

    ## docker version >= 19.03
    # docker run --name paddlescience_container --gpus all --network=host -it --shm-size 64g hydrogensulfate/paddlescience:latest /bin/bash
    ```

    !!! note

        Dockerhub 拉取的镜像**仅**预装了运行 PaddleScience 所需的依赖包，如 pymesh、open3d，**并不包含 PaddleScience**。
        因此请在镜像拉取和容器构建完成后，参考 [1.4 安装 PaddleScience](#14-paddlescience) 中的步骤，在容器中安装 PaddleScience。

=== "通过 Dockerfile 构建镜像"

    ``` sh
    git clone https://github.com/PaddlePaddle/PaddleScience.git
    cd PaddleScience/docker/
    wget -c https://paddle-org.bj.bcebos.com/paddlescience/docker/pymesh.tar.xz
    bash run.sh
    ```

    如果出现因网络问题导致的 docker 构建时 apt 下载报错，则重复执行 `bash run.sh` 直至构建完成。

    更多关于 Paddle Docker 的安装和使用，请参考 [Docker 安装](https://www.paddlepaddle.org.cn/documentation/docs/zh/install/docker/fromdocker.html)。

### 1.2 Python 环境安装[可选]

推荐使用 [uv](https://docs.astral.sh/uv/) 管理 Python 和项目虚拟环境。uv 可以自动下载所需的 Python 版本，并在项目目录中创建轻量的 `.venv`，无需额外的环境管理器。

使用系统 Python 自带的 pip 安装 uv，然后在 PaddleScience 项目根目录创建 Python 3.12 虚拟环境并激活。如果本机没有 Python 3.12，uv 会自动下载。

=== "Linux / macOS"

    ``` sh
    python3 -m pip install --user uv
    cd PaddleScience
    uv venv --python 3.12 .venv
    source .venv/bin/activate
    ```

=== "Windows PowerShell"

    ``` powershell
    py -m pip install --user uv
    cd PaddleScience
    uv venv --python 3.12 .venv
    .venv\Scripts\Activate.ps1
    ```

后续安装 Python 包时，使用 `uv pip install` 将依赖安装到当前 `.venv` 中。

### 1.3 安装 PaddlePaddle

--8<--
./README.md:paddle_install
--8<--

### 1.4 安装 PaddleScience

#### 1.4.1 安装基础功能

从以下三种安装方式中**任选一种**。

=== "git 源码安装[**推荐**]"

    执行以下命令，从 github 上 clone PaddleScience 源代码，并以 editable 的方式安装 PaddleScience。

    --8<--
    ./README.md:git_install
    --8<--

=== "PyPI 安装（uv）"

    执行以下命令使用 `uv` 从 PyPI 安装最新版本的 PaddleScience。

    --8<--
    ./README.md:pip_install
    --8<--

=== "设置 PYTHONPATH"

    如果在您的环境中，上述两种方式都无法正常安装，则可以选择本方式，在终端内将环境变量 `PYTHONPATH` 临时设置为 `PaddleScience` 的**绝对路径**，如下所示。

    === "Linux"

        ``` sh
        cd PaddleScience/
        export PYTHONPATH=$PYTHONPATH:$PWD
        uv pip install -r requirements.txt --default-index https://pypi.tuna.tsinghua.edu.cn/simple # manually install requirements
        ```

    === "Windows"

        ``` sh
        cd PaddleScience/
        set PYTHONPATH=%PYTHONPATH%;%CD%
        uv pip install -r requirements.txt --default-index https://pypi.tuna.tsinghua.edu.cn/simple # manually install requirements
        ```

    上述方式的优点是步骤简单无需安装，缺点是当环境变量生效的终端被关闭后，需要重新执行上述命令设置 `PYTHONPATH` 才能再次使用 PaddleScience，较为繁琐。

#### 1.4.2 安装Mesh几何[可选]

PaddleScience 提供了两种复杂几何类型，如下所示：

| API 名称 | 支持的文件类型 | 安装方式 | 使用方式 |
| -- | -- | -- | -- |
|[`ppsci.geometry.Mesh`](./api/geometry.md#ppsci.geometry.Mesh) | `.obj`, `.ply`, `.off`, `.stl`, `.mesh`, `.node`, `.poly` and `.msh`| 参考下方的 "PyMesh 安装命令"| `ppsci.geometry.Mesh(mesh_path)`|
|[`ppsci.geometry.SDFMesh`](./api/geometry.md#ppsci.geometry.SDFMesh "实验性功能") | `.stl` | `uv pip install warp-lang 'numpy-stl>=2.16,<2.17'` | `ppsci.geometry.SDFMesh.from_stl(stl_path)` |

!!! warning "相关案例运行说明"

    [Bracket](./examples/bracket.md)、[Aneurysm](./examples/aneurysm.md) 等个别案例使用了 `ppsci.geometry.Mesh` 接口构建复杂几何，因此这些案例运行前需要按照下方给出的命令，安装 open3d、
    pybind11、pysdf、PyMesh 四个依赖库（上述**1.1 从 docker 镜像启动**中已安装上述依赖库）。如使用 `ppsci.geometry.SDFMesh` 接口构建复杂几何，则只需要安装 `warp-lang` 即可。

=== "一键安装[推荐]"

    ```sh
    bash PaddleScience/install_mesh.sh
    ```

=== "手动安装"

    ``` sh
    set -euxo pipefail

    [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]] || {
        echo "Manual installation supports Linux x86_64 only." >&2
        exit 1
    }

    # 确认已激活 Python 3.10～3.12 的 uv 虚拟环境，并具备 Python 开发头文件。
    python -V
    PYTHON_VERSION="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    case "$PYTHON_VERSION" in
        3.10|3.11|3.12) ;;
        *) echo "Expected Python 3.10, 3.11 or 3.12." >&2; exit 1 ;;
    esac
    python -c 'import sys; assert sys.prefix != sys.base_prefix, "Activate a uv virtual environment first"'
    python -c 'import sysconfig; from pathlib import Path; p = Path(sysconfig.get_path("include"), "Python.h"); assert p.is_file(), p'

    # 安装与 install_mesh.sh 一致的 Python 依赖。
    uv pip install "setuptools>=68" wheel \
        --default-index https://pypi.tuna.tsinghua.edu.cn/simple
    uv pip install "numpy>=1.26,<2.0" \
        --default-index https://pypi.tuna.tsinghua.edu.cn/simple
    uv pip install "pybind11==2.13.6" "pysdf==0.1.9" "open3d==0.19.0" \
        --default-index https://pypi.tuna.tsinghua.edu.cn/simple

    # 安装编译工具和系统依赖，自动使用 root 或 sudo。
    export DEBIAN_FRONTEND=noninteractive
    if [[ $EUID -eq 0 ]]; then APT_GET=(apt-get); else APT_GET=(sudo apt-get); fi
    "${APT_GET[@]}" update
    "${APT_GET[@]}" install -y \
        build-essential ca-certificates ccache python3-dev wget \
        libeigen3-dev libgmp-dev libgmpxx4ldbl libmpfr-dev \
        libboost-dev libboost-thread-dev libtbb-dev
    if "${APT_GET[@]}" install -y gcc-9 g++-9; then
        export CC=gcc-9 CXX=g++-9
    else
        export CC=gcc CXX=g++
    fi
    export LDFLAGS="${LDFLAGS:-} -Wl,--allow-multiple-definition"

    # 下载并启用与 install_mesh.sh 相同的 CMake 版本。
    wget -c https://paddle-org.bj.bcebos.com/paddlescience/cmake-3.23.0-linux-x86_64.tar.gz
    tar -zxvf cmake-3.23.0-linux-x86_64.tar.gz
    rm -f cmake-3.23.0-linux-x86_64.tar.gz
    export PATH=$PWD/cmake-3.23.0-linux-x86_64/bin:$PATH

    # 下载并解压 PaddleScience 维护的 PyMesh 源码包。
    wget -c https://paddle-org.bj.bcebos.com/paddlescience/PyMesh.tar.gz
    tar -zxvf PyMesh.tar.gz

    cd PyMesh
    export PYMESH_PATH="$PWD"
    uv pip install -r "$PYMESH_PATH/python/requirements.txt" \
        --default-index https://pypi.tuna.tsinghua.edu.cn/simple

    # 使用外部的现代 pybind11，并显式指定当前虚拟环境的 Python。
    export PYBIND11_CMAKE_DIR="$(python -m pybind11 --cmakedir)"
    export pybind11_DIR="$PYBIND11_CMAKE_DIR"
    export CMAKE_PREFIX_PATH="$PYBIND11_CMAKE_DIR${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
    export PYTHON_EXECUTABLE="$(command -v python)"
    python - <<'PY'
    import sys
    from pathlib import Path

    settings_path = Path("Settings.cmake")
    settings = settings_path.read_text(encoding="utf-8")
    vendored = "add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/pybind11)"
    external = "find_package(pybind11 CONFIG REQUIRED)"
    if vendored in settings:
        settings_path.write_text(settings.replace(vendored, external), encoding="utf-8")
    elif external not in settings:
        raise RuntimeError("Unable to configure external pybind11.")

    cmake_path = Path("python/CMakeLists.txt")
    cmake = cmake_path.read_text(encoding="utf-8")
    if "PYBIND11_ADD_MODULE(PyMesh" in cmake:
        cmake_path.write_text(
            cmake.replace("PYBIND11_ADD_MODULE(PyMesh", "pybind11_add_module(PyMesh"),
            encoding="utf-8",
        )
    elif "pybind11_add_module(PyMesh" not in cmake:
        raise RuntimeError("Unable to update the pybind11 CMake target.")

    setup_path = Path("setup.py")
    setup = setup_path.read_text(encoding="utf-8")
    old = '"cmake .. -DCMAKE_BUILD_TYPE=Release" + cmake_args,'
    new = (
        '"cmake .. -DCMAKE_BUILD_TYPE=Release '
        f"-DPYTHON_EXECUTABLE={sys.executable} "
        '-DPYBIND11_FINDPYTHON=OFF" + cmake_args,'
    )
    if old in setup:
        setup_path.write_text(setup.replace(old, new), encoding="utf-8")
    elif "-DPYTHON_EXECUTABLE=" not in setup:
        raise RuntimeError("Unable to configure the CMake Python executable.")
    PY

    # 构建一次，并在安装时复用已经生成的二进制产物。
    export NUM_CORES="${NUM_CORES:-$(nproc)}"
    export CMAKE_BUILD_PARALLEL_LEVEL="$NUM_CORES"
    export CMAKE_C_COMPILER_LAUNCHER=ccache
    export CMAKE_CXX_COMPILER_LAUNCHER=ccache
    rm -rf "build_${PYTHON_VERSION}"
    python setup.py build
    python setup.py install --skip-build

    # 验证扩展可以从当前虚拟环境正常导入。
    cd ..
    python -c "import numpy, open3d, pymesh, pybind11, pysdf; print(pymesh.__version__)"
    ```

    !!! warning "安装注意事项"

        1. PyMesh 的测试依赖 `nose`，它未适配 Python>=3.10，因此不要执行 `pymesh.test()`；这不影响 `import pymesh` 和正常使用。

        2. 手动安装流程当前仅适用于 Linux x86_64。其他平台建议先参考 `install_mesh.sh` 调整系统依赖和 CMake 平台参数。

#### 1.4.3 安装第三方库[可选]

PaddleScience 提供了多种第三方库供用户在开发时使用，这些库位于 `ppsci/externals` 目录下，可以通过 `git submodule` 命令进行下载、安装，或者直接安装我们提供的 whl 包。以下是具体操作步骤：

=== "安装"

    === "deepali"

        ``` sh
        cd PaddleScience
        git submodule update --init ppsci/externals/deepali
        # install from source(recommended)
        uv pip install -e ppsci/externals/deepali

        # install from whl
        uv pip install https://paddle-qa.bj.bcebos.com/deepali/whl/latest/dist/hf_deepali-0.1.0-py3-none-any.whl
        ```

    === "neuraloperator"

        ``` sh
        cd PaddleScience
        git submodule update --init ppsci/externals/neuraloperator
        # install from source(recommended)
        uv pip install -e ppsci/externals/neuraloperator

        # install from whl
        uv pip install https://paddle-qa.bj.bcebos.com/neuraloperator/whl/cuda11.8/latest/dist/neuraloperator-0.3.0-py3-none-any.whl
        ```

    === "open3d"

        预编译 whl 仅支持 Python 3.10。如果使用 Python 3.12，从源码编译安装。

        ``` sh
        cd PaddleScience
        git submodule update --init ppsci/externals/Open3D
        # 源码编译安装（Python 3.12 推荐）: https://github.com/PFCCLab/Open3D?tab=readme-ov-file#build-and-install

        # 预编译 whl（仅支持 Python 3.10，CUDA 11.8）
        uv pip install https://paddle-qa.bj.bcebos.com/Open3D/whl/cuda11.8/latest/open3d-0.18.0-cp310-cp310-linux_x86_64.whl
        # 预编译 whl（仅支持 Python 3.10，CUDA 12.3）
        uv pip install https://paddle-qa.bj.bcebos.com/Open3D/whl/cuda12.3/latest/open3d-0.18.0-cp310-cp310-linux_x86_64.whl
        ```

    === "paddle_harmonics"

        ``` sh
        cd PaddleScience
        git submodule update --init ppsci/externals/paddle_harmonics
        # install from source(recommended)
        uv pip install -e ppsci/externals/paddle_harmonics

        # install from whl(cuda 118)
        uv pip install https://paddle-qa.bj.bcebos.com/paddle_harmonics/whl/latest/dist/paddle_harmonics-0.1.0-py3-none-any.whl
        ```

    === "paddle_scatter"

        ``` sh
        cd PaddleScience
        git submodule update --init ppsci/externals/paddle_scatter
        # install from source(recommended)
        uv pip install ppsci/externals/paddle_scatter --no-build-isolation
        ```

    === "paddle_sparse"

        ``` sh
        cd PaddleScience
        git submodule update --init ppsci/externals/paddle_sparse
        # install from source(recommended)
        uv pip install ppsci/externals/paddle_sparse --no-build-isolation
        ```

    === "paddle_cluster"

        ``` sh
        cd PaddleScience
        git submodule update --init ppsci/externals/paddle_cluster
        # install from source(recommended)
        uv pip install ppsci/externals/paddle_cluster --no-build-isolation
        ```

    === "tensorly"

        ``` sh
        cd PaddleScience
        git submodule update --init ppsci/externals/tensorly
        # install from source(recommended)
        uv pip install -e ppsci/externals/tensorly

        # install from whl
        uv pip install https://paddle-qa.bj.bcebos.com/tensorly/whl/latest/dist/tensorly-0.9.0-py3-none-any.whl
        ```

    === "warp"

        ``` sh
        cd PaddleScience
        git submodule update --init ppsci/externals/warp
        # install from source(recommended)
        uv pip install -e ppsci/externals/warp

        # install from whl, see: https://nvidia.github.io/warp/installation.html#
        uv pip install warp-lang
        ```

=== "使用"

    以 `tensorly` 为例，使用方法如下：

    ``` python
    >>> from ppsci import externals
    >>> print(externals.__all__)
    ['deepali', 'neuraloperator', 'open3d', 'paddle_harmonics', 'paddle_scatter', 'paddle_sparse', 'paddle_cluster', 'tensorly', 'warp']

    >>> tl = externals.tensorly
    >>> tl.set_backend("paddle")

    >>> x = tl.tensor(np.ones((3, 3)))
    Tensor(shape=[3, 3], dtype=float32, place=Place(gpu:0), stop_gradient=True,
       [[1., 1., 1.],
        [1., 1., 1.],
        [1., 1., 1.]])
    ```

请根据以上步骤下载、安装和使用您所需的第三方库。

## 2. 验证安装

- 执行以下代码，验证安装的 PaddleScience 基础功能是否正常。

    ``` sh
    python -c "import ppsci; ppsci.run_check()"
    ```

    如果出现 `PaddleScience is installed successfully.✨ 🍰 ✨`，则说明安装验证成功。

- [可选]如果已按照 [1.4.2 安装Mesh几何](#142-mesh) 正确安装了 4 个依赖库，则可以执行以下代码，
    验证 PaddleScience 的 `ppsci.geometry.Mesh` 模块是否能正常运行。

    ``` sh
    python -c "import ppsci; ppsci.run_check_mesh()"
    ```

    如果出现 `ppsci.geometry.Mesh module running successfully.✨ 🍰 ✨`，则说明该模块运行正常。

## 3. 开始使用

- 运行内置的案例（以 **ldc2d_unsteady_Re10.py** 为例）

    ``` sh
    cd examples/ldc/
    python ./ldc2d_unsteady_Re10.py
    ```

    ???+ example "终端演示：验证安装与首次运行"

        <div class="asciinema-cast" data-cast="install_verify_first_run.cast" data-poster="npt:0:22"></div>

- 编写自己的案例（假设案例名为 demo）

    推荐在 `examples/` 下新建 `demo` 文件夹，然后在 `demo` 文件夹下新建 `demo.py`，最后在 `demo.py` 文件中使用 PaddleScience 提供的 [API](./api/arch.md) 编写代码。

    ``` py linenums="1" title="examples/demo/demo.py"
    import ppsci

    # write your code here...
    ```

    编写完毕后运行你的代码

    ``` sh
    cd examples/demo
    python ./demo.py
    ```

    如不了解接下来该如何基于 PaddleScience 编写代码，则推荐参考 [**快速开始**](./quickstart.md) 和其他案例的文档、代码，进一步了解如何使用 `ppsci` 下的模块来编写自己的案例。
