# Welcome to PaddleScience

## 1. Installation

### 1.1 Start from Docker Image [Optional]

=== "Pull Image from DockerHub"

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

        The image pulled from Dockerhub **only** pre-installs the dependencies required to run PaddleScience, such as pymesh and open3d, and **does not contain PaddleScience**.
        Therefore, after the image pull and container construction are completed, please refer to the steps in [1.4 Install PaddleScience](#14-install-paddlescience) to install PaddleScience in the container.

=== "Build Image via Dockerfile"

    ``` sh
    git clone https://github.com/PaddlePaddle/PaddleScience.git
    cd PaddleScience/docker/
    wget -c https://paddle-org.bj.bcebos.com/paddlescience/docker/pymesh.tar.xz
    bash run.sh
    ```

    If `apt` download errors occur during the docker build due to network issues, repeat `bash run.sh` until the build completes.

    For more information on the installation and use of Paddle Docker, please refer to [Docker Installation](https://www.paddlepaddle.org.cn/documentation/docs/en/install/docker/fromdocker.html).

### 1.2 Python Environment Installation with uv [Optional]

We recommend [uv](https://docs.astral.sh/uv/) for managing Python and the project virtual environment. uv can download the required Python version and create a lightweight `.venv` in the project directory without an additional environment manager.

Install uv with the system Python's pip, then create and activate a Python 3.12 virtual environment from the PaddleScience project root. uv downloads Python 3.12 automatically when it is not installed.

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

Use `uv pip install` to install subsequent Python packages into the active `.venv`.

### 1.3 Install PaddlePaddle

--8<--
./README_en.md:paddle_install
--8<--

### 1.4 Install PaddleScience

#### 1.4.1 Install Basic Functions

Choose **one** of the following three installation methods.

=== "Git Source Installation [**Recommended**]"

    Execute the following command to clone the PaddleScience source code from github and install PaddleScience in editable mode.

    --8<--
    ./README_en.md:git_install
    --8<--

=== "PyPI Installation (uv)"

    Execute the following command to install the latest version of PaddleScience from PyPI using `uv`.

    --8<--
    ./README_en.md:pip_install
    --8<--

=== "Set PYTHONPATH"

    If neither of the above two methods can be installed properly in your environment, you can choose this method to temporarily set the environment variable `PYTHONPATH` to the **absolute path** of `PaddleScience` in the terminal, as shown below.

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

    The advantage of the above method is that the steps are simple and no installation is required. The disadvantage is that after the terminal where the environment variable takes effect is closed, you need to re-execute the above command to set `PYTHONPATH` to use PaddleScience again, which is cumbersome.

#### 1.4.2 Install Mesh Geometry [Optional]

PaddleScience provides two complex geometry types, as shown below:

| API Name | Supported File Types | Installation Method | Usage Method |
| -- | -- | -- | -- |
|[`ppsci.geometry.Mesh`](./api/geometry.md#ppsci.geometry.Mesh) | `.obj`, `.ply`, `.off`, `.stl`, `.mesh`, `.node`, `.poly` and `.msh`| Refer to "PyMesh Installation Command" below| `ppsci.geometry.Mesh(mesh_path)`|
|[`ppsci.geometry.SDFMesh`](./api/geometry.md#ppsci.geometry.SDFMesh "Experimental Feature") | `.stl` | `uv pip install warp-lang 'numpy-stl>=2.16,<2.17'` | `ppsci.geometry.SDFMesh.from_stl(stl_path)` |

!!! warning "Relevant Example Running Instructions"

    Individual examples such as [Bracket](./examples/bracket.md) and [Aneurysm](./examples/aneurysm.md) use the `ppsci.geometry.Mesh` interface to construct complex geometries, so before running these examples, you need to follow the commands given below to install four dependent libraries: open3d, pybind11, pysdf, and PyMesh (the above dependent libraries have been installed in **1.1 Start from Docker Image**). If you use the `ppsci.geometry.SDFMesh` interface to construct complex geometries, you only need to install `warp-lang`.

=== "One-click Installation [Recommended]"

    ```sh
    bash PaddleScience/install_mesh.sh
    ```

=== "Manual Installation"

    ``` sh
    set -euxo pipefail

    [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]] || {
        echo "Manual installation supports Linux x86_64 only." >&2
        exit 1
    }

    # Verify that a Python 3.10-3.12 uv environment with development headers is active.
    python -V
    PYTHON_VERSION="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    case "$PYTHON_VERSION" in
        3.10|3.11|3.12) ;;
        *) echo "Expected Python 3.10, 3.11 or 3.12." >&2; exit 1 ;;
    esac
    python -c 'import sys; assert sys.prefix != sys.base_prefix, "Activate a uv virtual environment first"'
    python -c 'import sysconfig; from pathlib import Path; p = Path(sysconfig.get_path("include"), "Python.h"); assert p.is_file(), p'

    # Install the same Python dependencies as install_mesh.sh.
    uv pip install "setuptools>=68" wheel \
        --default-index https://pypi.tuna.tsinghua.edu.cn/simple
    uv pip install "numpy>=1.26,<2.0" \
        --default-index https://pypi.tuna.tsinghua.edu.cn/simple
    uv pip install "pybind11==2.13.6" "pysdf==0.1.9" "open3d==0.19.0" \
        --default-index https://pypi.tuna.tsinghua.edu.cn/simple

    # Install build tools and system dependencies using root or sudo automatically.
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

    # Download and enable the same CMake version as install_mesh.sh.
    wget -c https://paddle-org.bj.bcebos.com/paddlescience/cmake-3.23.0-linux-x86_64.tar.gz
    tar -zxvf cmake-3.23.0-linux-x86_64.tar.gz
    rm -f cmake-3.23.0-linux-x86_64.tar.gz
    export PATH=$PWD/cmake-3.23.0-linux-x86_64/bin:$PATH

    # Download and extract the PaddleScience-maintained PyMesh source archive.
    wget -c https://paddle-org.bj.bcebos.com/paddlescience/PyMesh.tar.gz
    tar -zxvf PyMesh.tar.gz

    cd PyMesh
    export PYMESH_PATH="$PWD"
    uv pip install -r "$PYMESH_PATH/python/requirements.txt" \
        --default-index https://pypi.tuna.tsinghua.edu.cn/simple

    # Use the modern external pybind11 and explicitly select this venv's Python.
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

    # Build once and reuse the generated artifacts during installation.
    export NUM_CORES="${NUM_CORES:-$(nproc)}"
    export CMAKE_BUILD_PARALLEL_LEVEL="$NUM_CORES"
    export CMAKE_C_COMPILER_LAUNCHER=ccache
    export CMAKE_CXX_COMPILER_LAUNCHER=ccache
    rm -rf "build_${PYTHON_VERSION}"
    python setup.py build
    python setup.py install --skip-build

    # Verify the extension imports from the current virtual environment.
    cd ..
    python -c "import numpy, open3d, pymesh, pybind11, pysdf; print(pymesh.__version__)"
    ```

    !!! warning "Installation Precautions"

        1. PyMesh's test suite depends on `nose`, which is not compatible with Python>=3.10, so do not run `pymesh.test()`. This does not affect `import pymesh` or normal use.

        2. The manual installation flow currently targets Linux x86_64. On other platforms, first adjust the system dependencies and CMake platform parameters according to `install_mesh.sh`.

#### 1.4.3 Install Third-party Libraries [Optional]

PaddleScience provides a variety of third-party libraries for users to use during development. These libraries are located in the `ppsci/externals` directory and can be downloaded and installed via the `git submodule` command, or directly installed using the whl packages we provide. The specific operation steps are as follows:

=== "Install"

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

        Prebuilt wheels support Python 3.10 only. If you use Python 3.12, build Open3D from source.

        ``` sh
        cd PaddleScience
        git submodule update --init ppsci/externals/Open3D
        # Build from source (recommended for Python 3.12): https://github.com/PFCCLab/Open3D?tab=readme-ov-file#build-and-install

        # Prebuilt wheel (Python 3.10 only, CUDA 11.8)
        uv pip install https://paddle-qa.bj.bcebos.com/Open3D/whl/cuda11.8/latest/open3d-0.18.0-cp310-cp310-linux_x86_64.whl
        # Prebuilt wheel (Python 3.10 only, CUDA 12.3)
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

=== "Usage"

    Taking `tensorly` as an example, the usage method is as follows:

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

Please download, install and use the third-party libraries you need according to the above steps.

## 2. Verify Installation

- Execute the following code to verify whether the basic functions of installed PaddleScience are normal.

    ``` sh
    python -c "import ppsci; ppsci.run_check()"
    ```

    If `PaddleScience is installed successfully.✨ 🍰 ✨` appears, the installation verification is successful.

- [Optional] If the 4 dependent libraries have been correctly installed according to [1.4.2 Install Mesh Geometry](#142-install-mesh-geometry-optional), you can execute the following code to verify whether the `ppsci.geometry.Mesh` module of PaddleScience works properly.

    ``` sh
    python -c "import ppsci; ppsci.run_check_mesh()"
    ```

    If `ppsci.geometry.Mesh module running successfully.✨ 🍰 ✨` appears, the module is running normally.

## 3. Start Using

- Run built-in examples (taking **ldc2d_unsteady_Re10.py** as an example)

    ``` sh
    cd examples/ldc/
    python ./ldc2d_unsteady_Re10.py
    ```

    ???+ example "Terminal Demo: Installation Verification and First Run"

        <div class="asciinema-cast" data-cast="install_verify_first_run.cast" data-poster="npt:0:22"></div>

- Write your own example (assuming the example name is demo)

    It is recommended to create a new `demo` folder under `examples/`, then create `demo.py` in the `demo` folder, and finally use the [API](./api/arch.md) provided by PaddleScience to write code in the `demo.py` file.

    ``` py linenums="1" title="examples/demo/demo.py"
    import ppsci

    # write your code here...
    ```

    After writing, run your code

    ``` sh
    cd examples/demo
    python ./demo.py
    ```

    If you don't know how to write code based on PaddleScience next, it is recommended to refer to [**Quick Start**](./quickstart.md) and documents and codes of other examples to further understand how to use modules under `ppsci` to write your own examples.
