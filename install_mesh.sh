#!/usr/bin/env bash
set -Eeuo pipefail

# Install PyMesh into the active Python 3.10, 3.11, or 3.12 environment.
#
# Usage:
#   source .venv/bin/activate
#   bash install_mesh.sh
#
# The interpreter can also be selected explicitly:
#   PYTHON_BIN=/path/to/venv/bin/python bash install_mesh.sh

PYBIND11_VERSION="${PYBIND11_VERSION:-2.13.6}"
NUMPY_SPEC="${NUMPY_SPEC:-numpy>=1.26,<2.0}"
PYSDF_VERSION="${PYSDF_VERSION:-0.1.9}"
OPEN3D_VERSION="${OPEN3D_VERSION:-0.19.0}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
PYMESH_ARCHIVE_URL="${PYMESH_ARCHIVE_URL:-https://paddle-org.bj.bcebos.com/paddlescience/PyMesh.tar.gz}"
CMAKE_ARCHIVE_URL="${CMAKE_ARCHIVE_URL:-https://paddle-org.bj.bcebos.com/paddlescience/cmake-3.23.0-linux-x86_64.tar.gz}"
KEEP_BUILD_DIR="${KEEP_BUILD_DIR:-0}"
SKIP_APT_UPDATE="${SKIP_APT_UPDATE:-0}"
export PIP_INDEX_URL

die() {
    echo "Error: $*" >&2
    exit 1
}

requested_python="${PYTHON_BIN:-python}"
if ! command -v "${requested_python}" >/dev/null 2>&1; then
    die "Python interpreter '${requested_python}' was not found."
fi
PYTHON_BIN="$(command -v "${requested_python}")"

PYTHON_VERSION="$("${PYTHON_BIN}" -c \
    'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
case "${PYTHON_VERSION}" in
    3.10|3.11|3.12)
        ;;
    *)
        die "Unsupported Python ${PYTHON_VERSION}; expected Python 3.10, 3.11, or 3.12."
        ;;
esac

PYTHON_PREFIX="$("${PYTHON_BIN}" -c 'import sys; print(sys.prefix)')"
PYTHON_BASE_PREFIX="$("${PYTHON_BIN}" -c 'import sys; print(sys.base_prefix)')"
if [[ "${PYTHON_PREFIX}" == "${PYTHON_BASE_PREFIX}" ]]; then
    die "Activate a virtual environment or set PYTHON_BIN to a virtual environment interpreter."
fi

PYTHON_INCLUDE_DIR="$("${PYTHON_BIN}" -c \
    'import sysconfig; print(sysconfig.get_path("include"))')"
if [[ ! -f "${PYTHON_INCLUDE_DIR}/Python.h" ]]; then
    die "Python development headers are missing from ${PYTHON_INCLUDE_DIR}."
fi

NUM_CORES="${NUM_CORES:-$(nproc)}"
if [[ ! "${NUM_CORES}" =~ ^[1-9][0-9]*$ ]]; then
    die "NUM_CORES must be a positive integer, got '${NUM_CORES}'."
fi
export NUM_CORES
export PYTHON_EXECUTABLE="${PYTHON_BIN}"
export DEBIAN_FRONTEND=noninteractive

if [[ "$(uname -s)" != "Linux" ]]; then
    die "This installer currently supports Linux with apt-get."
fi
if [[ "$(uname -m)" != "x86_64" ]]; then
    die "The bundled CMake archive supports x86_64 Linux only."
fi
if ! command -v apt-get >/dev/null 2>&1; then
    die "apt-get is required to install PyMesh's system dependencies."
fi

if [[ "${EUID}" -eq 0 ]]; then
    APT_GET=(apt-get)
elif command -v sudo >/dev/null 2>&1; then
    APT_GET=(sudo apt-get)
else
    die "Run as root or install sudo to install the system dependencies."
fi

echo "==== Step 1: Checking Python environment ===="
"${PYTHON_BIN}" -V
echo "Interpreter: ${PYTHON_BIN}"
echo "Virtual environment: ${PYTHON_PREFIX}"
echo "Build parallelism: ${NUM_CORES}"

echo "==== Step 2: Installing system dependencies ===="
if [[ "${SKIP_APT_UPDATE}" != "1" ]]; then
    "${APT_GET[@]}" update
fi

apt_packages=(
    build-essential
    ca-certificates
    ccache
    python3-dev
    libeigen3-dev
    libgmp-dev
    libgmpxx4ldbl
    libmpfr-dev
    libboost-dev
    libboost-thread-dev
    libtbb-dev
    wget
)

if apt-cache show gcc-9 >/dev/null 2>&1 && apt-cache show g++-9 >/dev/null 2>&1; then
    apt_packages+=(gcc-9 g++-9)
    use_gcc9=1
else
    use_gcc9=0
fi

"${APT_GET[@]}" install -y "${apt_packages[@]}"

if [[ "${use_gcc9}" -eq 1 ]]; then
    export CC=/usr/bin/gcc-9
    export CXX=/usr/bin/g++-9
    echo "Using GCC 9."
else
    export CC="$(command -v gcc)"
    export CXX="$(command -v g++)"
    echo "GCC 9 packages are unavailable; using ${CC}."
fi
export LDFLAGS="${LDFLAGS:-} -Wl,--allow-multiple-definition"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/paddlescience-pymesh.XXXXXX")"
cleanup() {
    status=$?
    trap - EXIT
    cd /

    if [[ "${KEEP_BUILD_DIR}" == "1" ]]; then
        echo "PyMesh build directory kept at ${WORK_DIR}"
    else
        rm -rf "${WORK_DIR}"
        if [[ "${status}" -ne 0 ]]; then
            echo "Build files were removed; rerun with KEEP_BUILD_DIR=1 to inspect them." >&2
        fi
    fi
    exit "${status}"
}
trap cleanup EXIT
cd "${WORK_DIR}"

echo "==== Step 3: Installing a compatible CMake ===="
wget -q --show-progress --continue --tries=3 --timeout=30 \
    "${CMAKE_ARCHIVE_URL}" -O cmake.tar.gz
tar -xzf cmake.tar.gz
export PATH="${WORK_DIR}/cmake-3.23.0-linux-x86_64/bin:${PATH}"
echo "Using $(cmake --version | head -n 1)."

echo "==== Step 4: Downloading and extracting PyMesh ===="
wget -q --show-progress --continue --tries=3 --timeout=30 \
    "${PYMESH_ARCHIVE_URL}" -O PyMesh.tar.gz
tar -xzf PyMesh.tar.gz
cd PyMesh
export PYMESH_PATH="$(pwd)"

echo "==== Step 5: Installing Python dependencies ===="
"${PYTHON_BIN}" -m pip install "setuptools>=68" wheel
"${PYTHON_BIN}" -m pip install "${NUMPY_SPEC}"
"${PYTHON_BIN}" -m pip install -r "${PYMESH_PATH}/python/requirements.txt"
"${PYTHON_BIN}" -m pip install "pybind11==${PYBIND11_VERSION}"
"${PYTHON_BIN}" -m pip install "pysdf==${PYSDF_VERSION}"
"${PYTHON_BIN}" -m pip install "open3d==${OPEN3D_VERSION}"

PYBIND11_CMAKE_DIR="$("${PYTHON_BIN}" -m pybind11 --cmakedir)"
export pybind11_DIR="${PYBIND11_CMAKE_DIR}"
export CMAKE_PREFIX_PATH="${PYBIND11_CMAKE_DIR}${CMAKE_PREFIX_PATH:+:${CMAKE_PREFIX_PATH}}"

echo "==== Step 6: Adapting PyMesh for modern pybind11 and Python ===="
"${PYTHON_BIN}" - <<'PY'
import sys
from pathlib import Path

settings_path = Path("Settings.cmake")
settings = settings_path.read_text(encoding="utf-8")
vendored_pybind = (
    "add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/pybind11)"
)
external_pybind = "find_package(pybind11 CONFIG REQUIRED)"
if vendored_pybind in settings:
    settings = settings.replace(vendored_pybind, external_pybind)
    settings_path.write_text(settings, encoding="utf-8")
elif external_pybind not in settings:
    raise RuntimeError("Unable to configure PyMesh to use external pybind11.")

cmake_path = Path("python/CMakeLists.txt")
cmake = cmake_path.read_text(encoding="utf-8")
if "PYBIND11_ADD_MODULE(PyMesh" in cmake:
    cmake = cmake.replace(
        "PYBIND11_ADD_MODULE(PyMesh",
        "pybind11_add_module(PyMesh",
    )
    cmake_path.write_text(cmake, encoding="utf-8")
elif "pybind11_add_module(PyMesh" not in cmake:
    raise RuntimeError("Unable to update PyMesh's pybind11 CMake target.")

setup_path = Path("setup.py")
setup = setup_path.read_text(encoding="utf-8")
cmake_command = '"cmake .. -DCMAKE_BUILD_TYPE=Release" + cmake_args,'
python_cmake_command = (
    '"cmake .. -DCMAKE_BUILD_TYPE=Release '
    f"-DPYTHON_EXECUTABLE={sys.executable} "
    '-DPYBIND11_FINDPYTHON=OFF" + cmake_args,'
)
if cmake_command in setup:
    setup = setup.replace(cmake_command, python_cmake_command)
    setup_path.write_text(setup, encoding="utf-8")
elif "-DPYTHON_EXECUTABLE=" not in setup:
    raise RuntimeError("Unable to configure PyMesh's CMake Python executable.")
PY

echo "==== Step 7: Building PyMesh ===="
export CMAKE_BUILD_PARALLEL_LEVEL="${NUM_CORES}"
if command -v ccache >/dev/null 2>&1; then
    export CMAKE_C_COMPILER_LAUNCHER=ccache
    export CMAKE_CXX_COMPILER_LAUNCHER=ccache
fi

rm -rf "build_${PYTHON_VERSION}"
"${PYTHON_BIN}" setup.py build

echo "==== Step 8: Installing PyMesh ===="
"${PYTHON_BIN}" setup.py install --skip-build

echo "==== Step 9: Verifying the installation ===="
cd /
"${PYTHON_BIN}" - <<'PY'
import numpy
import open3d
import pymesh
import pybind11
import pysdf

print(f"PyMesh: {pymesh.__version__} ({pymesh.__file__})")
print(f"NumPy: {numpy.__version__}")
print(f"Open3D: {open3d.__version__}")
print(f"pybind11: {pybind11.__version__}")
print(f"pysdf: {pysdf.__file__}")
PY

echo "PyMesh installation completed successfully."

# PyMesh's test suite depends on nose, which does not import on Python 3.12.
# Verify the extension through `import pymesh` above instead of invoking it here.
