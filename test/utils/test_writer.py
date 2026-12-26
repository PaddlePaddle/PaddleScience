# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings

import numpy as np
import paddle
import pytest

from ppsci.utils import reader
from ppsci.utils import writer


def _render_original_tecplot(
    dump_filename,
    data_dict,
    keys,
    num_x,
    num_y,
    alias_dict,
    delimiter,
    t,
    nxy,
):
    fetch_keys = [alias_dict.get(key, key) for key in keys]
    header = ", ".join([f'"{key}"' for key in keys])
    lines = [
        f'title = "{dump_filename}"\n',
        f"variables = {header}\n",
        f"Zone I = {num_y}, J = {num_x}, F = POINT\n",
    ]
    data_cur_time_step = [data_dict[key][t * nxy : (t + 1) * nxy] for key in fetch_keys]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for items in zip(*data_cur_time_step):
            lines.append(delimiter.join([str(float(x)) for x in items]) + "\n")
    return "".join(lines).encode("utf-8")


def test_save_csv_file(tmp_path):
    keys = ["x1", "y1", "z1"]
    alias_dict = {
        "x": "x1",
        "y": "y1",
        "z": "z1",
    }
    data_dict = {
        keys[0]: np.random.randint(0, 255, (10, 1)),
        keys[1]: np.random.rand(10, 1),
        keys[2]: np.random.rand(10, 1),
    }
    csv_path = tmp_path / "test_writer.csv"
    file_path = str(csv_path)
    writer.save_csv_file(
        file_path,
        data_dict,
        keys,
        alias_dict=alias_dict,
        use_header=True,
    )
    assert csv_path.is_file()

    reload_data_dict = reader.load_csv_file(
        file_path,
        keys,
        alias_dict,
    )

    assert data_dict.keys() == reload_data_dict.keys()
    for k in reload_data_dict:
        assert reload_data_dict[k].shape == data_dict[k].shape
        assert np.allclose(reload_data_dict[k], data_dict[k])


@pytest.mark.parametrize("backend", ["numpy", "cpu_tensor", "gpu_tensor"])
@pytest.mark.parametrize("delimiter", [" ", ","])
def test_save_tecplot_file_byte_parity_and_no_deprecation(tmp_path, backend, delimiter):
    if backend == "gpu_tensor" and not (
        paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    ):
        pytest.skip("CUDA device required")

    x_arr = np.array(
        [[-1.0], [-0.0], [0.12345678], [1.5], [2.25], [3.75]], dtype=np.float32
    )
    y_arr = np.array([1.0, 2.0, 3.141592653589793, 1.0, 2.0, -4.5], dtype=np.float64)
    val_arr = np.array([[3], [33], [-333], [3333], [0], [333333]], dtype=np.int32)

    if backend == "numpy":
        data_dict = {"x": x_arr, "y": y_arr, "value": val_arr}
    elif backend == "cpu_tensor":
        with paddle.device.device_guard("cpu"):
            data_dict = {
                "x": paddle.to_tensor(x_arr),
                "y": paddle.to_tensor(y_arr),
                "value": paddle.to_tensor(val_arr),
            }
    else:
        with paddle.device.device_guard("gpu:0"):
            data_dict = {
                "x": paddle.to_tensor(x_arr),
                "y": paddle.to_tensor(y_arr),
                "value": paddle.to_tensor(val_arr),
            }

    keys = ("X", "Y", "value")
    alias_dict = {"X": "x", "Y": "y"}
    out_base = tmp_path / "tecplot_out.dat"

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        writer.save_tecplot_file(
            str(out_base),
            data_dict,
            keys,
            num_x=1,
            num_y=3,
            alias_dict=alias_dict,
            delimiter=delimiter,
            num_timestamps=2,
        )

    for t in range(2):
        dump_path = tmp_path / f"tecplot_out_t-{t}.dat"
        expected = _render_original_tecplot(
            str(dump_path),
            data_dict,
            keys,
            num_x=1,
            num_y=3,
            alias_dict=alias_dict,
            delimiter=delimiter,
            t=t,
            nxy=3,
        )
        assert dump_path.read_bytes() == expected

    # Also verify num_timestamps=1 single-file path
    if backend == "numpy" and delimiter == " ":
        single_base = tmp_path / "tecplot_single.dat"
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            writer.save_tecplot_file(
                str(single_base),
                data_dict,
                keys,
                num_x=2,
                num_y=3,
                alias_dict=alias_dict,
                delimiter=delimiter,
                num_timestamps=1,
            )
        expected_single = _render_original_tecplot(
            str(single_base),
            data_dict,
            keys,
            num_x=2,
            num_y=3,
            alias_dict=alias_dict,
            delimiter=delimiter,
            t=0,
            nxy=6,
        )
        assert single_base.read_bytes() == expected_single


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_save_tecplot_file_bfloat16_byte_parity(tmp_path, device):
    if device == "gpu" and not (
        paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    ):
        pytest.skip("CUDA device required")

    with paddle.device.device_guard(device):
        data_dict = {
            "x": paddle.to_tensor(
                [[1.0], [2.5], [-3.0], [0.0], [0.25], [10.0]], dtype="bfloat16"
            ),
            "u": paddle.to_tensor(
                [[-0.0], [0.125], [-1.5], [3.5], [100.0], [-42.0]], dtype="bfloat16"
            ),
        }
        keys = ("x", "u")
        out_base = tmp_path / f"tecplot_bf16_{device}.dat"
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            writer.save_tecplot_file(
                str(out_base), data_dict, keys, num_x=2, num_y=3, num_timestamps=1
            )
        expected = _render_original_tecplot(
            str(out_base),
            data_dict,
            keys,
            num_x=2,
            num_y=3,
            alias_dict={},
            delimiter=" ",
            t=0,
            nxy=6,
        )
        assert out_base.read_bytes() == expected


if __name__ == "__main__":
    pytest.main()
