# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import shutil
from types import SimpleNamespace

import numpy as np
import paddle
import pytest
import requests

import ppsci
from ppsci.utils import download
from ppsci.utils import save_load


def _make_model():
    return ppsci.arch.MLP(("x",), ("u",), 2, 8)


def _make_optimizer(model):
    return ppsci.optimizer.Adam(1e-3)(model)


def _step_once(model, optimizer):
    """Run one tiny forward/backward/step so optimizer state is populated."""
    x = paddle.rand([4, 1])
    label = paddle.rand([4, 1])
    loss = paddle.nn.functional.mse_loss(model({"x": x})["u"], label)
    loss.backward()
    optimizer.step()
    optimizer.clear_grad()


def _state_to_numpy(model):
    return {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}


def _assert_state_allclose(model, expected):
    state = model.state_dict()
    assert set(state) == set(expected)
    for key, value in state.items():
        np.testing.assert_allclose(
            value.detach().numpy(), expected[key], rtol=1e-6, atol=1e-6
        )


def test_save_load_checkpoint_roundtrip(tmp_path, device):
    model = _make_model()
    optimizer = _make_optimizer(model)
    _step_once(model, optimizer)

    output_dir = str(tmp_path / "out")
    save_load.save_checkpoint(
        model,
        optimizer,
        {"metric": 0.25, "epoch": 3},
        output_dir=output_dir,
        prefix="model",
    )

    ckpt_dir = tmp_path / "out" / "checkpoints"
    for suffix in (".pdparams", ".pdopt", ".pdstates"):
        assert (ckpt_dir / f"model{suffix}").is_file()

    expected_state = _state_to_numpy(model)
    expected_optim_keys = set(optimizer.state_dict().keys())

    new_model = _make_model()
    new_optimizer = _make_optimizer(new_model)
    metric = save_load.load_checkpoint(
        str(ckpt_dir / "model"), new_model, new_optimizer
    )

    assert metric == {"metric": 0.25, "epoch": 3}
    _assert_state_allclose(new_model, expected_state)

    loaded_optim_state = new_optimizer.state_dict()
    assert len(loaded_optim_state) > 0
    assert set(loaded_optim_state.keys()) == expected_optim_keys


def test_save_checkpoint_model_only(tmp_path, device):
    model = _make_model()

    # metric=None -> only model params.
    none_dir = str(tmp_path / "none")
    save_load.save_checkpoint(
        model,
        None,
        None,
        output_dir=none_dir,
        prefix="model_none",
    )
    none_files = set(os.listdir(tmp_path / "none" / "checkpoints"))
    assert none_files == {"model_none.pdparams"}

    # metric={} -> still no .pdstates.
    empty_dir = str(tmp_path / "empty")
    save_load.save_checkpoint(
        model,
        None,
        {},
        output_dir=empty_dir,
        prefix="model_empty",
    )
    empty_files = set(os.listdir(tmp_path / "empty" / "checkpoints"))
    assert empty_files == {"model_empty.pdparams"}


def test_save_checkpoint_none_output_dir_is_noop(tmp_path, device):
    model = _make_model()
    save_load.save_checkpoint(model, None, None, output_dir=None)
    assert list(tmp_path.iterdir()) == []


def test_load_checkpoint_missing_pdparams_raises(tmp_path, device):
    model = _make_model()
    optimizer = _make_optimizer(model)
    with pytest.raises(FileNotFoundError):
        save_load.load_checkpoint(str(tmp_path / "does_not_exist"), model, optimizer)


def test_load_checkpoint_missing_pdopt_raises(tmp_path, device):
    model = _make_model()
    output_dir = str(tmp_path / "out")
    save_load.save_checkpoint(
        model, None, None, output_dir=output_dir, prefix="model_only"
    )

    ckpt_path = tmp_path / "out" / "checkpoints" / "model_only"
    assert ckpt_path.with_suffix(".pdparams").is_file()
    assert not ckpt_path.with_suffix(".pdopt").exists()

    new_model = _make_model()
    new_optimizer = _make_optimizer(new_model)
    with pytest.raises(FileNotFoundError):
        save_load.load_checkpoint(str(ckpt_path), new_model, new_optimizer)


def test_load_pretrain_roundtrip_and_pdparams_suffix(tmp_path, device):
    model = _make_model()
    output_dir = str(tmp_path / "out")
    save_load.save_checkpoint(
        model, None, None, output_dir=output_dir, prefix="pretrain"
    )
    expected_state = _state_to_numpy(model)
    ckpt_path = tmp_path / "out" / "checkpoints" / "pretrain"

    # Without the ".pdparams" suffix.
    model_without_suffix = _make_model()
    save_load.load_pretrain(model_without_suffix, str(ckpt_path))
    _assert_state_allclose(model_without_suffix, expected_state)

    # With the ".pdparams" suffix (exercises the suffix normalization).
    model_with_suffix = _make_model()
    save_load.load_pretrain(model_with_suffix, f"{ckpt_path}.pdparams")
    _assert_state_allclose(model_with_suffix, expected_state)


def test_load_pretrain_missing_path_raises(tmp_path, device):
    model = _make_model()
    with pytest.raises(FileNotFoundError):
        save_load.load_pretrain(model, str(tmp_path / "does_not_exist"))


def test_save_load_checkpoint_with_equation_learnable_params(tmp_path, device):
    pde = ppsci.equation.Vibration(1.0, 4.0, -1.0)
    assert len(pde.learnable_parameters) == 2

    model = _make_model()
    optimizer = _make_optimizer(model)
    output_dir = str(tmp_path / "out")
    save_load.save_checkpoint(
        model,
        optimizer,
        {"epoch": 1},
        output_dir=output_dir,
        prefix="vib",
        equation={"vib": pde},
    )

    ckpt_path = tmp_path / "out" / "checkpoints" / "vib"
    assert ckpt_path.with_suffix(".pdeqn").is_file()
    equation_dict = paddle.load(str(ckpt_path) + ".pdeqn")
    assert "vib" in equation_dict

    new_model = _make_model()
    new_optimizer = _make_optimizer(new_model)
    new_pde = ppsci.equation.Vibration(1.0, 0.0, 0.0)
    save_load.load_checkpoint(
        str(ckpt_path),
        new_model,
        new_optimizer,
        equation={"vib": new_pde},
    )

    saved_state = pde.state_dict()
    loaded_state = new_pde.state_dict()
    assert set(loaded_state) == set(saved_state)
    for key in saved_state:
        np.testing.assert_allclose(
            loaded_state[key].detach().numpy(),
            saved_state[key].detach().numpy(),
            rtol=1e-6,
            atol=1e-6,
        )

    # Saved values correspond to the constructor arguments k1=4.0, k2=-1.0.
    assert float(loaded_state["0"]) == pytest.approx(4.0, abs=1e-6)
    assert float(loaded_state["1"]) == pytest.approx(-1.0, abs=1e-6)


def test_load_checkpoint_without_pdeqn_when_equation_has_no_state(tmp_path, device):
    pde = ppsci.equation.Laplace(2)
    model = _make_model()
    optimizer = _make_optimizer(model)
    output_dir = str(tmp_path / "out")
    save_load.save_checkpoint(model, optimizer, output_dir=output_dir, prefix="no_eq")

    new_model = _make_model()
    new_optimizer = _make_optimizer(new_model)
    warnings = []
    original_warning = save_load.logger.warning
    save_load.logger.warning = lambda message: warnings.append(message)
    try:
        save_load.load_checkpoint(
            str(tmp_path / "out" / "checkpoints" / "no_eq"),
            new_model,
            new_optimizer,
            equation={"laplace": pde},
        )
    finally:
        save_load.logger.warning = original_warning
    assert not any("pdeqn not found" in message for message in warnings)


def test_load_checkpoint_warns_missing_pdeqn_when_equation_has_state(tmp_path, device):
    pde = ppsci.equation.Vibration(1.0, 4.0, -1.0)
    model = _make_model()
    optimizer = _make_optimizer(model)
    output_dir = str(tmp_path / "out")
    save_load.save_checkpoint(model, optimizer, output_dir=output_dir, prefix="need_eq")

    new_model = _make_model()
    new_optimizer = _make_optimizer(new_model)
    warnings = []
    original_warning = save_load.logger.warning
    save_load.logger.warning = lambda message: warnings.append(message)
    try:
        save_load.load_checkpoint(
            str(tmp_path / "out" / "checkpoints" / "need_eq"),
            new_model,
            new_optimizer,
            equation={"vib": pde},
        )
    finally:
        save_load.logger.warning = original_warning
    assert any("pdeqn not found" in message for message in warnings)


def test_load_pretrain_loads_pdeqn(tmp_path, device):
    pde = ppsci.equation.Vibration(1.0, 4.0, -1.0)
    model = _make_model()
    output_dir = str(tmp_path / "out")
    save_load.save_checkpoint(
        model,
        None,
        None,
        output_dir=output_dir,
        prefix="pre_vib",
        equation={"vib": pde},
    )

    ckpt_path = tmp_path / "out" / "checkpoints" / "pre_vib"
    expected_state = _state_to_numpy(model)

    new_model = _make_model()
    new_pde = ppsci.equation.Vibration(1.0, 0.0, 0.0)
    save_load.load_pretrain(new_model, str(ckpt_path), equation={"vib": new_pde})

    _assert_state_allclose(new_model, expected_state)
    loaded_state = new_pde.state_dict()
    assert float(loaded_state["0"]) == pytest.approx(4.0, abs=1e-6)
    assert float(loaded_state["1"]) == pytest.approx(-1.0, abs=1e-6)


def test_save_checkpoint_skips_pdeqn_without_learnable_params(tmp_path, device):
    # Laplace has no learnable parameters, so no .pdeqn sidecar is written.
    pde = ppsci.equation.Laplace(2)
    assert len(pde.learnable_parameters) == 0

    model = _make_model()
    output_dir = str(tmp_path / "out")
    save_load.save_checkpoint(
        model,
        None,
        None,
        output_dir=output_dir,
        prefix="no_vib",
        equation={"laplace": pde},
    )

    ckpt_dir = tmp_path / "out" / "checkpoints"
    assert (ckpt_dir / "no_vib.pdparams").is_file()
    assert not (ckpt_dir / "no_vib.pdeqn").exists()


@pytest.mark.parametrize(
    "equation_factory",
    [
        lambda: None,
        lambda: {"laplace": ppsci.equation.Laplace(2)},
    ],
)
def test_load_pretrain_http_skips_pdeqn_probe_without_learnable_equation(
    tmp_path, monkeypatch, equation_factory
):
    model = _make_model()
    expected_state = _state_to_numpy(model)
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    paddle.save(model.state_dict(), str(remote_dir / "pre.pdparams"))

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(download, "WEIGHTS_HOME", str(cache_dir))

    downloaded_urls = []

    def fake_download(url, path, md5sum=None, check_exist=True):
        downloaded_urls.append(url)
        os.makedirs(path, exist_ok=True)
        fname = os.path.split(url)[-1]
        dst = os.path.join(path, fname)
        shutil.copyfile(remote_dir / fname, dst)
        return dst

    head_calls = []

    def fake_head(url, timeout=None):
        head_calls.append((url, timeout))
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(download, "_download", fake_download)
    monkeypatch.setattr(requests, "head", fake_head)

    url = "https://example.com/weights/pre.pdparams"
    new_model = _make_model()
    save_load.load_pretrain(new_model, url, equation=equation_factory())

    assert head_calls == []
    assert downloaded_urls == [url]
    for key, value in new_model.state_dict().items():
        np.testing.assert_allclose(
            value.detach().numpy(), expected_state[key], rtol=0.0, atol=0.0
        )


def test_load_pretrain_http_non_pdparams_url_skips_probe_and_duplicate_download(
    tmp_path, monkeypatch
):
    model = _make_model()
    expected_state = _state_to_numpy(model)
    output_dir = str(tmp_path / "out")
    save_load.save_checkpoint(
        model, None, None, output_dir=output_dir, prefix="pre_stem"
    )
    local_stem = str(tmp_path / "out" / "checkpoints" / "pre_stem")

    get_calls = []

    def fake_get_weights(url, md5sum=None):
        get_calls.append(url)
        return local_stem

    head_calls = []

    def fake_head(url, timeout=None):
        head_calls.append((url, timeout))
        return SimpleNamespace(status_code=200)

    download_calls = []

    def fake_download(url, path, md5sum=None, check_exist=True):
        download_calls.append(url)
        return os.path.join(path, os.path.split(url)[-1])

    monkeypatch.setattr(download, "get_weights_path_from_url", fake_get_weights)
    monkeypatch.setattr(download, "_download", fake_download)
    monkeypatch.setattr(requests, "head", fake_head)

    url = "https://example.com/weights/pre_stem"
    new_model = _make_model()
    new_pde = ppsci.equation.Vibration(1.0, 0.0, 0.0)
    save_load.load_pretrain(new_model, url, equation={"vib": new_pde})

    assert head_calls == []
    assert get_calls == [url]
    assert download_calls == []
    for key, value in new_model.state_dict().items():
        np.testing.assert_allclose(
            value.detach().numpy(), expected_state[key], rtol=0.0, atol=0.0
        )


@pytest.mark.parametrize("probe_outcome", ["200", "404", "500", "request_exception"])
def test_load_pretrain_http_pdeqn_probe_outcomes_and_cache(
    tmp_path, monkeypatch, probe_outcome
):
    pde = ppsci.equation.Vibration(1.0, 4.0, -1.0)
    model = _make_model()
    expected_state = _state_to_numpy(model)
    remote_dir = tmp_path / "remote"
    remote_dir.mkdir()
    paddle.save(model.state_dict(), str(remote_dir / "pre.pdparams"))
    paddle.save({"vib": pde.state_dict()}, str(remote_dir / "pre.pdeqn"))

    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(download, "WEIGHTS_HOME", str(cache_dir))
    monkeypatch.setenv("PADDLE_RANK_IN_NODE", "0")
    monkeypatch.setattr(paddle.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(paddle.distributed, "get_world_size", lambda: 2)

    barrier_count = 0

    def fake_barrier():
        nonlocal barrier_count
        barrier_count += 1

    monkeypatch.setattr(paddle.distributed, "barrier", fake_barrier)

    downloaded_urls = []

    def fake_download(url, path, md5sum=None, check_exist=True):
        downloaded_urls.append(url)
        os.makedirs(path, exist_ok=True)
        fname = os.path.split(url)[-1]
        dst = os.path.join(path, fname)
        shutil.copyfile(remote_dir / fname, dst)
        return dst

    head_calls = []

    def fake_head(url, timeout=None):
        head_calls.append((url, timeout))
        if probe_outcome == "200":
            return SimpleNamespace(status_code=200)
        if probe_outcome == "404":
            return SimpleNamespace(status_code=404)
        if probe_outcome == "500":
            return SimpleNamespace(status_code=500)
        raise requests.Timeout("timed out")

    monkeypatch.setattr(download, "_download", fake_download)
    monkeypatch.setattr(requests, "head", fake_head)

    # Also verify suffix-only replacement when ".pdparams" appears in a directory segment.
    url = "https://example.com/v1.pdparams/pre.pdparams"
    expected_eqn_url = "https://example.com/v1.pdparams/pre.pdeqn"

    new_model = _make_model()
    new_pde = ppsci.equation.Vibration(1.0, 0.0, 0.0)
    if probe_outcome == "500":
        with pytest.raises(RuntimeError) as exc_info:
            save_load.load_pretrain(new_model, url, equation={"vib": new_pde})
        assert str(exc_info.value) == f"Failed to check {expected_eqn_url}: HTTP 500"
        assert head_calls == [(expected_eqn_url, 5)]
        assert barrier_count == 2
        assert downloaded_urls == [url]
        assert not (cache_dir / "pre.pdeqn").exists()
        return

    if probe_outcome == "request_exception":
        with pytest.raises(requests.Timeout, match="timed out"):
            save_load.load_pretrain(new_model, url, equation={"vib": new_pde})
        assert head_calls == [(expected_eqn_url, 5)]
        assert barrier_count == 2
        assert downloaded_urls == [url]
        assert not (cache_dir / "pre.pdeqn").exists()
        return

    save_load.load_pretrain(new_model, url, equation={"vib": new_pde})

    assert head_calls == [(expected_eqn_url, 5)]
    assert barrier_count == 2
    for key, value in new_model.state_dict().items():
        np.testing.assert_allclose(
            value.detach().numpy(), expected_state[key], rtol=0.0, atol=0.0
        )

    loaded_eqn = new_pde.state_dict()
    if probe_outcome == "200":
        assert downloaded_urls == [url, expected_eqn_url]
        np.testing.assert_allclose(
            loaded_eqn["0"].detach().numpy(),
            pde.state_dict()["0"].detach().numpy(),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            loaded_eqn["1"].detach().numpy(),
            pde.state_dict()["1"].detach().numpy(),
            rtol=0.0,
            atol=0.0,
        )

        # Second call with cached .pdeqn must not probe or download again.
        head_calls.clear()
        downloaded_urls.clear()
        barrier_count = 0
        cached_model = _make_model()
        cached_pde = ppsci.equation.Vibration(1.0, 0.0, 0.0)
        save_load.load_pretrain(cached_model, url, equation={"vib": cached_pde})
        assert head_calls == []
        assert downloaded_urls == []
        assert barrier_count == 2
    else:
        assert downloaded_urls == [url]
        assert not (cache_dir / "pre.pdeqn").exists()
        assert float(loaded_eqn["0"]) == 0.0
        assert float(loaded_eqn["1"]) == 0.0


def test_load_pretrain_http_non_master_rank_skips_probe_and_hits_single_barrier(
    tmp_path, monkeypatch
):
    pde = ppsci.equation.Vibration(1.0, 4.0, -1.0)
    model = _make_model()
    expected_state = _state_to_numpy(model)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    # Pre-populate local cache as if rank 0 downloaded both files before barrier.
    paddle.save(model.state_dict(), str(cache_dir / "pre.pdparams"))
    paddle.save({"vib": pde.state_dict()}, str(cache_dir / "pre.pdeqn"))

    monkeypatch.setattr(download, "WEIGHTS_HOME", str(cache_dir))
    monkeypatch.setenv("PADDLE_RANK_IN_NODE", "1")
    monkeypatch.setattr(paddle.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(paddle.distributed, "get_world_size", lambda: 2)

    barrier_count = 0

    def fake_barrier():
        nonlocal barrier_count
        barrier_count += 1

    head_calls = []
    download_calls = []

    monkeypatch.setattr(paddle.distributed, "barrier", fake_barrier)
    monkeypatch.setattr(
        requests, "head", lambda url, timeout=None: head_calls.append(url)
    )
    monkeypatch.setattr(
        download,
        "_download",
        lambda url, path, md5sum=None, check_exist=True: download_calls.append(url),
    )

    url = "https://example.com/weights/pre.pdparams"
    new_model = _make_model()
    new_pde = ppsci.equation.Vibration(1.0, 0.0, 0.0)
    save_load.load_pretrain(new_model, url, equation={"vib": new_pde})

    assert head_calls == []
    assert download_calls == []
    # 1 barrier from download.get_weights_path_from_url + 1 barrier from .pdeqn RankZeroOnly.
    assert barrier_count == 2
    for key, value in new_model.state_dict().items():
        np.testing.assert_allclose(
            value.detach().numpy(), expected_state[key], rtol=0.0, atol=0.0
        )
    np.testing.assert_allclose(
        new_pde.state_dict()["0"].detach().numpy(),
        pde.state_dict()["0"].detach().numpy(),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        new_pde.state_dict()["1"].detach().numpy(),
        pde.state_dict()["1"].detach().numpy(),
        rtol=0.0,
        atol=0.0,
    )


if __name__ == "__main__":
    pytest.main()
