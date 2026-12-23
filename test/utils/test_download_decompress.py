# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline tests for the download helpers (no network)."""

import os.path as osp
import tarfile
import zipfile

import pytest

from ppsci.utils import download


def test_is_url():
    assert download.is_url("http://a.b/c")
    assert download.is_url("https://a.b/c")
    assert not download.is_url("/local/path")
    assert not download.is_url("ftp://a.b/c")


def test_map_path():
    mapped = download._map_path("https://host/dir/file.zip", "/root")
    assert mapped == osp.join("/root", "file.zip")


def test_get_weights_path_uses_cache(tmp_path, monkeypatch):
    """An already-downloaded weight is returned from the cache untouched."""
    cache = tmp_path / "weights"
    cache.mkdir()
    (cache / "w.zip").write_bytes(b"cached")

    monkeypatch.setattr(download, "WEIGHTS_HOME", str(cache))
    path = download.get_weights_path_from_url("https://host/w.zip")
    assert path == osp.join(str(cache), "w.zip")


def _make_zip(path, names):
    with zipfile.ZipFile(path, "w") as zf:
        for name in names:
            zf.writestr(name, "data")


def _make_tar(path, names):
    with tarfile.open(path, "w") as tf:
        for name in names:
            info = tarfile.TarInfo(name)
            data = b"data"
            info.size = len(data)
            import io

            tf.addfile(info, io.BytesIO(data))


def test_decompress_single_file_zip(tmp_path):
    archive = tmp_path / "single.zip"
    _make_zip(archive, ["only.txt"])
    out = download._decompress(str(archive))
    assert out == osp.join(str(tmp_path), "only.txt")
    assert osp.isfile(out)


def test_decompress_multi_file_zip(tmp_path):
    archive = tmp_path / "multi.zip"
    _make_zip(archive, ["a.txt", "b.txt"])
    out = download._decompress(str(archive))
    assert out == osp.join(str(tmp_path), "multi")
    assert osp.isdir(out)
    assert (tmp_path / "multi" / "a.txt").is_file()


def test_decompress_single_dir_zip(tmp_path):
    archive = tmp_path / "dir.zip"
    _make_zip(archive, ["sub/a.txt", "sub/b.txt"])
    out = download._decompress(str(archive))
    assert out == osp.join(str(tmp_path), "sub")
    assert osp.isdir(out)
    assert (tmp_path / "sub" / "a.txt").is_file()


def test_decompress_tar(tmp_path):
    archive = tmp_path / "data.tar"
    _make_tar(archive, ["x.txt"])
    out = download._decompress(str(archive))
    assert out == osp.join(str(tmp_path), "x.txt")
    assert osp.isfile(out)

    dir_archive = tmp_path / "dir_data.tar"
    _make_tar(dir_archive, ["pkg/x.txt", "pkg/y.txt"])
    dir_out = download._decompress(str(dir_archive))
    assert dir_out == osp.join(str(tmp_path), "pkg")
    assert osp.isdir(dir_out)


def test_decompress_rejects_unknown_format(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"not an archive")
    with pytest.raises(TypeError, match="Unsupported compress file type"):
        download._decompress(str(path))


def test_is_a_single_file():
    assert download._is_a_single_file(["a.txt"]) is True
    assert download._is_a_single_file(["sub/a.txt"]) is False
    assert download._is_a_single_file(["a.txt", "b.txt"]) is False
    assert download._is_a_single_file([]) is False


def test_get_path_from_url_non_master_returns_decompressed_path(tmp_path, monkeypatch):
    archive = tmp_path / "dir.zip"
    _make_zip(archive, ["sub/a.txt", "sub/b.txt"])
    monkeypatch.setenv("PADDLE_RANK_IN_NODE", "1")
    out = download.get_path_from_url(
        "https://host/dir.zip", str(tmp_path), check_exist=True, decompress=True
    )
    assert out == osp.join(str(tmp_path), "sub")


def test_is_a_single_dir():
    assert download._is_a_single_dir(["sub/a", "sub/b"]) is True
    assert download._is_a_single_dir(["a/x", "b/y"]) is False
    # windows-style separators are normalised too
    assert download._is_a_single_dir(["sub\\a", "sub\\b"]) is True


def test_md5check(tmp_path):
    import hashlib

    path = tmp_path / "f.bin"
    path.write_bytes(b"payload")
    good = hashlib.md5(b"payload").hexdigest()

    # matching md5 returns True
    assert download._md5check(str(path), good) is True
    # mismatching md5 is reported as False (not an exception)
    assert download._md5check(str(path), "0" * 32) is False
    # None md5 skips hashing and returns True
    assert download._md5check(str(path), None) is True


if __name__ == "__main__":
    pytest.main()
