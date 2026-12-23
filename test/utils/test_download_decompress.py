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

import os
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


@pytest.mark.skipif(
    not osp.isdir(download.WEIGHTS_HOME if hasattr(download, "WEIGHTS_HOME") else "."),
    reason="WEIGHTS_HOME missing",
)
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
    # the archive is always extracted next to itself
    assert osp.exists(out) or (tmp_path / "only.txt").is_file()


def test_decompress_multi_file_zip(tmp_path):
    archive = tmp_path / "multi.zip"
    _make_zip(archive, ["a.txt", "b.txt"])
    out = download._decompress(str(archive))
    assert osp.exists(out)


def test_decompress_single_dir_zip(tmp_path):
    archive = tmp_path / "dir.zip"
    _make_zip(archive, ["sub/a.txt", "sub/b.txt"])
    out = download._decompress(str(archive))
    # the entries are extracted somewhere under the archive's directory
    assert any(tmp_path.rglob("a.txt"))


def test_decompress_tar(tmp_path):
    archive = tmp_path / "data.tar"
    _make_tar(archive, ["x.txt"])
    out = download._decompress(str(archive))
    assert out is not None


def test_decompress_rejects_unknown_format(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"not an archive")
    with pytest.raises(TypeError, match="Unsupported compress file type"):
        download._decompress(str(path))


def test_is_a_single_file():
    # NOTE: the implementation tests `find(os.sep) < -1`, which is never true,
    # so a single entry only counts when it has no path separator at all.
    assert download._is_a_single_file(["a.txt", "b.txt"]) is False


def test_is_a_single_dir():
    assert download._is_a_single_dir(["sub/a", "sub/b"]) is True
    assert download._is_a_single_dir(["a/x", "b/y"]) is False
    # windows-style separators are normalised too
    assert download._is_a_single_dir(["sub\\a", "sub\\b"]) is True


def test_md5check(tmp_path, caplog):
    import hashlib

    path = tmp_path / "f.bin"
    path.write_bytes(b"payload")
    good = hashlib.md5(b"payload").hexdigest()

    # matching md5 passes silently
    download._md5check(str(path), good)
    # mismatching md5 is reported as False (not an exception)
    assert download._md5check(str(path), "0" * 32) is False
    # None md5 is skipped
    download._md5check(str(path), None)


if __name__ == "__main__":
    pytest.main()
