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

"""Download tests against a local HTTP server (no external network)."""

import hashlib
import http.server
import os
import threading
from pathlib import Path

import pytest

from ppsci.utils import download

_PAYLOAD = b"ppsci-download-payload" * 64


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/missing.bin":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(_PAYLOAD)))
        self.end_headers()
        self.wfile.write(_PAYLOAD)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def http_base():
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            yield f"http://{host}:{port}"
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_download_fetches_file(tmp_path, http_base):
    path = download._download(f"{http_base}/weights.bin", str(tmp_path))
    assert os.path.isfile(path)
    with open(path, "rb") as f:
        assert f.read() == _PAYLOAD
    # the temp file used mid-download is cleaned up
    assert not os.path.exists(path + "_tmp")

    # second call is a no-op (already present)
    again = download._download(f"{http_base}/weights.bin", str(tmp_path))
    assert again == path


def test_download_checks_md5(tmp_path, http_base):
    good = hashlib.md5(_PAYLOAD).hexdigest()
    path = download._download(f"{http_base}/ok.bin", str(tmp_path), md5sum=good)
    assert os.path.isfile(path)


def test_download_raises_on_bad_status(tmp_path, http_base):
    with pytest.raises(RuntimeError, match="failed with code 404"):
        download._download(f"{http_base}/missing.bin", str(tmp_path))


def test_download_retries_then_raises(tmp_path, monkeypatch, http_base):
    """A connection error is retried up to the limit and then reported."""
    import time as _time

    monkeypatch.setattr(download, "DOWNLOAD_RETRY_LIMIT", 1)
    monkeypatch.setattr(_time, "sleep", lambda *_: None)

    def _boom(*args, **kwargs):
        raise ConnectionError("simulated")

    monkeypatch.setattr(download.requests, "get", _boom)
    with pytest.raises(RuntimeError, match="Retry limit reached"):
        download._download(f"{http_base}/unreachable.bin", str(tmp_path))


def test_get_path_from_url_downloads(tmp_path, http_base, monkeypatch):
    path = download.get_path_from_url(
        f"{http_base}/pkg.bin", str(tmp_path), check_exist=False, decompress=False
    )
    assert os.path.isfile(path)

    # with check_exist=True on an existing file it should return immediately
    path2 = download.get_path_from_url(f"{http_base}/pkg.bin", str(tmp_path))
    assert path2 == path

    # with check_exist=False on an existing stale file it must re-download
    with open(path, "wb") as f:
        f.write(b"stale")
    path3 = download.get_path_from_url(
        f"{http_base}/pkg.bin", str(tmp_path), check_exist=False, decompress=False
    )
    assert path3 == path
    with open(path3, "rb") as f:
        assert f.read() == _PAYLOAD


def test_get_path_from_url_decompresses(tmp_path):
    import zipfile

    archive = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a.txt", "data")

    class _ZipHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            data = archive.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ZipHandler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            dst = tmp_path / "dst"
            dst.mkdir()
            result = download.get_path_from_url(
                f"http://{host}:{port}/bundle.zip",
                str(dst),
                check_exist=False,
                decompress=True,
            )
            assert result == str(dst / "a.txt")
            assert os.path.isfile(result)
            assert Path(result).read_text(encoding="utf-8") == "data"
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_get_path_from_url_enters_rank_zero_barrier_on_cache_hit(
    tmp_path, http_base, monkeypatch
):
    """get_path_from_url must enter RankZeroOnly on both cache miss and cache hit."""
    entries = []
    orig_rzo = download.misc.RankZeroOnly

    class _TrackingRZO(orig_rzo):
        def __enter__(self):
            entries.append(self.rank)
            return super().__enter__()

    monkeypatch.setattr(download.misc, "RankZeroOnly", _TrackingRZO)

    p1 = download.get_path_from_url(
        f"{http_base}/cached.bin", str(tmp_path), check_exist=True, decompress=False
    )
    p2 = download.get_path_from_url(
        f"{http_base}/cached.bin", str(tmp_path), check_exist=True, decompress=False
    )
    assert p1 == p2
    assert len(entries) == 2


def test_uncompress_file_tar_blocks_traversal_and_symlink_escape(tmp_path, monkeypatch):
    """_uncompress_file_tar extracts safe archives and blocks Tar Slip attacks."""
    import io
    import tarfile

    # 1) Safe archive extracts cleanly (both absolute path and relative filename)
    safe_dir = tmp_path / "safe"
    safe_dir.mkdir()
    safe_tar = safe_dir / "ok.tar"
    with tarfile.open(safe_tar, "w") as tf:
        payload = b"hello-ppsci"
        info = tarfile.TarInfo("pkg/data.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    out_path = download._uncompress_file_tar(str(safe_tar))
    assert (safe_dir / "pkg" / "data.txt").read_bytes() == b"hello-ppsci"
    assert os.path.isdir(out_path)

    rel_dir = tmp_path / "safe_rel"
    rel_dir.mkdir()
    (rel_dir / "ok.tar").write_bytes(safe_tar.read_bytes())
    monkeypatch.chdir(rel_dir)
    rel_out = download._uncompress_file_tar("ok.tar")
    assert (rel_dir / "pkg" / "data.txt").read_bytes() == b"hello-ppsci"
    assert os.path.isdir(rel_out)

    # 2) Path traversal member (../escape.txt) must be rejected before writing
    bad_dir = tmp_path / "bad_path"
    bad_dir.mkdir()
    bad_tar = bad_dir / "evil.tar"
    with tarfile.open(bad_tar, "w") as tf:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 4
        tf.addfile(info, io.BytesIO(b"evil"))
    with pytest.raises(tarfile.FilterError):
        download._uncompress_file_tar(str(bad_tar))
    assert not (tmp_path / "escape.txt").exists()

    # 3) Symlink pointing outside destination must be rejected
    sym_dir = tmp_path / "bad_sym"
    sym_dir.mkdir()
    sym_tar = sym_dir / "sym.tar"
    with tarfile.open(sym_tar, "w") as tf:
        info = tarfile.TarInfo("pkg/link")
        info.type = tarfile.SYMTYPE
        info.linkname = "../../outside.txt"
        tf.addfile(info)
    with pytest.raises(tarfile.FilterError):
        download._uncompress_file_tar(str(sym_tar))
    assert not (sym_dir / "pkg" / "link").exists()

    # 4) Two-step symlink chain escaping destination must be rejected
    chain_dir = tmp_path / "bad_chain"
    chain_dir.mkdir()
    chain_tar = chain_dir / "chain.tar"
    with tarfile.open(chain_tar, "w") as tf:
        for dirname in ("a", "a/b"):
            dinfo = tarfile.TarInfo(dirname)
            dinfo.type = tarfile.DIRTYPE
            tf.addfile(dinfo)
        s1 = tarfile.TarInfo("a/b/s1")
        s1.type = tarfile.SYMTYPE
        s1.linkname = ".."
        tf.addfile(s1)
        s2 = tarfile.TarInfo("a/b/s1/s2")
        s2.type = tarfile.SYMTYPE
        s2.linkname = "../.."
        tf.addfile(s2)
        pwn = tarfile.TarInfo("a/b/s1/s2/pwned.txt")
        pwn.size = 3
        tf.addfile(pwn, io.BytesIO(b"pwn"))
    with pytest.raises(tarfile.FilterError):
        download._uncompress_file_tar(str(chain_tar))
    assert not (tmp_path / "pwned.txt").exists()

    # 5) Special files (FIFO) must be rejected
    fifo_dir = tmp_path / "bad_fifo"
    fifo_dir.mkdir()
    fifo_tar = fifo_dir / "fifo.tar"
    with tarfile.open(fifo_tar, "w") as tf:
        finfo = tarfile.TarInfo("pkg/pipe")
        finfo.type = tarfile.FIFOTYPE
        tf.addfile(finfo)
    with pytest.raises(tarfile.FilterError):
        download._uncompress_file_tar(str(fifo_tar))
    assert not (fifo_dir / "pkg" / "pipe").exists()


if __name__ == "__main__":
    pytest.main()
