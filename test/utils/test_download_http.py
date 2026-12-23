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

import functools
import hashlib
import http.server
import os
import threading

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
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    yield f"http://{host}:{port}"
    server.shutdown()
    thread.join(timeout=5)


def test_download_fetches_file(tmp_path, http_base):
    path = download._download(f"{http_base}/weights.bin", str(tmp_path))
    assert os.path.isfile(path)
    assert open(path, "rb").read() == _PAYLOAD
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


def test_get_path_from_url_decompresses(tmp_path, http_base, monkeypatch):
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

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ZipHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        # decompress into a separate dir so the source zip is not re-used
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        src = tmp_path / "src"
        src.mkdir()
        (src / "bundle.zip").write_bytes(archive.read_bytes())
        result = download.get_path_from_url(
            f"http://{host}:{port}/bundle.zip",
            str(src),
            check_exist=False,
            decompress=True,
        )
        assert result
    finally:
        server.shutdown()
        thread.join(timeout=5)


if __name__ == "__main__":
    pytest.main()
