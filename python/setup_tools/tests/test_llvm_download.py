# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import ast
import contextlib
import io
import os
import socket
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

# No compiled Triton or build-time dependencies are needed for these tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llvm_download import download_llvm_archive, llvm_download_url  # noqa: E402


class ArchiveServer:

    def __init__(self, data, *, mode="resume", etag='"v1"', cut=None):
        self.data = data
        self.mode = mode
        self.etag = etag
        self.cut = cut
        self.requests = []

    def __enter__(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):

            def log_message(self, *_args):
                pass

            def do_GET(self):
                request = (self.headers.get("Range"), self.headers.get("If-Range"))
                owner.requests.append(request)
                range_header = request[0]
                start = int(range_header.split("=")[1].split("-")[0]) if range_header else 0
                if range_header and owner.mode == "416":
                    self.send_error(416)
                    return
                if range_header and owner.mode in ("resume", "bad-range", "changed-etag"):
                    data = owner.data[start:]
                    self.send_response(206)
                    content_start = start + 1 if owner.mode == "bad-range" else start
                    self.send_header("Content-Range", f"bytes {content_start}-{len(owner.data)-1}/{len(owner.data)}")
                else:
                    data = owner.data
                    self.send_response(200)
                if owner.mode != "unknown-length":
                    self.send_header("Content-Length", str(len(data)))
                if owner.etag is not None:
                    self.send_header("ETag", owner.etag)
                self.end_headers()
                cut = owner.cut if len(owner.requests) == 1 else None
                try:
                    if cut is not None:
                        self.wfile.write(data[:cut])
                        self.wfile.flush()
                        self.connection.shutdown(socket.SHUT_RDWR)
                    else:
                        self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}"
        self.url = self.base_url + "/llvm-pinned.tar.gz"
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


class LLVMDownloadTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name)
        self.data = bytes(range(256)) * 8192
        self.output = io.StringIO()

    def download(self, server):
        return download_llvm_archive(server.url, self.cache, stream=self.output)

    def interrupted(self, server):
        with self.assertRaises(OSError) as caught:
            self.download(server)
        self.assertIn("Incomplete LLVM download", str(caught.exception))
        self.assertEqual(len(list(self.cache.glob("*.part"))), 1)
        self.assertFalse(list(self.cache.glob("*.tar.gz")))

    def test_mirror_preserves_pinned_filename(self):
        url = "https://origin.example/llvm-builds/llvm-abcdef-ubuntu-x64.tar.gz"
        with patch.dict(os.environ, {"FLAGTREE_LLVM_MIRROR": ""}):
            self.assertEqual(llvm_download_url(url), url)
        with patch.dict(os.environ, {"FLAGTREE_LLVM_MIRROR": "https://mirror.example/artifacts/"}):
            self.assertEqual(llvm_download_url(url), "https://mirror.example/artifacts/llvm-abcdef-ubuntu-x64.tar.gz")
        for mirror in ["file:///tmp", "https://user:pass@example", "https://example/?secret=x"]:
            with self.subTest(mirror=mirror), patch.dict(os.environ, {"FLAGTREE_LLVM_MIRROR": mirror}):
                with self.assertRaises(ValueError):
                    llvm_download_url(url)

    def test_full_download_and_progress(self):
        with ArchiveServer(self.data) as server:
            archive = self.download(server)
            self.assertEqual(archive.read_bytes(), self.data)
            self.assertIn("100.0%", self.output.getvalue())
            self.assertIn("MiB/s", self.output.getvalue())
            self.assertFalse(list(self.cache.glob("*.part")))
            self.assertFalse(list(self.cache.glob("*.json")))
            self.assertEqual(self.download(server), archive)
            self.assertEqual(server.requests, [(None, None)])

    def test_resume_with_strong_etag(self):
        with ArchiveServer(self.data, cut=123456) as server:
            self.interrupted(server)
            self.assertEqual(self.download(server).read_bytes(), self.data)
            self.assertEqual(server.requests, [(None, None), ("bytes=123456-", '"v1"')])

    def test_azure_bare_hex_etag(self):
        with ArchiveServer(self.data, etag="0x8DDFCE8129A1070", cut=123456) as server:
            self.interrupted(server)
            self.assertEqual(self.download(server).read_bytes(), self.data)
            self.assertEqual(server.requests, [(None, None), ("bytes=123456-", '"0x8DDFCE8129A1070"')])

    def test_server_ignores_range(self):
        with ArchiveServer(self.data, cut=123456, mode="ignore") as server:
            self.interrupted(server)
            self.assertEqual(self.download(server).read_bytes(), self.data)
            self.assertEqual(len(server.requests), 2)
            self.assertIsNotNone(server.requests[1][0])

    def test_invalid_partial_response_restarts(self):
        for mode in ("bad-range", "416", "changed-etag"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                with ArchiveServer(self.data, mode=mode, cut=123456) as server:
                    with self.assertRaises(OSError):
                        download_llvm_archive(server.url, tmp, stream=self.output)
                    if mode == "changed-etag":
                        server.etag = '"v2"'
                    result = download_llvm_archive(server.url, tmp, stream=self.output)
                    self.assertEqual(result.read_bytes(), self.data)
                    self.assertEqual(server.requests, [(None, None), ("bytes=123456-", '"v1"'), (None, None)])

    def test_no_strong_etag_restarts(self):
        for etag in (None, 'W/"v1"'):
            with self.subTest(etag=etag), tempfile.TemporaryDirectory() as tmp:
                with ArchiveServer(self.data, etag=etag, cut=123456) as server:
                    with self.assertRaises(OSError):
                        download_llvm_archive(server.url, tmp, stream=self.output)
                    result = download_llvm_archive(server.url, tmp, stream=self.output)
                    self.assertEqual(result.read_bytes(), self.data)
                    self.assertEqual(server.requests, [(None, None), (None, None)])

    def test_unknown_length_progress(self):
        with ArchiveServer(self.data, mode="unknown-length") as server:
            self.assertEqual(self.download(server).read_bytes(), self.data)
            self.assertIn("MiB", self.output.getvalue())
            self.assertNotIn("%", self.output.getvalue())


class SetupIntegrationTest(unittest.TestCase):

    def test_pinned_package_extraction_and_offline_cache(self):
        # Execute the real resolver function without importing setup.py's
        # packaging side effects or loading the compiled backend.
        import shutil
        from io import BytesIO
        from unittest.mock import Mock
        source = Path(__file__).resolve().parents[3] / "setup.py"
        node = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "get_thirdparty_packages")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            contents = b"pinned LLVM payload"
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as archive:
                member = tarfile.TarInfo("llvm-pinned/include/example.h")
                member.size = len(contents)
                archive.addfile(member, io.BytesIO(contents))
            offline = Mock(return_value=False)
            context = dict(os=os, Path=Path, contextlib=contextlib, shutil=shutil, tarfile=tarfile, BytesIO=BytesIO,
                           get_triton_cache_path=lambda: tmp, is_offline_build=offline, YELLOW="", NC="", sys=sys,
                           download_llvm_archive=download_llvm_archive, llvm_download_url=llvm_download_url,
                           update_symlink=Mock())
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), context)
            resolve = context["get_thirdparty_packages"]
            # Retain the real pinned URL as cache identity even through a mirror.
            pkg = SimpleNamespace(package="llvm", name="llvm-pinned", url="https://origin.invalid/llvm-pinned.tar.gz",
                                  include_flag="LLVM_INCLUDE_DIRS", lib_flag="LLVM_LIBRARY_DIR",
                                  syspath_var_name="LLVM_SYSPATH", sym_name=None)
            with ArchiveServer(buf.getvalue(), cut=40) as server:
                with patch.dict(os.environ, {"FLAGTREE_LLVM_MIRROR": server.base_url, "NO_PROXY": "127.0.0.1"},
                                clear=True):
                    with self.assertRaises(OSError):
                        resolve([pkg])
                    self.assertFalse((root / "llvm/llvm-pinned/version.txt").exists())
                    self.assertEqual(len(list((root / "llvm-downloads").glob("*.part"))), 1)
                    args = resolve([pkg])
                with patch.dict(os.environ, {"FLAGTREE_LLVM_MIRROR": "https://unreachable.invalid"}, clear=True):
                    self.assertEqual(resolve([pkg]), args)
                self.assertEqual(server.requests, [(None, None), ('bytes=40-', '"v1"')])
            package_dir = root / "llvm/llvm-pinned"
            self.assertEqual((package_dir / "include/example.h").read_bytes(), contents)
            self.assertEqual((package_dir / "version.txt").read_text(), pkg.url)
            self.assertFalse(list((root / "llvm-downloads").glob("*.tar.gz")))
            offline.return_value = True
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "offline build"):
                    resolve([pkg])
            with patch.dict(os.environ, {"LLVM_SYSPATH": str(package_dir)}, clear=True):
                self.assertEqual(resolve([pkg]), args)


if __name__ == "__main__":
    unittest.main()
