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
"""PPU FlagCX runtime configuration.

Path discovery and device-library linking reuse the shared
``triton.experimental._flagcx_config`` implementation.  PPU adds:

* verification of the backend-local FlagCX bundle ``metadata.json``
  (host/device/header hashes, target triple and arch);
* the asymmetric IPC window requirement (``window_flags = 0``) and the
  PPU-specific ``FLAGCX_VMM_ENABLE=0`` default, applied only when the
  communicator is initialized (``apply_runtime_env``).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import warnings
from pathlib import Path

from triton.experimental._flagcx_config import (
    CudaFlagCXBackendAdapter,
    Distributed as _Distributed,
    FlagcxRuntimeConfig as _FlagcxRuntimeConfig,
)

_METADATA_NAME = "metadata.json"
_METADATA_VERSION = 1
_EXPECTED_TRIPLE = "ppu"


@functools.lru_cache(maxsize=32)
def _file_sha256_cached(path: str, mtime_ns: int, size: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_sha256(path: Path) -> str:
    stat = path.stat()
    return _file_sha256_cached(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


def _headers_sha256(include_dir: Path) -> str:
    digest = hashlib.sha256()
    for header in sorted(include_dir.glob("*.h")):
        digest.update(header.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(header.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


class FlagcxRuntimeConfig(_FlagcxRuntimeConfig):
    # PPU builds its own bundle from the backend-local FlagCX checkout.
    use_wheel = False

    def __init__(self):
        super().__init__(Path(__file__).parent)
        self.window_flags = int(os.environ.get("FLAGCX_PPU_WINDOW_FLAGS", "0"))
        self.metadata = None
        self.metadata_paths = []
        self.metadata_error = None
        if self.enabled:
            wrapper = self.triton_path / "experimental" / "tle" / "language" / "flagcx_wrapper.py"
            self.is_available = bool(self.shared_lib_path and self.include_path and self.bitcode_path
                                     and wrapper.is_file())
            self._load_bundle_metadata()

    def _metadata_candidates(self) -> list[Path]:
        candidates: list[Path] = []

        def add(candidate: Path) -> None:
            if candidate.is_file() and candidate not in candidates:
                candidates.append(candidate)

        if self.module_path is not None:
            add(self.module_path / _METADATA_NAME)
        for path in (self.bitcode_path, self.shared_lib_path, self.include_path):
            if path is not None:
                add(path / _METADATA_NAME if path.is_dir() else path.parent / _METADATA_NAME)
        return candidates

    def _load_bundle_metadata(self) -> None:
        """Read metadata.json; artifact hashes are verified at runtime init."""
        try:
            paths = self._metadata_candidates()
            self.metadata_paths = paths
            if not paths:
                return
            merged: dict = {}
            consistency_keys = ("metadata_version", "flagcx_commit", "arch", "target_triple", "host_library_sha256",
                                "device_bitcode_sha256", "headers_sha256", "wrapper_sha256")
            for path in paths:
                try:
                    data = json.loads(path.read_text())
                except (OSError, ValueError) as exc:
                    raise RuntimeError(f"invalid FlagCX metadata {path}: {exc}") from exc
                if not isinstance(data, dict):
                    raise RuntimeError(f"invalid FlagCX metadata {path}: expected a JSON object")
                version = data.get("metadata_version")
                if version is not None and version > _METADATA_VERSION:
                    raise RuntimeError(f"FlagCX metadata {path} uses unsupported version {version}")
                for key in consistency_keys:
                    value = data.get(key)
                    if value is None:
                        continue
                    if key in merged and merged[key] != value:
                        raise RuntimeError(f"FlagCX bundle mismatch for {key}: {merged[key]!r} vs {value!r} ({path})")
                    merged[key] = value
            triple = merged.get("target_triple")
            if triple is not None and triple != _EXPECTED_TRIPLE:
                raise RuntimeError(f"FlagCX device bitcode target triple is {triple!r}, expected {_EXPECTED_TRIPLE!r}")
            expected_arch = os.environ.get("FLAGCX_PPU_ARCH", "ppu001").strip()
            arch = merged.get("arch")
            if arch is not None and expected_arch and arch != expected_arch:
                raise RuntimeError(f"FlagCX bundle arch is {arch!r}, expected {expected_arch!r}")
            self.metadata = merged
        except RuntimeError as exc:
            self.metadata_error = str(exc)

    def validate_bundle(self) -> None:
        """Verify host library, device bitcode, headers and wrapper consistency."""
        if not self.is_available:
            return
        if self.metadata_error:
            raise RuntimeError(self.metadata_error)
        if self.metadata is None:
            warnings.warn("FlagCX bundle has no metadata.json; host/device artifact consistency cannot be verified",
                          RuntimeWarning, stacklevel=2)
            return
        mismatches = []
        for key, path in (
            ("host_library_sha256", self.shared_lib_path),
            ("device_bitcode_sha256", self.bitcode_path),
            ("wrapper_sha256", self.triton_path / "experimental" / "tle" / "language" / "flagcx_wrapper.py"),
        ):
            expected = self.metadata.get(key)
            if expected:
                actual = _file_sha256(path)
                if expected != actual:
                    mismatches.append(f"{key}: metadata={expected} actual={actual}")
        expected_headers = self.metadata.get("headers_sha256")
        if expected_headers:
            actual = _headers_sha256(self.include_path)
            if expected_headers != actual:
                mismatches.append(f"headers_sha256: metadata={expected_headers} actual={actual}")
        if mismatches:
            raise RuntimeError("FlagCX bundle ABI mismatch:\n  " + "\n  ".join(mismatches))

        bitcode_override = os.environ.get("FLAGCX_BITCODE_PATH")
        lib_override = os.environ.get("FLAGCX_LIB_PATH")
        if bitcode_override and lib_override:
            bitcode_parent = Path(bitcode_override).expanduser().resolve().parent
            lib_parent = Path(lib_override).expanduser().resolve().parent
            if bitcode_parent != lib_parent and len(self.metadata_paths) < 2:
                warnings.warn(
                    "FLAGCX_BITCODE_PATH and FLAGCX_LIB_PATH point to different bundle roots "
                    "but only one metadata.json was found; version consistency cannot be verified",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def apply_runtime_env(self) -> None:
        """Apply PPU FlagCX defaults just before communicator initialization.

        User-provided values always win.  The validated PPU path uses
        ``FLAGCX_VMM_ENABLE=0`` with the asymmetric IPC window; the symmetric
        window is rejected because its VMM signal buffers cannot be exported
        over IPC on PPU.
        """
        if not self.enabled:
            return
        if self.window_flags & 0x1:
            raise RuntimeError("PPU does not support the symmetric FlagCX window "
                               "(FLAGCX_PPU_WINDOW_FLAGS=1): VMM signal buffers cannot be "
                               "IPC-exported on PPU. Keep FLAGCX_PPU_WINDOW_FLAGS=0 (asymmetric).")
        vmm = os.environ.get("FLAGCX_VMM_ENABLE")
        if vmm is None:
            os.environ["FLAGCX_VMM_ENABLE"] = "0"
        elif vmm.strip().lower() in ("1", "on", "true"):
            warnings.warn(
                "FLAGCX_VMM_ENABLE=1 is set explicitly; the validated PPU TLE path "
                "uses FLAGCX_VMM_ENABLE=0 with the asymmetric IPC window.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.validate_bundle()


flagcx_rt_conf = FlagcxRuntimeConfig()


class PPUBackendAdapter(CudaFlagCXBackendAdapter):

    @property
    def window_registration_flags(self):
        return flagcx_rt_conf.window_flags


backend_adapter = PPUBackendAdapter()


class Distributed(_Distributed):

    def __init__(self):
        super().__init__(flagcx_rt_conf)
