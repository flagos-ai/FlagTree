# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""SDK selection and shared host/device compilation helpers."""

import hashlib
import logging
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
import tempfile

from . import hardware


def _tool_digest(path, size, mtime_ns, ctime_ns):
    """Read current contents even when rapid writes share the same stat identity.

    Some deployed filesystems update timestamps only once per clock tick.
    Equal-sized in-place tool updates can therefore preserve every stat field.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tool_digest(path):
    """Fingerprint the selected executable without importing a native backend."""
    path = str(Path(path).resolve())
    stat = os.stat(path)
    return _tool_digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def get_sdk_root():
    """Require one explicit SDK installation for host and device compilation."""
    override = os.environ.get("EVAS_SDK_ROOT")
    if not override:
        raise EnvironmentError("Set EVAS_SDK_ROOT to the SDK installation root before compiling or launching kernels.")
    root = Path(override).expanduser().resolve()
    evcc = root / "base_env/hgss/bin/evcc"
    includes = ("application/visa/include", "base_env/hgss/include", "base_env/hgss/dev/include/devrt",
                "base_env/hgss/misc/include")
    missing = [str(evcc)] if not evcc.is_file() or not os.access(evcc, os.X_OK) else []
    missing.extend(str(root / path) for path in includes if not (root / path).is_dir())
    if missing:
        raise FileNotFoundError(f"Invalid EVAS SDK at {root}: missing {', '.join(missing)}. "
                                "Set EVAS_SDK_ROOT to a complete SDK installation.")
    return root


def sdk_environment(evcc):
    """evcc itself searches PATH for ev-clang; keep child tools in the same SDK."""
    hgss = Path(evcc).parent.parent
    env = os.environ.copy()
    env["PATH"] = str(hgss / "bin") + os.pathsep + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(hgss / "lib"), env.get("LD_LIBRARY_PATH"))))
    return env


def get_py_include_dir():
    scheme = sysconfig.get_default_scheme()
    # Debian's posix_local scheme needs the system Python development headers.
    return sysconfig.get_path("include", scheme="posix_prefix" if scheme == "posix_local" else scheme)


def evcc_command(src_path, dst_path, *, device=False):
    """Use one SDK/profile for host/device flags and target header selection."""
    sdk = get_sdk_root()
    config = hardware.EPOCH100
    hgss = sdk / "base_env/hgss"
    command = [
        str(hgss / "bin/evcc"),
        *("-O2 -Wall -Werror -std=c++17 -fno-omit-frame-pointer "
          "-Wno-unused-command-line-argument -Wno-implicitly-unsigned-literal "
          "-Wno-unused-variable -Wno-unused-but-set-variable "
          "-ftls-model=local-exec -fno-common -ffunction-sections -fdata-sections "
          "-Wl,--gc-sections").split(),
        f"-D__riscv_v_vlen={config.vector_bits}",
    ]
    if device:
        command.extend(f"-D{define}" for define in config.device_defines)
        command.extend("-ffast-math --ac-device-only -emit-device-elf -x ac".split())
        includes = (sdk / "application/visa/include", sdk / "application/visa/include/target" / config.visa_target,
                    hgss / "include", hgss / "dev/include/devrt", hgss / "misc/include")
    else:
        gcc = os.environ.get("EVAS_GCC_INSTALL_DIR")
        if gcc:
            command.append(f"--gcc-install-dir={gcc}")
        command.extend(["-shared", "-fPIC"])
        includes = (get_py_include_dir(), hgss / "include")
    command.extend(["-o", str(dst_path), str(src_path)])
    for directory in includes:
        command.extend(["-I", str(directory)])
    return command


def compile_cpp(source, *, device=False):
    """Compile generated C++ with one SDK's driver, headers and child tools."""
    with tempfile.TemporaryDirectory() as directory:
        src = Path(directory) / "kernel.cc"
        dst = src.with_suffix(".elf" if device else ".so")
        src.write_bytes(source)
        command = evcc_command(src, dst, device=device)
        run_command(command, env=sdk_environment(command[0]))
        return dst.read_bytes()


def run_command(command, *, env=None):
    display = shlex.join(command)
    result = subprocess.run(command, text=True, stderr=subprocess.PIPE, env=env)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode:
        detail = result.stderr.strip() or "no diagnostic was emitted"
        raise RuntimeError(f"Command '{display}' failed:\n{detail}")
    logging.getLogger(__name__).debug("Command '%s' executed successfully.", display)
