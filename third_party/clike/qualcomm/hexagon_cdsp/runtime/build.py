"""Compile generated C++ into a Hexagon shared library."""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

INCLUDE = Path(__file__).resolve().parent / "include"


def _home(env: str, default: str) -> Path:
    return Path(os.environ.get(env) or Path.home() / default)


def command(source: Path, library: Path) -> list[str]:
    tools = _home("HEXAGON_TOOLS_ROOT", "armfm/tools")
    sdk = _home("HEXAGON_SDK_ROOT", "armloop/sdk")
    pic = tools / "target/hexagon/lib/v73/G0/pic"
    return [
        str(tools / "bin/hexagon-clang++"),
        "-mv73", "-mhvx", "-mhvx-length=128B", "-mhvx-qfloat", "-mno-hvx-ieee-fp",
        "-DFTT_HEXAGON_NOIEEE=1", "-include", str(INCLUDE / "noieee_v73.h"), "-G0",
        "-DFTT_HEXAGON_FASTRPC", "-DFTT_ARCH_HEXAGON",
        f"-I{sdk / 'incs'}", f"-I{sdk / 'incs/stddef'}",
        f"-I{sdk / 'rtos/qurt/computev73/include/qurt'}", f"-I{INCLUDE}",
        "-fno-exceptions", "-fno-rtti", "-std=c++20", "-O3", "-fPIC", "-shared",
        str(source), "-o", str(library),
        "-nostdlib", str(pic / "libgcc.a"), "-Wl,--no-as-needed", str(pic / "libc.so"),
    ]


def build(source: str, workdir: Path) -> Path:
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    cpp, library, stamp = workdir / "kernel.cpp", workdir / "libkernel.so", workdir / "kernel.sha256"
    cmd = command(cpp, library)
    digest = hashlib.sha256(source.encode())
    digest.update("\0".join(cmd).encode())
    for header in sorted(INCLUDE.glob("*.h")):
        digest.update(header.read_bytes())
    key = digest.hexdigest()
    if library.exists() and stamp.exists() and stamp.read_text() == key:
        return library
    cpp.write_text(source)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"hexagon-clang++ failed on {cpp}:\n{result.stderr}")
    stamp.write_text(key)
    return library
