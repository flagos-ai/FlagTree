"""Select the buffer-resource count type accepted by the native tools."""

from functools import lru_cache
from os import devnull
from pathlib import Path
import subprocess

from triton.runtime.errors import HSACOError

_RESOURCE_INTRINSIC = "llvm.amdgcn.make.buffer.rsrc.p8.p1"
_PROBE = """
target triple = "amdgcn-amd-amdhsa"
declare ptr addrspace(8) @{intrinsic}(ptr addrspace(1), i16, {count}, i32)
declare i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8), i32, i32, i32 immarg)

define amdgpu_kernel void @probe(ptr addrspace(1) inreg %base, ptr addrspace(1) inreg %out) {{
  %resource = call ptr addrspace(8) @{intrinsic}(ptr addrspace(1) %base, i16 0, {count} 4096, i32 131072)
  %value = call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8) %resource, i32 0, i32 0, i32 0)
  store i32 %value, ptr addrspace(1) %out
  ret void
}}
"""


def _tool_identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return str(path), (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=32)
def _count_width(clang, arch, linker):
    clang_path, _ = clang
    commands = [[
        clang_path, "-x", "ir", "-target", "amdgcn-amd-amdhsa", f"-mcpu={arch}", "-O0", "-S", "-o", devnull, "-"
    ]]
    if linker is not None:
        commands.append([linker[0], "-S", "-o", devnull, "-"])
    failures = []
    for width in (64, 32):
        probe = _PROBE.format(intrinsic=_RESOURCE_INTRINSIC, count=f"i{width}")
        for command in commands:
            result = subprocess.run(command, input=probe, capture_output=True, text=True)
            if result.returncode:
                stderr = result.stderr.strip().splitlines()
                failure = stderr[0] if stderr else f"exit status {result.returncode}"
                failures.append(f"{Path(command[0]).name} i{width}: {failure}")
                break
        else:
            return width
    raise HSACOError(f"No compatible HCU buffer-resource count width for {arch}: " + "; ".join(failures))


def adapt_buffer_resources(source, clang, arch, llvm, linker=None):
    if "llvm.amdgcn.make.buffer.rsrc." not in source:
        return source
    try:
        width = _count_width(_tool_identity(clang), arch, _tool_identity(linker) if linker else None)
        return llvm.adapt_hcu_buffer_resources_for_clang18(source) if width == 32 else source
    except (OSError, ValueError) as error:
        raise HSACOError(str(error)) from error
