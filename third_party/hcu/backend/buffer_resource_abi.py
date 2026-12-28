"""Select the buffer-resource count type accepted by the native tools."""

from functools import lru_cache
from os import devnull
from pathlib import Path
import re
import subprocess

from triton._C.libtriton import hcu
from triton.runtime.errors import HSACOError

_RESOURCE_PREFIX = "llvm.amdgcn.make.buffer.rsrc."
_RESOURCE_INTRINSIC = _RESOURCE_PREFIX + "p8.p1"
# Match up to the parameter list, skipping comments and quoted tokens.
_RESOURCE_DECLARATION = re.compile(r'declare\b(?:[^@;"]|;[^\n]*\n|"(?:[^"\\]|\\.)*")*@"?' +
                                   re.escape(_RESOURCE_PREFIX) + r'(?:[-\w.$]|\\[0-9a-fA-F]{2})+"?\s*\(')
_LEGACY_RESOURCE_PARAMS = re.compile(r"\s*ptr(?:\s+addrspace\(\d+\))?[^,();\n]*,\s*i16\b[^,();\n]*,\s*i32\b")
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


# Tool paths are stable within a compiler process. Resolve and stat each path
# only on its first use, then reuse its identity for native ABI probes.
@lru_cache(maxsize=32)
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


def adapt_buffer_resources(source, clang, arch, linker=None):
    if _RESOURCE_PREFIX not in source:
        return source
    # Skip native probing and LLVM parsing when there are no declarations or
    # all of them already use i32. Let LLVM handle unfamiliar parameter syntax.
    if all(_LEGACY_RESOURCE_PARAMS.match(source, decl.end()) for decl in _RESOURCE_DECLARATION.finditer(source)):
        return source
    try:
        width = _count_width(_tool_identity(str(clang)), arch, _tool_identity(str(linker)) if linker else None)
        return hcu.adapt_buffer_resources_for_clang18(source) if width == 32 else source
    except (OSError, ValueError) as error:
        raise HSACOError(str(error)) from error
