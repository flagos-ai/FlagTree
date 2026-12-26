"""非 2 幂次 TLE 测试共享工具。

本模块集中存放 ``test_tle_non_pow2_*.py`` 共用的设备检查、IR 阶段读取、
DSM 字节统计、结果精确对比与子进程执行辅助函数，避免各测试文件重复实现。
"""

import os
import re
import subprocess
import sys
import textwrap

import pytest
import torch
import triton
import triton.language as tl
import triton._common_ir as _common_ir

import triton.experimental.tle.language as tle

COMMON_IR_ENABLED = _common_ir.ENABLED
L2 = tl.constexpr(tle.gpu.swizzled_shared_layout.make_default(rank=2))
L3 = tl.constexpr(tle.gpu.swizzled_shared_layout.make_default(rank=3))

ELEMENT_BYTES = {
    "i1": 1,
    "i8": 1,
    "u8": 1,
    "i16": 2,
    "i32": 4,
    "i64": 8,
    "f16": 2,
    "bf16": 2,
    "f32": 4,
    "f64": 8,
}


def is_enflame_backend():
    return triton.runtime.driver.active.get_current_target().backend == "gcu"


def require_device():
    try:
        if not is_enflame_backend():
            torch.cuda.init()
    except Exception as exc:
        pytest.skip(f"device init failed: {exc}")


@pytest.fixture(scope="module", autouse=True)
def _device_guard():
    require_device()


def stage_ir(compiled, stage):
    assert stage in compiled.asm, f"missing stage {stage!r}, got {sorted(compiled.asm)}"
    return compiled.asm[stage]


def count_local_allocs(compiled):
    return stage_ir(compiled, "ttgir").count("ttg.local_alloc")


def shared_alloc_count(compiled):
    count = 0
    for line in stage_ir(compiled, "gcuir").splitlines():
        if "memref.alloc" in line and re.search(r"memref<[^>]+,\s*2>", line):
            count += 1
    return count


def shared_dsm_bytes(compiled):
    shared = getattr(compiled.metadata, "shared", 0) or 0
    if shared:
        return int(shared)
    total = 0
    for line in stage_ir(compiled, "gcuir").splitlines():
        if "memref.alloc" not in line:
            continue
        match = re.search(r"memref<((?:\d+x)*)([a-z0-9]+),\s*2>", line)
        if not match:
            continue
        numel = 1
        for dim in [dim for dim in match.group(1).split("x") if dim]:
            numel *= int(dim)
        total += numel * ELEMENT_BYTES[match.group(2)]
    assert total > 0, "no shared memref.alloc found in gcuir"
    return total


def assert_exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def exception_text(exc):
    parts = []
    cur = exc
    while cur is not None and len(parts) < 8:
        parts.append(f"{type(cur).__name__}: {cur}")
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return "\n".join(parts)


def run_kernel_script(tmp_path, name, source):
    script = tmp_path / f"{name}.py"
    script.write_text(textwrap.dedent(source))
    return subprocess.run(
        [sys.executable, str(script)],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=180,
    )
