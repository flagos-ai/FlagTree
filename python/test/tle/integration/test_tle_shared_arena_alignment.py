# flagtree tle
"""Propagate a byte arena's explicit alignment into the normal allocator."""

import re

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._C.libtriton import ir
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def _aligned_arena(output, addresses, ALIGNMENT: tl.constexpr):
    # The larger live buffer goes first and ends at an unaligned offset.
    guard = tle.gpu.alloc([4112], tl.uint8, scope=tle.gpu.smem, nv_mma_shared_layout=False)
    guard_view = tle.gpu.alloc([1], tl.uint8, scope=tle.gpu.smem, alias=guard, nv_mma_shared_layout=False)
    guard_ptr = tle.gpu.local_ptr(guard_view, (0, ))
    tl.store(guard_ptr, 7)
    arena = tle.gpu.alloc([4096], tl.uint8, layout=None, scope=tle.gpu.smem, nv_mma_shared_layout=False,
                          alignment_bytes=ALIGNMENT)
    view = tle.gpu.alloc([128], tl.int32, layout=None, scope=tle.gpu.smem, alias=arena, alias_offset_bytes=1024,
                         nv_mma_shared_layout=False)
    i = tl.arange(0, 128)
    pointers = tle.gpu.local_ptr(view, (i, ), (128, ))
    tl.store(pointers, i * 3)
    tl.debug_barrier()
    tl.store(output + i, tl.load(pointers))
    tl.store(addresses, tle.gpu.local_ptr(arena, (0, )).to(tl.int64))
    tl.store(addresses + 1, tle.gpu.local_ptr(view, (0, )).to(tl.int64))
    tl.store(addresses + 2, tl.load(guard_ptr).to(tl.int64))


@pytest.mark.parametrize("alignment", (1024, 2048, 4096))
def test_shared_arena_allocation_has_explicit_alignment(alignment):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    out = torch.empty((128, ), device="cuda", dtype=torch.int32)
    addresses = torch.empty((3, ), device="cuda", dtype=torch.int64)
    compiled = _aligned_arena[(1, )](out, addresses, alignment, num_warps=4)
    assert f"alignment = {alignment}" in compiled.asm["ttir"]
    torch.testing.assert_close(out, torch.arange(128, device="cuda", dtype=torch.int32) * 3, rtol=0, atol=0)
    base, alias, guard = addresses.tolist()
    assert base % alignment == 0
    assert alias == base + 1024
    assert guard == 7


@pytest.mark.parametrize("alignment", (1024, 2048, 4096))
def test_shared_arena_alignment_reaches_nvidia_allocator(alignment, tmp_path):
    if "nvidia" not in backends:
        pytest.skip("NVIDIA backend is required")
    from triton._C.libtriton import nvidia

    target = GPUTarget("cuda", 90, 32)
    backend = backends["nvidia"].compiler(target)
    source = ASTSource(_aligned_arena, {"output": "*i32", "addresses": "*i64", "ALIGNMENT": "constexpr"},
                       constexprs={"ALIGNMENT": alignment})
    compiled = triton.compile(source, target=target, options={"num_warps": 4})
    ttgir_path = tmp_path / "arena.ttgir"
    ttgir_path.write_text(compiled.asm["ttgir"])
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = ir.parse_mlir_module(str(ttgir_path), context)
    pm = ir.pass_manager(context)
    nvidia.passes.ttgpuir.add_allocate_shared_memory_nv(pm, 90, 80)
    pm.run(module, "arena_allocation")

    guard, arena = [line for line in str(module).splitlines() if "ttg.local_alloc" in line and "xi8," in line]
    assert "4112xi8" in guard and "allocation.offset = 0 : i32" in guard
    assert "alignment =" not in guard and "tle.gpu_alignment_bytes" not in guard
    assert "4096xi8" in arena
    assert re.search(r"\balignment = " + str(alignment) + r" : i32", arena)
    offset = int(re.search(r"allocation.offset = (\d+)", arena)[1])
    assert offset >= 4112 and offset % alignment == 0
    assert compiled.metadata.shared >= offset + 4096 + alignment - 16
