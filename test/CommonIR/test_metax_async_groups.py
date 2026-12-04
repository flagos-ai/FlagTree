import re

import pytest
import torch
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._common_ir import ENABLED
from triton._flagtree_backend import FLAGTREE_BACKEND

pytestmark = pytest.mark.skipif(FLAGTREE_BACKEND != "metax", reason="requires MetaX")


@triton.jit
def _copy_groups(src, out, valid, BLOCK: tl.constexpr, MASKED: tl.constexpr, EMPTY: tl.constexpr,
                 PENDING: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    a = tle.gpu.alloc((BLOCK, ), tl.float32)
    b = tle.gpu.alloc((BLOCK, ), tl.float32)
    tle.gpu.copy(src + idx, a, (BLOCK, ), is_async=True)
    tle.gpu.async_commit_group()
    if MASKED:
        tle.gpu.copy(src + BLOCK + idx, b, (BLOCK, ), mask=idx < valid, is_async=True)
    else:
        tle.gpu.copy(src + BLOCK + idx, b, (BLOCK, ), is_async=True)
    tle.gpu.async_commit_group()
    if EMPTY:
        tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(PENDING)
    tle.gpu.metax.barrier_shared()
    # Rotate the tile so the consumer reads another warp's portion.
    tl.store(out + idx, tl.load(tle.gpu.local_ptr(a, (idx ^ (BLOCK // 2), ))))
    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier_shared()
    tl.store(out + BLOCK + idx, b.load())


@pytest.mark.parametrize("block,warps,masked,empty,pending", [(1024, 4, False, False, 1), (4096, 4, False, False, 1),
                                                              (4096, 8, False, False, 1), (1024, 4, True, False, 1),
                                                              (1024, 4, False, True, 1), (1024, 4, False, True, 2)])
@pytest.mark.skipif(not ENABLED, reason="requires CommonIR")
@pytest.mark.parametrize("pipeline", ["basic", ""])
def test_async_groups(block, warps, masked, empty, pending, pipeline):
    x = torch.arange(2 * block, dtype=torch.float32, device="cuda") + 1
    out = torch.empty_like(x)

    def launch(masked, valid):
        return _copy_groups[(1, )](x, out, valid, block, masked, empty, pending, num_warps=warps, pipeline=pipeline)

    def count_ldg(kernel):
        return len(re.findall(r"call .*@llvm\.mxc\.ldg\.predicator\.bsm", kernel.asm["llir"]))

    # Both unmasked copies emit the same number of LDGs. Subtract the first
    # copy's count to measure the second in each specialization.
    first_copy = count_ldg(launch(False, block)) // 2
    for valid in ([0, block // 2, block - 1, block] if masked else [block]):
        out.fill_(-1)
        kernel = launch(masked, valid)
        reference = x.clone()
        reference[:block] = x[:block].roll(block // 2)
        if masked:
            reference[block + valid:] = 0
        torch.testing.assert_close(out, reference, rtol=0, atol=0)
        waits = [int(n) for n in re.findall(r"ttg.gvm_arrive \{num = (\d+)", kernel.asm["ttgir"])]
        assert first_copy > 0
        assert waits == [0 if empty and pending == 1 else min(63, count_ldg(kernel) - first_copy), 0]
    ttgir = kernel.asm["ttgir"]
    assert len(re.findall(r"ttg\.async_copy_global_to_local[^\n]*intrinsic = true", ttgir)) == 2
    assert ttgir.count("ttg.barrier_shared") == 2
    assert "ttg.async_commit_group" not in ttgir and "ttg.async_wait " not in ttgir


@triton.jit
def _loop_groups(src, out, n, EXTRA_AT_ENTRY: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    a = tle.gpu.alloc((BLOCK, ), tl.float32)
    b = tle.gpu.alloc((BLOCK, ), tl.float32)
    tle.gpu.copy(src + idx, a, (BLOCK, ), is_async=True)
    if EXTRA_AT_ENTRY:
        tle.gpu.copy(src + BLOCK + idx, b, (BLOCK, ), is_async=True)
    tle.gpu.async_commit_group()
    for _ in range(n):
        tle.gpu.async_wait_group(1)
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier_shared()
        tle.gpu.copy(src + idx, a, (BLOCK, ), is_async=True)
        if not EXTRA_AT_ENTRY:
            tle.gpu.copy(src + BLOCK + idx, b, (BLOCK, ), is_async=True)
        tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier_shared()
    tl.store(out + idx, a.load())
    tl.store(out + BLOCK + idx, b.load())


@pytest.mark.skipif(not ENABLED, reason="requires CommonIR")
@pytest.mark.parametrize("extra_at_entry", [True, False])
def test_wait_at_loop_header(extra_at_entry):
    block = 1024
    src = torch.arange(2 * block, device="cuda", dtype=torch.float32)
    out = torch.empty_like(src)
    kernel = _loop_groups[(1, )](src, out, 3, extra_at_entry, block, num_warps=4)
    torch.testing.assert_close(out, src)
    # The entry and backedge groups contain one and two copies in either order.
    ldg = len(re.findall(r"call .*@llvm\.mxc\.ldg\.predicator\.bsm", kernel.asm["llir"]))
    assert ldg > 0 and ldg % 3 == 0
    waits = [int(n) for n in re.findall(r"ttg.gvm_arrive \{num = (\d+)", kernel.asm["ttgir"])]
    assert waits == [ldg // 3, 0, 0]
    assert kernel.asm["ttgir"].count("ttg.barrier_shared") == 2


@triton.jit
def _refill_after_read(src, out, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    buf = tle.gpu.alloc((BLOCK, ), tl.float32)
    tle.gpu.copy(src + idx, buf, (BLOCK, ), is_async=True)
    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier()
    first = buf.load()
    tle.gpu.metax.barrier_shared()
    tle.gpu.copy(src + BLOCK + idx, buf, (BLOCK, ), is_async=True)
    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier()
    tl.store(out + idx, first + buf.load())


@pytest.mark.skipif(not ENABLED, reason="requires CommonIR")
def test_manual_barrier_protects_refill():
    block = 1024
    src = torch.arange(2 * block, device="cuda", dtype=torch.float32)
    out = torch.empty_like(src[:block])
    kernel = _refill_after_read[(1, )](src, out, block, num_warps=4)
    torch.testing.assert_close(out, src[:block] + src[block:], atol=0, rtol=0)
    between_writes = kernel.asm["ttgir"].split("ttg.async_copy_global_to_local")[1]
    after_read = between_writes.split("ttg.local_load")[1]
    assert "ttg.barrier_shared" in after_read


@triton.jit
def _reuse_shared(src, out, delay, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    src += tl.program_id(0) * 2 * BLOCK
    out += tl.program_id(0) * BLOCK
    a = tle.gpu.alloc((BLOCK, ), tl.float32)
    tle.gpu.copy(src + idx, a, (BLOCK, ), is_async=True)
    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier()
    offset = tl.full((BLOCK, ), 0, tl.int32)
    for _ in tl.static_range(4):
        offset = tl.load(delay + idx + offset, mask=idx < BLOCK // 2, other=0, volatile=True)
    first = tl.load(tle.gpu.local_ptr(a, ((idx ^ (BLOCK // 2)) + offset, )))
    tle.gpu.metax.barrier_shared()
    b = tle.gpu.alloc((BLOCK, ), tl.float32)
    tle.gpu.copy(src + BLOCK + idx, b, (BLOCK, ), is_async=True)
    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier()
    tl.store(out + idx, first + b.load())


@pytest.mark.skipif(not ENABLED, reason="requires CommonIR")
def test_cross_warp_read_before_shared_reuse():
    block = 1024
    src = torch.rand((128, 2 * block), device="cuda")
    out = torch.empty((128, block), device="cuda")
    delay = torch.zeros(block, dtype=torch.int32, device="cuda")
    kernel = _reuse_shared[(len(src), )](src, out, delay, block, num_warps=4)
    assert kernel.metadata.shared == block * src.element_size()
    order = torch.arange(block, device="cuda") ^ (block // 2)
    torch.testing.assert_close(out, src[:, order] + src[:, block:], atol=0, rtol=0)


@pytest.mark.parametrize("name", ["async_commit_group", "async_wait_group"])
def test_async_group_availability(name):
    from triton.experimental.tle import is_tle_supported

    assert is_tle_supported(getattr(tle.gpu, name)) == ENABLED


@pytest.mark.skipif(not ENABLED, reason="requires CommonIR")
@pytest.mark.parametrize("barrier_at", [None, "before", "after"])
def test_wait_preserves_explicit_barriers(tmp_path, barrier_at):
    from triton._C.libtriton import ir, passes
    from triton.backends.compiler import GPUTarget
    from triton.backends.metax.compiler import MACABackend

    path = tmp_path / "handoff.ttgir"
    src = "tensor<16x128x!tt.ptr<f32>, #writer>"
    desc = "<16x128xf32, #shared, #ttg.shared_memory, mutable>"
    path.write_text(f"""
#writer = #ttg.blocked<{{sizePerThread = [1, 4], threadsPerWarp = [2, 32], warpsPerCTA = [2, 1], order = [1, 0]}}>
#reader = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [4, 16], warpsPerCTA = [2, 1], order = [1, 0]}}>
#shared = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}}>
module attributes {{"ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32}} {{
  tt.func public @handoff(%src: {src}) {{
    %buf = ttg.local_alloc : () -> !ttg.memdesc{desc}
    %copy = ttg.async_copy_global_to_local %src, %buf {{intrinsic = true, maca.explicit_async_group}} : {src} -> {desc}
    %group = ttg.async_commit_group {{maca.explicit_async_group}}
    {"ttg.barrier" if barrier_at == "before" else ""}
    %wait = ttg.async_wait {{maca.explicit_async_group, num = 0 : i32}}
    {"ttg.barrier" if barrier_at == "after" else ""}
    %read = ttg.local_load %buf : !ttg.memdesc{desc} -> tensor<16x128xf32, #reader>
    tt.return
  }}
}}
""")
    ctx = ir.context()
    ir.load_dialects(ctx)
    MACABackend(GPUTarget("maca", 80, 64)).load_dialects(ctx)
    module = ir.parse_mlir_module(str(path), ctx)
    pm = ir.pass_manager(ctx)
    passes.commonir.add_lower_async_groups(pm)
    pm.run(module, "test")
    before, after = str(module).split("ttg.gvm_arrive")
    assert before.count("ttg.barrier") == int(barrier_at == "before")
    assert after.split("ttg.local_load")[0].count("ttg.barrier") == int(barrier_at == "after")
