"""Subgroup barrier safety and direct inter-warp gather tests for PPU reductions.

Covers:
1. Whole-function CFG & physical-SMEM subgroup barrier planning:
   - Broadcast warps (1D and 2D) fall back to CTA barriers.
   - Single-reduce and multi-reduce cross-subgroup RAW/WAR hazards (including
     loops and memdesc views) preserve CTA barriers.
   - Pure scratch-using ops (e.g. ttg.convert_layout) and pre-existing
     ttg.local_barrier ops are never bypassed or downgraded.
   - Clean 2-reduce and 3-reduce disjoint chains lower to 0 CTA barriers.
   - Mixed subgroup topologies (different W / barrier-ID sets) keep an
     intervening CTA barrier to prevent named-barrier ID collisions.
2. Direct inter-warp vector gather legality, accuracy, and profitability:
   - Inter-warp widths W in {2, 4, 8} across fp16, bf16, fp32, fp64.
   - Special floating-point values (NaN, +Inf, -Inf, -0.0).
   - Multi-operand reductions (ArgMax within budget vs heavy Welford / wide
     2D reductions that fall back to upstream two-stage lowering).
"""

import os
import re
import shutil
import tempfile

import pytest
import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir, passes, ppu
from triton.backends.compiler import GPUTarget

# Count calls only. The same intrinsic also appears in a declaration.
SUBGROUP_BARRIER_RE = re.compile(r"\bcall void @__ppukernel_barrier_sync_cnt_void\(i32 %")
CTA_BARRIER_RE = re.compile(
    r"\bcall void @(?:llvm\.nvvm\.barrier(?:\.cta\.sync\.aligned\.all|0)\(|__ppukernel_barrier_sync_cnt_void\(i32 0,)")


def _has_ppu_hw():
    return bool(torch.cuda.is_available()
                and (os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME") or shutil.which("ppu-llc")))


def _compile_ttgir_llir(ttgir_src: str, capability: int = 80) -> str:
    ctx = ir.context()
    ir.load_dialects(ctx)
    ppu.load_dialects(ctx)
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False) as f:
        f.write(ttgir_src)
        path = f.name
    try:
        mod = ir.parse_mlir_module(path, ctx)
        mod.context = ctx
        pm = ir.pass_manager(ctx)
        pm.enable_debug()
        passes.convert.add_scf_to_cf(pm)
        ppu.passes.ttgpuir.add_allocate_shared_memory_ppu(pm, capability)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        ppu.passes.ttgpuir.add_to_llvmir(pm, capability)
        ppu.passes.ttppugpuir.add_ppugpu_to_llvm(pm)
        pm.run(mod, "test_reduce_subgroup_barrier")
        return str(mod)
    finally:
        os.unlink(path)


def _mlir_barrier_counts(mlir_llvm: str):
    zero_consts = set(re.findall(r"(%\w+)\s*=\s*llvm\.mlir\.constant\(0\s*:\s*i32\)", mlir_llvm))
    cta = len(re.findall(r"nvvm\.barrier0|barrier\.cta\.sync", mlir_llvm))
    subgroup = 0
    for bar_id in re.findall(r"llvm\.call @__ppukernel_barrier_sync_cnt_void\((%\w+),", mlir_llvm):
        if bar_id in zero_consts:
            cta += 1
        else:
            subgroup += 1
    return cta, subgroup


def _has_mlir_cta_barrier(mlir_llvm: str) -> bool:
    cta, _ = _mlir_barrier_counts(mlir_llvm)
    return cta > 0


def _count_mlir_subgroup_barriers(mlir_llvm: str) -> int:
    _, subgroup = _mlir_barrier_counts(mlir_llvm)
    return subgroup


def _ptr_2d_ir(prefix: str, ptr_arg: str, rows: int, cols: int, dtype: str, layout: str, r_sl: str, c_sl: str) -> str:
    return f"""
    %{prefix}_r = tt.make_range {{start = 0 : i32, end = {rows} : i32}} : tensor<{rows}xi32, {r_sl}>
    %{prefix}_r2 = tt.expand_dims %{prefix}_r {{axis = 1 : i32}} : tensor<{rows}xi32, {r_sl}> -> tensor<{rows}x1xi32, {layout}>
    %{prefix}_s = arith.constant dense<{cols}> : tensor<{rows}x1xi32, {layout}>
    %{prefix}_rm = arith.muli %{prefix}_r2, %{prefix}_s : tensor<{rows}x1xi32, {layout}>
    %{prefix}_rb = tt.broadcast %{prefix}_rm : tensor<{rows}x1xi32, {layout}> -> tensor<{rows}x{cols}xi32, {layout}>
    %{prefix}_c = tt.make_range {{start = 0 : i32, end = {cols} : i32}} : tensor<{cols}xi32, {c_sl}>
    %{prefix}_c2 = tt.expand_dims %{prefix}_c {{axis = 0 : i32}} : tensor<{cols}xi32, {c_sl}> -> tensor<1x{cols}xi32, {layout}>
    %{prefix}_cb = tt.broadcast %{prefix}_c2 : tensor<1x{cols}xi32, {layout}> -> tensor<{rows}x{cols}xi32, {layout}>
    %{prefix}_off = arith.addi %{prefix}_rb, %{prefix}_cb : tensor<{rows}x{cols}xi32, {layout}>
    %{prefix}_spl = tt.splat {ptr_arg} : !tt.ptr<{dtype}> -> tensor<{rows}x{cols}x!tt.ptr<{dtype}>, {layout}>
    %{prefix}_ptr = tt.addptr %{prefix}_spl, %{prefix}_off : tensor<{rows}x{cols}x!tt.ptr<{dtype}>, {layout}>, tensor<{rows}x{cols}xi32, {layout}>
    """


@triton.jit
def broadcast_1d_reduce_kernel(x_ptr, y_ptr, out_ptr, N: tl.constexpr):
    # Pre-pollute shared memory via a small reduction, then branch on a 1D sum
    # where warps 2..15 are broadcast copies of warps 0..1.
    offs = tl.arange(0, N)
    dirty = tl.load(x_ptr + offs)
    dirty_sum = tl.sum(dirty, axis=0)
    flag = tl.load(y_ptr + offs)
    if tl.sum(flag, axis=0) > 0:
        tl.store(out_ptr + offs, dirty + dirty_sum)
    else:
        tl.store(out_ptr + offs, tl.zeros((N, ), dtype=tl.int32))


@triton.jit
def broadcast_2d_dot_reduce_kernel(a_ptr, b_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    a = tl.load(a_ptr + m[:, None] * K + k[None, :])
    b = tl.load(b_ptr + k[:, None] * N + n[None, :])
    s = tl.dot(a, b).to(tl.float32)
    row_max = tl.max(s, axis=0)
    probs = tl.exp(s - row_max[None, :])
    row_sum = tl.sum(probs, axis=0)
    tl.store(out_ptr + n, row_sum)


@triton.jit
def disjoint_2d_softmax_kernel(x_ptr, y_ptr, M: tl.constexpr, N: tl.constexpr):
    m = tl.arange(0, M)[:, None]
    n = tl.arange(0, N)[None, :]
    x = tl.load(x_ptr + m * N + n)
    mx = tl.max(x, axis=1)
    ex = tl.exp(x - mx[:, None])
    sm = tl.sum(ex, axis=1)
    tl.store(y_ptr + m * N + n, ex / sm[:, None])


@triton.jit
def disjoint_2d_three_reduce_kernel(x_ptr, y_ptr, M: tl.constexpr, N: tl.constexpr):
    m = tl.arange(0, M)[:, None]
    n = tl.arange(0, N)[None, :]
    x = tl.load(x_ptr + m * N + n)
    mx = tl.max(x, axis=1)
    shifted = x - mx[:, None]
    s1 = tl.sum(tl.exp(shifted), axis=1)
    s2 = tl.sum(shifted * shifted, axis=1)
    tl.store(y_ptr + m * N + n, shifted / (s1[:, None] + s2[:, None]))


def test_broadcast_warp_1d_reduce_uses_cta_barrier():
    src = triton.compiler.ASTSource(
        fn=broadcast_1d_reduce_kernel,
        signature={"x_ptr": "*i32", "y_ptr": "*i32", "out_ptr": "*i32", "N": "constexpr"},
        constexprs={"N": 64},
    )
    llir = triton.compile(src, target=GPUTarget("cuda", 80, 32), options={"num_warps": 16}).asm["llir"]
    assert not SUBGROUP_BARRIER_RE.search(llir), llir

    if _has_ppu_hw():
        x = torch.full((64, ), 7, device="cuda", dtype=torch.int32)
        y = torch.zeros((64, ), device="cuda", dtype=torch.int32)
        out = torch.full((64, ), -1, device="cuda", dtype=torch.int32)
        broadcast_1d_reduce_kernel[(1, )](x, y, out, N=64, num_warps=16)
        torch.cuda.synchronize()
        assert torch.equal(out, torch.zeros_like(out))


def test_broadcast_warp_2d_reduce_uses_cta_barrier():
    src = triton.compiler.ASTSource(
        fn=broadcast_2d_dot_reduce_kernel,
        signature={
            "a_ptr": "*i8",
            "b_ptr": "*i8",
            "out_ptr": "*fp32",
            "M": "constexpr",
            "N": "constexpr",
            "K": "constexpr",
        },
        constexprs={"M": 128, "N": 16, "K": 64},
    )
    compiled = triton.compile(src, target=GPUTarget("cuda", 80, 32), options={"num_warps": 16})
    llir = compiled.asm["llir"]
    assert not SUBGROUP_BARRIER_RE.search(llir), llir

    if _has_ppu_hw():
        torch.manual_seed(0)
        a = torch.randint(-4, 5, (128, 64), device="cuda", dtype=torch.int8)
        b = torch.randint(-4, 5, (64, 16), device="cuda", dtype=torch.int8)
        out = torch.empty((16, ), device="cuda", dtype=torch.float32)
        broadcast_2d_dot_reduce_kernel[(1, )](a, b, out, M=128, N=16, K=64, num_warps=16)
        torch.cuda.synchronize()
        s = (a.float() @ b.float())
        ref = torch.exp(s - s.max(dim=0, keepdim=True).values).sum(dim=0)
        torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)


def test_disjoint_2d_softmax_uses_subgroup_barriers():
    for M, N in ((2, 512), (8, 256)):
        src = triton.compiler.ASTSource(
            fn=disjoint_2d_softmax_kernel,
            signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "M": "constexpr", "N": "constexpr"},
            constexprs={"M": M, "N": N},
            attrs={(0, ): [["tt.divisibility", 16]], (1, ): [["tt.divisibility", 16]]},
        )
        llir = triton.compile(src, target=GPUTarget("cuda", 80, 32), options={"num_warps": 8}).asm["llir"]
        assert len(SUBGROUP_BARRIER_RE.findall(llir)) >= 3, llir
        assert not CTA_BARRIER_RE.search(llir), llir

        if _has_ppu_hw():
            torch.manual_seed(0)
            x = torch.randn((M, N), device="cuda", dtype=torch.float32)
            y = torch.empty_like(x)
            disjoint_2d_softmax_kernel[(1, )](x, y, M=M, N=N, num_warps=8)
            torch.cuda.synchronize()
            ref = torch.softmax(x, dim=-1)
            torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)


def test_transitive_three_reduce_chain_uses_only_subgroup_barriers():
    src = triton.compiler.ASTSource(
        fn=disjoint_2d_three_reduce_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "M": "constexpr", "N": "constexpr"},
        constexprs={"M": 2, "N": 512},
        attrs={(0, ): [["tt.divisibility", 16]], (1, ): [["tt.divisibility", 16]]},
    )
    llir = triton.compile(src, target=GPUTarget("cuda", 80, 32), options={"num_warps": 8}).asm["llir"]
    # 3 internal reduce barriers + 2 inter-reduce barriers = 5 subgroup barriers, 0 CTA barriers.
    assert len(SUBGROUP_BARRIER_RE.findall(llir)) >= 5, llir
    assert not CTA_BARRIER_RE.search(llir), llir

    if _has_ppu_hw():
        torch.manual_seed(1)
        x = torch.randn((2, 512), device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        disjoint_2d_three_reduce_kernel[(1, )](x, y, M=2, N=512, num_warps=8)
        torch.cuda.synchronize()
        shifted = x - x.max(dim=-1, keepdim=True).values
        ref = shifted / (torch.exp(shifted).sum(dim=-1, keepdim=True) + (shifted * shifted).sum(dim=-1, keepdim=True))
        torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)


# ============================================================================
# TTGIR CFG & SMEM Soundness Tests (Comments 1 & 2)
# ============================================================================


def _make_single_reduce_raw_hazard_ttgir(case):
    # LocalAlloc/Store(A) by warpsPerCTA=[8,1] -> Disjoint Reduce(B) by [4,2]
    # -> LocalLoad(A) by warpsPerCTA=[1,8] (cross-subgroup RAW on A!).
    # Membar trusts Reduce(B)'s internal barrier to sync A; our planner MUST
    # retract Reduce(B) so it emits a full CTA barrier.
    # Keep a 2 KiB allocation live only across the reduction. Its freed space
    # can hold tile scratch without overlapping the reduction scratch. A
    # static, CTA-aligned tile only permutes registers and emits no barrier.
    tile_arg = reserve = tile_ir = ""
    if case in ("extract", "insert"):
        tile_arg = ", %tile_out: !tt.ptr<i32>"
        scratch = "!ttg.memdesc<16x32xi32, #shared_a, #smem, mutable>"
        reserve = f"%reserve = ttg.local_alloc : () -> {scratch}"
        tile_ir = f"""
    ttg.local_dealloc %reserve : {scratch}
    %idx = arith.constant 1 : i32
    """
        if case == "extract":
            rows = 8
            tile_ir += """
    %tile = tle.extract_tile %aval[%idx] {tile_shape = array<i64: 8, 32>} : tensor<32x32xi32, #a_w>, i32 -> tensor<8x32xi32, #a_w>
    """
        else:
            rows = 32
            tile_ir += """
    %ones = arith.constant dense<1> : tensor<8x32xi32, #a_w>
    %tile = tle.insert_tile %aval[%idx] = %ones {tile_shape = array<i64: 8, 32>} : tensor<32x32xi32, #a_w>, i32, tensor<8x32xi32, #a_w> -> tensor<32x32xi32, #a_w>
    """
        tile_ir += _ptr_2d_ir("tile", "%tile_out", rows, 32, "i32", "#a_w", "#a_wr", "#a_wc")
        tile_ir += f"    tt.store %tile_ptr, %tile : tensor<{rows}x32x!tt.ptr<i32>, #a_w>"
    # An input attribute must not override a failed safety proof.
    tag = "{ppu.subgroup_barrier = array<i32: 1, 64>}" if case == "stale_tag" else ""
    return f"""
#a_w = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}}>
#a_r = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 8], order = [1, 0]}}>
#a_wr = #ttg.slice<{{dim = 1, parent = #a_w}}>
#a_wc = #ttg.slice<{{dim = 0, parent = #a_w}}>
#a_rr = #ttg.slice<{{dim = 1, parent = #a_r}}>
#a_rc = #ttg.slice<{{dim = 0, parent = #a_r}}>
#shared_a = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}}>
#red_in = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#red_r = #ttg.slice<{{dim = 1, parent = #red_in}}>
#red_c = #ttg.slice<{{dim = 0, parent = #red_in}}>
#red_out = #ttg.slice<{{dim = 1, parent = #red_in}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @single_reduce_raw(%a_in: !tt.ptr<i32>, %a_out: !tt.ptr<i32>, %x_in: !tt.ptr<f32>, %r_out: !tt.ptr<f32>{tile_arg}) {{
    {_ptr_2d_ir("aw", "%a_in", 32, 32, "i32", "#a_w", "#a_wr", "#a_wc")}
    %aval = tt.load %aw_ptr : tensor<32x32x!tt.ptr<i32>, #a_w>
    %abuf = ttg.local_alloc %aval : (tensor<32x32xi32, #a_w>) -> !ttg.memdesc<32x32xi32, #shared_a, #smem, mutable>
    {reserve}
    {_ptr_2d_ir("xi", "%x_in", 8, 32, "f32", "#red_in", "#red_r", "#red_c")}
    %xval = tt.load %xi_ptr : tensor<8x32x!tt.ptr<f32>, #red_in>
    %r = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) {tag} : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    {tile_ir}
    %aload = ttg.local_load %abuf : !ttg.memdesc<32x32xi32, #shared_a, #smem, mutable> -> tensor<32x32xi32, #a_r>
    {_ptr_2d_ir("ar", "%a_out", 32, 32, "i32", "#a_r", "#a_rr", "#a_rc")}
    tt.store %ar_ptr, %aload : tensor<32x32x!tt.ptr<i32>, #a_r>
    %ro = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #red_out>
    %rspl = tt.splat %r_out : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #red_out>
    %rptr = tt.addptr %rspl, %ro : tensor<8x!tt.ptr<f32>, #red_out>, tensor<8xi32, #red_out>
    tt.store %rptr, %r : tensor<8x!tt.ptr<f32>, #red_out>
    tt.return
  }}
}}
"""


@pytest.mark.parametrize("case", ["plain", "stale_tag", "extract", "insert"])
def test_single_reduce_cross_subgroup_raw_hazard_keeps_cta_barrier(tmp_path, case):
    ttgir = _make_single_reduce_raw_hazard_ttgir(case)
    mlir_llvm = _compile_ttgir_llir(ttgir)
    assert _has_mlir_cta_barrier(mlir_llvm), mlir_llvm
    assert _count_mlir_subgroup_barriers(mlir_llvm) == 0, mlir_llvm

    if _has_ppu_hw():
        path = tmp_path / "single_raw.ttgir"
        path.write_text(ttgir)
        kernel = triton.compile(str(path))
        a_in = torch.arange(32 * 32, device="cuda", dtype=torch.int32).view(32, 32)
        a_out = torch.empty_like(a_in)
        torch.manual_seed(1783)
        x_in = torch.randn((8, 32), device="cuda", dtype=torch.float32)
        r_out = torch.empty((8, ), device="cuda", dtype=torch.float32)
        extra = []
        if case in ("extract", "insert"):
            tile_ref = a_in[8:16] if case == "extract" else a_in.clone()
            if case == "insert":
                tile_ref[8:16] = 1
            extra.append(torch.empty_like(tile_ref))
        kernel[(1, 1, 1)](a_in, a_out, x_in, r_out, *extra)
        torch.cuda.synchronize()
        if extra:
            assert torch.equal(extra[0].cpu(), tile_ref.cpu())
        assert torch.equal(a_out.cpu(), a_in.cpu())
        torch.testing.assert_close(r_out.cpu(), x_in.cpu().sum(dim=1), atol=1e-4, rtol=1e-4)


def test_single_reduce_cross_subgroup_war_hazard_keeps_cta_barrier(tmp_path):
    # LocalLoad(A) -> Reduce(B, disjoint) -> LocalStore(A): cross-subgroup WAR!
    ttgir = f"""
#a_w = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}}>
#a_r = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 8], order = [1, 0]}}>
#a_wr = #ttg.slice<{{dim = 1, parent = #a_w}}>
#a_wc = #ttg.slice<{{dim = 0, parent = #a_w}}>
#a_rr = #ttg.slice<{{dim = 1, parent = #a_r}}>
#a_rc = #ttg.slice<{{dim = 0, parent = #a_r}}>
#shared_a = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}}>
#red_in = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#red_r = #ttg.slice<{{dim = 1, parent = #red_in}}>
#red_c = #ttg.slice<{{dim = 0, parent = #red_in}}>
#red_out = #ttg.slice<{{dim = 1, parent = #red_in}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @single_reduce_war(%a_in: !tt.ptr<i32>, %a_out: !tt.ptr<i32>, %x_in: !tt.ptr<f32>, %r_out: !tt.ptr<f32>) {{
    {_ptr_2d_ir("aw", "%a_in", 8, 32, "i32", "#a_w", "#a_wr", "#a_wc")}
    %aval = tt.load %aw_ptr : tensor<8x32x!tt.ptr<i32>, #a_w>
    %abuf = ttg.local_alloc %aval : (tensor<8x32xi32, #a_w>) -> !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable>
    ttg.local_barrier
    %aload1 = ttg.local_load %abuf : !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable> -> tensor<8x32xi32, #a_r>
    {_ptr_2d_ir("xi", "%x_in", 8, 32, "f32", "#red_in", "#red_r", "#red_c")}
    %xval = tt.load %xi_ptr : tensor<8x32x!tt.ptr<f32>, #red_in>
    %r = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    %c1 = arith.constant dense<1> : tensor<8x32xi32, #a_w>
    %aval2 = arith.addi %aval, %c1 : tensor<8x32xi32, #a_w>
    ttg.local_store %aval2, %abuf : tensor<8x32xi32, #a_w> -> !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable>
    %aload2 = ttg.local_load %abuf : !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable> -> tensor<8x32xi32, #a_r>
    %sum_a = arith.addi %aload1, %aload2 : tensor<8x32xi32, #a_r>
    {_ptr_2d_ir("ar", "%a_out", 8, 32, "i32", "#a_r", "#a_rr", "#a_rc")}
    tt.store %ar_ptr, %sum_a : tensor<8x32x!tt.ptr<i32>, #a_r>
    %ro = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #red_out>
    %rspl = tt.splat %r_out : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #red_out>
    %rptr = tt.addptr %rspl, %ro : tensor<8x!tt.ptr<f32>, #red_out>, tensor<8xi32, #red_out>
    tt.store %rptr, %r : tensor<8x!tt.ptr<f32>, #red_out>
    tt.return
  }}
}}
"""
    mlir_llvm = _compile_ttgir_llir(ttgir)
    assert _count_mlir_subgroup_barriers(mlir_llvm) == 0, mlir_llvm
    assert _has_mlir_cta_barrier(mlir_llvm), mlir_llvm

    if _has_ppu_hw():
        path = tmp_path / "single_war.ttgir"
        path.write_text(ttgir)
        kernel = triton.compile(str(path))
        a_in = torch.arange(8 * 32, device="cuda", dtype=torch.int32).view(8, 32)
        a_out = torch.empty_like(a_in)
        torch.manual_seed(1783)
        x_in = torch.randn((8, 32), device="cuda", dtype=torch.float32)
        r_out = torch.empty((8, ), device="cuda", dtype=torch.float32)
        kernel[(1, 1, 1)](a_in, a_out, x_in, r_out)
        torch.cuda.synchronize()
        assert torch.equal(a_out.cpu(), (2 * a_in + 1).cpu())
        torch.testing.assert_close(r_out.cpu(), x_in.cpu().sum(dim=1), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("ptr_kind", ["scalar", "tensor"])
def test_shared_pointer_raw_hazard_keeps_cta_barrier(tmp_path, ptr_kind):
    # LocalAlloc(A) -> Disjoint Reduce(B) -> untracked addrspace(3) tt.load(A).
    # Round-tripping through ptr_to_int/int_to_ptr clears Allocation buffer IDs
    # while tt.load reports GlobalMemory effects; collectExplicitMemEffects must
    # still recognize both scalar and tensor address-space-3 pointers.
    if ptr_kind == "tensor":
        ptr_setup = """
    %sptr0 = "tle.local_pointers"(%abuf) : (!ttg.memdesc<32x32xi32, #shared_a, #smem, mutable>) -> tensor<32x32x!tt.ptr<i32, 3>, #a_r>
    %sptr_i64 = tt.ptr_to_int %sptr0 : tensor<32x32x!tt.ptr<i32, 3>, #a_r> -> tensor<32x32xi64, #a_r>
    %sptr = tt.int_to_ptr %sptr_i64 : tensor<32x32xi64, #a_r> -> tensor<32x32x!tt.ptr<i32, 3>, #a_r>
"""
        read_ir = f"""
    %aload = tt.load %sptr : tensor<32x32x!tt.ptr<i32, 3>, #a_r>
    {_ptr_2d_ir("ar", "%a_out", 32, 32, "i32", "#a_r", "#a_rr", "#a_rc")}
    tt.store %ar_ptr, %aload : tensor<32x32x!tt.ptr<i32>, #a_r>
"""
    else:
        ptr_setup = """
    %c31 = arith.constant 31 : i32
    %sptr0 = "tle.local_pointers"(%abuf, %c31, %c31) : (!ttg.memdesc<32x32xi32, #shared_a, #smem, mutable>, i32, i32) -> !tt.ptr<i32, 3>
    %sptr_i64 = tt.ptr_to_int %sptr0 : !tt.ptr<i32, 3> -> i64
    %sptr = tt.int_to_ptr %sptr_i64 : i64 -> !tt.ptr<i32, 3>
"""
        read_ir = """
    %aload = tt.load %sptr : !tt.ptr<i32, 3>
    tt.store %a_out, %aload : !tt.ptr<i32>
"""
    ttgir = f"""
#a_w = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}}>
#a_r = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 8], order = [1, 0]}}>
#a_wr = #ttg.slice<{{dim = 1, parent = #a_w}}>
#a_wc = #ttg.slice<{{dim = 0, parent = #a_w}}>
#a_rr = #ttg.slice<{{dim = 1, parent = #a_r}}>
#a_rc = #ttg.slice<{{dim = 0, parent = #a_r}}>
#shared_a = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}}>
#red_in = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#red_r = #ttg.slice<{{dim = 1, parent = #red_in}}>
#red_c = #ttg.slice<{{dim = 0, parent = #red_in}}>
#red_out = #ttg.slice<{{dim = 1, parent = #red_in}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @shared_ptr_raw_{ptr_kind}(%a_in: !tt.ptr<i32>, %a_out: !tt.ptr<i32>, %x_in: !tt.ptr<f32>, %r_out: !tt.ptr<f32>) {{
    {_ptr_2d_ir("aw", "%a_in", 32, 32, "i32", "#a_w", "#a_wr", "#a_wc")}
    %aval = tt.load %aw_ptr : tensor<32x32x!tt.ptr<i32>, #a_w>
    %abuf = ttg.local_alloc %aval : (tensor<32x32xi32, #a_w>) -> !ttg.memdesc<32x32xi32, #shared_a, #smem, mutable>
    {ptr_setup}
    {_ptr_2d_ir("xi", "%x_in", 8, 32, "f32", "#red_in", "#red_r", "#red_c")}
    %xval = tt.load %xi_ptr : tensor<8x32x!tt.ptr<f32>, #red_in>
    %r = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    {read_ir}
    ttg.local_dealloc %abuf : !ttg.memdesc<32x32xi32, #shared_a, #smem, mutable>
    %ro = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #red_out>
    %rspl = tt.splat %r_out : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #red_out>
    %rptr = tt.addptr %rspl, %ro : tensor<8x!tt.ptr<f32>, #red_out>, tensor<8xi32, #red_out>
    tt.store %rptr, %r : tensor<8x!tt.ptr<f32>, #red_out>
    tt.return
  }}
}}
"""
    mlir_llvm = _compile_ttgir_llir(ttgir)
    cta, _ = _mlir_barrier_counts(mlir_llvm)
    assert cta >= 1, mlir_llvm

    if _has_ppu_hw():
        path = tmp_path / f"shared_ptr_raw_{ptr_kind}.ttgir"
        path.write_text(ttgir)
        kernel = triton.compile(str(path))
        a_in = torch.arange(32 * 32, device="cuda", dtype=torch.int32).view(32, 32)
        a_out = torch.empty_like(a_in) if ptr_kind == "tensor" else torch.empty((1, ), device="cuda", dtype=torch.int32)
        torch.manual_seed(1783)
        x_in = torch.randn((8, 32), device="cuda", dtype=torch.float32)
        r_out = torch.empty((8, ), device="cuda", dtype=torch.float32)
        kernel[(1, 1, 1)](a_in, a_out, x_in, r_out)
        torch.cuda.synchronize()
        if ptr_kind == "tensor":
            assert torch.equal(a_out.cpu(), a_in.cpu())
        else:
            assert a_out.cpu().item() == a_in.cpu()[31, 31].item()
        torch.testing.assert_close(r_out.cpu(), x_in.cpu().sum(dim=1), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("ptr_kind", ["scalar", "tensor"])
def test_shared_pointer_war_hazard_keeps_cta_barrier(tmp_path, ptr_kind):
    # LocalLoad(A) -> Disjoint Reduce(B) -> untracked addrspace(3) tt.store(A)
    # -> LocalLoad(A). Both the WAR barrier before tt.store and the RAW barrier
    # after tt.store must remain CTA barriers (3 total with the pre-existing one).
    if ptr_kind == "tensor":
        ptr_setup = """
    %sptr0 = "tle.local_pointers"(%abuf) : (!ttg.memdesc<8x32xi32, #shared_a, #smem, mutable>) -> tensor<8x32x!tt.ptr<i32, 3>, #a_w>
    %sptr_i64 = tt.ptr_to_int %sptr0 : tensor<8x32x!tt.ptr<i32, 3>, #a_w> -> tensor<8x32xi64, #a_w>
    %sptr = tt.int_to_ptr %sptr_i64 : tensor<8x32xi64, #a_w> -> tensor<8x32x!tt.ptr<i32, 3>, #a_w>
"""
        write_ir = """
    %c1 = arith.constant dense<1> : tensor<8x32xi32, #a_w>
    %aval2 = arith.addi %aval, %c1 : tensor<8x32xi32, #a_w>
    tt.store %sptr, %aval2 : tensor<8x32x!tt.ptr<i32, 3>, #a_w>
"""
    else:
        ptr_setup = """
    %c7 = arith.constant 7 : i32
    %c31 = arith.constant 31 : i32
    %sptr0 = "tle.local_pointers"(%abuf, %c7, %c31) : (!ttg.memdesc<8x32xi32, #shared_a, #smem, mutable>, i32, i32) -> !tt.ptr<i32, 3>
    %sptr_i64 = tt.ptr_to_int %sptr0 : !tt.ptr<i32, 3> -> i64
    %sptr = tt.int_to_ptr %sptr_i64 : i64 -> !tt.ptr<i32, 3>
"""
        write_ir = """
    %c999 = arith.constant 999 : i32
    tt.store %sptr, %c999 : !tt.ptr<i32, 3>
"""
    ttgir = f"""
#a_w = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}}>
#a_r = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 8], order = [1, 0]}}>
#a_wr = #ttg.slice<{{dim = 1, parent = #a_w}}>
#a_wc = #ttg.slice<{{dim = 0, parent = #a_w}}>
#a_rr = #ttg.slice<{{dim = 1, parent = #a_r}}>
#a_rc = #ttg.slice<{{dim = 0, parent = #a_r}}>
#shared_a = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}}>
#red_in = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#red_r = #ttg.slice<{{dim = 1, parent = #red_in}}>
#red_c = #ttg.slice<{{dim = 0, parent = #red_in}}>
#red_out = #ttg.slice<{{dim = 1, parent = #red_in}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @shared_ptr_war_{ptr_kind}(%a_in: !tt.ptr<i32>, %a_out: !tt.ptr<i32>, %x_in: !tt.ptr<f32>, %r_out: !tt.ptr<f32>) {{
    {_ptr_2d_ir("aw", "%a_in", 8, 32, "i32", "#a_w", "#a_wr", "#a_wc")}
    %aval = tt.load %aw_ptr : tensor<8x32x!tt.ptr<i32>, #a_w>
    %abuf = ttg.local_alloc %aval : (tensor<8x32xi32, #a_w>) -> !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable>
    {ptr_setup}
    ttg.local_barrier
    %aload1 = ttg.local_load %abuf : !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable> -> tensor<8x32xi32, #a_r>
    {_ptr_2d_ir("xi", "%x_in", 8, 32, "f32", "#red_in", "#red_r", "#red_c")}
    %xval = tt.load %xi_ptr : tensor<8x32x!tt.ptr<f32>, #red_in>
    %r = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    {write_ir}
    %aload2 = ttg.local_load %abuf : !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable> -> tensor<8x32xi32, #a_r>
    %sum_a = arith.addi %aload1, %aload2 : tensor<8x32xi32, #a_r>
    {_ptr_2d_ir("ar", "%a_out", 8, 32, "i32", "#a_r", "#a_rr", "#a_rc")}
    tt.store %ar_ptr, %sum_a : tensor<8x32x!tt.ptr<i32>, #a_r>
    %ro = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #red_out>
    %rspl = tt.splat %r_out : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #red_out>
    %rptr = tt.addptr %rspl, %ro : tensor<8x!tt.ptr<f32>, #red_out>, tensor<8xi32, #red_out>
    tt.store %rptr, %r : tensor<8x!tt.ptr<f32>, #red_out>
    tt.return
  }}
}}
"""
    mlir_llvm = _compile_ttgir_llir(ttgir)
    cta, _ = _mlir_barrier_counts(mlir_llvm)
    assert cta >= 3, mlir_llvm

    if _has_ppu_hw():
        path = tmp_path / f"shared_ptr_war_{ptr_kind}.ttgir"
        path.write_text(ttgir)
        kernel = triton.compile(str(path))
        a_in = torch.arange(8 * 32, device="cuda", dtype=torch.int32).view(8, 32)
        a_out = torch.empty_like(a_in)
        torch.manual_seed(1783)
        x_in = torch.randn((8, 32), device="cuda", dtype=torch.float32)
        r_out = torch.empty((8, ), device="cuda", dtype=torch.float32)
        kernel[(1, 1, 1)](a_in, a_out, x_in, r_out)
        torch.cuda.synchronize()
        if ptr_kind == "tensor":
            ref_a = 2 * a_in + 1
        else:
            ref_a = 2 * a_in
            ref_a[7, 31] = a_in[7, 31] + 999
        assert torch.equal(a_out.cpu(), ref_a.cpu())
        torch.testing.assert_close(r_out.cpu(), x_in.cpu().sum(dim=1), atol=1e-4, rtol=1e-4)


def test_consecutive_reduces_with_cross_subgroup_raw_and_loop_hazard(tmp_path):
    # LocalAlloc(A) -> scf.for { Reduce1(S) -> bar -> Reduce2(S) -> LocalLoad(A) }
    # Even with two consecutive matching reduces, a CTA barrier MUST survive
    # between LocalAlloc(A) and LocalLoad(A) across the loop entry!
    ttgir = f"""
#a_w = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}}>
#a_r = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 8], order = [1, 0]}}>
#a_wr = #ttg.slice<{{dim = 1, parent = #a_w}}>
#a_wc = #ttg.slice<{{dim = 0, parent = #a_w}}>
#a_rr = #ttg.slice<{{dim = 1, parent = #a_r}}>
#a_rc = #ttg.slice<{{dim = 0, parent = #a_r}}>
#shared_a = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}}>
#red_in = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#red_r = #ttg.slice<{{dim = 1, parent = #red_in}}>
#red_c = #ttg.slice<{{dim = 0, parent = #red_in}}>
#red_out = #ttg.slice<{{dim = 1, parent = #red_in}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @loop_two_reduces_raw(%a_in: !tt.ptr<i32>, %a_out: !tt.ptr<i32>, %x_in: !tt.ptr<f32>, %r_out: !tt.ptr<f32>) {{
    {_ptr_2d_ir("aw", "%a_in", 8, 32, "i32", "#a_w", "#a_wr", "#a_wc")}
    %aval = tt.load %aw_ptr : tensor<8x32x!tt.ptr<i32>, #a_w>
    %abuf = ttg.local_alloc %aval : (tensor<8x32xi32, #a_w>) -> !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable>
    {_ptr_2d_ir("xi", "%x_in", 8, 32, "f32", "#red_in", "#red_r", "#red_c")}
    %xval = tt.load %xi_ptr : tensor<8x32x!tt.ptr<f32>, #red_in>
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c1 = arith.constant 1 : i32
    %z_a = arith.constant dense<0> : tensor<8x32xi32, #a_r>
    %z_r = arith.constant dense<0.0> : tensor<8xf32, #red_out>
    %res_a, %res_r = scf.for %iv = %c0 to %c2 step %c1 iter_args(%acc_a = %z_a, %acc_r = %z_r) -> (tensor<8x32xi32, #a_r>, tensor<8xf32, #red_out>) : i32 {{
      %r1 = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
      ^bb0(%arg0: f32, %arg1: f32):
        %m = arith.maximumf %arg0, %arg1 : f32
        tt.reduce.return %m : f32
      }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
      %r2 = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
      ^bb0(%arg0: f32, %arg1: f32):
        %s = arith.addf %arg0, %arg1 : f32
        tt.reduce.return %s : f32
      }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
      %aload = ttg.local_load %abuf : !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable> -> tensor<8x32xi32, #a_r>
      %na = arith.addi %acc_a, %aload : tensor<8x32xi32, #a_r>
      %rs = arith.addf %r1, %r2 : tensor<8xf32, #red_out>
      %nr = arith.addf %acc_r, %rs : tensor<8xf32, #red_out>
      scf.yield %na, %nr : tensor<8x32xi32, #a_r>, tensor<8xf32, #red_out>
    }}
    {_ptr_2d_ir("ar", "%a_out", 8, 32, "i32", "#a_r", "#a_rr", "#a_rc")}
    tt.store %ar_ptr, %res_a : tensor<8x32x!tt.ptr<i32>, #a_r>
    %ro = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #red_out>
    %rspl = tt.splat %r_out : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #red_out>
    %rptr = tt.addptr %rspl, %ro : tensor<8x!tt.ptr<f32>, #red_out>, tensor<8xi32, #red_out>
    tt.store %rptr, %res_r : tensor<8x!tt.ptr<f32>, #red_out>
    tt.return
  }}
}}
"""
    mlir_llvm = _compile_ttgir_llir(ttgir)
    assert _has_mlir_cta_barrier(mlir_llvm), mlir_llvm

    if _has_ppu_hw():
        path = tmp_path / "loop_two_raw.ttgir"
        path.write_text(ttgir)
        kernel = triton.compile(str(path))
        a_in = torch.arange(8 * 32, device="cuda", dtype=torch.int32).view(8, 32)
        a_out = torch.empty_like(a_in)
        torch.manual_seed(1783)
        x_in = torch.randn((8, 32), device="cuda", dtype=torch.float32)
        r_out = torch.empty((8, ), device="cuda", dtype=torch.float32)
        kernel[(1, 1, 1)](a_in, a_out, x_in, r_out)
        torch.cuda.synchronize()
        assert torch.equal(a_out.cpu(), (2 * a_in).cpu())
        ref_r = 2.0 * (x_in.cpu().max(dim=1).values + x_in.cpu().sum(dim=1))
        torch.testing.assert_close(r_out.cpu(), ref_r, atol=1e-4, rtol=1e-4)


def test_intervening_convert_layout_scratch_and_preexisting_barrier():
    # 1) Pure op using SMEM scratch (ttg.convert_layout) between two disjoint
    #    reduces must keep CTA synchronization.
    cvt_ttgir = f"""
#red_in = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#red_r = #ttg.slice<{{dim = 1, parent = #red_in}}>
#red_c = #ttg.slice<{{dim = 0, parent = #red_in}}>
#red_out = #ttg.slice<{{dim = 1, parent = #red_in}}>
#cvt_dst = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 8], order = [1, 0]}}>
#cvt_r = #ttg.slice<{{dim = 1, parent = #cvt_dst}}>
#cvt_c = #ttg.slice<{{dim = 0, parent = #cvt_dst}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @intervening_cvt(%x_in: !tt.ptr<f32>, %y_out: !tt.ptr<f32>, %r_out: !tt.ptr<f32>) {{
    {_ptr_2d_ir("xi", "%x_in", 8, 32, "f32", "#red_in", "#red_r", "#red_c")}
    %xval = tt.load %xi_ptr : tensor<8x32x!tt.ptr<f32>, #red_in>
    %r1 = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %m = arith.maximumf %arg0, %arg1 : f32
      tt.reduce.return %m : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    %cvt = ttg.convert_layout %xval : tensor<8x32xf32, #red_in> -> tensor<8x32xf32, #cvt_dst>
    %r2 = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    {_ptr_2d_ir("yo", "%y_out", 8, 32, "f32", "#cvt_dst", "#cvt_r", "#cvt_c")}
    tt.store %yo_ptr, %cvt : tensor<8x32x!tt.ptr<f32>, #cvt_dst>
    %rs = arith.addf %r1, %r2 : tensor<8xf32, #red_out>
    %ro = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #red_out>
    %rspl = tt.splat %r_out : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #red_out>
    %rptr = tt.addptr %rspl, %ro : tensor<8x!tt.ptr<f32>, #red_out>, tensor<8xi32, #red_out>
    tt.store %rptr, %rs : tensor<8x!tt.ptr<f32>, #red_out>
    tt.return
  }}
}}
"""
    mlir_cvt = _compile_ttgir_llir(cvt_ttgir)
    assert _has_mlir_cta_barrier(mlir_cvt), mlir_cvt

    # 2) Pre-existing user/dialect ttg.local_barrier between two disjoint
    #    reduces must never be downgraded.
    pre_bar_ttgir = f"""
#red_in = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#red_r = #ttg.slice<{{dim = 1, parent = #red_in}}>
#red_c = #ttg.slice<{{dim = 0, parent = #red_in}}>
#red_out = #ttg.slice<{{dim = 1, parent = #red_in}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @preexisting_bar(%x_in: !tt.ptr<f32>, %r_out: !tt.ptr<f32>) {{
    {_ptr_2d_ir("xi", "%x_in", 8, 32, "f32", "#red_in", "#red_r", "#red_c")}
    %xval = tt.load %xi_ptr : tensor<8x32x!tt.ptr<f32>, #red_in>
    %r1 = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %m = arith.maximumf %arg0, %arg1 : f32
      tt.reduce.return %m : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    ttg.local_barrier
    %r2 = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    %rs = arith.addf %r1, %r2 : tensor<8xf32, #red_out>
    %ro = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #red_out>
    %rspl = tt.splat %r_out : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #red_out>
    %rptr = tt.addptr %rspl, %ro : tensor<8x!tt.ptr<f32>, #red_out>, tensor<8xi32, #red_out>
    tt.store %rptr, %rs : tensor<8x!tt.ptr<f32>, #red_out>
    tt.return
  }}
}}
"""
    mlir_pre = _compile_ttgir_llir(pre_bar_ttgir)
    assert _has_mlir_cta_barrier(mlir_pre), mlir_pre
    stale = pre_bar_ttgir.replace("ttg.local_barrier", "ttg.local_barrier {ppu.subgroup_barrier = array<i32: 1, 64>}")
    assert _mlir_barrier_counts(_compile_ttgir_llir(stale)) == _mlir_barrier_counts(mlir_pre)

    # An opaque Triton inline assembly op has no MemDesc operand and has
    # not yet become llvm.inline_asm at planning time.
    opaque = pre_bar_ttgir.replace(
        "ttg.local_barrier", """
    %c = arith.constant 1 : i32
    %v = tt.elementwise_inline_asm "mov.b32 $0, $1;" {constraints = "=r,r", packed_element = 1 : i32, pure = false} %c : i32 -> i32
    """)
    mlir_asm = _compile_ttgir_llir(opaque)
    assert _has_mlir_cta_barrier(mlir_asm) and not _count_mlir_subgroup_barriers(mlir_asm), mlir_asm


def test_mixed_subgroup_topology_separates_barrier_id_epochs(tmp_path):
    # First reduce uses W=2 (4 subgroups, named barrier ids 1..4), second uses
    # W=4 (2 subgroups, named barrier ids 1..2). A CTA barrier must separate
    # the two named-barrier epochs so warps cannot deadlock on shared ids.
    ttgir = f"""
#in_w2 = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#in_w2_r = #ttg.slice<{{dim = 1, parent = #in_w2}}>
#in_w2_c = #ttg.slice<{{dim = 0, parent = #in_w2}}>
#out_w2 = #ttg.slice<{{dim = 1, parent = #in_w2}}>
#in_w4 = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [4, 8], warpsPerCTA = [2, 4], order = [1, 0]}}>
#in_w4_r = #ttg.slice<{{dim = 1, parent = #in_w4}}>
#in_w4_c = #ttg.slice<{{dim = 0, parent = #in_w4}}>
#out_w4 = #ttg.slice<{{dim = 1, parent = #in_w4}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @mixed_epochs(%x1: !tt.ptr<f32>, %x2: !tt.ptr<f32>, %o1: !tt.ptr<f32>, %o2: !tt.ptr<f32>) {{
    {_ptr_2d_ir("p1", "%x1", 8, 32, "f32", "#in_w2", "#in_w2_r", "#in_w2_c")}
    %v1 = tt.load %p1_ptr : tensor<8x32x!tt.ptr<f32>, #in_w2>
    %r1 = "tt.reduce"(%v1) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) : (tensor<8x32xf32, #in_w2>) -> tensor<8xf32, #out_w2>
    {_ptr_2d_ir("p2", "%x2", 8, 32, "f32", "#in_w4", "#in_w4_r", "#in_w4_c")}
    %v2 = tt.load %p2_ptr : tensor<8x32x!tt.ptr<f32>, #in_w4>
    %r2 = "tt.reduce"(%v2) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) : (tensor<8x32xf32, #in_w4>) -> tensor<8xf32, #out_w4>
    %ro1 = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #out_w2>
    %sp1 = tt.splat %o1 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #out_w2>
    %op1 = tt.addptr %sp1, %ro1 : tensor<8x!tt.ptr<f32>, #out_w2>, tensor<8xi32, #out_w2>
    tt.store %op1, %r1 : tensor<8x!tt.ptr<f32>, #out_w2>
    %ro2 = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #out_w4>
    %sp2 = tt.splat %o2 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #out_w4>
    %op2 = tt.addptr %sp2, %ro2 : tensor<8x!tt.ptr<f32>, #out_w4>, tensor<8xi32, #out_w4>
    tt.store %op2, %r2 : tensor<8x!tt.ptr<f32>, #out_w4>
    tt.return
  }}
}}
"""
    mlir_llvm = _compile_ttgir_llir(ttgir)
    assert _has_mlir_cta_barrier(mlir_llvm), mlir_llvm

    if _has_ppu_hw():
        path = tmp_path / "mixed_epochs.ttgir"
        path.write_text(ttgir)
        kernel = triton.compile(str(path))
        torch.manual_seed(1783)
        x1 = torch.randn((8, 32), device="cuda", dtype=torch.float32)
        x2 = torch.randn((8, 32), device="cuda", dtype=torch.float32)
        o1 = torch.empty((8, ), device="cuda", dtype=torch.float32)
        o2 = torch.empty((8, ), device="cuda", dtype=torch.float32)
        kernel[(1, 1, 1)](x1, x2, o1, o2)
        torch.cuda.synchronize()
        torch.testing.assert_close(o1.cpu(), x1.cpu().sum(dim=1), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(o2.cpu(), x2.cpu().sum(dim=1), atol=1e-4, rtol=1e-4)


def test_memdesc_subslice_alias_branch_and_call_preserve_cta_barriers():
    # 1) MemDesc alias (ttg.memdesc_subslice): write to parent memdesc, disjoint
    #    reduce, then cross-subgroup read via subslice alias -> CTA barrier kept.
    alias_ttgir = f"""
#a_w = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [8, 1], order = [1, 0]}}>
#a_r = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 8], order = [1, 0]}}>
#a_wr = #ttg.slice<{{dim = 1, parent = #a_w}}>
#a_wc = #ttg.slice<{{dim = 0, parent = #a_w}}>
#a_rr = #ttg.slice<{{dim = 1, parent = #a_r}}>
#a_rc = #ttg.slice<{{dim = 0, parent = #a_r}}>
#shared_a = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}}>
#red_in = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#red_r = #ttg.slice<{{dim = 1, parent = #red_in}}>
#red_c = #ttg.slice<{{dim = 0, parent = #red_in}}>
#red_out = #ttg.slice<{{dim = 1, parent = #red_in}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @memdesc_alias_raw(%a_in: !tt.ptr<i32>, %a_out: !tt.ptr<i32>, %x_in: !tt.ptr<f32>, %r_out: !tt.ptr<f32>) {{
    {_ptr_2d_ir("aw", "%a_in", 16, 32, "i32", "#a_w", "#a_wr", "#a_wc")}
    %aval = tt.load %aw_ptr : tensor<16x32x!tt.ptr<i32>, #a_w>
    %abuf = ttg.local_alloc %aval : (tensor<16x32xi32, #a_w>) -> !ttg.memdesc<16x32xi32, #shared_a, #smem, mutable>
    %asub = ttg.memdesc_subslice %abuf[8, 0] : !ttg.memdesc<16x32xi32, #shared_a, #smem, mutable> -> !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable, 16x32>
    {_ptr_2d_ir("xi", "%x_in", 8, 32, "f32", "#red_in", "#red_r", "#red_c")}
    %xval = tt.load %xi_ptr : tensor<8x32x!tt.ptr<f32>, #red_in>
    %r = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    %aload = ttg.local_load %asub : !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable, 16x32> -> tensor<8x32xi32, #a_r>
    {_ptr_2d_ir("ar", "%a_out", 8, 32, "i32", "#a_r", "#a_rr", "#a_rc")}
    tt.store %ar_ptr, %aload : tensor<8x32x!tt.ptr<i32>, #a_r>
    %ro = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #red_out>
    %rspl = tt.splat %r_out : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #red_out>
    %rptr = tt.addptr %rspl, %ro : tensor<8x!tt.ptr<f32>, #red_out>, tensor<8xi32, #red_out>
    tt.store %rptr, %r : tensor<8x!tt.ptr<f32>, #red_out>
    tt.return
  }}
}}
"""
    mlir_alias = _compile_ttgir_llir(alias_ttgir)
    assert _has_mlir_cta_barrier(mlir_alias), mlir_alias
    assert _count_mlir_subgroup_barriers(mlir_alias) == 0, mlir_alias

    # 2) Conditional branch (scf.if) carrying a cross-subgroup RAW across the
    #    taken path must preserve CTA barrier synchronization.
    branch_ttgir = f"""
#a_w = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [8, 1], order = [1, 0]}}>
#a_r = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 8], order = [1, 0]}}>
#a_wr = #ttg.slice<{{dim = 1, parent = #a_w}}>
#a_wc = #ttg.slice<{{dim = 0, parent = #a_w}}>
#a_rr = #ttg.slice<{{dim = 1, parent = #a_r}}>
#a_rc = #ttg.slice<{{dim = 0, parent = #a_r}}>
#shared_a = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}}>
#red_in = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#red_r = #ttg.slice<{{dim = 1, parent = #red_in}}>
#red_c = #ttg.slice<{{dim = 0, parent = #red_in}}>
#red_out = #ttg.slice<{{dim = 1, parent = #red_in}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func public @branch_raw(%cond: i1, %a_in: !tt.ptr<i32>, %a_out: !tt.ptr<i32>, %x_in: !tt.ptr<f32>, %r_out: !tt.ptr<f32>) {{
    {_ptr_2d_ir("aw", "%a_in", 8, 32, "i32", "#a_w", "#a_wr", "#a_wc")}
    %aval = tt.load %aw_ptr : tensor<8x32x!tt.ptr<i32>, #a_w>
    %abuf = ttg.local_alloc %aval : (tensor<8x32xi32, #a_w>) -> !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable>
    {_ptr_2d_ir("xi", "%x_in", 8, 32, "f32", "#red_in", "#red_r", "#red_c")}
    %xval = tt.load %xi_ptr : tensor<8x32x!tt.ptr<f32>, #red_in>
    %z_a = arith.constant dense<0> : tensor<8x32xi32, #a_r>
    %z_r = arith.constant dense<0.0> : tensor<8xf32, #red_out>
    %res_a, %res_r = scf.if %cond -> (tensor<8x32xi32, #a_r>, tensor<8xf32, #red_out>) {{
      %r = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
      ^bb0(%arg0: f32, %arg1: f32):
        %s = arith.addf %arg0, %arg1 : f32
        tt.reduce.return %s : f32
      }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
      %aload = ttg.local_load %abuf : !ttg.memdesc<8x32xi32, #shared_a, #smem, mutable> -> tensor<8x32xi32, #a_r>
      scf.yield %aload, %r : tensor<8x32xi32, #a_r>, tensor<8xf32, #red_out>
    }} else {{
      scf.yield %z_a, %z_r : tensor<8x32xi32, #a_r>, tensor<8xf32, #red_out>
    }}
    {_ptr_2d_ir("ar", "%a_out", 8, 32, "i32", "#a_r", "#a_rr", "#a_rc")}
    tt.store %ar_ptr, %res_a : tensor<8x32x!tt.ptr<i32>, #a_r>
    %ro = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #red_out>
    %rspl = tt.splat %r_out : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #red_out>
    %rptr = tt.addptr %rspl, %ro : tensor<8x!tt.ptr<f32>, #red_out>, tensor<8xi32, #red_out>
    tt.store %rptr, %res_r : tensor<8x!tt.ptr<f32>, #red_out>
    tt.return
  }}
}}
"""
    mlir_branch = _compile_ttgir_llir(branch_ttgir)
    assert _has_mlir_cta_barrier(mlir_branch), mlir_branch
    assert _count_mlir_subgroup_barriers(mlir_branch) == 0, mlir_branch

    # 3) Function call (tt.call) between two disjoint reduces is treated as
    #    aliasing all SMEM -> preserves CTA barriers, and private callees never
    #    downgrade barriers.
    call_ttgir = f"""
#red_in = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [2, 16], warpsPerCTA = [4, 2], order = [1, 0]}}>
#red_r = #ttg.slice<{{dim = 1, parent = #red_in}}>
#red_c = #ttg.slice<{{dim = 0, parent = #red_in}}>
#red_out = #ttg.slice<{{dim = 1, parent = #red_in}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32, ttg.target = "cuda:80", "ttg.threads-per-warp" = 32 : i32}} {{
  tt.func private @helper_reduce(%x: tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out> {{
    %r = "tt.reduce"(%x) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    tt.return %r : tensor<8xf32, #red_out>
  }}
  tt.func public @caller_with_call(%x_in: !tt.ptr<f32>, %r_out: !tt.ptr<f32>) {{
    {_ptr_2d_ir("xi", "%x_in", 8, 32, "f32", "#red_in", "#red_r", "#red_c")}
    %xval = tt.load %xi_ptr : tensor<8x32x!tt.ptr<f32>, #red_in>
    %r1 = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %m = arith.maximumf %arg0, %arg1 : f32
      tt.reduce.return %m : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    %r2 = tt.call @helper_reduce(%xval) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    %r3 = "tt.reduce"(%xval) <{{axis = 1 : i32}}> ({{
    ^bb0(%arg0: f32, %arg1: f32):
      %s = arith.addf %arg0, %arg1 : f32
      tt.reduce.return %s : f32
    }}) : (tensor<8x32xf32, #red_in>) -> tensor<8xf32, #red_out>
    %s12 = arith.addf %r1, %r2 : tensor<8xf32, #red_out>
    %s123 = arith.addf %s12, %r3 : tensor<8xf32, #red_out>
    %ro = tt.make_range {{start = 0 : i32, end = 8 : i32}} : tensor<8xi32, #red_out>
    %rspl = tt.splat %r_out : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>, #red_out>
    %rptr = tt.addptr %rspl, %ro : tensor<8x!tt.ptr<f32>, #red_out>, tensor<8xi32, #red_out>
    tt.store %rptr, %s123 : tensor<8x!tt.ptr<f32>, #red_out>
    tt.return
  }}
}}
"""
    mlir_call = _compile_ttgir_llir(call_ttgir)
    assert _has_mlir_cta_barrier(mlir_call), mlir_call


# ============================================================================
# Direct-Gather Coverage: W in {2, 4, 8}, dtypes, special floats, profitability
# ============================================================================


@triton.jit
def _reduce_1d_sum_kernel(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    s = tl.sum(x, axis=0)
    tl.store(out_ptr, s)


@triton.jit
def _reduce_1d_max_kernel(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    m = tl.max(x, axis=0)
    tl.store(out_ptr, m)


@triton.jit
def _reduce_1d_argmax_kernel(x_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    idx = tl.argmax(x, axis=0)
    tl.store(out_ptr, idx)


@triton.jit
def _welford_combine(m0, s0, c0, m1, s1, c1):
    c = c0 + c1
    delta = m1 - m0
    m = m0 + delta * (c1 / tl.maximum(c, 1.0))
    s = s0 + s1 + delta * delta * (c0 * c1 / tl.maximum(c, 1.0))
    return m, s, c


@triton.jit
def _reduce_2d_welford_kernel(x_ptr, m_ptr, s_ptr, M: tl.constexpr, N: tl.constexpr):
    rm = tl.arange(0, M)[:, None]
    rn = tl.arange(0, N)[None, :]
    x = tl.load(x_ptr + rm * N + rn)
    z = tl.zeros((M, N), dtype=tl.float32)
    o = tl.full((M, N), 1.0, dtype=tl.float32)
    mean, m2, _ = tl.reduce((x, z, o), axis=1, combine_fn=_welford_combine)
    tl.store(m_ptr + tl.arange(0, M), mean)
    tl.store(s_ptr + tl.arange(0, M), m2)


@pytest.mark.parametrize("num_warps", [2, 4, 8])
@pytest.mark.parametrize("dtype_str,torch_dtype", [
    ("fp16", torch.float16),
    ("bf16", torch.bfloat16),
    ("fp32", torch.float32),
    ("fp64", torch.float64),
])
def test_direct_gather_widths_and_dtypes(num_warps, dtype_str, torch_dtype):
    N = num_warps * 128
    src = triton.compiler.ASTSource(
        fn=_reduce_1d_sum_kernel,
        signature={"x_ptr": f"*{dtype_str}", "out_ptr": f"*{dtype_str}", "N": "constexpr"},
        constexprs={"N": N},
        attrs={(0, ): [["tt.divisibility", 16]]},
    )
    llir = triton.compile(src, target=GPUTarget("cuda", 80, 32), options={"num_warps": num_warps}).asm["llir"]
    # fp64 at W=8 needs 16 gather registers (> kMaxTotalGatherRegs = 8), so it
    # intentionally falls back to two-stage reduction (>= 2 CTA barriers).
    # All other 11 (W, dtype) cases use direct gather (1 CTA barrier); for
    # W >= 4 LLVM retains an explicit vector SMEM load (<2/4/8 x ...>).
    if num_warps == 8 and dtype_str == "fp64":
        assert len(CTA_BARRIER_RE.findall(llir)) >= 2, llir
    else:
        assert len(CTA_BARRIER_RE.findall(llir)) == 1, llir
        if num_warps >= 4:
            assert re.search(r"load <[248] x \w+>, ptr addrspace\(3\)", llir), llir

    if _has_ppu_hw():
        torch.manual_seed(num_warps)
        acc_dtype = torch.float64 if torch_dtype == torch.float64 else torch.float32
        x = (torch.randn((N, ), device="cuda", dtype=acc_dtype) * 0.25).to(torch_dtype)
        out = torch.empty((1, ), device="cuda", dtype=torch_dtype)
        _reduce_1d_sum_kernel[(1, )](x, out, N=N, num_warps=num_warps)
        torch.cuda.synchronize()
        ref = x.cpu().sum(dtype=acc_dtype).to(torch_dtype)
        tol = {torch.float64: 1e-12, torch.float32: 1e-4}.get(torch_dtype, 5e-2)
        torch.testing.assert_close(out.cpu().reshape(()), ref, atol=tol, rtol=tol)


def test_direct_gather_special_floats():
    if not _has_ppu_hw():
        pytest.skip("requires PPU hardware")
    N = 512
    # 1) NaN propagation in sum
    x_nan = torch.ones((N, ), device="cuda", dtype=torch.float32)
    x_nan[317] = float("nan")
    out = torch.empty((1, ), device="cuda", dtype=torch.float32)
    _reduce_1d_sum_kernel[(1, )](x_nan, out, N=N, num_warps=4)
    torch.cuda.synchronize()
    assert torch.isnan(out.cpu()).all()

    # 2) +Inf / -Inf handling in max
    x_inf = torch.full((N, ), float("-inf"), device="cuda", dtype=torch.float32)
    x_inf[200] = -3.5
    _reduce_1d_max_kernel[(1, )](x_inf, out, N=N, num_warps=4)
    torch.cuda.synchronize()
    assert out.cpu().item() == -3.5

    x_inf[401] = float("inf")
    _reduce_1d_max_kernel[(1, )](x_inf, out, N=N, num_warps=4)
    torch.cuda.synchronize()
    assert torch.isinf(out.cpu()).all() and out.cpu().item() > 0

    # 3) -0.0 preservation in sum of all -0.0
    x_neg0 = torch.full((N, ), -0.0, device="cuda", dtype=torch.float32)
    _reduce_1d_sum_kernel[(1, )](x_neg0, out, N=N, num_warps=4)
    torch.cuda.synchronize()
    assert out.cpu().item() == 0.0 and torch.signbit(out.cpu()).item()


def test_direct_gather_multi_operand_argmax_and_welford_fallback():
    # 1) 1D ArgMax at W=2 (2 operands, ~7 combine ops, 1 output per thread)
    #    fits within direct-gather profitability budget -> 1 CTA barrier;
    #    at W=4 (~21 combine ops > kMaxTotalCombineOps = 16) it falls back to
    #    two-stage reduction (>= 2 CTA barriers).
    src_argmax_w2 = triton.compiler.ASTSource(
        fn=_reduce_1d_argmax_kernel,
        signature={"x_ptr": "*fp32", "out_ptr": "*i32", "N": "constexpr"},
        constexprs={"N": 256},
        attrs={(0, ): [["tt.divisibility", 16]]},
    )
    llir_argmax_w2 = triton.compile(src_argmax_w2, target=GPUTarget("cuda", 80, 32), options={"num_warps":
                                                                                              2}).asm["llir"]
    assert len(CTA_BARRIER_RE.findall(llir_argmax_w2)) == 1, llir_argmax_w2

    src_argmax_w4 = triton.compiler.ASTSource(
        fn=_reduce_1d_argmax_kernel,
        signature={"x_ptr": "*fp32", "out_ptr": "*i32", "N": "constexpr"},
        constexprs={"N": 512},
        attrs={(0, ): [["tt.divisibility", 16]]},
    )
    llir_argmax_w4 = triton.compile(src_argmax_w4, target=GPUTarget("cuda", 80, 32), options={"num_warps":
                                                                                              4}).asm["llir"]
    assert len(CTA_BARRIER_RE.findall(llir_argmax_w4)) >= 2, llir_argmax_w4

    # 2) Heavy 2D multi-operand Welford (3 operands, ~10 combine ops, W=8)
    #    and heavy multi-row 2D softmax (8x512 w=8 -> 16 gather regs/thread)
    #    exceed profitability ceilings -> fall back to upstream two-stage.
    src_welford = triton.compiler.ASTSource(
        fn=_reduce_2d_welford_kernel,
        signature={"x_ptr": "*fp32", "m_ptr": "*fp32", "s_ptr": "*fp32", "M": "constexpr", "N": "constexpr"},
        constexprs={"M": 16, "N": 256},
        attrs={(0, ): [["tt.divisibility", 16]]},
    )
    llir_welford = triton.compile(src_welford, target=GPUTarget("cuda", 80, 32), options={"num_warps": 8}).asm["llir"]
    assert len(CTA_BARRIER_RE.findall(llir_welford)) >= 2, llir_welford

    src_heavy_sm = triton.compiler.ASTSource(
        fn=disjoint_2d_softmax_kernel,
        signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "M": "constexpr", "N": "constexpr"},
        constexprs={"M": 8, "N": 512},
        attrs={(0, ): [["tt.divisibility", 16]], (1, ): [["tt.divisibility", 16]]},
    )
    llir_heavy_sm = triton.compile(src_heavy_sm, target=GPUTarget("cuda", 80, 32), options={"num_warps": 8}).asm["llir"]
    assert len(CTA_BARRIER_RE.findall(llir_heavy_sm)) >= 4, llir_heavy_sm
    assert not SUBGROUP_BARRIER_RE.search(llir_heavy_sm), llir_heavy_sm

    if _has_ppu_hw():
        torch.manual_seed(42)
        for nw, N in ((2, 256), (4, 512)):
            x = torch.randn((N, ), device="cuda", dtype=torch.float32)
            out_idx = torch.empty((1, ), device="cuda", dtype=torch.int32)
            _reduce_1d_argmax_kernel[(1, )](x, out_idx, N=N, num_warps=nw)
            torch.cuda.synchronize()
            assert out_idx.cpu().item() == int(torch.argmax(x.cpu()).item())

        x2 = torch.randn((16, 256), device="cuda", dtype=torch.float32)
        m_out = torch.empty((16, ), device="cuda", dtype=torch.float32)
        s_out = torch.empty((16, ), device="cuda", dtype=torch.float32)
        _reduce_2d_welford_kernel[(1, )](x2, m_out, s_out, M=16, N=256, num_warps=8)
        torch.cuda.synchronize()
        ref_mean = x2.cpu().mean(dim=1)
        ref_m2 = ((x2.cpu() - ref_mean[:, None])**2).sum(dim=1)
        torch.testing.assert_close(m_out.cpu(), ref_mean, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(s_out.cpu(), ref_m2, atol=1e-3, rtol=1e-3)

        x3 = torch.randn((8, 512), device="cuda", dtype=torch.float32)
        y3 = torch.empty_like(x3)
        disjoint_2d_softmax_kernel[(1, )](x3, y3, M=8, N=512, num_warps=8)
        torch.cuda.synchronize()
        torch.testing.assert_close(y3.cpu(), torch.softmax(x3.cpu(), dim=-1), atol=1e-5, rtol=1e-5)
