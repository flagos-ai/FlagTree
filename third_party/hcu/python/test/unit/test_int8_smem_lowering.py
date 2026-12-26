import os
import re
import tempfile
import pytest
import torch
import triton
import triton.language as tl
from triton._C.libtriton import hcu, ir, passes
from triton.compiler import compile as triton_compile, make_backend


def _get_arch():
    return triton.runtime.driver.active.get_current_target().arch


def _count_inst(asm: str, op: str) -> int:
    return len(re.findall(rf"\b{op}\b", asm))


def _ref_int32_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.matmul(a.cpu().to(torch.int32), b.cpu().to(torch.int32))


def _shared_bytes(ir_str: str) -> int:
    m = re.search(r'"?ttg\.shared"?\s*=\s*(\d+)', ir_str)
    assert m is not None, ir_str
    return int(m.group(1))


@triton.jit
def _int8_transposed_b_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
                              NUM_STAGES: tl.constexpr):
    rm = tl.arange(0, M)
    rn = tl.arange(0, N)
    acc = tl.zeros((M, N), dtype=tl.int32)
    for k0 in tl.range(0, K, BK, num_stages=NUM_STAGES):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
        # Row-major [BK, N]: N is contiguous, K is non-contiguous -> transposed LDS load.
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _int8_transposed_a_via_trans_kernel(at_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                                        BK: tl.constexpr, NUM_STAGES: tl.constexpr):
    rm = tl.arange(0, M)
    rn = tl.arange(0, N)
    acc = tl.zeros((M, N), dtype=tl.int32)
    for k0 in tl.range(0, K, BK, num_stages=NUM_STAGES):
        rk = k0 + tl.arange(0, BK)
        # Row-major [BK, M] transposed via tl.trans -> non-K-contiguous operand A.
        at = tl.load(at_ptr + rk[:, None] * M + rm[None, :])
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
        acc = tl.dot(tl.trans(at), b, acc, out_dtype=tl.int32)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)


@triton.jit
def _int8_chained_dot_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr, K1: tl.constexpr,
                             D: tl.constexpr, TRANSPOSE_PV: tl.constexpr):
    rm, rn, rk, rd = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K1), tl.arange(0, D)
    q = tl.load(q_ptr + rm[:, None] * K1 + rk[None, :])
    k = tl.load(k_ptr + rn[:, None] * K1 + rk[None, :])
    v = tl.load(v_ptr + rn[:, None] * D + rd[None, :])
    if not TRANSPOSE_PV:
        s_i8 = (tl.dot(q, tl.trans(k), out_dtype=tl.int32) >> 7).to(tl.int8)
        out = tl.dot(s_i8, v, out_dtype=tl.int32)
        tl.store(o_ptr + rm[:, None] * D + rd[None, :], out)
    else:
        s_i8 = (tl.dot(k, tl.trans(q), out_dtype=tl.int32) >> 7).to(tl.int8)
        out = tl.dot(tl.trans(v), s_i8, out_dtype=tl.int32)
        tl.store(o_ptr + rd[:, None] * M + rm[None, :], out)


@triton.jit
def _int8_chained_dot_loop_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr, K1: tl.constexpr,
                                  D: tl.constexpr, STEPS: tl.constexpr, TRANSPOSE_PV: tl.constexpr):
    rm, rn, rk, rd = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K1), tl.arange(0, D)
    q = tl.load(q_ptr + rm[:, None] * K1 + rk[None, :])
    acc = tl.zeros((D, M) if TRANSPOSE_PV else (M, D), dtype=tl.int32)
    for step in tl.range(0, STEPS, num_stages=2):
        base_n = step * N
        k = tl.load(k_ptr + (base_n + rn)[:, None] * K1 + rk[None, :])
        v = tl.load(v_ptr + (base_n + rn)[:, None] * D + rd[None, :])
        if not TRANSPOSE_PV:
            s_i8 = (tl.dot(q, tl.trans(k), out_dtype=tl.int32) >> 7).to(tl.int8)
            acc = tl.dot(s_i8, v, acc, out_dtype=tl.int32)
        else:
            s_i8 = (tl.dot(k, tl.trans(q), out_dtype=tl.int32) >> 7).to(tl.int8)
            acc = tl.dot(tl.trans(v), s_i8, acc, out_dtype=tl.int32)
    if not TRANSPOSE_PV:
        tl.store(o_ptr + rm[:, None] * D + rd[None, :], acc)
    else:
        tl.store(o_ptr + rd[:, None] * M + rm[None, :], acc)


@pytest.mark.parametrize(
    "M,N,K,BK,kpack,num_warps,num_stages",
    [
        # Single 32x16 half-tile (numRegs == 8).
        (16, 16, 32, 32, 1, 1, 1),
        (32, 32, 64, 64, 1, 2, 1),
        (64, 64, 64, 64, 1, 4, 1),
        (64, 128, 128, 128, 1, 4, 1),
        (64, 128, 128, 128, 2, 4, 1),
        (64, 256, 64, 64, 1, 4, 1),
        # Multi-stage pipelined loops with memdesc_subview subslices.
        (64, 128, 256, 64, 1, 4, 2),
        (64, 128, 256, 64, 1, 4, 3),
    ],
)
def test_int8_transposed_dot_operand_b(device, M, N, K, BK, kpack, num_warps, num_stages):
    torch.manual_seed(0)
    a = torch.randint(-32, 32, (M, K), device=device, dtype=torch.int8)
    b = torch.randint(-32, 32, (K, N), device=device, dtype=torch.int8)
    c = torch.empty((M, N), device=device, dtype=torch.int32)
    compiled = _int8_transposed_b_kernel[(1, )](a, b, c, M=M, N=N, K=K, BK=BK, NUM_STAGES=num_stages,
                                                num_warps=num_warps, kpack=kpack)
    ref = _ref_int32_matmul(a, b)
    assert torch.equal(c.cpu(), ref), f"max_diff={(c.cpu() - ref).abs().max().item()}"
    if _get_arch() == "gfx936":
        asm = compiled.asm["amdgcn"]
        assert _count_inst(asm, "ds_read_m32x32_b8") > 0
        assert _count_inst(asm, "ds_read_u8") == 0


@pytest.mark.parametrize(
    "M,N,K,BK,num_warps,num_stages",
    [
        (64, 32, 64, 64, 4, 1),
        (128, 32, 64, 64, 4, 1),
        (128, 64, 128, 128, 4, 1),
        (128, 32, 192, 64, 4, 2),
    ],
)
def test_int8_transposed_dot_operand_a_via_trans(device, M, N, K, BK, num_warps, num_stages):
    torch.manual_seed(1)
    at = torch.randint(-32, 32, (K, M), device=device, dtype=torch.int8)
    b = torch.randint(-32, 32, (K, N), device=device, dtype=torch.int8)
    c = torch.empty((M, N), device=device, dtype=torch.int32)
    compiled = _int8_transposed_a_via_trans_kernel[(1, )](at, b, c, M=M, N=N, K=K, BK=BK, NUM_STAGES=num_stages,
                                                          num_warps=num_warps)
    ref = _ref_int32_matmul(at.t(), b)
    assert torch.equal(c.cpu(), ref), f"max_diff={(c.cpu() - ref).abs().max().item()}"
    if _get_arch() == "gfx936":
        asm = compiled.asm["amdgcn"]
        assert _count_inst(asm, "ds_read_m32x32_b8") > 0
        assert _count_inst(asm, "ds_read_u8") == 0


@pytest.mark.parametrize("transpose_pv", [False, True])
def test_int8_chained_dot_packed_smem_store(device, transpose_pv):
    torch.manual_seed(2)
    M, N, K1, D = 32, 64, 64, 128
    q = torch.randint(-16, 16, (M, K1), device=device, dtype=torch.int8)
    k = torch.randint(-16, 16, (N, K1), device=device, dtype=torch.int8)
    v = torch.randint(-16, 16, (N, D), device=device, dtype=torch.int8)
    out = torch.empty((D, M) if transpose_pv else (M, D), device=device, dtype=torch.int32)
    compiled = _int8_chained_dot_kernel[(1, )](q, k, v, out, M=M, N=N, K1=K1, D=D, TRANSPOSE_PV=transpose_pv,
                                               num_warps=4)
    if not transpose_pv:
        ref = _ref_int32_matmul((_ref_int32_matmul(q, k.t()) >> 7).to(torch.int8), v)
    else:
        ref = _ref_int32_matmul(v.t(), (_ref_int32_matmul(k, q.t()) >> 7).to(torch.int8))
    assert torch.equal(out.cpu(), ref), f"max_diff={(out.cpu() - ref).abs().max().item()}"
    if _get_arch() == "gfx936":
        asm = compiled.asm["amdgcn"]
        assert _count_inst(asm, "ds_read_m32x32_b8") > 0
        assert _count_inst(asm, "ds_read_u8") == 0
        assert _count_inst(asm, "ds_write_b8") == 0
        assert _count_inst(asm, "v_perm_b32") > 0


@pytest.mark.parametrize("transpose_pv", [False, True])
def test_int8_chained_dot_pipelined_loop(device, transpose_pv):
    torch.manual_seed(3)
    M, N, K1, D, STEPS = 32, 64, 64, 128, 3
    q = torch.randint(-16, 16, (M, K1), device=device, dtype=torch.int8)
    k = torch.randint(-16, 16, (STEPS * N, K1), device=device, dtype=torch.int8)
    v = torch.randint(-16, 16, (STEPS * N, D), device=device, dtype=torch.int8)
    out_shape = (D, M) if transpose_pv else (M, D)
    out = torch.empty(out_shape, device=device, dtype=torch.int32)
    compiled = _int8_chained_dot_loop_kernel[(1, )](q, k, v, out, M=M, N=N, K1=K1, D=D, STEPS=STEPS,
                                                    TRANSPOSE_PV=transpose_pv, num_warps=4)
    ref = torch.zeros(out_shape, dtype=torch.int32)
    for step in range(STEPS):
        ks, vs = k[step * N:(step + 1) * N], v[step * N:(step + 1) * N]
        if not transpose_pv:
            ref += _ref_int32_matmul((_ref_int32_matmul(q, ks.t()) >> 7).to(torch.int8), vs)
        else:
            ref += _ref_int32_matmul(vs.t(), (_ref_int32_matmul(ks, q.t()) >> 7).to(torch.int8))
    assert torch.equal(out.cpu(), ref), f"max_diff={(out.cpu() - ref).abs().max().item()}"
    if _get_arch() == "gfx936":
        asm = compiled.asm["amdgcn"]
        assert _count_inst(asm, "ds_read_m32x32_b8") > 0
        assert _count_inst(asm, "ds_read_u8") == 0
        assert _count_inst(asm, "ds_write_b8") == 0


def _compile_and_run_ttgir(ttgir_src: str, args):
    with tempfile.NamedTemporaryFile("w", suffix=".ttgir", delete=False) as f:
        f.write(ttgir_src)
        path = f.name
    try:
        compiled = triton_compile(path, target=triton.runtime.driver.active.get_current_target())
        if args is not None:
            compiled[(1, 1, 1)](*args)
        return compiled
    finally:
        os.unlink(path)


def _run_ttgir_passes(ttgir_src: str, *stages):
    target = triton.runtime.driver.active.get_current_target()
    with tempfile.NamedTemporaryFile("w", suffix=".ttgir", delete=False) as f:
        f.write(ttgir_src)
        path = f.name
    try:
        ctx = ir.context()
        ir.load_dialects(ctx)
        make_backend(target).load_dialects(ctx)
        mod = ir.parse_mlir_module(path, ctx)
        outs = []
        for idx, setup_fn in enumerate(stages):
            pm = ir.pass_manager(ctx)
            setup_fn(pm)
            pm.run(mod, f"stage_{idx}")
            outs.append(str(mod))
        return outs
    finally:
        os.unlink(path)


def _ttgir_2d_ptrs(ptr: str, m: int, n: int, layout: str, sfx: str) -> str:
    return (
        f"    %c_{sfx} = arith.constant dense<{n}> : tensor<{m}x1xi32, {layout}>\n"
        f"    %r_{sfx} = tt.make_range {{end = {m} : i32, start = 0 : i32}} : tensor<{m}xi32, #ttg.slice<{{dim = 1, parent = {layout}}}>>\n"
        f"    %k_{sfx} = tt.make_range {{end = {n} : i32, start = 0 : i32}} : tensor<{n}xi32, #ttg.slice<{{dim = 0, parent = {layout}}}>>\n"
        f"    %r2_{sfx} = tt.expand_dims %r_{sfx} {{axis = 1 : i32}} : tensor<{m}xi32, #ttg.slice<{{dim = 1, parent = {layout}}}>> -> tensor<{m}x1xi32, {layout}>\n"
        f"    %k2_{sfx} = tt.expand_dims %k_{sfx} {{axis = 0 : i32}} : tensor<{n}xi32, #ttg.slice<{{dim = 0, parent = {layout}}}>> -> tensor<1x{n}xi32, {layout}>\n"
        f"    %rm_{sfx} = arith.muli %r2_{sfx}, %c_{sfx} : tensor<{m}x1xi32, {layout}>\n"
        f"    %rb_{sfx} = tt.broadcast %rm_{sfx} : tensor<{m}x1xi32, {layout}> -> tensor<{m}x{n}xi32, {layout}>\n"
        f"    %kb_{sfx} = tt.broadcast %k2_{sfx} : tensor<1x{n}xi32, {layout}> -> tensor<{m}x{n}xi32, {layout}>\n"
        f"    %off_{sfx} = arith.addi %rb_{sfx}, %kb_{sfx} : tensor<{m}x{n}xi32, {layout}>\n"
        f"    %base_{sfx} = tt.splat {ptr} : !tt.ptr<i8> -> tensor<{m}x{n}x!tt.ptr<i8>, {layout}>\n"
        f"    %ptrs_{sfx} = tt.addptr %base_{sfx}, %off_{sfx} : tensor<{m}x{n}x!tt.ptr<i8>, {layout}>, tensor<{m}x{n}xi32, {layout}>"
    )


def _ttgir_2d_roundtrip(arch: str, name: str, m: int, n: int, aliases: str, smem_enc: str, dst_enc: str) -> str:
    return f"""{aliases}
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:{arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @{name}(%in_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %out_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}) {{
{_ttgir_2d_ptrs("%in_ptr", m, n, "#blocked", "in")}
    %val = tt.load %ptrs_in : tensor<{m}x{n}x!tt.ptr<i8>, #blocked>
    %buf = ttg.local_alloc %val : (tensor<{m}x{n}xi8, #blocked>) -> !ttg.memdesc<{m}x{n}xi8, {smem_enc}, #smem, mutable>
    %loaded = ttg.local_load %buf : !ttg.memdesc<{m}x{n}xi8, {smem_enc}, #smem, mutable> -> tensor<{m}x{n}xi8, {dst_enc}>
    %off_out = ttg.convert_layout %off_in : tensor<{m}x{n}xi32, #blocked> -> tensor<{m}x{n}xi32, {dst_enc}>
    %base_out = tt.splat %out_ptr : !tt.ptr<i8> -> tensor<{m}x{n}x!tt.ptr<i8>, {dst_enc}>
    %ptrs_out = tt.addptr %base_out, %off_out : tensor<{m}x{n}x!tt.ptr<i8>, {dst_enc}>, tensor<{m}x{n}xi32, {dst_enc}>
    tt.store %ptrs_out, %loaded : tensor<{m}x{n}x!tt.ptr<i8>, {dst_enc}>
    tt.return
  }}
}}
"""


# Live 2048xi8 [256:+1] buffer (2055 bytes) forces a following allocation with
# explicit alignment 1 or 4 onto an unaligned byte offset (2055 or 2056).
_PAD1D_ALIASES = (
    '#blk1d = #ttg.blocked<{sizePerThread = [32], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>\n'
    '#pad1d = #ttg.padded_shared<[256:+1] {order = [0], shape = [2048]}>')
_PAD1D_LOAD = (
    '    %idx1 = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blk1d>\n'
    '    %base_pin = tt.splat %pad_in : !tt.ptr<i8> -> tensor<2048x!tt.ptr<i8>, #blk1d>\n'
    '    %p_in = tt.addptr %base_pin, %idx1 : tensor<2048x!tt.ptr<i8>, #blk1d>, tensor<2048xi32, #blk1d>\n'
    '    %pv = tt.load %p_in : tensor<2048x!tt.ptr<i8>, #blk1d>\n'
    '    %pbuf = ttg.local_alloc %pv : (tensor<2048xi8, #blk1d>) -> !ttg.memdesc<2048xi8, #pad1d, #smem, mutable>')
_PAD1D_STORE = (
    '    %pload = ttg.local_load %pbuf : !ttg.memdesc<2048xi8, #pad1d, #smem, mutable> -> tensor<2048xi8, #blk1d>\n'
    '    %base_pout = tt.splat %pad_out : !tt.ptr<i8> -> tensor<2048x!tt.ptr<i8>, #blk1d>\n'
    '    %p_out = tt.addptr %base_pout, %idx1 : tensor<2048x!tt.ptr<i8>, #blk1d>, tensor<2048xi32, #blk1d>\n'
    '    tt.store %p_out, %pload : tensor<2048x!tt.ptr<i8>, #blk1d>')


def test_int8_packed_store_overlapping_reg_bases(device):
    # Swizzled outer register basis 288 (256 | 32) overlaps non-additive basis 32.
    arch = _get_arch()
    aliases = (
        "#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [2, 32], warpsPerCTA = [1, 1], order = [1, 0]}>\n"
        "#blocked_out = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 4], warpsPerCTA = [1, 1], order = [1, 0]}>\n"
        "#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>")
    ttgir = _ttgir_2d_roundtrip(arch, "test_store_overlap", 16, 64, aliases, "#shared", "#blocked_out")
    inp = ((torch.arange(16 * 64, device=device) * 37 + 13) % 251 - 125).to(torch.int8).view(16, 64)
    out = torch.empty_like(inp)
    compiled = _compile_and_run_ttgir(ttgir, (inp, out))
    assert torch.equal(out.cpu(), inp.cpu()), f"mismatches={(out != inp).sum().item()}"
    if arch == "gfx936":
        asm = compiled.asm["amdgcn"]
        assert _count_inst(asm, "ds_write_b8") == 0
        assert _count_inst(asm, "v_perm_b32") > 0


def test_int8_transposed_load_overlapping_reg_bases(device):
    # Swizzled outer register bases overlap across additive/non-additive partitions.
    arch = _get_arch()
    if arch != "gfx936":
        pytest.skip("HCU ds_read_m32x32_b8 test targets gfx936")
    aliases = (
        "#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 4], warpsPerCTA = [1, 1], order = [1, 0]}>\n"
        "#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}>\n"
        "#dot = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>\n"
        "#shared = #ttg.swizzled_shared<{vec = 16, perPhase = 32, maxPhase = 4, order = [1, 0]}>")
    ttgir = _ttgir_2d_roundtrip(arch, "test_load_overlap", 128, 64, aliases, "#shared", "#dot")
    inp = ((torch.arange(128 * 64, device=device) * 41 + 7) % 251 - 125).to(torch.int8).view(128, 64)
    out = torch.empty_like(inp)
    compiled = _compile_and_run_ttgir(ttgir, (inp, out))
    assert torch.equal(out.cpu(), inp.cpu()), f"mismatches={(out != inp).sum().item()}"
    asm = compiled.asm["amdgcn"]
    assert _count_inst(asm, "ds_read_m32x32_b8") > 0
    assert _count_inst(asm, "ds_read_u8") == 0


@pytest.mark.parametrize("pad_spec,expect_m32", [("[16:+1]", False), ("[32:+4]", False), ("[32:+8]", False),
                                                 ("[32:+16]", True)])
def test_int8_transposed_load_padded_shared_alignment(device, pad_spec, expect_m32):
    # gfx936 ds_read_m32x32_b8 silently masks the low 4 address bits.
    arch = _get_arch()
    if arch != "gfx936":
        pytest.skip("HCU ds_read_m32x32_b8 test targets gfx936")
    aliases = (
        "#blocked = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [32, 2], warpsPerCTA = [1, 1], order = [1, 0]}>\n"
        "#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}>\n"
        "#dot_b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 8}>\n"
        f"#padded = #ttg.padded_shared<{pad_spec} {{order = [1, 0], shape = [32, 32]}}>")
    ttgir = _ttgir_2d_roundtrip(arch, "test_pad", 32, 32, aliases, "#padded", "#dot_b")
    inp = ((torch.arange(32 * 32, device=device) * 29 + 5) % 251 - 125).to(torch.int8).view(32, 32)
    out = torch.empty_like(inp)
    compiled = _compile_and_run_ttgir(ttgir, (inp, out))
    assert torch.equal(out.cpu(), inp.cpu()), f"mismatches={(out != inp).sum().item()}"
    assert (_count_inst(compiled.asm["amdgcn"], "ds_read_m32x32_b8") > 0) == expect_m32


def test_pointer_tensor_skips_int8_matchers():
    # Pointer tensors must not assert inside getIntOrFloatBitWidth().
    arch = _get_arch()
    cvt_ir = f"""
#blocked = #ttg.blocked<{{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [1, 4], order = [1, 0]}}>
#mma = #ttg.amd_mfma<{{version = 3, warpsPerCTA = [2, 2], instrShape = [16, 16, 16], isTransposed = true}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:{arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @ptr_convert_layout(%p: !tt.ptr<f16>, %v: tensor<32x32xf16, #mma>) {{
    %ptrs = tt.splat %p : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %cvt = ttg.convert_layout %ptrs : tensor<32x32x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #mma>
    tt.store %cvt, %v : tensor<32x32x!tt.ptr<f16>, #mma>
    tt.return
  }}
}}
"""
    (out_ir, ) = _run_ttgir_passes(cvt_ir, passes.ttgpuir.add_reduce_data_duplication)
    assert "ttg.convert_layout" in out_ir
    _compile_and_run_ttgir(cvt_ir, None)

    cvt_trans_ir = f"""
#blocked = #ttg.blocked<{{sizePerThread = [1, 4], threadsPerWarp = [16, 4], warpsPerCTA = [1, 4], order = [1, 0]}}>
#blocked2 = #ttg.blocked<{{sizePerThread = [4, 1], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [0, 1]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:{arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @ptr_convert_trans(%p: !tt.ptr<f16>, %v: tensor<32x32xf16, #blocked>) {{
    %ptrs = tt.splat %p : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    %cvt = ttg.convert_layout %ptrs : tensor<32x32x!tt.ptr<f16>, #blocked> -> tensor<32x32x!tt.ptr<f16>, #blocked2>
    %tr = tt.trans %cvt {{order = array<i32: 1, 0>}} : tensor<32x32x!tt.ptr<f16>, #blocked2> -> tensor<32x32x!tt.ptr<f16>, #blocked>
    tt.store %tr, %v : tensor<32x32x!tt.ptr<f16>, #blocked>
    tt.return
  }}
}}
"""
    (out_tr, ) = _run_ttgir_passes(cvt_trans_ir, passes.ttgpuir.add_reduce_data_duplication)
    assert "ttg.convert_layout" in out_tr


@pytest.mark.parametrize("align,expect_m32", [(4, False), (16, True)])
def test_int8_explicit_alloc_alignment_transposed_load(device, align, expect_m32):
    arch = _get_arch()
    if arch != "gfx936":
        pytest.skip("HCU ds_read_m32x32_b8 test targets gfx936")
    ttgir = f"""{_PAD1D_ALIASES}
#blocked = #ttg.blocked<{{sizePerThread = [1, 16], threadsPerWarp = [32, 2], warpsPerCTA = [1, 1], order = [1, 0]}}>
#shared = #ttg.swizzled_shared<{{vec = 16, perPhase = 1, maxPhase = 2, order = [1, 0]}}>
#mma = #ttg.amd_mfma<{{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}}>
#dot_b = #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 8}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:{arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_explicit_align_load(%pad_in: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %pad_out: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %in_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %out_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}) {{
{_PAD1D_LOAD}
{_ttgir_2d_ptrs("%in_ptr", 32, 32, "#blocked", "in")}
    %val = tt.load %ptrs_in : tensor<32x32x!tt.ptr<i8>, #blocked>
    %buf = ttg.local_alloc %val {{alignment = {align} : i32}} : (tensor<32x32xi8, #blocked>) -> !ttg.memdesc<32x32xi8, #shared, #smem, mutable>
    %loaded = ttg.local_load %buf : !ttg.memdesc<32x32xi8, #shared, #smem, mutable> -> tensor<32x32xi8, #dot_b>
{_PAD1D_STORE}
{_ttgir_2d_ptrs("%out_ptr", 32, 32, "#dot_b", "out")}
    tt.store %ptrs_out, %loaded : tensor<32x32x!tt.ptr<i8>, #dot_b>
    tt.return
  }}
}}
"""
    pad_in = ((torch.arange(2048, device=device) * 7 + 11) % 241 - 120).to(torch.int8)
    pad_out = torch.empty_like(pad_in)
    inp = ((torch.arange(32 * 32, device=device) * 31 + 3) % 251 - 125).to(torch.int8).view(32, 32)
    out = torch.empty_like(inp)
    compiled = _compile_and_run_ttgir(ttgir, (pad_in, pad_out, inp, out))
    assert torch.equal(pad_out.cpu(), pad_in.cpu())
    assert torch.equal(out.cpu(), inp.cpu()), f"mismatches={(out != inp).sum().item()}"
    assert (_count_inst(compiled.asm["amdgcn"], "ds_read_m32x32_b8") > 0) == expect_m32


@pytest.mark.parametrize("use_local_store", [False, True])
@pytest.mark.parametrize("align,expect_packed", [(1, False), (4, True)])
def test_int8_explicit_alloc_alignment_packed_store(device, use_local_store, align, expect_packed):
    arch = _get_arch()
    if use_local_store:
        alloc_body = (
            f"    %buf = ttg.local_alloc {{alignment = {align} : i32}} : () -> !ttg.memdesc<16x64xi8, #shared, #smem, mutable>\n"
            f"    ttg.local_store %val, %buf : tensor<16x64xi8, #blocked> -> !ttg.memdesc<16x64xi8, #shared, #smem, mutable>"
        )
    else:
        alloc_body = f"    %buf = ttg.local_alloc %val {{alignment = {align} : i32}} : (tensor<16x64xi8, #blocked>) -> !ttg.memdesc<16x64xi8, #shared, #smem, mutable>"
    ttgir = f"""{_PAD1D_ALIASES}
#blocked = #ttg.blocked<{{sizePerThread = [8, 1], threadsPerWarp = [2, 32], warpsPerCTA = [1, 1], order = [1, 0]}}>
#blocked_out = #ttg.blocked<{{sizePerThread = [1, 16], threadsPerWarp = [16, 4], warpsPerCTA = [1, 1], order = [1, 0]}}>
#shared = #ttg.swizzled_shared<{{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:{arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_explicit_align_store(%pad_in: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %pad_out: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %in_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %out_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}) {{
{_PAD1D_LOAD}
{_ttgir_2d_ptrs("%in_ptr", 16, 64, "#blocked", "in")}
    %val = tt.load %ptrs_in : tensor<16x64x!tt.ptr<i8>, #blocked>
{alloc_body}
    %loaded = ttg.local_load %buf : !ttg.memdesc<16x64xi8, #shared, #smem, mutable> -> tensor<16x64xi8, #blocked_out>
{_PAD1D_STORE}
{_ttgir_2d_ptrs("%out_ptr", 16, 64, "#blocked_out", "out")}
    tt.store %ptrs_out, %loaded : tensor<16x64x!tt.ptr<i8>, #blocked_out>
    tt.return
  }}
}}
"""
    pad_in = ((torch.arange(2048, device=device) * 13 + 5) % 241 - 120).to(torch.int8)
    pad_out = torch.empty_like(pad_in)
    inp = ((torch.arange(16 * 64, device=device) * 19 + 9) % 251 - 125).to(torch.int8).view(16, 64)
    out = torch.empty_like(inp)
    compiled = _compile_and_run_ttgir(ttgir, (pad_in, pad_out, inp, out))
    assert torch.equal(pad_out.cpu(), pad_in.cpu())
    assert torch.equal(out.cpu(), inp.cpu()), f"mismatches={(out != inp).sum().item()}"
    assert ("llvm.amdgcn.perm" in compiled.asm["llir"]) == (expect_packed and arch.split(":")[0] == "gfx936")


def test_int8_mls_shared_local_load_skips_matrix_matcher():
    # 8-bit #ttg.mls_shared local_load must fall through to MLSLocalLoadOpConversion.
    arch = _get_arch()
    if arch != "gfx936":
        pytest.skip("HCU ds_read_m32x32_b8 test targets gfx936")
    ttgir = f"""
#mma = #ttg.amd_mfma<{{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}}>
#dot_a = #ttg.dot_op<{{opIdx = 0, parent = #mma, kWidth = 8}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:{arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_mls_load(%in_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %out_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}) {{
    %c0 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i32
    %c64 = arith.constant 64 : i32
    %c64_i64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %loaded = tt.matrix_load %in_ptr, shape = [%c16, %c64], strides = [%c64_i64, %c1_i64], tensorShape = [16, 64], indices = [%c0, %c0] {{MlsEncoding = #hcug<MlsEncoding opIdx = 0, mlsTile = [16, 64], elemBitWidth = 8, alt2Kind = 0, version = 1, order = [1, 0], warpsPerCTA = [1, 1]>}} : !tt.ptr<i8> -> tensor<16x64xi8, #dot_a>
    %base = tt.splat %out_ptr : !tt.ptr<i8> -> tensor<16x64x!tt.ptr<i8>, #dot_a>
    tt.store %base, %loaded : tensor<16x64x!tt.ptr<i8>, #dot_a>
    tt.return
  }}
}}
"""

    def _to_llvm(pm):
        hcu.passes.ttgpuir.add_update_async_wait_count(pm, arch)
        hcu.passes.ttgpuir.add_allocate_shared_memory(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        hcu.passes.ttgpuir.add_to_llvmir(pm, arch, True)

    mls_ir, llvm_ir = _run_ttgir_passes(ttgir, hcu.passes.ttgpuir.add_mls_lowering_pass, _to_llvm)
    assert "mls_shared" in mls_ir and "ttg.local_load" in mls_ir, mls_ir
    assert "llvm.hcu.ds.read.m32x32.b8" not in llvm_ir
    assert "ttg.local_load" not in llvm_ir
    assert "ds.read.matrix" in llvm_ir, llvm_ir


def test_reduce_data_duplication_cross_block_keeps_load_at_cvt():
    # Emit local_alloc, memdesc_trans, and local_load together at convert_layout
    # (before scf.if) so Membar never puts a CTA barrier inside a branch.
    ttgir = """
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#dot_a_lin_t = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [8, 0], [16, 0]], warp = [[0, 0], [0, 16]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @test_cross_block(%src: tensor<32x32xi8, #blocked>, %cond: i1, %out_ptr: !tt.ptr<i8>) {
    %cvt = ttg.convert_layout %src : tensor<32x32xi8, #blocked> -> tensor<32x32xi8, #dot_a_lin_t>
    scf.if %cond {
      %tr = tt.trans %cvt {order = array<i32: 1, 0>} : tensor<32x32xi8, #dot_a_lin_t> -> tensor<32x32xi8, #dot_a>
      %base = tt.splat %out_ptr : !tt.ptr<i8> -> tensor<32x32x!tt.ptr<i8>, #dot_a>
      tt.store %base, %tr : tensor<32x32x!tt.ptr<i8>, #dot_a>
    }
    tt.return
  }
}
"""
    (ir_str, ) = _run_ttgir_passes(ttgir, passes.ttgpuir.add_reduce_data_duplication)
    if_pos = ir_str.index("scf.if")
    assert ir_str.index("ttg.local_alloc") < ir_str.index("ttg.memdesc_trans") < ir_str.index("ttg.local_load") < if_pos
    assert "ttg.local_load" not in ir_str[if_pos:], ir_str


def test_int8_broadcast_recovery_linearly_dependent_reg_bases(device):
    # Register bases [16, 32, 16, 0]: expandZeroRegBases restores only the zero bit.
    arch = _get_arch()
    if arch != "gfx936":
        pytest.skip("HCU ds_read_m32x32_b8 test targets gfx936")
    ttgir = f"""{_PAD1D_ALIASES}
#blk256 = #ttg.blocked<{{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}}>
#shared = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}}>
#lin = #ttg.linear<{{register = [[16], [32], [16], [0]], lane = [[1], [2], [4], [8], [64], [128]], warp = [], block = []}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:{arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_lin_dep_bcast(%pad_in: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %pad_out: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %in_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %out_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}) {{
{_PAD1D_LOAD}
    %idx = tt.make_range {{end = 256 : i32, start = 0 : i32}} : tensor<256xi32, #blk256>
    %base_in = tt.splat %in_ptr : !tt.ptr<i8> -> tensor<256x!tt.ptr<i8>, #blk256>
    %ptrs_in = tt.addptr %base_in, %idx : tensor<256x!tt.ptr<i8>, #blk256>, tensor<256xi32, #blk256>
    %val = tt.load %ptrs_in : tensor<256x!tt.ptr<i8>, #blk256>
    %buf = ttg.local_alloc %val {{alignment = 16 : i32}} : (tensor<256xi8, #blk256>) -> !ttg.memdesc<256xi8, #shared, #smem, mutable>
    %loaded = ttg.local_load %buf : !ttg.memdesc<256xi8, #shared, #smem, mutable> -> tensor<256xi8, #lin>
{_PAD1D_STORE}
    %idx_lin = tt.make_range {{end = 256 : i32, start = 0 : i32}} : tensor<256xi32, #lin>
    %base_out = tt.splat %out_ptr : !tt.ptr<i8> -> tensor<256x!tt.ptr<i8>, #lin>
    %ptrs_out = tt.addptr %base_out, %idx_lin : tensor<256x!tt.ptr<i8>, #lin>, tensor<256xi32, #lin>
    tt.store %ptrs_out, %loaded : tensor<256x!tt.ptr<i8>, #lin>
    tt.return
  }}
}}
"""
    pad_in = ((torch.arange(2048, device=device) * 5 + 1) % 241 - 120).to(torch.int8)
    pad_out = torch.empty_like(pad_in)
    inp = ((torch.arange(256, device=device) * 37 + 13) % 251 - 125).to(torch.int8)
    out = torch.empty_like(inp)
    compiled = _compile_and_run_ttgir(ttgir, (pad_in, pad_out, inp, out))
    assert torch.equal(pad_out.cpu(), pad_in.cpu())
    assert torch.equal(out.cpu(), inp.cpu()), f"mismatches={(out != inp).sum().item()}"
    assert _count_inst(compiled.asm["amdgcn"], "ds_read_m32x32_b8") > 0


@pytest.mark.parametrize("inside_if,expect_rewrite", [(True, False), (False, True)])
def test_reduce_data_duplication_warp_sync_divergence_guard(inside_if, expect_rewrite):
    # Skip wave-local convert_layout -> tt.trans outside kernel entry block.
    core = (
        "    %cvt = ttg.convert_layout %src : tensor<32x32xi8, #blocked> -> tensor<32x32xi8, #dot_a_lin_t>\n"
        "    %tr = tt.trans %cvt {order = array<i32: 1, 0>} : tensor<32x32xi8, #dot_a_lin_t> -> tensor<32x32xi8, #dot_a>\n"
        "    %base = tt.splat %out_ptr : !tt.ptr<i8> -> tensor<32x32x!tt.ptr<i8>, #dot_a>\n"
        "    tt.store %base, %tr : tensor<32x32x!tt.ptr<i8>, #dot_a>")
    body = f"    scf.if %cond {{\n{core}\n    }}" if inside_if else core
    ttgir = f"""
#blocked = #ttg.blocked<{{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [1, 2], order = [1, 0]}}>
#mma = #ttg.amd_mfma<{{version = 3, warpsPerCTA = [2, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}}>
#dot_a = #ttg.dot_op<{{opIdx = 0, parent = #mma, kWidth = 8}}>
#dot_a_lin_t = #ttg.linear<{{register = [[1, 0], [2, 0], [4, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [8, 0], [16, 0]], warp = [[0, 16]], block = []}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_warp_sync_guard(%src: tensor<32x32xi8, #blocked>, %cond: i1, %out_ptr: !tt.ptr<i8>) {{
{body}
    tt.return
  }}
}}
"""
    (ir_str, ) = _run_ttgir_passes(ttgir, passes.ttgpuir.add_reduce_data_duplication)
    assert ("ttg.local_alloc" in ir_str) == expect_rewrite, ir_str
    assert ("ttg.convert_layout" not in ir_str) == expect_rewrite, ir_str


_LIVE_16K_ALIASES = (
    "#blk_live = #ttg.blocked<{sizePerThread = [64], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>\n"
    "#sh_live = #ttg.swizzled_shared<{vec = 16, perPhase = 1, maxPhase = 1, order = [0]}>\n"
    "#smem = #ttg.shared_memory\n"
    "#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}>\n"
    "#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>\n"
    "#dot_a_lin_t = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [32, 0], [64, 0], [128, 0], [256, 0], [512, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [8, 0], [16, 0]], warp = [[0, 16], [0, 32]], block = []}>"
)


def test_reduce_data_duplication_respects_lds_budget():
    # 128 KiB single alloc, 64 KiB + live 16 KiB rollback (multi-round & equal-size),
    # and mutable temp preventing CSE from merging disjoint 64 KiB allocations.
    oversized_ir = """
#blocked = #ttg.blocked<{sizePerThread = [32, 16], threadsPerWarp = [64, 1], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}>
#dot_a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 8}>
#dot_a_lin_t = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0], [32, 0], [64, 0], [128, 0], [256, 0], [512, 0], [1024, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [8, 0], [16, 0]], warp = [[0, 16], [0, 32]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @test_oversized(%src: tensor<2048x64xi8, #blocked>, %out_ptr: !tt.ptr<i8>) {
    %cvt = ttg.convert_layout %src : tensor<2048x64xi8, #blocked> -> tensor<2048x64xi8, #dot_a_lin_t>
    %tr = tt.trans %cvt {order = array<i32: 1, 0>} : tensor<2048x64xi8, #dot_a_lin_t> -> tensor<64x2048xi8, #dot_a>
    %base = tt.splat %out_ptr : !tt.ptr<i8> -> tensor<64x2048x!tt.ptr<i8>, #dot_a>
    tt.store %base, %tr : tensor<64x2048x!tt.ptr<i8>, #dot_a>
    tt.return
  }
}
"""
    combined_ir = f"""{_LIVE_16K_ALIASES}
#blocked = #ttg.blocked<{{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [1, 4], order = [1, 0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_combined(%live: tensor<16384xi8, #blk_live>, %src: tensor<1024x64xi8, #blocked>, %out_ptr: !tt.ptr<i8>, %live_out: !tt.ptr<i8>) {{
    %lbuf = ttg.local_alloc %live : (tensor<16384xi8, #blk_live>) -> !ttg.memdesc<16384xi8, #sh_live, #smem, mutable>
    %cvt = ttg.convert_layout %src : tensor<1024x64xi8, #blocked> -> tensor<1024x64xi8, #dot_a_lin_t>
    %tr = tt.trans %cvt {{order = array<i32: 1, 0>}} : tensor<1024x64xi8, #dot_a_lin_t> -> tensor<64x1024xi8, #dot_a>
    %base = tt.splat %out_ptr : !tt.ptr<i8> -> tensor<64x1024x!tt.ptr<i8>, #dot_a>
    tt.store %base, %tr : tensor<64x1024x!tt.ptr<i8>, #dot_a>
    %v = ttg.local_load %lbuf : !ttg.memdesc<16384xi8, #sh_live, #smem, mutable> -> tensor<16384xi8, #blk_live>
    %lbase = tt.splat %live_out : !tt.ptr<i8> -> tensor<16384x!tt.ptr<i8>, #blk_live>
    tt.store %lbase, %v : tensor<16384x!tt.ptr<i8>, #blk_live>
    tt.return
  }}
}}
"""
    equal_size_ir = combined_ir.replace("warpsPerCTA = [1, 4]", "warpsPerCTA = [2, 2]")

    def _opt_lds(pm):
        passes.common.add_cse(pm)
        hcu.passes.ttgpuir.add_optimize_lds_usage(pm, "gfx936", 64 * 1024)
        hcu.passes.ttgpuir.add_allocate_shared_memory(pm)

    for ir_src, check_opt in ((oversized_ir, False), (combined_ir, True), (equal_size_ir, True)):
        stages = (passes.ttgpuir.add_reduce_data_duplication,
                  _opt_lds) if check_opt else (passes.ttgpuir.add_reduce_data_duplication, )
        outs = _run_ttgir_passes(ir_src, *stages)
        assert "ttg.convert_layout" in outs[0] and "ttg.memdesc_trans" not in outs[0], outs[0]
        if check_opt:
            assert _shared_bytes(outs[1]) <= 64 * 1024

    cse_ir = f"""{_LIVE_16K_ALIASES}
#sh_ro = #ttg.swizzled_shared<{{vec = 16, perPhase = 2, maxPhase = 4, order = [1, 0]}}>
#blocked = #ttg.blocked<{{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [2, 2], order = [1, 0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_cse_disjoint(%live: tensor<16384xi8, #blk_live>, %src: tensor<1024x64xi8, #blocked>, %out0: !tt.ptr<i8>, %out1: !tt.ptr<i8>, %out2: !tt.ptr<i8>) {{
    %ro = ttg.local_alloc %src : (tensor<1024x64xi8, #blocked>) -> !ttg.memdesc<1024x64xi8, #sh_ro, #smem>
    %ro_v = ttg.local_load %ro : !ttg.memdesc<1024x64xi8, #sh_ro, #smem> -> tensor<1024x64xi8, #blocked>
    %b0 = tt.splat %out0 : !tt.ptr<i8> -> tensor<1024x64x!tt.ptr<i8>, #blocked>
    tt.store %b0, %ro_v : tensor<1024x64x!tt.ptr<i8>, #blocked>
    %mid = ttg.local_alloc %live : (tensor<16384xi8, #blk_live>) -> !ttg.memdesc<16384xi8, #sh_live, #smem, mutable>
    %mid_v = ttg.local_load %mid : !ttg.memdesc<16384xi8, #sh_live, #smem, mutable> -> tensor<16384xi8, #blk_live>
    %b1 = tt.splat %out1 : !tt.ptr<i8> -> tensor<16384x!tt.ptr<i8>, #blk_live>
    tt.store %b1, %mid_v : tensor<16384x!tt.ptr<i8>, #blk_live>
    %cvt = ttg.convert_layout %src : tensor<1024x64xi8, #blocked> -> tensor<1024x64xi8, #dot_a_lin_t>
    %tr = tt.trans %cvt {{order = array<i32: 1, 0>}} : tensor<1024x64xi8, #dot_a_lin_t> -> tensor<64x1024xi8, #dot_a>
    %b2 = tt.splat %out2 : !tt.ptr<i8> -> tensor<64x1024x!tt.ptr<i8>, #dot_a>
    tt.store %b2, %tr : tensor<64x1024x!tt.ptr<i8>, #dot_a>
    tt.return
  }}
}}
"""

    def _cse_pipeline(pm):
        passes.ttgpuir.add_reduce_data_duplication(pm)
        passes.common.add_canonicalizer(pm)
        _opt_lds(pm)

    (alloc_ir, ) = _run_ttgir_passes(cse_ir, _cse_pipeline)
    assert "ttg.memdesc_trans" in alloc_ir, alloc_ir
    assert _shared_bytes(alloc_ir) <= 64 * 1024


def test_reduce_data_duplication_skips_warp_specialize_partition():
    # Skip warp-specialized modules (both inside partitions and kernel entry block).
    partition_ir = """
#blocked1 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [1, 1], order = [1, 0]}>
#mma1 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}>
#dot_a1 = #ttg.dot_op<{opIdx = 0, parent = #mma1, kWidth = 8}>
#dot_a1_lin_t = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [8, 0], [16, 0]], warp = [], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @test_ws_partition(%in_ptr: !tt.ptr<i8>, %out_ptr: !tt.ptr<i8>) {
    ttg.warp_specialize(%in_ptr, %out_ptr)
    default { ttg.warp_yield }
    partition0(%pin: !tt.ptr<i8>, %pout: !tt.ptr<i8>) num_warps(1) {
      %bp_in = tt.splat %pin : !tt.ptr<i8> -> tensor<32x16x!tt.ptr<i8>, #blocked1>
      %src = tt.load %bp_in : tensor<32x16x!tt.ptr<i8>, #blocked1>
      %cvt = ttg.convert_layout %src : tensor<32x16xi8, #blocked1> -> tensor<32x16xi8, #dot_a1_lin_t>
      %tr = tt.trans %cvt {order = array<i32: 1, 0>} : tensor<32x16xi8, #dot_a1_lin_t> -> tensor<16x32xi8, #dot_a1>
      %bp_out = tt.splat %pout : !tt.ptr<i8> -> tensor<16x32x!tt.ptr<i8>, #dot_a1>
      tt.store %bp_out, %tr : tensor<16x32x!tt.ptr<i8>, #dot_a1>
      ttg.warp_return
    } : (!tt.ptr<i8>, !tt.ptr<i8>) -> ()
    tt.return
  }
}
"""
    entry_before_ws_ir = """
#blocked4 = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [1, 4], order = [1, 0]}>
#mma4 = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}>
#dot_a4 = #ttg.dot_op<{opIdx = 0, parent = #mma4, kWidth = 8}>
#dot_a4_lin_t = #ttg.linear<{register = [[1, 0], [2, 0], [4, 0]], lane = [[0, 1], [0, 2], [0, 4], [0, 8], [8, 0], [16, 0]], warp = [[0, 16], [0, 32]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @test_ws_entry(%src: tensor<32x64xi8, #blocked4>, %out_ptr: !tt.ptr<i8>) {
    %cvt = ttg.convert_layout %src : tensor<32x64xi8, #blocked4> -> tensor<32x64xi8, #dot_a4_lin_t>
    %tr = tt.trans %cvt {order = array<i32: 1, 0>} : tensor<32x64xi8, #dot_a4_lin_t> -> tensor<64x32xi8, #dot_a4>
    %bp_out = tt.splat %out_ptr : !tt.ptr<i8> -> tensor<64x32x!tt.ptr<i8>, #dot_a4>
    tt.store %bp_out, %tr : tensor<64x32x!tt.ptr<i8>, #dot_a4>
    ttg.warp_specialize()
    default { ttg.warp_yield }
    partition0() num_warps(1) { ttg.warp_return } : () -> ()
    tt.return
  }
}
"""
    for label, ttgir in (("partition", partition_ir), ("entry_before_ws", entry_before_ws_ir)):
        (out_ir, ) = _run_ttgir_passes(ttgir, passes.ttgpuir.add_reduce_data_duplication)
        assert "ttg.convert_layout" in out_ir and "ttg.memdesc_trans" not in out_ir, f"{label}: {out_ir}"


@pytest.mark.parametrize("non_target_arch", ["gfx928", "gfx92a"])
def test_reduce_data_duplication_skips_non_gfx936_targets(non_target_arch):
    # Non-gfx936 targets keep the 32 KiB multi-round scratch buffer instead of 64 KiB whole-tensor alloc.
    ttgir = f"""{_LIVE_16K_ALIASES}
#blocked = #ttg.blocked<{{sizePerThread = [1, 8], threadsPerWarp = [32, 2], warpsPerCTA = [1, 4], order = [1, 0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:{non_target_arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_non_gfx936(%src: tensor<1024x64xi8, #blocked>, %out_ptr: !tt.ptr<i8>) {{
    %cvt = ttg.convert_layout %src : tensor<1024x64xi8, #blocked> -> tensor<1024x64xi8, #dot_a_lin_t>
    %tr = tt.trans %cvt {{order = array<i32: 1, 0>}} : tensor<1024x64xi8, #dot_a_lin_t> -> tensor<64x1024xi8, #dot_a>
    %base = tt.splat %out_ptr : !tt.ptr<i8> -> tensor<64x1024x!tt.ptr<i8>, #dot_a>
    tt.store %base, %tr : tensor<64x1024x!tt.ptr<i8>, #dot_a>
    tt.return
  }}
}}
"""

    def _run(pm):
        passes.ttgpuir.add_reduce_data_duplication(pm)
        hcu.passes.ttgpuir.add_allocate_shared_memory(pm)

    (out_ir, ) = _run_ttgir_passes(ttgir, _run)
    assert "ttg.convert_layout" in out_ir and "ttg.memdesc_trans" not in out_ir, out_ir
    assert _shared_bytes(out_ir) == 32 * 1024, out_ir


@pytest.mark.parametrize("target_arch,expect_swizzle", [
    ("gfx936", True),
    ("gfx936:xnack-", True),
    ("gfx928", False),
    ("gfx938", False),
    ("gfx92a", False),
])
def test_compose_shared_layout_gated_by_hcu_capability(target_arch, expect_swizzle):
    # Direct non-K-contiguous 8-bit convert_layout -> #dot_op must only select
    # vec >= 16 swizzling on targets that support ds_read_m32x32_b8 (gfx936).
    ttgir = f"""
#blocked = #ttg.blocked<{{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}}>
#mma = #ttg.amd_mfma<{{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}}>
#dot_b = #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 8}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:{target_arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_direct_dot_swizzle(%src: tensor<32x64xi8, #blocked>, %out_ptr: !tt.ptr<i8>) {{
    %cvt = ttg.convert_layout %src : tensor<32x64xi8, #blocked> -> tensor<32x64xi8, #dot_b>
    %base = tt.splat %out_ptr : !tt.ptr<i8> -> tensor<32x64x!tt.ptr<i8>, #dot_b>
    tt.store %base, %cvt : tensor<32x64x!tt.ptr<i8>, #dot_b>
    tt.return
  }}
}}
"""
    (out_ir, ) = _run_ttgir_passes(ttgir, passes.ttgpuir.add_reduce_data_duplication)
    assert "ttg.local_alloc" in out_ir, out_ir
    if expect_swizzle:
        assert "vec = 16" in out_ir, out_ir
    else:
        assert "vec = 1, perPhase = 1, maxPhase = 1" in out_ir, out_ir


@pytest.mark.parametrize("target_arch,expect_packed", [
    ("gfx936", True),
    ("gfx928", False),
    ("gfx938", False),
    ("gfx92a", False),
    ("gfx908", False),
])
def test_packed_store_gated_by_hcu_capability(target_arch, expect_packed):
    # Packed 8-bit store lowering is restricted to verified gfx936 targets
    # (excluding CDNA1/gfx908 without DPP and other unverified HCU SKUs).
    aliases = (
        "#blocked = #ttg.blocked<{sizePerThread = [8, 1], threadsPerWarp = [2, 32], warpsPerCTA = [1, 1], order = [1, 0]}>\n"
        "#blocked_out = #ttg.blocked<{sizePerThread = [1, 16], threadsPerWarp = [16, 4], warpsPerCTA = [1, 1], order = [1, 0]}>\n"
        "#shared = #ttg.swizzled_shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>")
    ttgir = _ttgir_2d_roundtrip(target_arch, "test_cap_store", 16, 64, aliases, "#shared", "#blocked_out")

    def _to_llvm(pm):
        passes.convert.add_scf_to_cf(pm)
        hcu.passes.ttgpuir.add_allocate_shared_memory(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        hcu.passes.ttgpuir.add_to_llvmir(pm, target_arch, True)

    (llvm_ir, ) = _run_ttgir_passes(ttgir, _to_llvm)
    assert ("llvm.amdgcn.perm" in llvm_ir) == expect_packed


@pytest.mark.parametrize("lane_case,rows,cols,expect_packed",
                         [("lb23", 64, 64, True),  # numRegs = 16 -> profitable (1.8x on BW1000)
                          ("lb23", 64, 128, False),  # numRegs = 32, cost 4 -> heuristic falls back
                          ("lb01", 64, 128, True),  # numRegs = 32, cost 2 (DPP quad_perm) -> packed
                          ("lb45", 64, 128, True),  # numRegs = 32, cost 3 (ds_swizzle+bpermute) -> packed
                          ])
def test_packed_store_profitability_heuristic(device, lane_case, rows, cols, expect_packed):
    arch = _get_arch()
    if arch != "gfx936":
        pytest.skip("HCU packed store profitability test targets gfx936")
    # Construct #blocked_in layouts with specific (laneBit0, laneBit1) on dim 1.
    if lane_case == "lb01":
        # 4 warps -> 64*128/256 = 32 regs; lane[0..1] along cols (order=[1,0], tpw=[16,4] -> wait tpw=[4,16] has lane[0..3]=cols)
        # Use explicit #ttg.linear for exact lane bits.
        in_enc = (
            "#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [16, 4], warpsPerCTA = [1, 4], order = [1, 0]}>"
            if cols == 64 else
            "#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [16, 4], warpsPerCTA = [1, 4], order = [1, 0]}>"
        )
        # With sizePerThread=[4,1], threadsPerWarp=[16,4], warpsPerCTA=[1,4], order=[1,0]:
        # total_m = 4*16*1 = 64, total_n = 1*4*4 = 16 -> rep along n for cols=128 gives 4*8=32 regs; lane[0..1] = cols 1,2!
    elif lane_case == "lb23":
        # order=[0,1], sizePerThread=[4,1], threadsPerWarp=[4,16], warpsPerCTA=[4,1]:
        # lane[0..1] = rows 4,8; lane[2..5] = cols 1,2,4,8 -> laneBit0=2, laneBit1=3!
        # total_m = 4*4*4 = 64, total_n = 16 -> cols=64 => 16 regs, cols=128 => 32 regs!
        in_enc = "#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [0, 1]}>"
    else:
        # lb45: order=[0,1], sizePerThread=[4,1], threadsPerWarp=[16,4], warpsPerCTA=[1,4]:
        # lane[0..3] = rows 4..32, lane[4..5] = cols 1,2 -> laneBit0=4, laneBit1=5!
        # total_m = 4*16*1 = 64, total_n = 16 -> cols=128 => 32 regs!
        in_enc = "#blocked = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [16, 4], warpsPerCTA = [1, 4], order = [0, 1]}>"
    out_enc = "#blocked_out = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>"
    smem_enc = "#shared = #ttg.swizzled_shared<{vec = 16, perPhase = 1, maxPhase = 4, order = [1, 0]}>"
    ttgir = f"""
{in_enc}
{out_enc}
{smem_enc}
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:{arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_heur(%in_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}, %out_ptr: !tt.ptr<i8> {{tt.divisibility = 16 : i32}}) {{
{_ttgir_2d_ptrs("%in_ptr", rows, cols, "#blocked", "in")}
    %val = tt.load %ptrs_in : tensor<{rows}x{cols}x!tt.ptr<i8>, #blocked>
    %buf = ttg.local_alloc %val : (tensor<{rows}x{cols}xi8, #blocked>) -> !ttg.memdesc<{rows}x{cols}xi8, #shared, #smem, mutable>
    %loaded = ttg.local_load %buf : !ttg.memdesc<{rows}x{cols}xi8, #shared, #smem, mutable> -> tensor<{rows}x{cols}xi8, #blocked_out>
{_ttgir_2d_ptrs("%out_ptr", rows, cols, "#blocked_out", "out")}
    tt.store %ptrs_out, %loaded : tensor<{rows}x{cols}x!tt.ptr<i8>, #blocked_out>
    tt.return
  }}
}}
"""
    inp = ((torch.arange(rows * cols, device=device) * 43 + 19) % 256 - 128).to(torch.int8).view(rows, cols)
    out = torch.empty_like(inp)
    compiled = _compile_and_run_ttgir(ttgir, (inp, out))
    assert torch.equal(out.cpu(), inp.cpu()), f"mismatches={(out != inp).sum().item()}"
    asm = compiled.asm["amdgcn"]
    assert (_count_inst(asm, "v_perm_b32") > 0) == expect_packed
    if expect_packed:
        assert _count_inst(asm, "ds_write_b8") == 0
    else:
        assert _count_inst(asm, "ds_write_b8") > 0


@pytest.mark.parametrize("mlir_ty", ["i8", "f8E4M3FN", "f8E5M2"])
def test_8bit_dtypes_bit_exact_packed_store_and_trans_load(device, mlir_ty):
    # Verify bit-exact movement across all 256 8-bit encodings (int8, uint8,
    # FP8 NaN/Inf/-0/subnormals, and packed FP4 pairs in i8) through both
    # packed 32-bit store and ds_read_m32x32_b8 transposed load.
    arch = _get_arch()
    if arch != "gfx936":
        pytest.skip("HCU 8-bit packed store + ds_read_m32x32_b8 test targets gfx936")
    m, n = 32, 32
    ttgir = f"""
#blocked = #ttg.blocked<{{sizePerThread = [4, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}}>
#mma = #ttg.amd_mfma<{{version = 3, warpsPerCTA = [1, 1], instrShape = [16, 16, 32], isTransposed = false, mmacLayout = 1}}>
#dot_b = #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 8}}>
#shared = #ttg.swizzled_shared<{{vec = 16, perPhase = 1, maxPhase = 2, order = [1, 0]}}>
#smem = #ttg.shared_memory
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:{arch}", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_8bit_roundtrip(%in_ptr: !tt.ptr<{mlir_ty}> {{tt.divisibility = 16 : i32}}, %out_ptr: !tt.ptr<{mlir_ty}> {{tt.divisibility = 16 : i32}}) {{
    %c_in = arith.constant dense<{n}> : tensor<{m}x1xi32, #blocked>
    %r_in = tt.make_range {{end = {m} : i32, start = 0 : i32}} : tensor<{m}xi32, #ttg.slice<{{dim = 1, parent = #blocked}}>>
    %k_in = tt.make_range {{end = {n} : i32, start = 0 : i32}} : tensor<{n}xi32, #ttg.slice<{{dim = 0, parent = #blocked}}>>
    %r2_in = tt.expand_dims %r_in {{axis = 1 : i32}} : tensor<{m}xi32, #ttg.slice<{{dim = 1, parent = #blocked}}>> -> tensor<{m}x1xi32, #blocked>
    %k2_in = tt.expand_dims %k_in {{axis = 0 : i32}} : tensor<{n}xi32, #ttg.slice<{{dim = 0, parent = #blocked}}>> -> tensor<1x{n}xi32, #blocked>
    %rm_in = arith.muli %r2_in, %c_in : tensor<{m}x1xi32, #blocked>
    %rb_in = tt.broadcast %rm_in : tensor<{m}x1xi32, #blocked> -> tensor<{m}x{n}xi32, #blocked>
    %kb_in = tt.broadcast %k2_in : tensor<1x{n}xi32, #blocked> -> tensor<{m}x{n}xi32, #blocked>
    %off_in = arith.addi %rb_in, %kb_in : tensor<{m}x{n}xi32, #blocked>
    %base_in = tt.splat %in_ptr : !tt.ptr<{mlir_ty}> -> tensor<{m}x{n}x!tt.ptr<{mlir_ty}>, #blocked>
    %ptrs_in = tt.addptr %base_in, %off_in : tensor<{m}x{n}x!tt.ptr<{mlir_ty}>, #blocked>, tensor<{m}x{n}xi32, #blocked>
    %val = tt.load %ptrs_in : tensor<{m}x{n}x!tt.ptr<{mlir_ty}>, #blocked>
    %buf = ttg.local_alloc %val : (tensor<{m}x{n}x{mlir_ty}, #blocked>) -> !ttg.memdesc<{m}x{n}x{mlir_ty}, #shared, #smem, mutable>
    %loaded = ttg.local_load %buf : !ttg.memdesc<{m}x{n}x{mlir_ty}, #shared, #smem, mutable> -> tensor<{m}x{n}x{mlir_ty}, #dot_b>
    %off_out = ttg.convert_layout %off_in : tensor<{m}x{n}xi32, #blocked> -> tensor<{m}x{n}xi32, #dot_b>
    %base_out = tt.splat %out_ptr : !tt.ptr<{mlir_ty}> -> tensor<{m}x{n}x!tt.ptr<{mlir_ty}>, #dot_b>
    %ptrs_out = tt.addptr %base_out, %off_out : tensor<{m}x{n}x!tt.ptr<{mlir_ty}>, #dot_b>, tensor<{m}x{n}xi32, #dot_b>
    tt.store %ptrs_out, %loaded : tensor<{m}x{n}x!tt.ptr<{mlir_ty}>, #dot_b>
    tt.return
  }}
}}
"""
    # Cover every single 8-bit pattern 0x00..0xFF four times across 32x32=1024 bytes.
    raw_in = ((torch.arange(m * n, device=device, dtype=torch.int32) * 17 + 3) & 0xFF).to(torch.uint8)
    raw_in[:256] = torch.arange(256, device=device, dtype=torch.uint8)
    raw_in = raw_in.view(m, n)
    raw_out = torch.empty_like(raw_in)
    compiled = _compile_and_run_ttgir(ttgir, (raw_in, raw_out))
    assert torch.equal(raw_out.cpu(), raw_in.cpu()), f"bit mismatches={(raw_out != raw_in).sum().item()}"
    asm = compiled.asm["amdgcn"]
    assert _count_inst(asm, "v_perm_b32") > 0
    assert _count_inst(asm, "ds_write_b8") == 0
    assert _count_inst(asm, "ds_read_m32x32_b8") > 0
    assert _count_inst(asm, "ds_read_u8") == 0
