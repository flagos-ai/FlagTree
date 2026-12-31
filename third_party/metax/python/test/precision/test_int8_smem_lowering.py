import re

import pytest
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    BlockedLayout,
    SliceLayout,
    SwizzledSharedLayout,
)


@triton.jit
def int8_matmul_kernel(
    a_ptr,
    b_ptr,
    output_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    A_TRANS: tl.constexpr = False,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    if not A_TRANS:
        a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    else:
        a_ptrs = a_ptr + (offs_k[:, None] * stride_ak + offs_am[None, :] * stride_am)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=output_ptr.dtype.element_ty)
    for _ in tl.range(0, tl.cdiv(K, BLOCK_K), num_stages=NUM_STAGES):
        a = tl.load(a_ptrs)
        if A_TRANS:
            a = a.T
        b = tl.load(b_ptrs)
        accumulator = tl.dot(a, b, acc=accumulator, out_dtype=output_ptr.dtype.element_ty)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    output_ptrs = output_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(output_ptrs, accumulator)


@triton.jit
def chained_dot(Q, K, V, Out, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    m, n, d = tl.arange(0, M), tl.arange(0, N), tl.arange(0, D)
    q = tl.load(Q + pid * M * D + m[:, None] * D + d[None, :])
    k = tl.load(K + pid * N * D + n[:, None] * D + d[None, :])
    v = tl.load(V + pid * N * D + n[:, None] * D + d[None, :])
    scores = (tl.dot(q, tl.trans(k)) >> 7).to(tl.int8)
    tl.store(Out + pid * M * D + m[:, None] * D + d[None, :], tl.dot(scores, v))


def random_i8(shape, device):
    values = torch.randint(-128, 128, shape, dtype=torch.int8)
    values.flatten()[:5] = torch.tensor([-128, -1, 0, 1, 127])
    return values.to(device)


@pytest.mark.parametrize("ta,tb", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("m,n,k,bk,warps,stages", [(32, 64, 32, 32, 2, 1), (64, 128, 192, 64, 4, 2),
                                                   (128, 64, 256, 64, 8, 3)])
def test_gemm(metax_device, ta, tb, m, n, k, bk, warps, stages):
    torch.manual_seed(1782)
    a = random_i8((k, m) if ta else (m, k), metax_device)
    b = random_i8((n, k) if tb else (k, n), metax_device)
    c = torch.empty((m, n), dtype=torch.int32, device=metax_device)
    a = a.T if ta else a
    b = b.T if tb else b
    int8_matmul_kernel[(1, )](a, b, c, m, n, k, *a.stride(), *b.stride(), *c.stride(), m, n, bk, stages, A_TRANS=ta,
                              num_warps=warps, num_stages=stages)
    assert torch.equal(c.cpu(), a.cpu().int() @ b.cpu().int())


def test_chained_dot(metax_device):
    torch.manual_seed(1868)
    m, n, d = 32, 128, 64
    q, k, v = [random_i8((rows, d), metax_device) for rows in (m, n, n)]
    out = torch.empty((m, d), dtype=torch.int32, device=metax_device)
    chained_dot[(1, )](q, k, v, out, m, n, d)
    scores = ((q.cpu().int() @ k.cpu().int().T) >> 7).to(torch.int8)
    assert torch.equal(out.cpu(), scores.int() @ v.cpu().int())


@gluon.jit
def shared_copy(X, Y, SLICE: gl.constexpr, STORE_LAYOUT: gl.constexpr, LOAD_LAYOUT: gl.constexpr,
                SHARED_LAYOUT: gl.constexpr, M: gl.constexpr, N: gl.constexpr):
    pid = gl.program_id(0)
    m = gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, STORE_LAYOUT)))
    n = gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, STORE_LAYOUT)))
    data = gl.load(X + pid * (M * N) + m[:, None] * N + n[None, :])
    if SLICE:
        buf = gl.allocate_shared_memory(X.dtype.element_ty, [M, N * 2], SHARED_LAYOUT)
        tile = buf.slice(N, N, 1)
        tile.store(data)
        data = tile.load(LOAD_LAYOUT)
    else:
        tile = gl.allocate_shared_memory(X.dtype.element_ty, [M, N], SHARED_LAYOUT, data)
        data = tile.load(LOAD_LAYOUT)
    rm = gl.arange(0, M, layout=gl.constexpr(SliceLayout(1, LOAD_LAYOUT)))
    rn = gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, LOAD_LAYOUT)))
    gl.store(Y + pid * (M * N) + rm[:, None] * N + rn[None, :], data)


@pytest.mark.parametrize("subslice", [False, True])
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.float8_e4m3fn])
def test_row_major_shared_copy(metax_device, subslice, dtype):
    torch.manual_seed(1782)
    src = random_i8((32, 64), metax_device).view(dtype)
    dst = torch.empty_like(src)
    store_layout = BlockedLayout([4, 1], [4, 16], [2, 1], [1, 0])
    load_layout = BlockedLayout([1, 4], [4, 16], [2, 1], [1, 0])
    shared_layout = SwizzledSharedLayout(4, 2, 4, [1, 0])
    kernel = shared_copy[(1, )](src, dst, subslice, store_layout, load_layout, shared_layout, 32, 64, num_warps=2)
    assert "llvm.mxc.byte.perm" in kernel.asm["llir"]
    assert torch.equal(src.view(torch.uint8), dst.view(torch.uint8))


@pytest.mark.parametrize("subslice", [False, True])
@pytest.mark.parametrize("broadcast", [False, True])
def test_additive_reg_basis_overlap(metax_device, tmp_path, subslice, broadcast):
    # Reproduces packed word register bases [4, 13] (from raw register bases
    # [4, 8, 16, 52] and lane bases [1, 2, 64, 128, 256, 512]) where 4 overlaps
    # bit 2 of non-additive basis 13. Using ADD for 4 on top of XOR for 13
    # corrupts addresses unless fixed-point partitioning keeps both in XOR.
    if subslice:
        alloc_ir = """
        %buf = ttg.local_alloc : () -> !ttg.memdesc<16x128xi8, #shared, #ttg.shared_memory, mutable>
        %tile = ttg.memdesc_subslice %buf[0, 64] : !ttg.memdesc<16x128xi8, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<16x64xi8, #shared, #ttg.shared_memory, mutable, 16x128>
        ttg.local_store %lin, %tile : tensor<16x64xi8, #linear> -> !ttg.memdesc<16x64xi8, #shared, #ttg.shared_memory, mutable, 16x128>
        %out = ttg.local_load %tile : !ttg.memdesc<16x64xi8, #shared, #ttg.shared_memory, mutable, 16x128> -> tensor<16x64xi8, #blocked>
        """
    else:
        alloc_ir = """
        %tile = ttg.local_alloc %lin : (tensor<16x64xi8, #linear>) -> !ttg.memdesc<16x64xi8, #shared, #ttg.shared_memory>
        %out = ttg.local_load %tile : !ttg.memdesc<16x64xi8, #shared, #ttg.shared_memory> -> tensor<16x64xi8, #blocked>
        """
    # Insert a zero basis between the two registers exchanged with lanes.
    # Compaction must preserve the overlapping word bases in either case.
    registers = [[0, 4], [0, 8], [0, 16], [0, 52]]
    if broadcast:
        registers.insert(1, [0, 0])
    path = tmp_path / "overlap.ttgir"
    path.write_text(f"""
    #blocked = #ttg.blocked<{{sizePerThread=[1,4], threadsPerWarp=[4,16], warpsPerCTA=[1,1], order=[1,0]}}>
    #src_blocked = #ttg.blocked<{{sizePerThread=[1,1], threadsPerWarp=[16,4], warpsPerCTA=[1,1], order=[1,0]}}>
    #ms = #ttg.slice<{{dim=1, parent=#src_blocked}}>
    #ns = #ttg.slice<{{dim=0, parent=#src_blocked}}>
    #m = #ttg.slice<{{dim=1, parent=#blocked}}>
    #n = #ttg.slice<{{dim=0, parent=#blocked}}>
    #linear = #ttg.linear<{{register={registers},
                           lane=[[0,1],[0,2],[1,0],[2,0],[4,0],[8,0]],
                           warp=[], block=[]}}>
    #shared = #ttg.swizzled_shared<{{vec=1, perPhase=1, maxPhase=1, order=[1,0]}}>
    module attributes {{"ttg.num-warps"=1:i32, "ttg.threads-per-warp"=64:i32, "ttg.num-ctas"=1:i32}} {{
      tt.func public @overlap_copy(%x: !tt.ptr<i8>, %y: !tt.ptr<i8>) {{
        %ms = tt.make_range {{start=0:i32, end=16:i32}} : tensor<16xi32, #ms>
        %ms2 = tt.expand_dims %ms {{axis=1:i32}} : tensor<16xi32, #ms> -> tensor<16x1xi32, #src_blocked>
        %ss = arith.constant dense<64> : tensor<16x1xi32, #src_blocked>
        %rs = arith.muli %ms2, %ss : tensor<16x1xi32, #src_blocked>
        %rsb = tt.broadcast %rs : tensor<16x1xi32, #src_blocked> -> tensor<16x64xi32, #src_blocked>
        %ns = tt.make_range {{start=0:i32, end=64:i32}} : tensor<64xi32, #ns>
        %ns2 = tt.expand_dims %ns {{axis=0:i32}} : tensor<64xi32, #ns> -> tensor<1x64xi32, #src_blocked>
        %csb = tt.broadcast %ns2 : tensor<1x64xi32, #src_blocked> -> tensor<16x64xi32, #src_blocked>
        %offs = arith.addi %rsb, %csb : tensor<16x64xi32, #src_blocked>
        %xspl = tt.splat %x : !tt.ptr<i8> -> tensor<16x64x!tt.ptr<i8>, #src_blocked>
        %xp = tt.addptr %xspl, %offs : tensor<16x64x!tt.ptr<i8>, #src_blocked>, tensor<16x64xi32, #src_blocked>
        %val = tt.load %xp : tensor<16x64x!tt.ptr<i8>, #src_blocked>
        %lin = ttg.convert_layout %val : tensor<16x64xi8, #src_blocked> -> tensor<16x64xi8, #linear>
        {alloc_ir}
        %m = tt.make_range {{start=0:i32, end=16:i32}} : tensor<16xi32, #m>
        %m2 = tt.expand_dims %m {{axis=1:i32}} : tensor<16xi32, #m> -> tensor<16x1xi32, #blocked>
        %s = arith.constant dense<64> : tensor<16x1xi32, #blocked>
        %r = arith.muli %m2, %s : tensor<16x1xi32, #blocked>
        %rb = tt.broadcast %r : tensor<16x1xi32, #blocked> -> tensor<16x64xi32, #blocked>
        %n = tt.make_range {{start=0:i32, end=64:i32}} : tensor<64xi32, #n>
        %n2 = tt.expand_dims %n {{axis=0:i32}} : tensor<64xi32, #n> -> tensor<1x64xi32, #blocked>
        %cb = tt.broadcast %n2 : tensor<1x64xi32, #blocked> -> tensor<16x64xi32, #blocked>
        %off = arith.addi %rb, %cb : tensor<16x64xi32, #blocked>
        %yspl = tt.splat %y : !tt.ptr<i8> -> tensor<16x64x!tt.ptr<i8>, #blocked>
        %yp = tt.addptr %yspl, %off : tensor<16x64x!tt.ptr<i8>, #blocked>, tensor<16x64xi32, #blocked>
        tt.store %yp, %out : tensor<16x64x!tt.ptr<i8>, #blocked>
        tt.return
      }}
    }}""")
    torch.manual_seed(1892)
    src = random_i8((16, 64), metax_device)
    dst = torch.empty_like(src)
    kernel = triton.compile(str(path))
    kernel[(1, 1, 1)](src, dst)
    assert "llvm.mxc.byte.perm" in kernel.asm["llir"]
    assert torch.equal(src.view(torch.uint8), dst.view(torch.uint8))


@pytest.mark.parametrize("subslice", [False, True])
def test_broadcast_reg_packed_store(metax_device, subslice):
    # sizePerThread=[8, 1] on a [4, 64] tile duplicates register bit 2 (basis 0).
    # Packed store must strip broadcasted registers before packing and emit only
    # one 32-bit shared store per thread instead of duplicating stores.
    torch.manual_seed(1892)
    src = random_i8((4, 64), metax_device)
    dst = torch.empty_like(src)
    store_layout = BlockedLayout([8, 1], [1, 64], [1, 1], [1, 0])
    load_layout = BlockedLayout([1, 4], [4, 16], [1, 1], [1, 0])
    shared_layout = SwizzledSharedLayout(4, 2, 4, [1, 0])
    kernel = shared_copy[(1, )](src, dst, subslice, store_layout, load_layout, shared_layout, 4, 64, num_warps=1)
    llir = kernel.asm["llir"]
    assert "llvm.mxc.byte.perm" in llir
    smem_i32_stores = re.findall(r"store i32 .*addrspace\(3\)", llir)
    assert len(smem_i32_stores) == 1
    assert torch.equal(src.view(torch.uint8), dst.view(torch.uint8))


@pytest.mark.parametrize("width,alignment", [(1, 16), (2, 16), (4, 16), (1, 1)])
def test_dot_from_subslice(metax_device, tmp_path, width, alignment):
    # Fix the fragment layout so the three transpose paths are independent
    # of the tiling heuristics. Both operands are views into the same allocation.
    def pointers(name, cols, dtype):
        tile = f"tensor<64x{cols}xi32, #blocked>"
        ptrs = f"tensor<64x{cols}x!tt.ptr<{dtype}>, #blocked>"
        return f"""
        %{name}stride = arith.constant dense<{cols}> : tensor<64x1xi32, #blocked>
        %{name}rows = arith.muli %rows, %{name}stride : tensor<64x1xi32, #blocked>
        %{name}row = tt.broadcast %{name}rows : tensor<64x1xi32, #blocked> -> {tile}
        %{name}n = tt.make_range {{start = 0 : i32, end = {cols} : i32}} : tensor<{cols}xi32, #n>
        %{name}ns = tt.expand_dims %{name}n {{axis = 0 : i32}} : tensor<{cols}xi32, #n> -> tensor<1x{cols}xi32, #blocked>
        %{name}col = tt.broadcast %{name}ns : tensor<1x{cols}xi32, #blocked> -> {tile}
        %{name}off = arith.addi %{name}row, %{name}col : {tile}
        %{name}splat = tt.splat %{name} : !tt.ptr<{dtype}> -> {ptrs}
        %{name}ptr = tt.addptr %{name}splat, %{name}off : {ptrs}, {tile}
        """

    allocation = "!ttg.memdesc<64x128xi8, #shared, #ttg.shared_memory>"
    view = "!ttg.memdesc<64x64xi8, #shared, #ttg.shared_memory, 64x128>"
    path = tmp_path / "dot_slice.ttgir"
    path.write_text(f"""
    #blocked = #ttg.blocked<{{sizePerThread=[1,4], threadsPerWarp=[4,16], warpsPerCTA=[2,2], order=[1,0]}}>
    #m = #ttg.slice<{{dim=1, parent=#blocked}}>
    #n = #ttg.slice<{{dim=0, parent=#blocked}}>
    #shared = #ttg.swizzled_shared<{{vec=16, perPhase=2, maxPhase=4, order=[1,0]}}>
    #mma = #ttg.maca_mma<{{versionMajor=2, versionMinor=0, warpsPerCTA=[2,2], elementsMNK=[1,{width},4],
                          colMajor=0, isATrans=false, isBTrans=false, elementsStride=[1,1]}}>
    #a = #ttg.dot_op<{{opIdx=0, parent=#mma}}>
    #b = #ttg.dot_op<{{opIdx=1, parent=#mma}}>
    module attributes {{"ttg.num-warps"=4:i32, "ttg.threads-per-warp"=64:i32, "ttg.num-ctas"=1:i32}} {{
      tt.func public @dot_slice(%x: !tt.ptr<i8>, %y: !tt.ptr<i32>) {{
        %m = tt.make_range {{start=0:i32, end=64:i32}} : tensor<64xi32, #m>
        %rows = tt.expand_dims %m {{axis=1:i32}} : tensor<64xi32, #m> -> tensor<64x1xi32, #blocked>
        {pointers("x", 128, "i8")}
        {pointers("y", 64, "i32")}
        %data = tt.load %xptr : tensor<64x128x!tt.ptr<i8>, #blocked>
        %buf = ttg.local_alloc %data {{alignment={alignment}:i32}} : (tensor<64x128xi8, #blocked>) -> {allocation}
        %left = ttg.memdesc_subslice %buf[0, 0] : {allocation} -> {view}
        %right = ttg.memdesc_subslice %buf[0, 64] : {allocation} -> {view}
        %a = ttg.local_load %left : {view} -> tensor<64x64xi8, #a>
        %b = ttg.local_load %right : {view} -> tensor<64x64xi8, #b>
        %zero = arith.constant dense<0> : tensor<64x64xi32, #mma>
        %out = tt.dot %a, %b, %zero : tensor<64x64xi8, #a> * tensor<64x64xi8, #b> -> tensor<64x64xi32, #mma>
        %result = ttg.convert_layout %out : tensor<64x64xi32, #mma> -> tensor<64x64xi32, #blocked>
        tt.store %yptr, %result : tensor<64x64x!tt.ptr<i32>, #blocked>
        tt.return
      }}
    }}""")
    torch.manual_seed(1782)
    src = random_i8((64, 128), metax_device)
    dst = torch.empty((64, 64), dtype=torch.int32, device=metax_device)
    kernel = triton.compile(str(path))
    kernel[(1, 1, 1)](src, dst)
    assert ("llvm.mxc.byte.perm" in kernel.asm["llir"]) == (alignment >= 4)
    assert torch.equal(dst.cpu(), src[:, :64].cpu().int() @ src[:, 64:].cpu().int())


@pytest.mark.parametrize("n_per_thread", [4, 8, 16])
def test_broadcast_reg_packed_load(metax_device, tmp_path, n_per_thread):
    # Operand B has four columns. Larger N fragments introduce one or two
    # broadcast bits between the K fragment and its repetitions.
    path = tmp_path / "dot_bcast_load.ttgir"
    path.write_text("""
    #blocked_a = #ttg.blocked<{sizePerThread=[1,4], threadsPerWarp=[4,16], warpsPerCTA=[1,1], order=[1,0]}>
    #blocked_b = #ttg.blocked<{sizePerThread=[1,4], threadsPerWarp=[64,1], warpsPerCTA=[1,1], order=[1,0]}>
    #blocked_out = #ttg.blocked<{sizePerThread=[1,4], threadsPerWarp=[64,1], warpsPerCTA=[1,1], order=[1,0]}>
    #m_a = #ttg.slice<{dim=1, parent=#blocked_a}>
    #k_a = #ttg.slice<{dim=0, parent=#blocked_a}>
    #k_b = #ttg.slice<{dim=1, parent=#blocked_b}>
    #n_b = #ttg.slice<{dim=0, parent=#blocked_b}>
    #m_o = #ttg.slice<{dim=1, parent=#blocked_out}>
    #n_o = #ttg.slice<{dim=0, parent=#blocked_out}>
    #shared = #ttg.swizzled_shared<{vec=4, perPhase=1, maxPhase=1, order=[1,0]}>
    #mma = #ttg.maca_mma<{versionMajor=2, versionMinor=0, warpsPerCTA=[1,1], elementsMNK=[1,$TN,4],
                          colMajor=0, isATrans=false, isBTrans=false, elementsStride=[1,1]}>
    #a = #ttg.dot_op<{opIdx=0, parent=#mma}>
    #b = #ttg.dot_op<{opIdx=1, parent=#mma}>
    module attributes {"ttg.num-warps"=1:i32, "ttg.threads-per-warp"=64:i32, "ttg.num-ctas"=1:i32} {
      tt.func public @dot_bcast_load(%a_ptr: !tt.ptr<i8>, %b_ptr: !tt.ptr<i8>, %y_ptr: !tt.ptr<i32>) {
        %ma = tt.make_range {start=0:i32, end=64:i32} : tensor<64xi32, #m_a>
        %ma2 = tt.expand_dims %ma {axis=1:i32} : tensor<64xi32, #m_a> -> tensor<64x1xi32, #blocked_a>
        %as = arith.constant dense<64> : tensor<64x1xi32, #blocked_a>
        %ar = arith.muli %ma2, %as : tensor<64x1xi32, #blocked_a>
        %arb = tt.broadcast %ar : tensor<64x1xi32, #blocked_a> -> tensor<64x64xi32, #blocked_a>
        %ka = tt.make_range {start=0:i32, end=64:i32} : tensor<64xi32, #k_a>
        %ka2 = tt.expand_dims %ka {axis=0:i32} : tensor<64xi32, #k_a> -> tensor<1x64xi32, #blocked_a>
        %acb = tt.broadcast %ka2 : tensor<1x64xi32, #blocked_a> -> tensor<64x64xi32, #blocked_a>
        %aoff = arith.addi %arb, %acb : tensor<64x64xi32, #blocked_a>
        %aspl = tt.splat %a_ptr : !tt.ptr<i8> -> tensor<64x64x!tt.ptr<i8>, #blocked_a>
        %ap = tt.addptr %aspl, %aoff : tensor<64x64x!tt.ptr<i8>, #blocked_a>, tensor<64x64xi32, #blocked_a>
        %aval = tt.load %ap : tensor<64x64x!tt.ptr<i8>, #blocked_a>

        %kb = tt.make_range {start=0:i32, end=64:i32} : tensor<64xi32, #k_b>
        %kb2 = tt.expand_dims %kb {axis=1:i32} : tensor<64xi32, #k_b> -> tensor<64x1xi32, #blocked_b>
        %bs = arith.constant dense<4> : tensor<64x1xi32, #blocked_b>
        %br = arith.muli %kb2, %bs : tensor<64x1xi32, #blocked_b>
        %brb = tt.broadcast %br : tensor<64x1xi32, #blocked_b> -> tensor<64x4xi32, #blocked_b>
        %nb = tt.make_range {start=0:i32, end=4:i32} : tensor<4xi32, #n_b>
        %nb2 = tt.expand_dims %nb {axis=0:i32} : tensor<4xi32, #n_b> -> tensor<1x4xi32, #blocked_b>
        %bcb = tt.broadcast %nb2 : tensor<1x4xi32, #blocked_b> -> tensor<64x4xi32, #blocked_b>
        %boff = arith.addi %brb, %bcb : tensor<64x4xi32, #blocked_b>
        %bspl = tt.splat %b_ptr : !tt.ptr<i8> -> tensor<64x4x!tt.ptr<i8>, #blocked_b>
        %bp = tt.addptr %bspl, %boff : tensor<64x4x!tt.ptr<i8>, #blocked_b>, tensor<64x4xi32, #blocked_b>
        %bval = tt.load %bp : tensor<64x4x!tt.ptr<i8>, #blocked_b>

        %abuf = ttg.local_alloc %aval : (tensor<64x64xi8, #blocked_a>) -> !ttg.memdesc<64x64xi8, #shared, #ttg.shared_memory>
        %bbuf = ttg.local_alloc %bval : (tensor<64x4xi8, #blocked_b>) -> !ttg.memdesc<64x4xi8, #shared, #ttg.shared_memory>
        %a_op = ttg.local_load %abuf : !ttg.memdesc<64x64xi8, #shared, #ttg.shared_memory> -> tensor<64x64xi8, #a>
        %b_op = ttg.local_load %bbuf : !ttg.memdesc<64x4xi8, #shared, #ttg.shared_memory> -> tensor<64x4xi8, #b>
        %zero = arith.constant dense<0> : tensor<64x4xi32, #mma>
        %out = tt.dot %a_op, %b_op, %zero : tensor<64x64xi8, #a> * tensor<64x4xi8, #b> -> tensor<64x4xi32, #mma>
        %res = ttg.convert_layout %out : tensor<64x4xi32, #mma> -> tensor<64x4xi32, #blocked_out>

        %mo = tt.make_range {start=0:i32, end=64:i32} : tensor<64xi32, #m_o>
        %mo2 = tt.expand_dims %mo {axis=1:i32} : tensor<64xi32, #m_o> -> tensor<64x1xi32, #blocked_out>
        %os = arith.constant dense<4> : tensor<64x1xi32, #blocked_out>
        %or = arith.muli %mo2, %os : tensor<64x1xi32, #blocked_out>
        %orb = tt.broadcast %or : tensor<64x1xi32, #blocked_out> -> tensor<64x4xi32, #blocked_out>
        %no = tt.make_range {start=0:i32, end=4:i32} : tensor<4xi32, #n_o>
        %no2 = tt.expand_dims %no {axis=0:i32} : tensor<4xi32, #n_o> -> tensor<1x4xi32, #blocked_out>
        %ocb = tt.broadcast %no2 : tensor<1x4xi32, #blocked_out> -> tensor<64x4xi32, #blocked_out>
        %ooff = arith.addi %orb, %ocb : tensor<64x4xi32, #blocked_out>
        %ospl = tt.splat %y_ptr : !tt.ptr<i32> -> tensor<64x4x!tt.ptr<i32>, #blocked_out>
        %op = tt.addptr %ospl, %ooff : tensor<64x4x!tt.ptr<i32>, #blocked_out>, tensor<64x4xi32, #blocked_out>
        tt.store %op, %res : tensor<64x4x!tt.ptr<i32>, #blocked_out>
        tt.return
      }
    }""".replace("$TN", str(n_per_thread)))
    torch.manual_seed(1892)
    a = random_i8((64, 64), metax_device)
    b = random_i8((64, 4), metax_device)
    dst = torch.empty((64, 4), dtype=torch.int32, device=metax_device)
    kernel = triton.compile(str(path))
    kernel[(1, 1, 1)](a, b, dst)
    llir = kernel.asm["llir"]
    assert "llvm.mxc.byte.perm" in llir
    # Four lanes partition K=64. Each thread reads 16 rows of four bytes
    # from B, independent of the number of broadcast bits.
    assert len(re.findall(r"load i32, ptr addrspace\(3\)", llir)) == 16
    assert torch.equal(dst.cpu(), a.cpu().int() @ b.cpu().int())
