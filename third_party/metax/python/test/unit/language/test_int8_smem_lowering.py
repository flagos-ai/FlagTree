import pytest
import torch
import triton
import triton.language as tl
from test_matmul import matmul_kernel
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout, SliceLayout, SwizzledSharedLayout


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
def test_gemm(device, ta, tb, m, n, k, bk, warps, stages):
    torch.manual_seed(1782)
    a = random_i8((k, m) if ta else (m, k), device)
    b = random_i8((n, k) if tb else (k, n), device)
    c = torch.empty((m, n), dtype=torch.int32, device=device)
    a = a.T if ta else a
    b = b.T if tb else b
    matmul_kernel[(1, )](a, b, c, m, n, k, *a.stride(), *b.stride(), *c.stride(), m, n, bk, stages, A_TRANS=ta,
                         num_warps=warps, num_stages=stages)
    assert torch.equal(c.cpu(), a.cpu().int() @ b.cpu().int())


def test_chained_dot(device):
    torch.manual_seed(1868)
    m, n, d = 32, 128, 64
    q, k, v = [random_i8((rows, d), device) for rows in (m, n, n)]
    out = torch.empty((m, d), dtype=torch.int32, device=device)
    chained_dot[(1, )](q, k, v, out, m, n, d)
    scores = ((q.cpu().int() @ k.cpu().int().T) >> 7).to(torch.int8)
    assert torch.equal(out.cpu(), scores.int() @ v.cpu().int())


@gluon.jit
def shared_copy(X, Y, SLICE: gl.constexpr, STORE_LAYOUT: gl.constexpr, LOAD_LAYOUT: gl.constexpr):
    pid = gl.program_id(0)
    m = gl.arange(0, 32, layout=gl.constexpr(SliceLayout(1, STORE_LAYOUT)))
    n = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, STORE_LAYOUT)))
    data = gl.load(X + pid * 2048 + m[:, None] * 64 + n[None, :])
    shared: gl.constexpr = SwizzledSharedLayout(4, 2, 4, [1, 0])
    if SLICE:
        buf = gl.allocate_shared_memory(X.dtype.element_ty, [32, 128], shared)
        tile = buf.slice(64, 64, 1)
        tile.store(data)
        data = tile.load(LOAD_LAYOUT)
    else:
        tile = gl.allocate_shared_memory(X.dtype.element_ty, [32, 64], shared, data)
        data = tile.load(LOAD_LAYOUT)
    rm = gl.arange(0, 32, layout=gl.constexpr(SliceLayout(1, LOAD_LAYOUT)))
    rn = gl.arange(0, 64, layout=gl.constexpr(SliceLayout(0, LOAD_LAYOUT)))
    gl.store(Y + pid * 2048 + rm[:, None] * 64 + rn[None, :], data)


@pytest.mark.parametrize("subslice", [False, True])
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.float8_e4m3fn])
def test_row_major_shared_copy(device, subslice, dtype):
    torch.manual_seed(1782)
    src = random_i8((32, 64), device).view(dtype)
    dst = torch.empty_like(src)
    store_layout = BlockedLayout([4, 1], [4, 16], [2, 1], [1, 0])
    load_layout = BlockedLayout([1, 4], [4, 16], [2, 1], [1, 0])
    kernel = shared_copy[(1, )](src, dst, subslice, store_layout, load_layout, num_warps=2)
    assert "llvm.mxc.byte.perm" in kernel.asm["llir"]
    assert torch.equal(src.view(torch.uint8), dst.view(torch.uint8))


@pytest.mark.parametrize("width,alignment", [(1, 16), (2, 16), (4, 16), (1, 1)])
def test_dot_from_subslice(device, tmp_path, width, alignment):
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
    src = random_i8((64, 128), device)
    dst = torch.empty((64, 64), dtype=torch.int32, device=device)
    kernel = triton.compile(str(path))
    kernel[(1, 1, 1)](src, dst)
    assert ("llvm.mxc.byte.perm" in kernel.asm["llir"]) == (alignment >= 4)
    assert torch.equal(dst.cpu(), src[:, :64].cpu().int() @ src[:, 64:].cpu().int())
