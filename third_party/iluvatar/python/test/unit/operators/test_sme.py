import triton
import triton.language as tl
import torch
import re
import random
import math
import pytest

USE_SME = "use_sme"


def col8_intrinsic():
    return "llvm.bi.sme.load.16x1b64.colxfb8"


def print_result_decorator(func):

    def wrapper(*args, **kwargs):
        is_close, is_sme = func(*args, **kwargs)
        print(f"======> tests {func.__name__} results is close: {is_close}, sme result: {is_sme}")

    return wrapper


def check_dot_use_sme(lines, use_smes):
    dot_cnt = 0
    pattern = r"useSme = (\d+)"
    for line in lines:
        if "tt.dot" in line:
            if dot_cnt >= len(use_smes):
                return False
            matches = re.findall(pattern, line)
            matches = tuple([int(match) for match in matches])
            expected = use_smes[dot_cnt]
            if len(matches) != len(expected):
                print(f"expect {expected}, but got {matches}")
                return False
            for actual, expect in zip(matches, expected):
                if expect == USE_SME:
                    if actual == 0:
                        print(f"expect non-zero useSme, but got {matches}")
                        return False
                elif actual != expect:
                    print(f"expect {expected}, but got {matches}")
                    return False
            dot_cnt += 1
    return True


def check_mlir(F, use_smes):
    lines = F.asm["ttgir"].split("\n")
    return check_dot_use_sme(lines, use_smes)


@triton.jit
def dot_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    A_vals = tl.load(A + M_offs[:, None] * K + K_offs[None, :])
    B_vals = tl.load(B + K_offs[:, None] * N + N_offs[None, :])
    C_vals = tl.dot(A_vals, B_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@triton.jit
def dot_trans_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    A_vals = tl.load(A + M_offs[:, None] * K + K_offs[None, :])
    B_vals = tl.load(B + N_offs[:, None] * K + K_offs[None, :])
    B_vals = tl.trans(B_vals)
    C_vals = tl.dot(A_vals, B_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@triton.jit
def dot_a_trans_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    A_vals = tl.load(A + K_offs[:, None] * M + M_offs[None, :])
    A_vals = tl.trans(A_vals)
    B_vals = tl.load(B + K_offs[:, None] * N + N_offs[None, :])
    C_vals = tl.dot(A_vals, B_vals, out_dtype=tl.int32)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@triton.jit
def dot_a_trans_stride_kernel(A, B, C, A_stride, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    A_vals = tl.load(A + K_offs[:, None] * A_stride + M_offs[None, :], stride=A_stride)
    A_vals = tl.trans(A_vals)
    B_vals = tl.load(B + K_offs[:, None] * N + N_offs[None, :])
    C_vals = tl.dot(A_vals, B_vals, out_dtype=tl.int32)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@triton.jit
def dot_b_trans_stride_kernel(A, B, C, B_stride, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    A_vals = tl.load(A + M_offs[:, None] * K + K_offs[None, :])
    B_vals = tl.load(B + N_offs[:, None] * B_stride + K_offs[None, :], stride=B_stride)
    B_vals = tl.trans(B_vals)
    C_vals = tl.dot(A_vals, B_vals, out_dtype=tl.int32)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@print_result_decorator
def test_16x32_f16_dot():
    A = torch.randn((16, 32), dtype=torch.half, device="cuda")
    B = torch.randn((32, 16), dtype=torch.half, device="cuda")
    C = torch.zeros((16, 16), dtype=torch.half, device="cuda")
    F = dot_kernel[(1, )](A, B, C, 16, 16, 32)
    D = A @ B
    assert check_mlir(F, [(32, 0)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(32, 0)])


@triton.jit
def test_corex_sme_kernel(addrs, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, use_sme: tl.constexpr):
    A = tl.load(addrs).to(tl.pointer_type(tl.float16))
    B = tl.load(addrs + 1).to(tl.pointer_type(tl.float16))
    C = tl.load(addrs + 2).to(tl.pointer_type(tl.float16))
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    A_offset = A + M_offs[:, None] * K + K_offs[None, :]
    if use_sme:
        tl.corex_sme(A_offset, 32)
    A_vals = tl.load(A_offset)
    B_vals = tl.load(B + K_offs[:, None] * N + N_offs[None, :])
    C_vals = tl.dot(A_vals, B_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@triton.jit
def test_corex_stride_kernel(addrs, A_stride, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    A = tl.load(addrs).to(tl.pointer_type(tl.float16))
    B = tl.load(addrs + 1).to(tl.pointer_type(tl.float16))
    C = tl.load(addrs + 2).to(tl.pointer_type(tl.float16))
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    A_offset = A + M_offs[:, None] * K + K_offs[None, :]
    a_stride = tl.load(A_stride)
    A_vals = tl.load(A_offset, stride=a_stride)
    B_vals = tl.load(B + K_offs[:, None] * N + N_offs[None, :])
    C_vals = tl.dot(A_vals, B_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@print_result_decorator
def test_corex_stride():
    A = torch.randn((16, 32), dtype=torch.half, device="cuda")
    B = torch.randn((32, 16), dtype=torch.half, device="cuda")
    C = torch.zeros((16, 16), dtype=torch.half, device="cuda")
    addrs = [A.data_ptr(), B.data_ptr(), C.data_ptr()]
    addr_input = torch.tensor(addrs, device="cuda")
    A_stride = torch.tensor(32, dtype=torch.int32, device="cuda")
    F = test_corex_stride_kernel[(1, )](addr_input, A_stride, 16, 16, 32)
    D = A @ B
    assert check_mlir(F, [(64, 0)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(64, 0)])


@triton.jit
def dot_noncontig_kernel(A, B, C, TILE_M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, TILE_M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    physical_row = M_offs + tl.where(M_offs >= 16, TILE_M, 0)
    A_ptrs = A + physical_row[:, None] * K + K_offs[None, :]
    A_vals = tl.load(A_ptrs, stride=K)
    B_vals = tl.load(B + K_offs[:, None] * N + N_offs[None, :])
    C_vals = tl.dot(A_vals, B_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


# The rows the tile gathers are not a stride apart, so its origin cannot be
# derived from the row stride: the transfer has to take the address the pointer
# arithmetic produced.
@print_result_decorator
def test_noncontig_tile_dot():
    M, N, K = 64, 64, 64
    TILE_M = 32
    A = torch.randn((M, K), dtype=torch.half, device="cuda")
    B = torch.randn((K, N), dtype=torch.half, device="cuda")
    C = torch.zeros((TILE_M, N), dtype=torch.half, device="cuda")
    F = dot_noncontig_kernel[(1, )](A, B, C, TILE_M, N, K)
    D = torch.cat([A[0:16], A[48:64]], dim=0) @ B
    is_close = torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    assert is_close
    return is_close, check_mlir(F, [(K, N)])


@print_result_decorator
def test_corex_sme():
    A = torch.randn((16, 32), dtype=torch.half, device="cuda")
    B = torch.randn((32, 16), dtype=torch.half, device="cuda")
    C = torch.zeros((16, 16), dtype=torch.half, device="cuda")
    addrs = [A.data_ptr(), B.data_ptr(), C.data_ptr()]
    addr_input = torch.tensor(addrs, device="cuda")
    O = test_corex_sme_kernel[(1, )](addr_input, 16, 16, 32, 0)
    assert check_mlir(O, [(0, 0)])
    F = test_corex_sme_kernel[(1, )](addr_input, 16, 16, 32, 1)
    assert check_mlir(F, [(32, 0)])
    D = A @ B
    return torch.allclose(C, D, atol=1e-3, rtol=1e-3), check_mlir(F, [(32, 0)])


@print_result_decorator
def test_16x32_i8_dot():
    A = torch.randint(-127, 127, (64, 64), dtype=torch.int8, device="cuda")
    B = torch.randint(-127, 127, (64, 64), dtype=torch.int8, device="cuda")
    C = torch.zeros((64, 64), dtype=torch.int32, device="cuda")
    # A = torch.randn((16, 32), dtype=torch.half, device="cuda")
    F = dot_kernel[(1, )](A, B, C, 64, 64, 64)
    D = A.to(torch.float32) @ B.to(torch.float32)
    assert check_mlir(F, [(64, 64)])
    assert torch.allclose(C.to(torch.float32), D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(64, 64)])


@print_result_decorator
def test_16x32_f16_trans_dot():
    A = torch.randn((16, 32), dtype=torch.half, device="cuda")
    B = torch.randn((16, 32), dtype=torch.half, device="cuda")
    C = torch.zeros((16, 16), dtype=torch.half, device="cuda")
    F = dot_trans_kernel[(1, )](A, B, C, 16, 16, 32)
    D = A @ B.T
    assert check_mlir(F, [(32, 32)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(32, 32)])


@pytest.mark.parametrize(
    "trans_operand,M,N,K,num_warps",
    [
        ("a", 64, 64, 64, 1),
        ("b", 64, 32, 64, 1),
        ("a", 64, 64, 128, 4),
        ("b", 64, 64, 128, 4),
    ],
)
def test_i8_trans_dot_sme(trans_operand, M, N, K, num_warps):
    if trans_operand == "a":
        A = torch.randint(-8, 8, (K, M), dtype=torch.int8, device="cuda")
        B = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        ref = A.T.cpu().to(torch.int32) @ B.cpu().to(torch.int32)
        C = torch.empty((M, N), dtype=torch.int32, device="cuda")
        compiled = dot_a_trans_kernel[(1, )](A, B, C, M, N, K, num_warps=num_warps)
    else:
        A = torch.randint(-8, 8, (M, K), dtype=torch.int8, device="cuda")
        B = torch.randint(-8, 8, (N, K), dtype=torch.int8, device="cuda")
        ref = A.cpu().to(torch.int32) @ B.T.cpu().to(torch.int32)
        C = torch.empty((M, N), dtype=torch.int32, device="cuda")
        compiled = dot_trans_kernel[(1, )](A, B, C, M, N, K, num_warps=num_warps)

    assert check_mlir(compiled, [(USE_SME, USE_SME)])
    assert col8_intrinsic() in compiled.asm["llir"]
    torch.testing.assert_close(C.cpu(), ref, rtol=0, atol=0)


@pytest.mark.parametrize("trans_operand", ["a", "b"])
def test_i8_trans_dot_dynamic_stride(trans_operand):
    M = N = K = 64
    leading_dim = 128
    C = torch.empty((M, N), dtype=torch.int32, device="cuda")

    if trans_operand == "a":
        A_storage = torch.randint(-8, 8, (K, leading_dim), dtype=torch.int8, device="cuda")
        B = torch.randint(-8, 8, (K, N), dtype=torch.int8, device="cuda")
        ref = A_storage[:, :M].T.cpu().to(torch.int32) @ B.cpu().to(torch.int32)
        compiled = dot_a_trans_stride_kernel[(1, )](A_storage, B, C, A_storage.stride(0), M, N, K, num_warps=4)
    else:
        A = torch.randint(-8, 8, (M, K), dtype=torch.int8, device="cuda")
        B_storage = torch.randint(-8, 8, (N, leading_dim), dtype=torch.int8, device="cuda")
        ref = A.cpu().to(torch.int32) @ B_storage[:, :K].T.cpu().to(torch.int32)
        compiled = dot_b_trans_stride_kernel[(1, )](A, B_storage, C, B_storage.stride(0), M, N, K, num_warps=4)

    assert check_mlir(compiled, [(USE_SME, USE_SME)])
    assert "operandSegmentSizes = array<i32: 1, 0, 0, 1>" in compiled.asm["ttir"]
    assert col8_intrinsic() in compiled.asm["llir"]
    torch.testing.assert_close(C.cpu(), ref, rtol=0, atol=0)


@triton.jit
def loop_k_dot_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    K_offs = tl.arange(0, 32)
    N_offs = tl.arange(0, N)
    K_ITER = K // 32
    C_vals = tl.zeros((M, N), dtype=tl.float32)
    for k_iter in range(K_ITER):
        A_offs = A + k_iter * 32 + M_offs[:, None] * K + K_offs[None, :]
        B_offs = B + (k_iter * 32 + K_offs[:, None]) * N + N_offs[None, :]
        A_vals = tl.load(A_offs)
        B_vals = tl.load(B_offs)
        C_vals = tl.dot(A_vals, B_vals, C_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@print_result_decorator
def test_loop_k_dot():
    A = torch.randn((32, 256), dtype=torch.float16, device="cuda")
    B = torch.randn((256, 32), dtype=torch.float16, device="cuda")
    C = torch.zeros((32, 32), dtype=torch.float16, device="cuda")
    D = A @ B
    F = loop_k_dot_kernel[(1, )](A, B, C, 32, 32, 256, num_warps=1, num_stages=1)
    assert check_mlir(F, [(256, 32)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(256, 32)])


@triton.jit
def loop_k_dot_kernel2(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    K_offs = tl.arange(0, 32)
    N_offs = tl.arange(0, N)
    K_ITER = K // 32
    C_vals = tl.zeros((M, N), dtype=tl.float32)
    for k_iter in range(K_ITER):
        A_offs = A + M_offs[:, None] * K + K_offs[None, :] + k_iter * 32
        B_offs = B + k_iter * 32 * N + K_offs[:, None] * N + N_offs[None, :]
        A_vals = tl.load(A_offs)
        B_vals = tl.load(B_offs)
        C_vals = tl.dot(A_vals, B_vals, C_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@print_result_decorator
def test_loop_k_dot2():
    A = torch.randn((32, 256), dtype=torch.float16, device="cuda")
    B = torch.randn((256, 32), dtype=torch.float16, device="cuda")
    C = torch.zeros((32, 32), dtype=torch.float16, device="cuda")
    D = A @ B
    F = loop_k_dot_kernel2[(1, )](A, B, C, 32, 32, 256, num_warps=1, num_stages=1)
    # this case may get stride failed, cause can't get B stride
    assert check_mlir(F, [(256, 32)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(256, 32)])


@triton.jit
def loop_k_dot_kernel3(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    K_offs = tl.arange(0, 32)
    N_offs = tl.arange(0, N)
    K_ITER = K // 32
    C_vals = tl.zeros((M, N), dtype=tl.float32)
    A_base = A + M_offs[:, None] * K + K_offs[None, :]
    B_base = B + K_offs[:, None] * N + N_offs[None, :]
    for k_iter in range(K_ITER):
        A_offs = A_base + k_iter * 32
        B_offs = B_base + k_iter * 32 * N
        A_vals = tl.load(A_offs)
        B_vals = tl.load(B_offs)
        C_vals = tl.dot(A_vals, B_vals, C_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@print_result_decorator
def test_loop_k_dot3():
    A = torch.randn((32, 256), dtype=torch.float16, device="cuda")
    B = torch.randn((256, 32), dtype=torch.float16, device="cuda")
    C = torch.zeros((32, 32), dtype=torch.float16, device="cuda")
    D = A @ B
    F = loop_k_dot_kernel3[(1, )](A, B, C, 32, 32, 256, num_warps=1, num_stages=1)
    # this case may get stride failed, cause can't get B stride
    assert check_mlir(F, [(256, 32)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(256, 32)])


@triton.jit
def loop_n_dot_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    K_offs = tl.arange(0, K)
    N_offs = tl.arange(0, 32)
    N_ITER = N // 32
    A_offs = A + M_offs[:, None] * K + K_offs[None, :]
    A_vals = tl.load(A_offs)
    B_base = B + K_offs[:, None] * N + N_offs[None, :]
    for n_iter in range(N_ITER):
        B_offs = B_base + n_iter * 32
        B_vals = tl.load(B_offs)
        C_vals = tl.dot(
            A_vals,
            B_vals,
        )
        tl.store(C + M_offs[:, None] * N + N_offs[None, :] + n_iter * 32, C_vals)


@print_result_decorator
def test_loop_n_dot():
    A = torch.randn((32, 32), dtype=torch.float16, device="cuda")
    B = torch.randn((32, 256), dtype=torch.float16, device="cuda")
    C = torch.zeros((32, 256), dtype=torch.float16, device="cuda")
    D = A @ B
    F = loop_n_dot_kernel[(1, )](A, B, C, 32, 256, 32, num_warps=1, num_stages=1)
    assert check_mlir(F, [(32, 256)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(32, 256)])


@triton.jit
def dot_stride_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    A_vals = tl.load(A + M_offs[:, None] * (K * 2) + K_offs[None, :] * 2)
    B_vals = tl.load(B + K_offs[:, None] * (N * 2) + N_offs[None, :] * 2)
    C_vals = tl.dot(A_vals, B_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@print_result_decorator
def test_dot_stride():
    A = torch.randn((32, 64), dtype=torch.float16, device="cuda")
    B = torch.randn((32, 64), dtype=torch.float16, device="cuda")
    C = torch.zeros((32, 32), dtype=torch.float16, device="cuda")
    D = A[:, ::2] @ B[:, ::2]
    F = dot_stride_kernel[(1, )](A, B, C, 32, 32, 32, num_warps=1, num_stages=1)
    assert check_mlir(F, [(0, 0)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(0, 0)])


@triton.jit
def load_dot_kernel(A, B, C, R, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    K_vals = tl.load(R + K_offs)
    A_offs = A + K_vals[:, None] * K + K_offs[None, :]
    B_offs = B + K_offs[:, None] * N + K_vals[None, :]
    A_vals = tl.load(A_offs)
    B_vals = tl.load(B_offs)
    C_vals = tl.dot(A_vals, B_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@print_result_decorator
def test_load_dot():
    R = torch.arange(0, 32, dtype=torch.int32, device="cuda")
    A = torch.randn((32, 32), dtype=torch.float16, device="cuda")
    B = torch.randn((32, 32), dtype=torch.float16, device="cuda")
    C = torch.zeros((32, 32), dtype=torch.float16, device="cuda")
    D = A @ B
    F = load_dot_kernel[(1, )](A, B, C, R, 32, 32, 32)
    assert check_mlir(F, [(0, 0)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(0, 0)])


@triton.jit
def multi_use_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    K_offs = tl.arange(0, K)
    A_offs = A + M_offs[:, None] * K + K_offs[None, :]
    B_offs = B + K_offs[:, None] * N + N_offs[None, :]
    A_vals = tl.load(A_offs)
    B_vals = tl.load(B_offs)
    C_vals = tl.dot(A_vals, B_vals)
    C_vals += A_vals
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@print_result_decorator
def test_multi_use_dot():
    A = torch.randn((32, 32), dtype=torch.float16, device="cuda")
    B = torch.randn((32, 32), dtype=torch.float16, device="cuda")
    C = torch.zeros((32, 32), dtype=torch.float16, device="cuda")
    D = A @ B + A
    F = multi_use_kernel[(1, )](A, B, C, 32, 32, 32)
    # A also feeds C += A. Mixed 16-bit readers now share one SME tile, so
    # both operands report a non-zero useSme (was (0, 32) before sharing).
    assert check_mlir(F, [(32, 32)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(32, 32)])


@triton.jit
def vllm_paged_attention_fwd(
    output,
    query,
    key_cache,
    value_cahe,
    block_tables,
    context_lens,
    query_stride,
    block_tables_stride,
    kv_block_stride,
    kv_head_stride,
    scale,
    num_kv_group: tl.constexpr,
    head_size: tl.constexpr,
    block_size: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    head_offs = tl.arange(0, head_size)
    kv_group_offs = tl.arange(0, 16)
    block_offs = tl.arange(0, block_size)
    context_len = tl.load(context_lens + batch_idx)
    num_blocks = (context_len + block_size - 1) // block_size
    # 16xhead_size
    query_vals = tl.load(query + batch_idx * query_stride + kv_head_idx * num_kv_group * head_size +
                         kv_group_offs[:, None] * head_size + head_offs[None, :])
    block_tables_base = block_tables + batch_idx * block_tables_stride
    key_cache = key_cache + kv_head_idx * kv_head_stride
    value_cache = value_cahe + kv_head_idx * kv_head_stride
    min_val = -float("inf")
    qk_max = tl.full((16, ), min_val, dtype=tl.float32)
    sum_exp = tl.zeros((16, block_size), dtype=tl.float32)
    sum_exp_dot = tl.zeros((16, head_size), dtype=tl.float32)
    key_base = key_cache + block_offs[:, None] * head_size + head_offs[None, :]
    val_base = value_cache + block_offs[:, None] * head_size + head_offs[None, :]
    # tl.store(output, num_blocks,)
    for block_idx in range(num_blocks):
        if block_idx == num_blocks - 1:
            mask = block_size - 1
            block_res = ((context_len - 1) & mask) + 1
        else:
            block_res = 16
        physical_block_idx = tl.load(block_tables_base + block_idx)
        key_offs = key_base + physical_block_idx * kv_block_stride
        # block_size x head_size
        # head_size x block_size
        key_vals = tl.trans(tl.load(key_offs, ))
        # 16 x head_size @ head_size x block_size = 16 x block_size
        qk = tl.dot(query_vals, key_vals) * scale
        qk = tl.where(block_offs[None, :] < block_res, qk, min_val)
        # 16
        new_max = tl.max(qk, axis=1)
        new_max = tl.maximum(qk_max, new_max)
        scale_factor = tl.exp(qk_max - new_max)
        qk_max = new_max
        sum_exp *= scale_factor[:, None]
        sum_exp_dot *= scale_factor[:, None]
        qk_exp = tl.exp(qk - qk_max[:, None])
        sum_exp += qk_exp
        val_offs = val_base + physical_block_idx * kv_block_stride
        # block_size x head_size
        val_vals = tl.load(val_offs)
        sum_exp_dot = tl.dot(qk_exp.to(tl.float16), val_vals, sum_exp_dot)
        # tl.store(output + kv_group_offs[:, None] * head_size + head_offs[None, :], sum_exp_dot)

    # # tl.store(output + kv_group_offs[:, None] * head_size + head_offs[None, :], sum_exp_dot)
    sum_exp_sum = tl.sum(sum_exp, axis=1)
    # tl.store(output + kv_group_offs, sum_exp_sum)
    sum_exp_dot /= sum_exp_sum[:, None]
    # tl.store(output + kv_group_offs[:, None] * head_size + head_offs[None, :], sum_exp_dot)
    tl.store(
        output + batch_idx * query_stride + (kv_head_idx * num_kv_group + kv_group_offs[:, None]) * head_size +
        head_offs[None, :], sum_exp_dot, mask=kv_group_offs[:, None] < num_kv_group)


def vllm_paged_attention_triton(
    output,
    query,  # (batch_size, num_head, head_size)
    key_cache,  # (num_blocks, num_kv_heads, block_size, head_size),
    value_cache,  # (num_blocks, num_kv_heads, block_size, head_size),
    num_kv_heads,  # (batch_size)
    scale,  # (batch_size, )
    block_tables,
    context_lens,
    block_size,
    max_context_len,
):
    batch_size, num_heads, head_size = query.shape
    _, num_kv_heads, block_size, _ = key_cache.shape
    num_kv_group = num_heads // num_kv_heads
    grid = [batch_size, num_kv_heads]
    block_tables_stride = block_tables.stride(0)
    kv_block_stride = key_cache.stride(0)
    kv_head_stride = key_cache.stride(1)
    query_stride = query.stride(0)
    num_warps = 1
    F = vllm_paged_attention_fwd[grid](output, query, key_cache, value_cache, block_tables, context_lens, query_stride,
                                       block_tables_stride, kv_block_stride, kv_head_stride, scale, num_kv_group,
                                       head_size, block_size, num_warps=num_warps, num_stages=1)
    return F


@print_result_decorator
def test_vllm_paged_attention():
    batch_size = 256
    num_kv_heads = 2
    num_heads = 32
    block_size = 16
    head_size = 128
    num_blocks = 81920
    scale = float(1.0 / (head_size**0.5))
    query = torch.randn(batch_size, num_heads, head_size, dtype=torch.float16, device="cuda")
    output = torch.empty_like(query)
    key_block_shape = (num_kv_heads, block_size, head_size)
    key_cache = torch.randn(size=(num_blocks, *key_block_shape), dtype=torch.float16, device="cuda")
    value_block_shape = (num_kv_heads, block_size, head_size)
    value_cache = torch.randn(size=(num_blocks, *value_block_shape), dtype=torch.float16, device="cuda")
    context_len = 4096
    block_tables = []

    for _ in range(batch_size):
        block_table = [random.randint(0, num_blocks - 1) for _ in range((context_len + block_size - 1) // block_size)]
        block_tables.append(block_table)

    block_tables = torch.tensor(block_tables, dtype=torch.int, device="cuda")
    b_seq_len = torch.full((batch_size, ), context_len, dtype=torch.int32, device="cuda")
    F = vllm_paged_attention_triton(
        output,
        query,
        key_cache,
        value_cache,
        num_kv_heads,
        scale,
        block_tables,
        b_seq_len,
        block_size,
        context_len,
    )
    assert check_mlir(F, [(128, 128), (0, 128)])
    return True, check_mlir(F, [(128, 128), (0, 128)])


@triton.jit
def ceil_div(x, y):
    return (x + y - 1) // y


@triton.jit
def _fwd_batch_mla_paged_attention_stage1(q_nope, q_pe, ckv_cache, kpe_cache, out, kv_indices, q_indptr, kv_indptr,
                                          partial_indptr, q_start_ptr, kv_start_ptr, kv_end_ptr, work_indptr,
                                          partial_o_ptr, partial_lse_ptr, page_size: tl.constexpr,
                                          num_heads: tl.constexpr, head_dim_ckv: tl.constexpr,
                                          head_dim_kpe: tl.constexpr, scale: tl.constexpr,
                                          CTA_TILE_Q: tl.constexpr = 64, TILE_KV: tl.constexpr = 16):
    bx = tl.program_id(0)
    by = tl.program_id(1)
    cta_tile_q_off = tl.arange(0, CTA_TILE_Q)
    tile_kv_off = tl.arange(0, TILE_KV)
    head_ckv_off = tl.arange(0, head_dim_ckv)
    head_kpe_off = tl.arange(0, head_dim_kpe)
    work_start = tl.load(work_indptr + by)
    work_end = tl.load(work_indptr + by + 1)
    mask = TILE_KV - 1
    min_val = -float("inf")
    for work_idx in range(work_start, work_end):
        q_idx = tl.load(q_indptr + work_idx)
        q_start = tl.load(q_start_ptr + work_idx)
        kv_start = tl.load(kv_start_ptr + work_idx)
        kv_end = tl.load(kv_end_ptr + work_idx)
        ceil_kv_end = ceil_div(kv_end, TILE_KV) * TILE_KV
        partial_idx = tl.load(partial_indptr + work_idx)
        kv_idx = tl.load(kv_indptr + work_idx)
        batch_q_nope = tl.load(q_nope + q_idx * num_heads * head_dim_ckv + (q_start + bx * CTA_TILE_Q) * head_dim_ckv +
                               cta_tile_q_off[:, None] * head_dim_ckv + head_ckv_off[None, :])
        batch_q_pe = tl.load(q_pe + q_idx * num_heads * head_dim_kpe + (q_start + bx * CTA_TILE_Q) * head_dim_kpe +
                             cta_tile_q_off[:, None] * head_dim_kpe + head_kpe_off[None, :])
        kv_load_cnt = (ceil_kv_end - kv_start) // TILE_KV
        qk_max = tl.full(
            (CTA_TILE_Q, ),
            min_val,
            dtype=tl.float32,
        )
        sum_exp = tl.zeros(
            (CTA_TILE_Q, TILE_KV),
            dtype=tl.float32,
        )
        sum_exp_dot = tl.zeros(
            (CTA_TILE_Q, head_dim_ckv),
            dtype=tl.float32,
        )
        log2e = 1.4426950408889634073599246810019
        for kv_load_idx in range(kv_load_cnt):
            if kv_load_idx == kv_load_cnt - 1:
                block_res = ((kv_end - 1) & mask) + 1
            else:
                block_res = TILE_KV
            kv_base_off = (kv_start + kv_load_idx * TILE_KV)
            tile_loc = kv_base_off // page_size
            kv_page_idx = kv_base_off % page_size
            page_idx = tl.load(kv_indices + kv_idx + tile_loc)
            # num_pages, pages_size, head_dim_ckv
            tile_ckv = tl.load(ckv_cache + page_idx * page_size * head_dim_ckv + kv_page_idx * head_dim_ckv +
                               tile_kv_off[None, :] * head_dim_ckv + head_ckv_off[:, None])
            # num_pages, pages_size, head_dim_kpe
            tile_kpe = tl.load(kpe_cache + page_idx * page_size * head_dim_kpe + kv_page_idx * head_dim_kpe +
                               tile_kv_off[None, :] * head_dim_kpe + head_kpe_off[:, None])
            qk = tl.dot(batch_q_nope, tile_ckv)
            qk += tl.dot(batch_q_pe, tile_kpe)
            qk *= scale
            tmp = tile_kv_off[None, :] < block_res
            qk = tl.where(tmp, qk, min_val)
            new_max = tl.max(qk, axis=1)
            new_max = tl.maximum(qk_max, new_max)
            qk_diff = qk_max - new_max
            scale_factor = tl.exp(qk_diff)
            qk_max = new_max
            sum_exp *= scale_factor[:, None]
            sum_exp_dot *= scale_factor[:, None]
            qk -= qk_max[:, None]
            qk_exp = tl.exp(qk)
            sum_exp += qk_exp
            qk_exp = qk_exp.to(tile_ckv.dtype)
            sum_exp_dot = tl.dot(qk_exp, tile_ckv.T, sum_exp_dot)
        sum_exp_sum = tl.sum(sum_exp, axis=1)
        sum_exp_dot /= sum_exp_sum[:, None]
        if partial_idx == -1:
            tl.store(
                out + q_idx * num_heads * head_dim_ckv + (q_start + bx * CTA_TILE_Q) * head_dim_ckv +
                cta_tile_q_off[:, None] * head_dim_ckv + head_ckv_off[None, :], sum_exp_dot)
        else:
            tl.store(
                partial_o_ptr + partial_idx * head_dim_ckv + bx * CTA_TILE_Q * head_dim_ckv +
                cta_tile_q_off[:, None] * head_dim_ckv + head_ckv_off[None, :], sum_exp_dot)
            tl.store(partial_lse_ptr + partial_idx + bx * CTA_TILE_Q + cta_tile_q_off,
                     qk_max * log2e + tl.log(sum_exp_sum) * log2e)


@print_result_decorator
def test_batch_mla():
    capability = torch.cuda.get_device_capability()
    if capability == (8, 0):
        pytest.skip("QS do not support load result used by both TransOp and DotOp when dtype=float32 for now.")
    kv_len = [128, 1275, 1275, 1273]
    qo_len = [125, 1, 1, 1]
    num_heads = 128
    page_size = 256
    head_dim_ckv = 512
    head_dim_kpe = 64
    dtype = torch.float16
    batch_size = len(kv_len)
    q_nope = torch.randn(sum(qo_len), num_heads, head_dim_ckv, dtype=torch.float16, device="cuda").to(dtype) * 0.1
    q_pe = torch.randn(sum(qo_len), num_heads, head_dim_kpe, dtype=torch.float16, device="cuda").to(dtype) * 0.1
    page_nums = [math.ceil(x / page_size) for x in kv_len]
    total_pages = 128
    ckv = torch.randn(
        total_pages,
        page_size,
        head_dim_ckv,
        dtype=torch.float16,
        device="cuda",
    ).to(dtype) * 0.1
    kpe = torch.randn(
        total_pages,
        page_size,
        head_dim_kpe,
        dtype=torch.float16,
        device="cuda",
    ).to(dtype) * 0.1
    sm_scale = 0.1352337788608801
    total_q = sum(qo_len)
    q_indptr = torch.arange(0, total_q, dtype=torch.int32, device="cuda")
    kv_indptr_base = torch.cumsum(
        torch.tensor([
            0,
        ] + page_nums, dtype=torch.int32, device="cuda"),
        dim=0,
    ).to(torch.int32)
    kv_indices = torch.randint(0, 1, (kv_indptr_base[-1].item(), ), dtype=torch.int32, device="cuda")
    batch_ids = torch.repeat_interleave(
        torch.arange(batch_size, device="cuda"),
        torch.tensor(qo_len, dtype=torch.int32, device="cuda"),
    ).to(torch.int32)
    kv_indptr = kv_indptr_base[batch_ids]
    # kv_lens = torch.tensor(kv_len, dtype=torch.int32, device="cuda")
    # bsz_tensor = torch.tensor([batch_size, ], dtype=torch.int32, device="cuda")
    out = torch.empty_like(q_nope)
    partial_indptr = torch.full((total_q, ), -1, dtype=torch.int32, device="cuda")
    q_start_ptr = torch.zeros((total_q, ), dtype=torch.int32, device="cuda")
    kv_start_ptr = torch.zeros((total_q, ), dtype=torch.int32, device="cuda")
    kv_len_tensor = torch.tensor(kv_len, dtype=torch.int32, device="cuda")
    kv_end_ptr = kv_len_tensor[batch_ids]
    work_indptr = torch.tensor([0, 16, 32, 48, 64, 80, 96, 112, 128], dtype=torch.int32, device="cuda")
    partial_o_ptr = torch.zeros((7077888, ), dtype=torch.float32, device="cuda")
    partial_lse_ptr = torch.zeros((27000832, ), dtype=torch.float32, device="cuda")

    F = _fwd_batch_mla_paged_attention_stage1[2, 8](q_nope, q_pe, ckv, kpe, out, kv_indices, q_indptr, kv_indptr,
                                                    partial_indptr, q_start_ptr, kv_start_ptr, kv_end_ptr, work_indptr,
                                                    partial_o_ptr, partial_lse_ptr, page_size, num_heads, head_dim_ckv,
                                                    head_dim_kpe, sm_scale, num_warps=8, num_stages=1)
    assert check_mlir(F, [(512, 512), (64, 64), (0, 512)])
    return True, check_mlir(F, [(512, 512), (64, 64), (0, 512)])


@triton.jit
def nested_kernel_d2(A, B, C, M_offs, N_offs, K_offs, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    A_vals = tl.load(A + M_offs[:, None] * K + K_offs[None, :])
    B_vals = tl.load(B + K_offs[:, None] * N + N_offs[None, :])
    C_vals = tl.dot(A_vals, B_vals)
    tl.store(C + M_offs[:, None] * N + N_offs[None, :], C_vals)


@triton.jit
def nested_kernel_d1(A, B, C, M_offs, N_offs, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    K_offs = tl.arange(0, K)
    nested_kernel_d2(A, B, C, M_offs, N_offs, K_offs, M, N, K)


@triton.jit
def nested_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    M_offs = tl.arange(0, M)
    N_offs = tl.arange(0, N)
    nested_kernel_d1(A, B, C, M_offs, N_offs, M, N, K)


def test_nested_dot():
    M, N, K = 16, 16, 32
    dtype = torch.half
    A = torch.randn((M, K), dtype=dtype, device='cuda')
    B = torch.randn((K, N), dtype=dtype, device='cuda')
    C = torch.randn((M, N), dtype=dtype, device='cuda')
    F = nested_kernel[(1, )](A, B, C, M, N, K)
    D = A @ B
    assert check_mlir(F, [(32, 0)])
    assert torch.allclose(C, D, atol=1e-3, rtol=1e-3)
    return True, check_mlir(F, [(32, 0)])


@triton.jit
def mask_sme_kernel(q_ptr, k_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, mask: tl.constexpr,
                    other: tl.constexpr, outTy: tl.constexpr):

    rm = tl.arange(0, M)  # (M,)
    rk = tl.arange(0, K)  # (K,)

    q_ptrs = q_ptr + rm[:, None] * K + rk[None, :]
    # With mask load
    q = tl.load(q_ptrs, mask=rk[None, :] < mask, other=other)

    cn = tl.arange(0, N)
    k_ptrs = k_ptr + rk[:, None] + cn[None, :] * K
    bk = tl.load(k_ptrs, mask=rk[:, None] < mask, other=other)

    acc = tl.dot(q, bk)  # (M, N)
    o_ptrs = o_ptr + rm[:, None] * N + cn[None, :]
    tl.store(o_ptrs, acc.to(outTy))


@triton.jit
def mask_sme_pipeline_kernel(a_ptr, b_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                             VALID_K: tl.constexpr, BLOCK_K: tl.constexpr):
    rm = tl.arange(0, M)
    rn = tl.arange(0, N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((M, N), tl.float32)
    for k in tl.range(0, K, BLOCK_K, num_stages=2):
        kk = k + rk
        a = tl.load(a_ptr + rm[:, None] * K + kk[None, :], mask=kk[None, :] < VALID_K, other=0.0)
        b = tl.load(b_ptr + kk[:, None] * N + rn[None, :], mask=kk[:, None] < VALID_K, other=0.0)
        acc += tl.dot(a, b)
    tl.store(o_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


@print_result_decorator
def test_mask_sme():
    pytest.skip("tl.dot mask do not support on corex now")
    M, K, N = 64, 256, 64
    mask = K // 2
    other = 3.0
    #fp16 test case
    q = torch.randn((M, K), dtype=torch.float16, device="cuda")
    k = torch.randn((N, K), dtype=torch.float16, device="cuda")
    out = torch.empty((M, N), dtype=torch.float16, device="cuda")

    q_ref = q.clone()
    k_ref = k.clone()
    q_ref[:, mask:] = other
    k_ref[:, mask:] = other
    ref = q_ref @ k_ref.T

    F = mask_sme_kernel[(1, )](q, k, out, M, N, K, mask=mask, other=other, outTy=tl.float16)
    assert check_mlir(F, [(256, 256)])
    assert torch.allclose(ref, out)
    #int8 test case
    q_8 = torch.randint(-128, 127, (M, K), dtype=torch.int8, device="cuda")
    k_8 = torch.randint(-128, 127, (N, K), dtype=torch.int8, device="cuda")
    out_8 = torch.empty((M, N), dtype=torch.int32, device="cuda")
    q_ref8 = q_8.clone()
    k_ref8 = k_8.clone()
    q_ref8[:, mask:] = other
    k_ref8[:, mask:] = other
    ref_8 = q_ref8 @ k_ref8.T

    I = mask_sme_kernel[(1, )](q_8, k_8, out_8, M, N, K, mask=mask, other=other, outTy=tl.int32)
    assert check_mlir(I, [(256, 256)])
    assert torch.equal(ref_8, out_8)
    return True, True


@print_result_decorator
def test_mask_sme_pipeline():
    pytest.skip("tl.dot mask do not support on corex now")
    M, N, K, VALID_K, BLOCK_K = 64, 64, 256, 224, 64
    a = torch.randn((M, K), dtype=torch.float16, device="cuda")
    b = torch.randn((K, N), dtype=torch.float16, device="cuda")
    out = torch.empty((M, N), dtype=torch.float16, device="cuda")
    a_ref = a.clone()
    b_ref = b.clone()
    a_ref[:, VALID_K:] = 0
    b_ref[VALID_K:, :] = 0
    ref = a_ref @ b_ref

    compiled = mask_sme_pipeline_kernel[(1, )](a, b, out, M, N, K, VALID_K, BLOCK_K, num_stages=3)
    # Only B keeps the SME path here: A masks its contiguous K dimension, which
    # leaves the pointer short of the contiguity the gather needs.
    assert check_mlir(compiled, [(0, USE_SME)])
    assert torch.allclose(ref, out, atol=1e-2, rtol=1e-2)
    return True, True


@triton.jit
def _masked_load_no_other_kernel(in_ptr, out_ptr, in_size, OUT_SIZE: tl.constexpr):
    offsets = tl.arange(0, OUT_SIZE)
    mask = offsets < in_size
    # NOTE: no `other` argument -> exercises the implicit-default path.
    x = tl.load(in_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x.to(tl.float32))


@pytest.mark.parametrize("dtype", [torch.float8_e5m2, torch.float8_e4m3fn, torch.float16, torch.int8])
@pytest.mark.parametrize("size_diff", [0, 1, 4])
def test_masked_load_no_other(dtype, size_diff):
    """Masked load without `other` must compile and zero-fill masked lanes.
    """
    out_size = 256
    in_size = out_size - size_diff

    torch.manual_seed(0)
    if dtype == torch.int8:
        inp = torch.randint(-64, 64, (in_size, ), dtype=dtype, device="cuda")
    else:
        inp = torch.randn(in_size, dtype=torch.float32, device="cuda").to(dtype)
    out = torch.empty(out_size, dtype=torch.float32, device="cuda")

    _masked_load_no_other_kernel[(1, )](inp, out, in_size, OUT_SIZE=out_size, num_warps=4, num_stages=1)
    torch.cuda.synchronize()

    ref = torch.zeros(out_size, dtype=torch.float32, device="cuda")
    ref[:in_size] = inp.to(torch.float32)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


# Copied from FlagGems flash_mla
@triton.heuristics(values={
    "EVEN_H": lambda META: META["head_num"] % META["BLOCK_H"] == 0,
})
@triton.jit
def flash_mla_attn_kernel(
    Q_ptr,
    Kv_cache,
    Req_to_tokens,
    B_seq_len,
    O,
    sm_scale,
    head_num,
    stride_q_bs,
    stride_q_h,
    stride_kv_bs,
    stride_req_to_tokens_bs,
    stride_o_b,
    stride_o_h,
    stride_o_s,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_H: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM_V: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    cur_head_id = tl.program_id(0)
    cur_batch_id = tl.program_id(1)
    Req_to_tokens += stride_req_to_tokens_bs * cur_batch_id

    cur_head = cur_head_id * BLOCK_H + tl.arange(0, BLOCK_H)

    offs_d_ckv = tl.arange(0, HEAD_DIM_V)
    offs_q_nope = (cur_batch_id * stride_q_bs + cur_head[:, None] * stride_q_h + offs_d_ckv[None, :])

    offs_d_kpe = tl.arange(HEAD_DIM_V, HEAD_DIM)
    offs_q_pe = (cur_batch_id * stride_q_bs + cur_head[:, None] * stride_q_h + offs_d_kpe[None, :])

    if EVEN_H:
        q_nope = tl.load(Q_ptr + offs_q_nope)
        q_pe = tl.load(Q_ptr + offs_q_pe)
    else:
        mask_head = cur_head < head_num
        q_nope = tl.load(Q_ptr + offs_q_nope, mask=mask_head[:, None])
        q_pe = tl.load(Q_ptr + offs_q_pe, mask=mask_head[:, None])

    e_max = tl.full([BLOCK_H], value=float("-inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM_V], dtype=tl.float32)

    cur_batch_seq_len = tl.load(B_seq_len + cur_batch_id)
    loop_time = cur_batch_seq_len // BLOCK_N
    remainder = cur_batch_seq_len % BLOCK_N
    offs_n = tl.arange(0, BLOCK_N)
    for i in range(0, loop_time):
        kv_page_number = tl.load(Req_to_tokens + offs_n // PAGE_SIZE)
        kv_loc = kv_page_number * PAGE_SIZE + offs_n % PAGE_SIZE
        offs_v_c = kv_loc[:, None] * stride_kv_bs + offs_d_ckv[None, :]
        v_c = tl.load(Kv_cache + offs_v_c)
        k_c = tl.trans(v_c)

        qk = tl.dot(q_nope, k_c)  # qk_nope

        offs_k_pe = kv_loc[None, :] * stride_kv_bs + offs_d_kpe[:, None]
        k_pe = tl.load(Kv_cache + offs_k_pe)

        qk = tl.dot(q_pe, k_pe, acc=qk)  # qk_rope
        qk *= sm_scale

        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max[:, None])
        acc *= re_scale[:, None]
        acc = tl.dot(p.to(v_c.dtype), v_c, acc=acc)

        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max
        offs_n += BLOCK_N

    if remainder:
        mask_kvsplit = offs_n < cur_batch_seq_len
        kv_page_number = tl.load(
            Req_to_tokens + offs_n // PAGE_SIZE,
            mask=mask_kvsplit,
            other=0,
        )
        kv_loc = kv_page_number * PAGE_SIZE + offs_n % PAGE_SIZE
        offs_v_c = kv_loc[:, None] * stride_kv_bs + offs_d_ckv[None, :]
        v_c = tl.load(Kv_cache + offs_v_c, mask=mask_kvsplit[:, None], other=0.0)
        k_c = tl.trans(v_c)

        qk = tl.dot(q_nope, k_c)  # qk_nope

        offs_k_pe = kv_loc[None, :] * stride_kv_bs + offs_d_kpe[:, None]
        k_pe = tl.load(Kv_cache + offs_k_pe, mask=mask_kvsplit[None, :], other=0.0)

        qk = tl.dot(q_pe, k_pe, acc=qk)  # qk_rope
        qk *= sm_scale

        qk = tl.where(mask_kvsplit[None, :], qk, float("-inf"))

        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max[:, None])
        acc *= re_scale[:, None]
        acc = tl.dot(p.to(v_c.dtype), v_c, acc=acc)

        e_sum = e_sum * re_scale + tl.sum(p, 1)

    offs_o = (cur_batch_id * stride_o_b + cur_head[:, None] * stride_o_h + offs_d_ckv[None, :])
    if EVEN_H:
        tl.store(
            O + offs_o,
            acc / e_sum[:, None],
        )
    else:
        tl.store(O + offs_o, acc / e_sum[:, None], mask=mask_head[:, None])


def _flash_mla_cal_diff(x: torch.Tensor, y: torch.Tensor, name: str) -> None:
    # Cast via CPU: iluvatar GPU bf16->float64 incorrectly yields zeros.
    x, y = x.cpu().double(), y.cpu().double()
    RMSE = ((x - y) * (x - y)).mean().sqrt().item()
    cos_diff = 1 - 2 * (x * y).sum().item() / max((x * x + y * y).sum().item(), 1e-12)
    amax_diff = (x - y).abs().max().item()
    assert cos_diff < 1e-5, f"{name}: {cos_diff=}, {RMSE=}, {amax_diff=}"


def _flash_mla_scaled_dot_product_attention(query, key, value, h_q, h_kv, is_causal=False):
    query = query.float()
    key = key.float()
    value = value.float()
    key = key.repeat_interleave(h_q // h_kv, dim=0)
    value = value.repeat_interleave(h_q // h_kv, dim=0)
    attn_weight = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
    if is_causal:
        s_q = query.shape[-2]
        s_k = key.shape[-2]
        attn_bias = torch.zeros(s_q, s_k, dtype=query.dtype, device=query.device)
        temp_mask = torch.ones(s_q, s_k, dtype=torch.bool, device=query.device).tril(diagonal=s_k - s_q)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_weight += attn_bias
    lse = attn_weight.logsumexp(dim=-1)
    attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32)
    return attn_weight @ value, lse


def _flash_mla_ref(
    q,
    block_table,
    blocked_k,
    max_seqlen_pad,
    block_size,
    b,
    s_q,
    cache_seqlens,
    h_q,
    h_kv,
    d,
    dv,
    causal,
):
    device = q.device
    blocked_v = blocked_k[..., :dv]
    out = torch.empty(b, s_q, h_q, dv, dtype=torch.float32, device=device)
    lse = torch.empty(b, h_q, s_q, dtype=torch.float32, device=device)
    for i in range(b):
        begin = i * max_seqlen_pad
        end = begin + cache_seqlens[i]
        O, LSE = _flash_mla_scaled_dot_product_attention(
            q[i].transpose(0, 1),
            blocked_k.view(-1, h_kv, d)[begin:end].transpose(0, 1),
            blocked_v.view(-1, h_kv, dv)[begin:end].transpose(0, 1),
            h_q=h_q,
            h_kv=h_kv,
            is_causal=causal,
        )
        out[i] = O.transpose(0, 1)
        lse[i] = LSE
    return out, lse


@print_result_decorator
def test_flash_mla_for_if_q_reuse():
    """flash_mla for/if Q SME reuse: shared must stay within 128KB."""
    # Same dims as FlagGems flash_mla Iluvatar path; small batch, seqlen with remainder.
    b, s_q, h_q, h_kv, d, dv = 2, 1, 32, 1, 576, 512
    block_size, dtype = 64, torch.bfloat16
    seqlen = 2 * 64 + 17
    cache_seqlens = torch.full((b, ), seqlen, dtype=torch.int32, device="cuda")
    max_seqlen_pad = triton.cdiv(seqlen, 256) * 256
    q = torch.randn([b, s_q, h_q, d], dtype=dtype, device="cuda")
    block_table = torch.arange(b * max_seqlen_pad // block_size, dtype=torch.int32,
                               device="cuda").view(b, max_seqlen_pad // block_size)
    blocked_k = torch.randn([block_table.numel(), block_size, h_kv, d], dtype=dtype, device="cuda")

    q_in = q.view([-1, h_q, d]).contiguous()
    kv_in = blocked_k.view([-1, d]).contiguous()
    o = torch.empty([b * s_q, h_q, dv], dtype=dtype, device="cuda")
    sm_scale = 1 / math.sqrt(d)
    BLOCK_H, BLOCK_N = 32, 64
    grid = (triton.cdiv(h_q, BLOCK_H), b)
    F = flash_mla_attn_kernel[grid](
        q_in,
        kv_in,
        block_table,
        cache_seqlens,
        o,
        sm_scale,
        h_q,
        q_in.stride(0),
        q_in.stride(1),
        kv_in.stride(-2),
        block_table.stride(0),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        PAGE_SIZE=block_size,
        HEAD_DIM_V=dv,
        HEAD_DIM=d,
        num_warps=8,
        num_stages=1,
    )

    assert F.metadata.shared <= 131072, (f"shared OOM regression: required {F.metadata.shared}, limit 131072")
    assert check_mlir(F, [
        (576, 576),
        (576, 576),
        (0, 576),
        (576, 0),
        (576, 0),
        (0, 0),
    ])

    ref_out, _ = _flash_mla_ref(
        q.cpu(),
        block_table.cpu(),
        blocked_k.cpu(),
        max_seqlen_pad,
        block_size,
        b,
        s_q,
        cache_seqlens.cpu(),
        h_q,
        h_kv,
        d,
        dv,
        True,
    )
    _flash_mla_cal_diff(o.view(b, s_q, h_q, dv), ref_out, "out")
    return True, True


# -----------------------------------------------------------------------------
# use_sme check: `use_sme` is True iff the kernel (or a transitive callee)
# mentions a dot at all. It is a substring-style check kept for back-compat.
# -----------------------------------------------------------------------------
# CASE 1: main is jitted before helper exists
@triton.jit
def main_before_helper(x, y, out):
    offs = tl.arange(0, 16)
    a = tl.load(x + offs[:, None] * 16 + offs[None, :])
    b = tl.load(y + offs[:, None] * 16 + offs[None, :])
    c = helper_defined_later(a, b)
    tl.store(out + offs[:, None] * 16 + offs[None, :], c)


@triton.jit
def helper_defined_later(a, b):
    return tl.dot(a, b)


def test_use_sme_forward_reference():
    assert main_before_helper.use_sme is True
    assert helper_defined_later.use_sme is True


# CASE 2: helper is jitted before main
@triton.jit
def helper_defined_first(a, b):
    return tl.dot(a, b)


@triton.jit
def main_after_helper(x, y, out):
    offs = tl.arange(0, 16)
    a = tl.load(x + offs[:, None] * 16 + offs[None, :])
    b = tl.load(y + offs[:, None] * 16 + offs[None, :])
    c = helper_defined_first(a, b)
    tl.store(out + offs[:, None] * 16 + offs[None, :], c)


def test_use_sme_normal_order():
    assert main_after_helper.use_sme is True
    assert helper_defined_first.use_sme is True


# CASE 3: no dot
@triton.jit
def pure_copy(x, out):
    offs = tl.arange(0, 16)
    tl.store(out + offs, tl.load(x + offs))


def test_use_sme_no_dot():
    assert pure_copy.use_sme is False


# CASE 4: cached_property is computed once, then invalidated when src changes.
def test_use_sme_invalidated_when_src_changes():

    @triton.jit
    def stub(x, out):
        offs = tl.arange(0, 16)
        tl.store(out + offs, tl.load(x + offs))

    assert stub.use_sme is False
    assert "use_sme" in stub.__dict__

    # 3.6 blocks direct `stub.src = ...`; go through the invalidating setter.
    new_src = stub.src.replace("tl.store", "# dot\n    tl.store")
    stub._unsafe_update_src(new_src)
    assert "use_sme" not in stub.__dict__, "src is changed, use_sme should be invalidated"
    assert stub.use_sme is True, "new src string contains 'dot', should be True"


# -----------------------------------------------------------------------------
# dot_found / dot_all_strided check: `dot_found` tells whether a real dot
# exists, `dot_all_strided` tells whether every load feeding a dot operand
# carries an explicit `stride=` argument. The SME cache fast-path triggers only
# when both are True.
# -----------------------------------------------------------------------------
# CASE 1: both dot operand loads carry an explicit stride -> all strided
@triton.jit
def dot_all_strided(A, B, C, sa, sb, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    a = tl.load(A + m[:, None] * K + k[None, :], stride=sa)
    b = tl.load(B + k[:, None] * N + n[None, :], stride=sb)
    c = tl.dot(a, b)
    tl.store(C + m[:, None] * N + n[None, :], c)


# CASE 2: one operand load is missing the stride -> False
@triton.jit
def dot_partial_strided(A, B, C, sa, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    a = tl.load(A + m[:, None] * K + k[None, :], stride=sa)
    b = tl.load(B + k[:, None] * N + n[None, :])
    c = tl.dot(a, b)
    tl.store(C + m[:, None] * N + n[None, :], c)


# CASE 3: strided loads reached through `.to(...)` / `tl.trans(...)` -> True
@triton.jit
def dot_strided_through_ops(A, B, C, sa, sb, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    a = tl.load(A + m[:, None] * K + k[None, :], stride=sa).to(tl.float16)
    b = tl.trans(tl.load(B + n[:, None] * K + k[None, :], stride=sb))
    c = tl.dot(a, b)
    tl.store(C + m[:, None] * N + n[None, :], c)


# CASE 4: an operand does not originate from a load -> False (conservative)
@triton.jit
def dot_operand_not_load(A, C, sa, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    a = tl.load(A + m[:, None] * K + k[None, :], stride=sa)
    b = tl.zeros((K, N), dtype=tl.float16)
    c = tl.dot(a, b)
    tl.store(C + m[:, None] * N + n[None, :], c)


# CASE 5: loop matmul with strided loads; accumulator is a non-operand -> True
@triton.jit
def dot_loop_strided(A, B, C, sa, sb, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, 32)
    acc = tl.zeros((M, N), dtype=tl.float32)
    for ki in range(K // 32):
        a = tl.load(A + m[:, None] * K + (ki * 32 + k[None, :]), stride=sa)
        b = tl.load(B + (ki * 32 + k[:, None]) * N + n[None, :], stride=sb)
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * N + n[None, :], acc)


def test_dot_loads_strided_all():
    assert dot_all_strided.dot_found is True
    assert dot_all_strided.dot_all_strided is True


def test_dot_loads_strided_partial():
    assert dot_partial_strided.dot_found is True
    assert dot_partial_strided.dot_all_strided is False


def test_dot_loads_strided_through_ops():
    assert dot_strided_through_ops.dot_found is True
    assert dot_strided_through_ops.dot_all_strided is True


def test_dot_loads_strided_operand_not_load():
    assert dot_operand_not_load.dot_found is True
    assert dot_operand_not_load.dot_all_strided is False


def test_dot_loads_strided_loop():
    assert dot_loop_strided.dot_found is True
    assert dot_loop_strided.dot_all_strided is True


def test_dot_loads_strided_no_dot():
    # no dot at all -> fast-path must not trigger (all_strided is vacuously True)
    assert pure_copy.dot_found is False
    assert pure_copy.dot_all_strided is True


# CASE 6: dot lives in a transitively-called helper.
@triton.jit
def strided_dot_helper(A, B, sa, sb, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    a = tl.load(A + m[:, None] * K + k[None, :], stride=sa)
    b = tl.load(B + k[:, None] * N + n[None, :], stride=sb)
    return tl.dot(a, b)


@triton.jit
def main_calls_strided_helper(A, B, C, sa, sb, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    c = strided_dot_helper(A, B, sa, sb, M, N, K)
    tl.store(C + m[:, None] * N + n[None, :], c)


def test_dot_loads_strided_self_contained_helper():
    # helper loads its own operands with stride -> both helper and caller strided
    assert strided_dot_helper.dot_found is True
    assert strided_dot_helper.dot_all_strided is True
    assert main_calls_strided_helper.dot_found is True
    assert main_calls_strided_helper.dot_all_strided is True


def test_dot_loads_strided_operands_passed_across_functions():
    # helper receives already-loaded operands as params -> cannot prove strided
    assert helper_defined_first.dot_found is True
    assert helper_defined_first.dot_all_strided is False
    assert main_after_helper.dot_found is True
    assert main_after_helper.dot_all_strided is False


# CASE 7: cached_property is recomputed when src changes.
def test_dot_loads_strided_invalidated_when_src_changes():

    @triton.jit
    def stub(A, B, C, sa, sb, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        m = tl.arange(0, M)
        n = tl.arange(0, N)
        k = tl.arange(0, K)
        a = tl.load(A + m[:, None] * K + k[None, :], stride=sa)
        b = tl.load(B + k[:, None] * N + n[None, :], stride=sb)
        c = tl.dot(a, b)
        tl.store(C + m[:, None] * N + n[None, :], c)

    assert stub.dot_all_strided is True
    assert "dot_all_strided" in stub.__dict__

    # drop the stride from the second load; the fast-path must switch off.
    new_src = stub.src.replace(", stride=sb", "")
    stub._unsafe_update_src(new_src)
    assert "dot_all_strided" not in stub.__dict__, "src changed, dot_all_strided should be invalidated"
    assert stub.dot_all_strided is False, "one load lost its stride, should be False"


if __name__ == "__main__":
    #test_16x32_f16_dot()
    #test_corex_stride()
    #test_corex_sme()
    #test_16x32_i8_dot()
    #test_16x32_f16_trans_dot()
    #test_i8_trans_dot_sme("a", 64, 64, 64, 1)
    #test_i8_trans_dot_sme("b", 64, 32, 64, 1)
    #test_i8_trans_dot_dynamic_stride("a")
    #test_i8_trans_dot_dynamic_stride("b")
    #test_loop_k_dot()
    #test_loop_k_dot2()
    #test_loop_k_dot3()
    #test_loop_n_dot()
    #test_dot_stride()
    #test_load_dot()
    #test_multi_use_dot()
    #test_vllm_paged_attention()
    #test_batch_mla()
    #test_nested_dot()
    #test_mask_sme()
    #test_mask_sme_pipeline()
    test_flash_mla_for_if_q_reuse()
    #test_noncontig_tile_dot()
    #test_use_sme_forward_reference()
    #test_use_sme_normal_order()
    #test_use_sme_no_dot()
    #test_use_sme_invalidated_when_src_changes()
    #test_dot_loads_strided_all()
    #test_dot_loads_strided_partial()
    #test_dot_loads_strided_through_ops()
    #test_dot_loads_strided_operand_not_load()
    #test_dot_loads_strided_loop()
    #test_dot_loads_strided_no_dot()
    #test_dot_loads_strided_self_contained_helper()
    #test_dot_loads_strided_operands_passed_across_functions()
    #test_dot_loads_strided_invalidated_when_src_changes()
