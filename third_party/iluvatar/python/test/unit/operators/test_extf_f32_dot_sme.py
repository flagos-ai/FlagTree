"""f16 load → ExtF → f32 dot stays on the f32 TCU and the SME path."""
import torch
import triton
import triton.language as tl


@triton.jit
def _fp16load_cvt(a_ptr, b_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr,
                  BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    grid_n = N // BLOCK_N
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ok = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a = tl.load(a_ptr + (ok[None, :] + K * rm[:, None])).to(tl.float32)
    b = tl.load(b_ptr + (rn[None, :] + N * ok[:, None])).to(tl.float32)
    acc += tl.dot(a, b, allow_tf32=False, out_dtype=tl.float32)
    tl.store(out_ptr + (rn[None, :] + N * rm[:, None]), acc)


@triton.jit
def _fp16load_trans_cvt(a_ptr, b_ptr, out_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """A/B stored K×M and N×K; tl.trans(load).to(f32) yields the M×K / K×N operands."""
    pid = tl.program_id(0)
    grid_n = N // BLOCK_N
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ok = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    a = tl.trans(tl.load(a_ptr + (rm[None, :] + M * ok[:, None]))).to(tl.float32)
    b = tl.trans(tl.load(b_ptr + (ok[None, :] + K * rn[:, None]))).to(tl.float32)
    acc += tl.dot(a, b, allow_tf32=False, out_dtype=tl.float32)
    tl.store(out_ptr + (rn[None, :] + N * rm[:, None]), acc)


def test_fp16_load_cvt_f32_dot():
    """Jira: fp16 load → .to(f32) → f32 dot."""
    M = N = K = 128
    BM = BN = 64
    BK = 128
    g = torch.Generator(device='cuda').manual_seed(0)
    x16 = torch.rand((M, K), dtype=torch.float16, device='cuda', generator=g)
    out = torch.empty((M, N), dtype=torch.float32, device='cuda')
    compiled = _fp16load_cvt[((M // BM) * (N // BN), )](x16, x16, out, M=M, N=N, K=K, BLOCK_M=BM, BLOCK_N=BN,
                                                        BLOCK_K=BK)
    torch.cuda.synchronize()
    torch.testing.assert_close(out.cpu(), (x16.float() @ x16.float()).cpu(), atol=0, rtol=0)
    if torch.cuda.get_device_capability() == (7, 1):
        llir = compiled.asm['llir']
        assert 'mad.f32x4.f32x4' in llir
        assert 'mad.f32x4.f16x4' not in llir
        assert 'llvm.bi.sme.load' in llir


def test_trans_load_cvt_f32_dot():
    """tl.trans(load).to(f32) → f32 dot."""
    M = N = K = 128
    BM = BN = 64
    BK = 128
    g = torch.Generator(device='cuda').manual_seed(2)
    a_km = torch.rand((K, M), dtype=torch.float16, device='cuda', generator=g)
    b_nk = torch.rand((N, K), dtype=torch.float16, device='cuda', generator=g)
    out = torch.empty((M, N), dtype=torch.float32, device='cuda')
    compiled = _fp16load_trans_cvt[((M // BM) * (N // BN), )](a_km, b_nk, out, M=M, N=N, K=K, BLOCK_M=BM, BLOCK_N=BN,
                                                              BLOCK_K=BK)
    torch.cuda.synchronize()
    torch.testing.assert_close(out.cpu(), (a_km.T.float() @ b_nk.T.float()).cpu(), atol=0, rtol=0)
    if torch.cuda.get_device_capability() == (7, 1):
        llir = compiled.asm['llir']
        assert 'mad.f32x4.f32x4' in llir
        assert 'mad.f32x4.f16x4' not in llir
        assert 'llvm.bi.sme.load' in llir
