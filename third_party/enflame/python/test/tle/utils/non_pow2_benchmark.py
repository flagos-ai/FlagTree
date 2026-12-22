"""非 2 幂次物理 arena 基准测试（GCU400）。

测量 DSM 占用（bytes）、rank-1 分块 copy 吞吐以及非 2 幂与补齐到 2 幂
GEMM 的延迟，并输出 CSV 行：

    python non_pow2_benchmark.py [--write]

``--write`` 会将结果写入 ``../data/baseline_non_pow2_physical.csv``。
运行基准时不要设置 ``TRITON_ALWAYS_COMPILE=1``，以启用 kernel cache。
"""

import argparse
import csv
import importlib.util
import os
import re
import sys

import torch
import triton
import triton.language as tl

if importlib.util.find_spec("triton.backends.enflame") is None:
    import triton_gcu.triton  # noqa: F401  (register GCU backend)
from torch_gcu import transfer_to_gcu  # noqa: F401  (enables .gcu())
import triton.experimental.tle.language as tle

L2 = tl.constexpr(tle.gpu.swizzled_shared_layout.make_default(rank=2))
ELEMENT_BYTES = {"i8": 1, "f32": 4}


def _dsm_bytes(compiled):
    shared = getattr(compiled.metadata, "shared", 0) or 0
    if shared:
        return int(shared)
    total = 0
    for line in compiled.asm["gcuir"].splitlines():
        if "memref.alloc" not in line:
            continue
        m = re.search(r"memref<((?:\d+x)*)([a-z0-9]+),\s*2>", line)
        if not m:
            continue
        numel = 1
        for dim in [d for d in m.group(1).split("x") if d]:
            numel *= int(dim)
        total += numel * ELEMENT_BYTES[m.group(2)]
    return total


@triton.jit
def _copy_kernel(src_ptr, dst_ptr, N: tl.constexpr, CT: tl.constexpr):
    arena = tle.gpu.alloc([N], tl.float32, scope=tle.gpu.smem,
                          nv_mma_shared_layout=False)
    offs = tl.arange(0, CT)
    n_chunks: tl.constexpr = (N + CT - 1) // CT
    for c in tl.range(0, n_chunks):
        idx = c * CT + offs
        m = idx < N
        tl.store(tle.gpu.local_ptr(arena, (idx,)),
                 tl.load(src_ptr + idx, mask=m, other=0.0), mask=m)
    tl.debug_barrier()
    for c in tl.range(0, n_chunks):
        idx = c * CT + offs
        m = idx < N
        tl.store(dst_ptr + idx,
                 tl.load(tle.gpu.local_ptr(arena, (idx,)), mask=m, other=0.0),
                 mask=m)


@triton.jit
def _gemm_kernel(a_ptr, b_ptr, c_ptr,
                 M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr):
    arena_a = tle.gpu.alloc([M, K], tl.float32, layout=L2,
                            scope=tle.gpu.smem, nv_mma_shared_layout=False)
    mi = tl.arange(0, BM)
    ni = tl.arange(0, BN)
    ki = tl.arange(0, K)
    ar = mi[:, None] + ki[None, :] * 0
    ac = ki[None, :] + mi[:, None] * 0
    n_m_chunks: tl.constexpr = (M + BM - 1) // BM
    for mchunk in tl.range(0, n_m_chunks):
        rows = mchunk * BM + ar
        m = rows < M
        tl.store(tle.gpu.local_ptr(arena_a, (rows, ac)),
                 tl.load(a_ptr + rows * K + ac, mask=m, other=0.0), mask=m)
    tl.debug_barrier()
    br = ki[:, None] + ni[None, :] * 0
    bc = ni[None, :] + ki[:, None] * 0
    for mchunk in tl.range(0, n_m_chunks):
        rows = mchunk * BM + ar
        m = rows < M
        a = tl.load(tle.gpu.local_ptr(arena_a, (rows, ac)), mask=m, other=0.0)
        out_rows = mchunk * BM + mi[:, None] + ni[None, :] * 0
        om = out_rows < M
        for nchunk in tl.range(0, N // BN):
            b = tl.load(b_ptr + br * N + (nchunk * BN + bc))
            acc = tl.dot(a, b, acc=tl.zeros((BM, BN), tl.float32))
            out_cols = nchunk * BN + ni[None, :] + mi[:, None] * 0
            tl.store(c_ptr + out_rows * N + out_cols, acc, mask=om)


def bench_case(kind, shape, name):
    if kind not in ("copy", "gemm"):
        raise ValueError(f"unsupported benchmark kind: {kind}")
    if kind == "copy":
        n = shape[0]
        src = torch.randn(n, device="cuda", dtype=torch.float32)
        dst = torch.empty_like(src)
        compiled = _copy_kernel[(1,)](src, dst, N=n, CT=2048, num_warps=1)
        torch.testing.assert_close(dst, src)

        def run_copy():
            _copy_kernel[(1,)](src, dst, N=n, CT=2048, num_warps=1)
        ms = triton.testing.do_bench(run_copy, warmup=5, rep=20)
        # 2 * N * 4 bytes (read + write)
        gbps = (2.0 * n * 4 / 1e9) / (ms / 1e3)
        return {"case": name, "kind": kind, "shape": "x".join(map(str, shape)),
                "dsm_bytes": _dsm_bytes(compiled), "latency_ms": round(ms, 4),
                "bandwidth_gbps": round(gbps, 1)}
    m, n, k, bm, bn = shape
    assert n % bn == 0, "GEMM benchmark requires N divisible by BN"
    a = torch.randn(m, k, device="cuda", dtype=torch.float32)
    b = torch.randn(k, n, device="cuda", dtype=torch.float32)
    c = torch.empty(m, n, device="cuda", dtype=torch.float32)
    compiled = _gemm_kernel[(1,)](a, b, c, M=m, N=n, K=k, BM=bm, BN=bn,
                                  num_warps=4)
    expected = a.cpu() @ b.cpu()
    torch.testing.assert_close(c.cpu(), expected, rtol=1e-3, atol=1e-3)

    def run_gemm():
        _gemm_kernel[(1,)](a, b, c, M=m, N=n, K=k, BM=bm, BN=bn, num_warps=4)
    ms = triton.testing.do_bench(run_gemm, warmup=5, rep=20)
    return {"case": name, "kind": "gemm", "shape": "x".join(map(str, shape)),
            "dsm_bytes": _dsm_bytes(compiled), "latency_ms": round(ms, 4),
            "bandwidth_gbps": ""}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    rows = [
        bench_case("copy", (40960,), "copy_nonpow2_N40960"),
        bench_case("copy", (65536,), "copy_pow2_N65536"),
        bench_case("copy", (135168,), "copy_nonpow2_N135168"),
        bench_case("gemm", (100, 80, 32, 16, 16), "gemm_nonpow2_M100_N80_K32"),
        bench_case("gemm", (128, 128, 32, 16, 16), "gemm_pow2_M128_N128_K32"),
    ]
    fields = ["case", "kind", "shape", "dsm_bytes", "latency_ms", "bandwidth_gbps"]
    out = sys.stdout
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    if args.write:
        path = os.path.join(os.path.dirname(__file__), "..", "data",
                            "baseline_non_pow2_physical.csv")
        path = os.path.normpath(path)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\nsaved {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
