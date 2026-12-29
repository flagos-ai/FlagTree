# Copyright 2026- FlagOS Contributors
"""Verify the unified `tle.dsa.ascend` Cube / Load3D frontend (`ascend/cube.py`)
and compare its lowered IR (TTIR, TTAdapter, PlanMemory, GraphSyncSolver)
against raw `tle_raw.call("ascend_*", ..., out=...)`.

Usage:
  pytest -s python/tutorials/tle/custom/test_ascend_cube_frontend.py
  python3 python/tutorials/tle/custom/test_ascend_cube_frontend.py --dump-ir
"""

import argparse
import re
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.experimental.tle.language.raw as tle_raw
import triton.language as tl
from triton.experimental.tle.language.dsa.ascend.custom_ops import FIXPIPE_RELU_ENABLE
from triton.experimental.tle.language.dsa.ascend.custom_ops.registry import custom_ops_arch_family


def _require_c220():
    arch = custom_ops_arch_family()
    if arch != "c220":
        pytest.skip(f"Ascend Cube/Load3D frontend currently targets dav-c220-cube (got {arch})")


def _find_latest_cache(kernel_name: str) -> Path | None:
    cache_root = Path.home() / ".triton" / "cache"
    matches = list(cache_root.rglob(f"{kernel_name}.ttadapter"))
    if not matches:
        return None
    matches.sort(key=lambda p: p.stat().st_mtime)
    return matches[-1].parent


def _detect_bishengir_target() -> str:
    try:
        name = torch.npu.get_device_name(0)
        if name:
            return name.split("-")[0]
    except Exception:
        pass
    return "Ascend910B4"


def _summarize_ir(cache_dir: Path, kernel_name: str, target: str) -> dict:
    ttir = (cache_dir / f"{kernel_name}.ttir").read_text(errors="ignore")
    ttad = (cache_dir / f"{kernel_name}.ttadapter").read_text(errors="ignore")
    bcmlir = cache_dir / f"{kernel_name}.bcmlir"

    info = {
        "ttir_lines": len(ttir.splitlines()),
        "ttad_lines": len(ttad.splitlines()),
        "ttad_allocs": len(re.findall(r"memref\.alloc\(\)", ttad)),
        "ttad_customs": len(re.findall(r"hivm\.hir\.custom\b", ttad)),
        "custom_symbols": sorted(set(re.findall(r'symbol = "([^"]+)"', ttad))),
    }

    cmd = [
        "bishengir-compile",
        str(bcmlir),
        "--enable-auto-multi-buffer=true",
        "--enable-hfusion-compile=true",
        "--enable-hivm-compile=true",
        "--enable-triton-kernel-compile=true",
        "--enable-legacy-insert-load-store-for-mix-cv=true",
        f"--target={target}",
        "--mlir-print-ir-after=hivm-graph-sync-solver",
        "-o",
        f"/tmp/ir_cmp_{kernel_name}.o",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dump = proc.stdout + "\n" + proc.stderr
    marker = "IR Dump After GraphSyncSolver (hivm-graph-sync-solver)"
    idx = dump.rfind(marker)
    sync_ir = dump[idx:] if idx != -1 else ""
    info["sync_set_flags"] = len(re.findall(r"hivm\.hir\.set_flag", sync_ir))
    info["sync_wait_flags"] = len(re.findall(r"hivm\.hir\.wait_flag", sync_ir))
    info["sync_barriers"] = len(re.findall(r"hivm\.hir\.pipe_barrier", sync_ir))
    info["sync_l1_ptrs"] = re.findall(r"hivm\.hir\.pointer_cast\(([^)]+)\) : (memref<[^>]+>)", sync_ir)
    info["sync_snippet"] = [
        line.strip()
        for line in sync_ir.splitlines()
        if any(tok in line for tok in ("hivm.hir.custom", "set_flag", "wait_flag", "pipe_barrier"))
    ][:16]
    return info


@triton.jit
def frontend_conv2d_relu(
    X5HD,
    WFZ,
    Y5HD,
    DB,
    DC,
    X_LEN: tl.constexpr,
    W_LEN: tl.constexpr,
    Y_LEN: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C1: tl.constexpr,
    N1: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    M_OUT: tl.constexpr,
    RELU: tl.constexpr,
    DTYPE: tl.constexpr,
):
    KT: tl.constexpr = C1 * KH * KW
    X_ELEMS: tl.constexpr = C1 * H * W * 16
    W_ELEMS: tl.constexpr = KT * N1 * 256

    xb = tl.make_block_ptr(X5HD, (X_LEN, ), (1, ), (0, ), (16, ), (0, ))
    wb = tl.make_block_ptr(WFZ, (W_LEN, ), (1, ), (0, ), (16, ), (0, ))
    yb = tl.make_block_ptr(Y5HD, (Y_LEN, ), (1, ), (0, ), (16, ), (0, ))

    x_l1 = tle.dsa.to_tensor(tle.dsa.alloc((16384, ), DTYPE, tle.dsa.ascend.L1))
    w_l1 = tle.dsa.to_tensor(tle.dsa.alloc((32768, ), DTYPE, tle.dsa.ascend.L1))
    a_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), DTYPE, tle.dsa.ascend.L1))
    b_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), DTYPE, tle.dsa.ascend.L1))
    c_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float32, tle.dsa.ascend.L1))
    done = tle.dsa.to_tensor(tle.dsa.alloc((16, 16), DTYPE, tle.dsa.ascend.L1))

    pid = tl.program_id(0)
    x_l1 = tle.dsa.ascend.copy_gm_to_l1(xb, out=x_l1, len_burst_32b=X_ELEMS // 16,
                                        src_offset=pid.to(tl.int64) * X_ELEMS)
    w_l1 = tle.dsa.ascend.copy_gm_to_l1(wb, out=w_l1, len_burst_32b=W_ELEMS // 16)

    for step in tl.static_range((KT + 3) // 4):
        kb = step * 4
        k_tiles = 4 if (KT - kb) >= 4 else (KT - kb)
        k_cur = k_tiles * 16
        a_tok = tle.dsa.ascend.load3d(
            x_l1,
            out=a_tok,
            hw=(H, W),
            channels=C1 * 16,
            kernel_size=(KH, KW),
            stride=(SH, SW),
            padding=(PH, PW),
            m_ext=M_OUT,
            k_ext=k_cur,
            k_start=kb * 16,
            target=tle.dsa.ascend.L0A,
        )
        b_tok = tle.dsa.ascend.load2d(
            w_l1,
            out=b_tok,
            repeat=k_tiles * N1,
            src_offset=kb * N1 * 256,
            target=tle.dsa.ascend.L0B,
            transpose=True,
        )
        c_tok = tle.dsa.ascend.mmad(a_tok, b_tok, out=c_tok, m=M_OUT, k=k_cur, n=N1 * 16, init_c=(step == 0))

    for ni in tl.static_range(N1):
        done = tle.dsa.ascend.fixpipe(
            c_tok,
            out=done,
            dst_gm=yb,
            m=M_OUT,
            n=16,
            c_byte_offset=ni * M_OUT * 64,
            dst_offset=(pid.to(tl.int64) * N1 + ni) * M_OUT * 16,
            relu=RELU,
            nz2nd=True,
        )

    r = tl.arange(0, 16)
    db = tl.load(DB + r[:, None] * 16 + r[None, :])
    tl.store(DC + pid * 256 + r[:, None] * 16 + r[None, :], tl.dot(done, db).to(DTYPE))


@triton.jit
def raw_baseline_conv2d_relu(
    X5HD,
    WFZ,
    Y5HD,
    DB,
    DC,
    X_LEN: tl.constexpr,
    W_LEN: tl.constexpr,
    Y_LEN: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    C1: tl.constexpr,
    N1: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    M_OUT: tl.constexpr,
):
    KT: tl.constexpr = C1 * KH * KW
    X_ELEMS: tl.constexpr = C1 * H * W * 16
    W_ELEMS: tl.constexpr = KT * N1 * 256

    xb = tl.make_block_ptr(X5HD, (X_LEN, ), (1, ), (0, ), (16, ), (0, ))
    wb = tl.make_block_ptr(WFZ, (W_LEN, ), (1, ), (0, ), (16, ), (0, ))
    yb = tl.make_block_ptr(Y5HD, (Y_LEN, ), (1, ), (0, ), (16, ), (0, ))

    x_l1 = tle.dsa.to_tensor(tle.dsa.alloc((16384, ), tl.float16, tle.dsa.ascend.L1))
    w_l1 = tle.dsa.to_tensor(tle.dsa.alloc((32768, ), tl.float16, tle.dsa.ascend.L1))
    a_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    b_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    c_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float32, tle.dsa.ascend.L1))
    done = tle.dsa.to_tensor(tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.L1))

    pid = tl.program_id(0)
    x_l1 = tle_raw.call("ascend_copy_gm_to_l1", xb, pid.to(tl.int64) * X_ELEMS, 0, 1, X_ELEMS // 16, 0, 0, out=x_l1)
    w_l1 = tle_raw.call("ascend_copy_gm_to_l1", wb, 0, 0, 1, W_ELEMS // 16, 0, 0, out=w_l1)

    for step in tl.static_range((KT + 3) // 4):
        kb = step * 4
        k_tiles = 4 if (KT - kb) >= 4 else (KT - kb)
        k_cur = k_tiles * 16
        a_tok = tle_raw.call("ascend_load3d_l1_to_l0a", x_l1, 0, 0, H, W, C1 * 16, PW, PW, PH, PH, KH, KW, SH, SW, 1, 1,
                             0, kb * 16, M_OUT, k_cur, out=a_tok)
        b_tok = tle_raw.call("ascend_load2d_l1_to_l0b", w_l1, kb * N1 * 256, 0, k_tiles * N1, 1, 1, out=b_tok)
        c_tok = tle_raw.call("ascend_mmad_l0", a_tok, b_tok, 0, 0, 0, M_OUT, k_cur, N1 * 16, 1 if step == 0 else 0,
                             out=c_tok)

    for ni in tl.static_range(N1):
        done = tle_raw.call(
            "ascend_fixpipe_l0c_to_gm",
            c_tok,
            yb,
            ni * M_OUT * 64,
            (pid.to(tl.int64) * N1 + ni) * M_OUT * 16,
            M_OUT,
            16,
            M_OUT,
            16,
            FIXPIPE_RELU_ENABLE,
            1,
            out=done,
        )

    r = tl.arange(0, 16)
    db = tl.load(DB + r[:, None] * 16 + r[None, :])
    tl.store(DC + pid * 256 + r[:, None] * 16 + r[None, :], tl.dot(done, db).to(tl.float16))


@triton.jit
def frontend_fused_2layer_mlp(A_ZZ, B1_FZ, B2_FZ, C2_ND, DB, DC):
    ab = tl.make_block_ptr(A_ZZ, (64 * 64, ), (1, ), (0, ), (16, ), (0, ))
    b1b = tl.make_block_ptr(B1_FZ, (64 * 16, ), (1, ), (0, ), (16, ), (0, ))
    b2b = tl.make_block_ptr(B2_FZ, (16 * 32, ), (1, ), (0, ), (16, ), (0, ))
    cb = tl.make_block_ptr(C2_ND, (64 * 32, ), (1, ), (0, ), (16, ), (0, ))

    a_l1 = tle.dsa.to_tensor(tle.dsa.alloc((4096, ), tl.float16, tle.dsa.ascend.L1))
    b1_l1 = tle.dsa.to_tensor(tle.dsa.alloc((1024, ), tl.float16, tle.dsa.ascend.L1))
    b2_l1 = tle.dsa.to_tensor(tle.dsa.alloc((512, ), tl.float16, tle.dsa.ascend.L1))
    h_l1 = tle.dsa.to_tensor(tle.dsa.alloc((1024, ), tl.float16, tle.dsa.ascend.L1))
    a_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    b_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    c_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float32, tle.dsa.ascend.L1))
    done = tle.dsa.to_tensor(tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.L1))

    a_l1 = tle.dsa.ascend.copy_gm_to_l1(ab, out=a_l1, len_burst_32b=256)
    b1_l1 = tle.dsa.ascend.copy_gm_to_l1(b1b, out=b1_l1, len_burst_32b=64)
    b2_l1 = tle.dsa.ascend.copy_gm_to_l1(b2b, out=b2_l1, len_burst_32b=32)

    a_tok = tle.dsa.ascend.load2d(a_l1, out=a_tok, repeat=16, target=tle.dsa.ascend.L0A)
    b_tok = tle.dsa.ascend.load2d(b1_l1, out=b_tok, repeat=4, target=tle.dsa.ascend.L0B, transpose=True)
    c_tok = tle.dsa.ascend.mmad(a_tok, b_tok, out=c_tok, m=64, k=64, n=16, init_c=True)
    h_l1 = tle.dsa.ascend.fixpipe(c_tok, out=h_l1, m=64, n=16, relu=True, nz2nd=False)

    a_tok = tle.dsa.ascend.load2d(h_l1, out=a_tok, repeat=4, target=tle.dsa.ascend.L0A)
    b_tok = tle.dsa.ascend.load2d(b2_l1, out=b_tok, repeat=2, target=tle.dsa.ascend.L0B, transpose=True)
    c_tok = tle.dsa.ascend.mmad(a_tok, b_tok, out=c_tok, m=64, k=16, n=32, init_c=True)
    done = tle.dsa.ascend.fixpipe(c_tok, out=done, dst_gm=cb, m=64, n=32, relu=False, nz2nd=True)

    r = tl.arange(0, 16)
    db = tl.load(DB + r[:, None] * 16 + r[None, :])
    tl.store(DC + r[:, None] * 16 + r[None, :], tl.dot(done, db).to(tl.float16))


@triton.jit
def frontend_conv2d_dw(DY_ZZ, X5HD, DW_ND, DB, DC):
    dyb = tl.make_block_ptr(DY_ZZ, (16 * 64, ), (1, ), (0, ), (16, ), (0, ))
    xb = tl.make_block_ptr(X5HD, (16 * 64, ), (1, ), (0, ), (16, ), (0, ))
    dwb = tl.make_block_ptr(DW_ND, (16 * 144, ), (1, ), (0, ), (16, ), (0, ))

    dy_l1 = tle.dsa.to_tensor(tle.dsa.alloc((1024, ), tl.float16, tle.dsa.ascend.L1))
    x_l1 = tle.dsa.to_tensor(tle.dsa.alloc((1024, ), tl.float16, tle.dsa.ascend.L1))
    a_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    b_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float16, tle.dsa.ascend.L1))
    c_tok = tle.dsa.to_tensor(tle.dsa.alloc((16, ), tl.float32, tle.dsa.ascend.L1))
    done = tle.dsa.to_tensor(tle.dsa.alloc((16, 16), tl.float16, tle.dsa.ascend.L1))

    dy_l1 = tle.dsa.ascend.copy_gm_to_l1(dyb, out=dy_l1, len_burst_32b=64)
    x_l1 = tle.dsa.ascend.copy_gm_to_l1(xb, out=x_l1, len_burst_32b=64)
    a_tok = tle.dsa.ascend.load2d(dy_l1, out=a_tok, repeat=4, target=tle.dsa.ascend.L0A)

    for step in tl.static_range(3):
        n_start = step * 64
        n_cur = 64 if (144 - n_start) >= 64 else (144 - n_start)
        b_tok = tle.dsa.ascend.load3d(
            x_l1,
            out=b_tok,
            hw=(8, 8),
            channels=16,
            kernel_size=3,
            padding=1,
            m_ext=64,
            k_ext=n_cur,
            k_start=n_start,
            target=tle.dsa.ascend.L0B,
        )
        c_tok = tle.dsa.ascend.mmad(a_tok, b_tok, out=c_tok, m=16, k=64, n=n_cur, init_c=True)
        done = tle.dsa.ascend.fixpipe(c_tok, out=done, dst_gm=dwb, m=16, n=n_cur, dst_offset=n_start, dst_stride=144,
                                      nz2nd=True)

    r = tl.arange(0, 16)
    db = tl.load(DB + r[:, None] * 16 + r[None, :])
    tl.store(DC + r[:, None] * 16 + r[None, :], tl.dot(done, db).to(tl.float16))


def test_frontend_conv2d_relu_and_raw_equivalence():
    _require_c220()
    torch.manual_seed(2026)
    B, CI, H, W, CO, KH, KW, S, P = 4, 32, 18, 18, 32, 5, 5, 2, 1

    # Run BF16 first, FP16 second so latest cache matches FP16 raw baseline.
    for dt, tl_dt, label in ((torch.bfloat16, tl.bfloat16, "BF16"), (torch.float16, tl.float16, "FP16")):
        x = torch.randn(B, CI, H, W, device="npu", dtype=dt)
        w = torch.randn(CO, CI, KH, KW, device="npu", dtype=dt)
        x5 = x.view(B, CI // 16, 16, H, W).permute(0, 1, 3, 4, 2).contiguous()
        wf = w.view(CO // 16, 16, CI // 16, 16, KH, KW).permute(2, 4, 5, 0, 3, 1).contiguous().view(-1)
        y5 = torch.empty((B, CO // 16, 64, 16), device="npu", dtype=dt)
        db = torch.zeros(16, 16, device="npu", dtype=dt)
        dc = torch.empty(B, 16, 16, device="npu", dtype=dt)

        frontend_conv2d_relu[(B, )](x5, wf, y5, db, dc, X_LEN=x5.numel(), W_LEN=wf.numel(), Y_LEN=y5.numel(), H=H, W=W,
                                    C1=CI // 16, N1=CO // 16, KH=KH, KW=KW, SH=S, SW=S, PH=P, PW=P, M_OUT=64, RELU=True,
                                    DTYPE=tl_dt, enable_legacy_insert_load_store_for_mix_cv=True)
        torch.npu.synchronize()
        y = y5.permute(0, 1, 3, 2).contiguous().view(B, CO, 8, 8)
        ref = F.relu(F.conv2d(x, w, stride=S, padding=P))
        err = (y.float() - ref.float()).abs().max().item()
        print(f"[frontend/Conv2D+ReLU/{label}] max_abs vs torch_npu = {err:.4e}")
        torch.testing.assert_close(y.float(), ref.float(), atol=5e-2, rtol=1e-2)

        if dt == torch.float16:
            y5_raw = torch.empty_like(y5)
            raw_baseline_conv2d_relu[(B, )](x5, wf, y5_raw, db, dc, X_LEN=x5.numel(), W_LEN=wf.numel(),
                                            Y_LEN=y5_raw.numel(), H=H, W=W, C1=CI // 16, N1=CO // 16, KH=KH, KW=KW,
                                            SH=S, SW=S, PH=P, PW=P, M_OUT=64,
                                            enable_legacy_insert_load_store_for_mix_cv=True)
            torch.npu.synchronize()
            diff_fr = (y5.float() - y5_raw.float()).abs().max().item()
            print(f"[frontend vs raw/FP16  ] max_abs = {diff_fr:.4e}")
            assert diff_fr == 0.0


def test_frontend_fused_2layer_mlp():
    _require_c220()
    torch.manual_seed(2026)
    db16 = torch.zeros(16, 16, device="npu", dtype=torch.float16)
    dc1 = torch.empty(1, 16, 16, device="npu", dtype=torch.float16)
    a_m = torch.randn(64, 64, device="npu", dtype=torch.float16)
    b1_m = torch.randn(64, 16, device="npu", dtype=torch.float16)
    b2_m = torch.randn(16, 32, device="npu", dtype=torch.float16)
    a_zz = a_m.view(4, 16, 4, 16).permute(0, 2, 1, 3).contiguous()
    b1_fz = b1_m.view(4, 16, 1, 16).permute(0, 2, 1, 3).contiguous()
    b2_fz = b2_m.view(1, 16, 2, 16).permute(0, 2, 1, 3).contiguous()
    c2_nd = torch.empty((64, 32), device="npu", dtype=torch.float16)
    frontend_fused_2layer_mlp[(1, )](a_zz, b1_fz, b2_fz, c2_nd, db16, dc1,
                                     enable_legacy_insert_load_store_for_mix_cv=True)
    torch.npu.synchronize()
    ref_mlp = torch.matmul(F.relu(torch.matmul(a_m, b1_m)), b2_m)
    err_mlp = (c2_nd.float() - ref_mlp.float()).abs().max().item()
    print(f"[frontend/Fused2LayerMLP] max_abs vs torch_npu = {err_mlp:.4e}")
    torch.testing.assert_close(c2_nd.float(), ref_mlp.float(), atol=5e-2, rtol=1e-2)


def test_frontend_conv2d_dw():
    _require_c220()
    torch.manual_seed(2026)
    db16 = torch.zeros(16, 16, device="npu", dtype=torch.float16)
    dc1 = torch.empty(1, 16, 16, device="npu", dtype=torch.float16)
    xb_dw = torch.randn(1, 16, 8, 8, device="npu", dtype=torch.float16)
    dy_dw = torch.randn(1, 16, 8, 8, device="npu", dtype=torch.float16)
    dy_zz = dy_dw.view(1, 16, 4, 16).permute(0, 2, 1, 3).contiguous()
    x5_dw = xb_dw.view(1, 1, 16, 8, 8).permute(0, 1, 3, 4, 2).contiguous()
    dw_nd = torch.empty((16, 144), device="npu", dtype=torch.float16)
    frontend_conv2d_dw[(1, )](dy_zz, x5_dw, dw_nd, db16, dc1, enable_legacy_insert_load_store_for_mix_cv=True)
    torch.npu.synchronize()
    w_req = torch.zeros(16, 16, 3, 3, device="npu", dtype=torch.float16, requires_grad=True)
    ref_dw = torch.autograd.grad((F.conv2d(xb_dw, w_req, stride=1, padding=1) * dy_dw).sum(), w_req)[0]
    dw_got = dw_nd.view(16, 1, 3, 3, 16).permute(0, 1, 4, 2, 3).contiguous().view(16, 16, 3, 3)
    err_dw = (dw_got.float() - ref_dw.float()).abs().max().item()
    print(f"[frontend/Conv2D_Bwd_dW ] max_abs vs torch_npu = {err_dw:.4e}")
    torch.testing.assert_close(dw_got.float(), ref_dw.float(), atol=5e-2, rtol=1e-2)


def dump_ir_comparison(target: str | None = None):
    target = target or _detect_bishengir_target()
    fe_dir = _find_latest_cache("frontend_conv2d_relu")
    raw_dir = _find_latest_cache("raw_baseline_conv2d_relu")
    print(f"\n=== IR Comparison ({target}): Unified `ascend.load3d` Frontend vs Raw `tle_raw.call` ===")
    for tag, d, kname in (("Unified Frontend", fe_dir, "frontend_conv2d_relu"), ("Raw tle_raw.call", raw_dir,
                                                                                 "raw_baseline_conv2d_relu")):
        if d is None:
            print(f"[{tag}] cache dir not found")
            continue
        st = _summarize_ir(d, kname, target=target)
        print(f"[{tag}]")
        print(f"  TTIR lines={st['ttir_lines']}, TTAdapter lines={st['ttad_lines']}, "
              f"L1 memref.alloc={st['ttad_allocs']}, hivm.hir.custom={st['ttad_customs']}")
        print(f"  GraphSyncSolver: set_flag={st['sync_set_flags']}, wait_flag={st['sync_wait_flags']}, "
              f"pipe_barrier={st['sync_barriers']}")
        print(f"  Custom symbols : {st['custom_symbols']}")
        print(f"  L1 pointer_cast: {st['sync_l1_ptrs']}")
        if tag == "Unified Frontend":
            print("  --- First 16 lowered HIVM ops after GraphSyncSolver ---")
            for ln in st["sync_snippet"]:
                print("   ", ln)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify unified tle.dsa.ascend Cube/Load3D frontend & IR")
    parser.add_argument("--dump-ir", action="store_true", help="Compare lowered TTIR/TTAdapter/GraphSyncSolver IR")
    parser.add_argument("--target", default=None, help="Optional bishengir-compile --target override")
    args = parser.parse_args()
    test_frontend_conv2d_relu_and_raw_equivalence()
    test_frontend_fused_2layer_mlp()
    test_frontend_conv2d_dw()
    print("\nALL UNIFIED FRONTEND TESTS PASSED!")
    if args.dump_ir:
        dump_ir_comparison(target=args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
