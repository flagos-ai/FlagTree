import os
import re

os.environ.setdefault("TRITON_BACKENDS_IN_TREE", "1")

import pytest
import torch
import triton
import triton.language as tl
from triton._C import libtriton
from triton.backends import backends
from triton.backends.compiler import GPUTarget

if not hasattr(libtriton, "mthreads"):
    pytest.skip("mthreads backend not built in libtriton", allow_module_level=True)


def _get_mthreads_backend():
    if "mthreads" not in backends:
        pytest.skip("mthreads backend not discovered")
    return backends["mthreads"].compiler(GPUTarget("musa", "ph1", 32))


def _require_musa(device):
    if device != "musa":
        pytest.skip("requires --device musa")
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA GPU not available")
    triton.set_allocator(lambda size, align, stream: torch.empty(size, device="musa", dtype=torch.int8))


def _require_pipeline_enhance_compiled():
    if not hasattr(libtriton.passes.ttgpuir, "add_merge_duplicate_loads"):
        pytest.skip("built with FLAGTREE_PIPELINE_ENHANCE=OFF")


def _extract_for_body(ttgir: str) -> str:
    m = re.search(r"scf\.for\b.*?\{(.*)\n\s*scf\.yield", ttgir, re.S)
    assert m is not None, f"expected scf.for in TTGIR:\n{ttgir}"
    return m.group(1)


# ---------------------------------------------------------------------------
# 1. Option parsing, validation, hashing, and rollback normalization
# ---------------------------------------------------------------------------


def test_musa_pipeline_enhance_options_defaults_and_validation():
    backend = _get_mthreads_backend()

    with triton.knobs.musa.scope():
        triton.knobs.musa.pipeline_enhance = True
        default = backend.parse_options({})
        assert default.pipeline_hoist_copy is True
        assert default.pipeline_index_prefetch is True
        assert default.pipeline_merge_loads == "all"
        assert default.pipeline_wgmma_carry is True

        # Every option affects the cache hash.
        for key, alt in [
            ("pipeline_hoist_copy", False),
            ("pipeline_index_prefetch", False),
            ("pipeline_merge_loads", "off"),
            ("pipeline_merge_loads", "any"),
            ("pipeline_wgmma_carry", False),
        ]:
            opt = backend.parse_options({key: alt})
            assert getattr(opt, key) == alt
            assert opt.hash() != default.hash()

        # Strict type/value validation.
        from triton.backends.mthreads.compiler import MUSAOptions

        for bool_opt in (
                "pipeline_hoist_copy",
                "pipeline_index_prefetch",
                "pipeline_wgmma_carry",
        ):
            for bad in (1, 0, "true"):
                with pytest.raises(ValueError, match=bool_opt):
                    backend.parse_options({bool_opt: bad})
            with pytest.raises(ValueError, match=bool_opt):
                MUSAOptions(**{bool_opt: None})

        for bad in ("yes", "", "none", 1, True):
            with pytest.raises(ValueError, match="pipeline_merge_loads"):
                backend.parse_options({"pipeline_merge_loads": bad})
        with pytest.raises(ValueError, match="pipeline_merge_loads"):
            MUSAOptions(pipeline_merge_loads=None)

    # Hash changes when toggling knobs.musa.pipeline_enhance and stays
    # snapshotted on MUSAOptions after the scope exits (deferred compile).
    with triton.knobs.musa.scope():
        triton.knobs.musa.pipeline_enhance = True
        opt_on = backend.parse_options({})
        h_on = opt_on.hash()
        triton.knobs.musa.pipeline_enhance = False
        opt_off = backend.parse_options({})
        h_off = opt_off.hash()
        assert h_on != h_off
        assert opt_on.pipeline_enhance is True
        assert opt_off.pipeline_enhance is False
        # Direct parse_options respects global rollback even for None or True.
        assert backend.parse_options({"pipeline_enhance": None}).pipeline_enhance is False
        assert backend.parse_options({"pipeline_enhance": True}).pipeline_enhance is False
        # Serialized MUSAOptions.__dict__ snapshot (AsyncCompileMode) preserves True.
        assert backend.parse_options(dict(opt_on.__dict__)).pipeline_enhance is True

        # set_env_option_defaults rolls back all per-kernel flags when disabled.
        opts = {
            "pipeline_hoist_copy": True,
            "pipeline_index_prefetch": False,
            "pipeline_merge_loads": "any",
            "pipeline_wgmma_carry": False,
        }
        backend.set_env_option_defaults(opts)
        assert opts["pipeline_enhance"] is False
        assert opts["pipeline_hoist_copy"] is False
        assert opts["pipeline_index_prefetch"] is True
        assert opts["pipeline_merge_loads"] == "off"
        assert opts["pipeline_wgmma_carry"] is True

    # Snapshotted option keeps disabled state even after knob turns back on.
    with triton.knobs.musa.scope():
        triton.knobs.musa.pipeline_enhance = True
        assert opt_off.pipeline_enhance is False
        assert opt_off.hash() == h_off


# ---------------------------------------------------------------------------
# 2. Kernels for GPU IR + numerical verification
# ---------------------------------------------------------------------------


@triton.jit
def _plain_sqmma_gemm(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pm, pn = pid // num_n, pid % num_n
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * stride_am + (k + rk)[None, :] * stride_ak)
        b = tl.load(b_ptr + (k + rk)[:, None] * stride_bk + rn[None, :] * stride_bn)
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc.to(tl.bfloat16))


@triton.jit
def _block_scale_g2s_kernel(
    a_ptr,
    b_ptr,
    as_ptr,
    bs_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_asm,
    stride_ask,
    stride_bsk,
    stride_bsn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pm, pn = pid // num_n, pid % num_n
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ki in range(0, tl.cdiv(K, BK)):
        k = ki * BK
        a = tl.load(a_ptr + rm[:, None] * stride_am + (k + rk)[None, :] * stride_ak)
        b = tl.load(b_ptr + (k + rk)[:, None] * stride_bk + rn[None, :] * stride_bn)
        a_s = tl.load(as_ptr + rm * stride_asm + ki * stride_ask)
        b_s = tl.load(bs_ptr + ki * stride_bsk + pn * stride_bsn)
        acc += tl.dot(a, b) * a_s[:, None] * b_s
    tl.store(c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc.to(tl.bfloat16))


@triton.jit
def _block_scale_tme_kernel(
    a_ptr,
    b_ptr,
    as_ptr,
    bs_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_asm,
    stride_ask,
    stride_bsk,
    stride_bsn,
    stride_cm,
    stride_cn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    pm, pn = pid // num_n, pid % num_n
    a_desc = tl.make_tensor_descriptor(a_ptr, shape=[M, K], strides=[stride_am, stride_ak], block_shape=[BM, BK])
    b_desc = tl.make_tensor_descriptor(b_ptr, shape=[K, N], strides=[stride_bk, stride_bn], block_shape=[BK, BN])
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ki in range(0, tl.cdiv(K, BK)):
        k = ki * BK
        a = a_desc.load([pm * BM, k])
        b = b_desc.load([k, pn * BN])
        a_s = tl.load(as_ptr + rm * stride_asm + ki * stride_ask)
        b_s = tl.load(bs_ptr + ki * stride_bsk + pn * stride_bsn)
        acc += tl.dot(a, b) * a_s[:, None] * b_s
    tl.store(c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc.to(tl.bfloat16))


@triton.jit
def _sparse_attn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    idx_ptr,
    o_ptr,
    stride_qm,
    stride_qd,
    stride_kn,
    stride_kd,
    stride_vn,
    stride_vd,
    stride_om,
    stride_od,
    N_TOPK,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
):
    rm = tl.arange(0, BM)
    rd = tl.arange(0, D)
    q = tl.load(q_ptr + rm[:, None] * stride_qm + rd[None, :] * stride_qd)
    m_i = tl.full((BM, ), -1e9, dtype=tl.float32)
    l_i = tl.zeros((BM, ), dtype=tl.float32)
    acc = tl.zeros((BM, D), dtype=tl.float32)
    for start in range(0, N_TOPK, BN):
        rn = start + tl.arange(0, BN)
        tok = tl.load(idx_ptr + rn)
        valid = tok >= 0
        tok_safe = tl.where(valid, tok, 0)
        k = tl.load(k_ptr + tok_safe[:, None] * stride_kn + rd[None, :] * stride_kd)
        v = tl.load(v_ptr + tok_safe[:, None] * stride_vn + rd[None, :] * stride_vd)
        qk = tl.dot(q, tl.trans(k)) * (1.0 / (D**0.5))
        qk = tl.where(valid[None, :], qk, -1e9)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(o_ptr + rm[:, None] * stride_om + rd[None, :] * stride_od, out.to(tl.bfloat16))


@triton.jit
def _no_store_dup_loads_kernel(
    idx_ptr,
    k_ptr,
    b_ptr,
    out_ptr,
    side_ptr,
    N_ITERS,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    side = tl.zeros((BM, ), dtype=tl.int32)
    for ki in range(0, N_ITERS):
        idx_ptrs = idx_ptr + ki * BM + rm
        # tok1 feeds an indirect gather load (not tl.dot directly), so it is
        # pipelined AND eligible for MergeDuplicateLoads (feedsDotOperandLayout == False).
        tok1 = tl.load(idx_ptrs)
        k = tl.load(k_ptr + tok1[:, None] * BK + rk[None, :])
        b = tl.load(b_ptr + ki * (BK * BN) + rk[:, None] * BN + rn[None, :])
        acc += tl.dot(k, b)
        tok2 = tl.load(idx_ptrs)
        side += tok2
    tl.store(out_ptr + rm[:, None] * BN + rn[None, :], acc)
    tl.store(side_ptr + rm, side)


@triton.jit
def _store_between_loads_kernel(
    idx_ptr,
    k_ptr,
    b_ptr,
    out_ptr,
    side_ptr,
    N_ITERS,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    side = tl.zeros((BM, ), dtype=tl.int32)
    for ki in range(0, N_ITERS):
        idx_ptrs = idx_ptr + ki * BM + rm
        tok1 = tl.load(idx_ptrs)
        k = tl.load(k_ptr + tok1[:, None] * BK + rk[None, :])
        b = tl.load(b_ptr + ki * (BK * BN) + rk[:, None] * BN + rn[None, :])
        acc += tl.dot(k, b)
        # Disjoint slice per iteration: prefetching tok1 is valid, while tok2
        # reads the updated slice after this global store and must not merge.
        tl.store(idx_ptrs, tok1 + 1)
        tok2 = tl.load(idx_ptrs)
        side += tok2
    tl.store(out_ptr + rm[:, None] * BN + rn[None, :], acc)
    tl.store(side_ptr + rm, side)


# ---------------------------------------------------------------------------
# 3. GPU IR & numerical correctness tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_tme", [False, True])
def test_pipeline_hoist_copy_g2s_and_tme(device, use_tme):
    _require_musa(device)
    _require_pipeline_enhance_compiled()
    torch.manual_seed(0)
    M, N, K = 256, 256, 512
    BM, BN, BK = 128, 128, 64
    a = torch.randn((M, K), device="musa", dtype=torch.bfloat16) * 0.2
    b = torch.randn((K, N), device="musa", dtype=torch.bfloat16) * 0.2
    as_t = torch.rand((M, K // BK), device="musa", dtype=torch.float32) + 0.5
    bs_t = torch.rand((K // BK, N // BN), device="musa", dtype=torch.float32) + 0.5

    ref = torch.zeros((M, N), dtype=torch.float64)
    a_cpu, b_cpu = a.cpu().double(), b.cpu().double()
    as_cpu, bs_cpu = as_t.cpu().double(), bs_t.cpu().double()
    for ki in range(K // BK):
        p = a_cpu[:, ki * BK:(ki + 1) * BK] @ b_cpu[ki * BK:(ki + 1) * BK, :]
        for pn in range(N // BN):
            ref[:, pn * BN:(pn + 1) * BN] += (p[:, pn * BN:(pn + 1) * BN] * as_cpu[:, ki:ki + 1] * bs_cpu[ki, pn])
    ref = ref.float()

    kern = _block_scale_tme_kernel if use_tme else _block_scale_g2s_kernel
    copy_op = ("async_tme_copy_global_to_local" if use_tme else "async_copy_global_to_local")
    grid = ((M // BM) * (N // BN), )

    def _run(enh, kw):
        with triton.knobs.musa.scope():
            triton.knobs.musa.pipeline_enhance = enh
            c = torch.empty((M, N), device="musa", dtype=torch.bfloat16)
            comp = kern[grid](
                a,
                b,
                as_t,
                bs_t,
                c,
                M,
                N,
                K,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                as_t.stride(0),
                as_t.stride(1),
                bs_t.stride(0),
                bs_t.stride(1),
                c.stride(0),
                c.stride(1),
                BM=BM,
                BN=BN,
                BK=BK,
                num_warps=4,
                num_stages=3,
                **kw,
            )
            torch.musa.synchronize()
            return c, comp

    c_off, comp_off = _run(False, {})
    c_nohoist, comp_nohoist = _run(True, {"pipeline_hoist_copy": False})
    c_hoist, comp_hoist = _run(True, {"pipeline_hoist_copy": True})

    # Accuracy against FP64 reference and exact agreement across variants.
    assert torch.allclose(c_hoist.cpu().float(), ref, atol=5e-2, rtol=2e-2)
    assert torch.equal(c_off, c_nohoist)
    assert torch.equal(c_off, c_hoist)

    # Temporary ring attributes must be stripped.
    assert "flagtree_ring_" not in comp_hoist.asm["ttgir"]

    # Check copy ordering relative to ttmg.squad_dot_wait.
    def _positions(comp):
        lines = _extract_for_body(comp.asm["ttgir"]).splitlines()
        waits = [i for i, l in enumerate(lines) if "ttmg.squad_dot_wait" in l]
        copies = [i for i, l in enumerate(lines) if copy_op in l]
        assert len(waits) == 1 and len(copies) == 2
        return waits[0], copies

    w_off, cp_off = _positions(comp_off)
    w_nh, cp_nh = _positions(comp_nohoist)
    w_h, cp_h = _positions(comp_hoist)
    assert all(i > w_off for i in cp_off), "baseline copies should sit after squad_dot_wait"
    assert all(i > w_nh for i in cp_nh), "hoist=False copies should sit after squad_dot_wait"
    assert all(i < w_h for i in cp_h), "hoist=True copies should move before squad_dot_wait"
    if use_tme:
        # Ensure barrier_add_trans and arrive_barrier_noret moved atomically with TME copies.
        lines_h = _extract_for_body(comp_hoist.asm["ttgir"]).splitlines()
        add_idx = [i for i, l in enumerate(lines_h) if "barrier_add_trans" in l]
        arr_idx = [i for i, l in enumerate(lines_h) if "arrive_barrier_noret" in l]
        assert add_idx and arr_idx
        assert all(i < w_h for i in add_idx + arr_idx)


def test_pipeline_wgmma_carry_control_and_metadata(device):
    _require_musa(device)
    _require_pipeline_enhance_compiled()
    torch.manual_seed(0)
    M, N, K = 256, 256, 512
    a = torch.randn((M, K), device="musa", dtype=torch.bfloat16) * 0.2
    b = torch.randn((K, N), device="musa", dtype=torch.bfloat16) * 0.2
    ref = (a.cpu().double() @ b.cpu().double()).float()

    def _run(enh, kw):
        with triton.knobs.musa.scope():
            triton.knobs.musa.pipeline_enhance = enh
            c = torch.empty((M, N), device="musa", dtype=torch.bfloat16)
            comp = _plain_sqmma_gemm[(4, )](
                a,
                b,
                c,
                M,
                N,
                K,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                c.stride(0),
                c.stride(1),
                BM=128,
                BN=128,
                BK=32,
                num_warps=4,
                num_stages=3,
                **kw,
            )
            torch.musa.synchronize()
            return c, comp

    c_off, comp_off = _run(False, {})
    c_carry_on, comp_carry_on = _run(True, {"pipeline_wgmma_carry": True})
    c_carry_off_nh, comp_carry_off_nh = _run(True, {"pipeline_wgmma_carry": False, "pipeline_hoist_copy": False})
    c_carry_off_h, comp_carry_off_h = _run(True, {"pipeline_wgmma_carry": False, "pipeline_hoist_copy": True})

    for c in (c_off, c_carry_on, c_carry_off_nh, c_carry_off_h):
        assert torch.allclose(c.cpu().float(), ref, atol=5e-2, rtol=2e-2)
    assert torch.equal(c_off, c_carry_on)
    assert torch.equal(c_off, c_carry_off_nh)
    assert torch.equal(c_off, c_carry_off_h)

    assert comp_off.metadata.pipeline_wgmma_carry_applied is False
    assert comp_carry_on.metadata.pipeline_wgmma_carry_applied is True
    assert comp_carry_off_nh.metadata.pipeline_wgmma_carry_applied is False
    assert comp_carry_off_h.metadata.pipeline_wgmma_carry_applied is False

    # carry=False inserts an in-loop mtgpu.sqmma_wait; hoist=True moves copies before it.
    body_on = _extract_for_body(comp_carry_on.asm["ttgir"])
    body_nh = _extract_for_body(comp_carry_off_nh.asm["ttgir"])
    body_h = _extract_for_body(comp_carry_off_h.asm["ttgir"])
    assert "sqmma_wait" not in body_on
    assert "sqmma_wait" in body_nh and "sqmma_wait" in body_h
    w_nh = [i for i, l in enumerate(body_nh.splitlines()) if "sqmma_wait" in l][0]
    cp_nh = [i for i, l in enumerate(body_nh.splitlines()) if "async_copy_global_to_local" in l]
    w_h = [i for i, l in enumerate(body_h.splitlines()) if "sqmma_wait" in l][0]
    cp_h = [i for i, l in enumerate(body_h.splitlines()) if "async_copy_global_to_local" in l]
    assert all(i > w_nh for i in cp_nh)
    assert all(i < w_h for i in cp_h)


def test_pipeline_index_prefetch_and_merge_loads(device):
    _require_musa(device)
    _require_pipeline_enhance_compiled()
    torch.manual_seed(0)
    BM, BN, D, N_KV, N_TOPK = 64, 64, 128, 1024, 512
    q = torch.randn((BM, D), device="musa", dtype=torch.bfloat16) * 0.3
    k = torch.randn((N_KV, D), device="musa", dtype=torch.bfloat16) * 0.3
    v = torch.randn((N_KV, D), device="musa", dtype=torch.bfloat16) * 0.3
    idx = torch.randint(0, N_KV, (N_TOPK, ), device="musa", dtype=torch.int32)
    idx[::17] = -1

    tok_safe = idx.cpu().clamp(min=0).long()
    qk_ref = (q.cpu().double() @ k.cpu()[tok_safe].double().T) / (D**0.5)
    qk_ref = qk_ref.masked_fill((idx.cpu() < 0)[None, :], -1e9)
    ref = (torch.softmax(qk_ref, dim=-1) @ v.cpu()[tok_safe].double()).float()

    def _run(enh, kw):
        with triton.knobs.musa.scope():
            triton.knobs.musa.pipeline_enhance = enh
            o = torch.empty((BM, D), device="musa", dtype=torch.bfloat16)
            comp = _sparse_attn_kernel[(1, )](
                q,
                k,
                v,
                idx,
                o,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                o.stride(0),
                o.stride(1),
                N_TOPK,
                BM=BM,
                BN=BN,
                D=D,
                num_warps=4,
                num_stages=3,
                **kw,
            )
            torch.musa.synchronize()
            return o, comp

    o_off, comp_off = _run(False, {})
    o_m_off, comp_m_off = _run(
        True,
        {
            "pipeline_index_prefetch": True,
            "pipeline_merge_loads": "off",
            "pipeline_hoist_copy": False,
        },
    )
    o_m_all, comp_m_all = _run(
        True,
        {
            "pipeline_index_prefetch": True,
            "pipeline_merge_loads": "all",
            "pipeline_hoist_copy": False,
        },
    )
    o_noidx_off, comp_noidx_off = _run(
        True,
        {
            "pipeline_index_prefetch": False,
            "pipeline_merge_loads": "off",
            "pipeline_hoist_copy": False,
        },
    )
    o_noidx_any, comp_noidx_any = _run(
        True,
        {
            "pipeline_index_prefetch": False,
            "pipeline_merge_loads": "any",
            "pipeline_hoist_copy": True,
        },
    )

    for out in (o_off, o_m_off, o_m_all, o_noidx_off, o_noidx_any):
        assert torch.allclose(out.cpu().float(), ref, atol=2e-2, rtol=2e-2)
        assert torch.equal(o_off, out)

    # merge="all" merges the two pipelined idx copies (4 -> 3 g2s, fewer local_allocs).
    body_m_off = _extract_for_body(comp_m_off.asm["ttgir"])
    body_m_all = _extract_for_body(comp_m_all.asm["ttgir"])
    assert body_m_off.count("async_copy_global_to_local") == 4
    assert body_m_all.count("async_copy_global_to_local") == 3
    assert comp_m_all.metadata.shared < comp_m_off.metadata.shared

    # index_prefetch=False keeps the address index synchronous and deepens K/V ring buffers.
    body_noidx_off = _extract_for_body(comp_noidx_off.asm["ttgir"])
    assert body_noidx_off.count("tt.load") >= 1
    assert comp_noidx_off.metadata.shared > comp_m_off.metadata.shared

    # merge="any" removes the remaining duplicate idx async_copy and enables K/V hoisting.
    body_noidx_any = _extract_for_body(comp_noidx_any.asm["ttgir"])
    assert body_noidx_any.count("async_copy_global_to_local") == 2
    assert comp_noidx_any.metadata.shared < comp_noidx_off.metadata.shared


def test_pipeline_merge_loads_respects_intervening_store(device):
    _require_musa(device)
    _require_pipeline_enhance_compiled()
    BM, BN, BK = 64, 64, 64
    N_ITERS = 4
    base_idx = torch.arange(N_ITERS * BM, device="musa", dtype=torch.int32)
    k = torch.full((N_ITERS * BM, BK), 1.0, device="musa", dtype=torch.bfloat16)
    b = torch.full((N_ITERS, BK, BN), 0.25, device="musa", dtype=torch.bfloat16)
    expected_dot = torch.full((BM, BN), float(N_ITERS * BK) * 0.25, dtype=torch.float32)
    base_idx_2d = base_idx.cpu().view(N_ITERS, BM)
    expected_side_ctrl = base_idx_2d.sum(dim=0)
    expected_side_store = (base_idx_2d + 1).sum(dim=0)

    ctrl_ttgir_loads = {}
    for merge_mode in ("off", "all", "any"):
        idx = base_idx.clone()
        out = torch.empty((BM, BN), device="musa", dtype=torch.float32)
        side = torch.empty((BM, ), device="musa", dtype=torch.int32)
        with triton.knobs.musa.scope():
            triton.knobs.musa.pipeline_enhance = True
            comp = _store_between_loads_kernel[(1, )](
                idx,
                k,
                b,
                out,
                side,
                N_ITERS,
                BM=BM,
                BN=BN,
                BK=BK,
                num_warps=4,
                num_stages=3,
                pipeline_merge_loads=merge_mode,
            )
            torch.musa.synchronize()
            assert torch.allclose(out.cpu(), expected_dot, atol=1e-2)
            assert torch.equal(side.cpu(),
                               expected_side_store), (f"store between loads was mis-merged under mode={merge_mode}")
            body = _extract_for_body(comp.asm["ttgir"])
            assert "async_copy_global_to_local" in body
            assert "tt.store" in body
            assert body.count("tt.load") >= 1

            # Control without intervening store: merge-eligible loads must actually
            # merge under mode="any" (proving the store guard is non-vacuous).
            out_ctrl = torch.empty((BM, BN), device="musa", dtype=torch.float32)
            side_ctrl = torch.empty((BM, ), device="musa", dtype=torch.int32)
            comp_ctrl = _no_store_dup_loads_kernel[(1, )](
                base_idx,
                k,
                b,
                out_ctrl,
                side_ctrl,
                N_ITERS,
                BM=BM,
                BN=BN,
                BK=BK,
                num_warps=4,
                num_stages=3,
                pipeline_merge_loads=merge_mode,
            )
            torch.musa.synchronize()
            assert torch.allclose(out_ctrl.cpu(), expected_dot, atol=1e-2)
            assert torch.equal(side_ctrl.cpu(), expected_side_ctrl)
            ctrl_ttgir_loads[merge_mode] = _extract_for_body(comp_ctrl.asm["ttgir"]).count("tt.load")
    assert ctrl_ttgir_loads["off"] >= 1
    assert ctrl_ttgir_loads["any"] == 0


def test_pipeline_enhance_rollback_and_live_scope_invalidation(device):
    _require_musa(device)
    _require_pipeline_enhance_compiled()
    torch.manual_seed(0)
    M, N, K = 256, 256, 512
    BM, BN, BK = 128, 128, 64
    a = torch.randn((M, K), device="musa", dtype=torch.bfloat16) * 0.2
    b = torch.randn((K, N), device="musa", dtype=torch.bfloat16) * 0.2
    as_t = torch.rand((M, K // BK), device="musa", dtype=torch.float32) + 0.5
    bs_t = torch.rand((K // BK, N // BN), device="musa", dtype=torch.float32) + 0.5
    c = torch.empty((M, N), device="musa", dtype=torch.bfloat16)

    def _compile(enh, kw):
        with triton.knobs.musa.scope():
            triton.knobs.musa.pipeline_enhance = enh
            return _block_scale_g2s_kernel[(4, )](
                a,
                b,
                as_t,
                bs_t,
                c,
                M,
                N,
                K,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                as_t.stride(0),
                as_t.stride(1),
                bs_t.stride(0),
                bs_t.stride(1),
                c.stride(0),
                c.stride(1),
                BM=BM,
                BN=BN,
                BK=BK,
                num_warps=4,
                num_stages=3,
                **kw,
            )

    # Live scope toggle must recompile (not hit stale in-memory JIT cache).
    comp_on = _compile(True, {})
    comp_off = _compile(False, {})
    comp_off_override = _compile(
        False,
        {
            "pipeline_hoist_copy": True,
            "pipeline_index_prefetch": False,
            "pipeline_merge_loads": "any",
            "pipeline_wgmma_carry": False,
        },
    )
    assert comp_on.asm["ttgir"] != comp_off.asm["ttgir"]
    assert comp_off.asm["ttgir"] == comp_off_override.asm["ttgir"]


def test_mubin_private_memory_bytes_parser():
    """Pure-Python MTGPU ELF64 `.note` MsgPack parser extracts `.private_memory_size`."""
    import struct
    from triton.backends.mthreads.compiler import _mubin_private_memory_bytes

    # Non-ELF / truncated bytes gracefully return 0.
    assert _mubin_private_memory_bytes(b"") == 0
    assert _mubin_private_memory_bytes(b"not-an-elf") == 0

    # Construct a minimal ELF64 little-endian image with `.shstrtab` and `.note`
    # containing an MTGPU MsgPack payload: {"mtgpu.kernels": [{".private_memory_size": 384}]}.
    def _mp_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return bytes([0xA0 | len(b)]) + b

    payload = (
        bytes([0x81])  # fixmap(1)
        + _mp_str("mtgpu.kernels") + bytes([0x91])  # fixarray(1)
        + bytes([0x81])  # fixmap(1)
        + _mp_str(".private_memory_size") + bytes([0xCD]) + struct.pack(">H", 384))
    name = b"MTGPU\x00"
    note_bytes = (struct.pack("<III", len(name), len(payload), 0x40) + name + b"\x00" * ((4 - len(name) % 4) % 4) +
                  payload + b"\x00" * ((4 - len(payload) % 4) % 4))
    shstrtab = b"\x00.shstrtab\x00.note\x00"
    ehdr_size = 64
    shstr_off = ehdr_size
    note_off = shstr_off + len(shstrtab)
    shoff = (note_off + len(note_bytes) + 7) & ~7
    pad = b"\x00" * (shoff - (note_off + len(note_bytes)))

    ehdr = bytearray(64)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    struct.pack_into("<Q", ehdr, 40, shoff)
    struct.pack_into("<HHH", ehdr, 58, 64, 3, 1)  # shentsize=64, shnum=3, shstrndx=1

    sh_null = b"\x00" * 64
    sh_str = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0)
    sh_note = struct.pack("<IIQQQQIIQQ", 11, 7, 0, 0, note_off, len(note_bytes), 0, 0, 4, 0)
    elf = bytes(ehdr) + shstrtab + note_bytes + pad + sh_null + sh_str + sh_note
    assert _mubin_private_memory_bytes(elf) == 384


def test_carry_guard_reverts_on_spills_and_ra_failure(device, monkeypatch):
    """Carry guard retries once with pipeline_wgmma_carry=False on spills or PTXASError."""
    _require_musa(device)
    _require_pipeline_enhance_compiled()
    from triton.backends.mthreads.compiler import MUSABackend
    from triton.runtime.errors import PTXASError

    torch.manual_seed(0)
    M, N, K = 256, 256, 512
    a = torch.randn((M, K), device="musa", dtype=torch.bfloat16) * 0.2
    b = torch.randn((K, N), device="musa", dtype=torch.bfloat16) * 0.2
    ref = (a.cpu().double() @ b.cpu().double()).float()

    real_make_mubin = MUSABackend.make_mubin

    # Case 1: Simulated extra spills with carry=True -> guard replaces with carry=False.
    calls = []

    def _spilling_make_mubin(src, metadata, opt, arch):
        calls.append(opt.pipeline_wgmma_carry)
        res = real_make_mubin(src, metadata, opt, arch)
        metadata["mubin_private_memory_bytes"] = 256 if opt.pipeline_wgmma_carry else 0
        return res

    def _clear_jit_cache():
        for attr in ("device_caches", "cache"):
            obj = getattr(_plain_sqmma_gemm, attr, None)
            if isinstance(obj, dict):
                obj.clear()

    monkeypatch.setattr(MUSABackend, "make_mubin", staticmethod(_spilling_make_mubin))
    _clear_jit_cache()
    with triton.knobs.musa.scope(), triton.knobs.cache.scope():
        import tempfile
        with tempfile.TemporaryDirectory() as cdir:
            triton.knobs.cache.dir = cdir
            triton.knobs.musa.pipeline_enhance = True
            c = torch.empty((M, N), device="musa", dtype=torch.bfloat16)
            comp = _plain_sqmma_gemm[(4, )](
                a,
                b,
                c,
                M,
                N,
                K,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                c.stride(0),
                c.stride(1),
                BM=128,
                BN=128,
                BK=32,
                num_warps=4,
                num_stages=3,
                pipeline_wgmma_carry=True,
            )
            torch.musa.synchronize()
    assert calls == [True, False]
    assert comp.metadata.pipeline_wgmma_carry is False
    assert comp.metadata.pipeline_wgmma_carry_applied is False
    assert comp.metadata.mubin_private_memory_bytes == 0
    assert "sqmma_wait" in _extract_for_body(comp.asm["ttgir"])
    assert torch.allclose(c.cpu().float(), ref, atol=5e-2, rtol=2e-2)

    # Case 2: Simulated MTGPU RA failure (PTXASError) with carry=True -> recovers with carry=False.
    ra_calls = []

    def _ra_fail_make_mubin(src, metadata, opt, arch):
        ra_calls.append(opt.pipeline_wgmma_carry)
        if opt.pipeline_wgmma_carry:
            raise PTXASError("simulated MTGPU RA failure with carry")
        return real_make_mubin(src, metadata, opt, arch)

    monkeypatch.setattr(MUSABackend, "make_mubin", staticmethod(_ra_fail_make_mubin))
    _clear_jit_cache()
    with triton.knobs.musa.scope(), triton.knobs.cache.scope():
        import tempfile
        with tempfile.TemporaryDirectory() as cdir:
            triton.knobs.cache.dir = cdir
            triton.knobs.musa.pipeline_enhance = True
            c2 = torch.empty((M, N), device="musa", dtype=torch.bfloat16)
            comp2 = _plain_sqmma_gemm[(4, )](
                a,
                b,
                c2,
                M,
                N,
                K,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                c2.stride(0),
                c2.stride(1),
                BM=128,
                BN=128,
                BK=32,
                num_warps=4,
                num_stages=3,
                pipeline_wgmma_carry=True,
            )
            torch.musa.synchronize()
    assert ra_calls == [True, False]
    assert comp2.metadata.pipeline_wgmma_carry is False
    assert comp2.metadata.pipeline_wgmma_carry_applied is False
    assert isinstance(comp2.metadata.mubin_private_memory_bytes, int)
    assert torch.allclose(c2.cpu().float(), ref, atol=5e-2, rtol=2e-2)

    # Case 3: Optional spill probe failure (e.g. OutOfResources / RuntimeError)
    # must retain the working initial binary instead of aborting compilation.
    fail_probe_calls = []

    def _fail_probe_make_mubin(src, metadata, opt, arch):
        fail_probe_calls.append(opt.pipeline_wgmma_carry)
        if not opt.pipeline_wgmma_carry:
            raise RuntimeError("simulated optional spill probe failure")
        res = real_make_mubin(src, metadata, opt, arch)
        metadata["mubin_private_memory_bytes"] = 256
        return res

    monkeypatch.setattr(MUSABackend, "make_mubin", staticmethod(_fail_probe_make_mubin))
    _clear_jit_cache()
    with triton.knobs.musa.scope(), triton.knobs.cache.scope():
        import tempfile
        with tempfile.TemporaryDirectory() as cdir:
            triton.knobs.cache.dir = cdir
            triton.knobs.musa.pipeline_enhance = True
            c3 = torch.empty((M, N), device="musa", dtype=torch.bfloat16)
            comp3 = _plain_sqmma_gemm[(4, )](
                a,
                b,
                c3,
                M,
                N,
                K,
                a.stride(0),
                a.stride(1),
                b.stride(0),
                b.stride(1),
                c3.stride(0),
                c3.stride(1),
                BM=128,
                BN=128,
                BK=32,
                num_warps=4,
                num_stages=3,
                pipeline_wgmma_carry=True,
            )
            torch.musa.synchronize()
    assert fail_probe_calls == [True, False]
    assert comp3.metadata.pipeline_wgmma_carry is True
    assert torch.allclose(c3.cpu().float(), ref, atol=5e-2, rtol=2e-2)
    _clear_jit_cache()


def test_carry_guard_preserves_ws_num_warps_and_respects_stage_hook(monkeypatch):
    """Carry fallback must preserve lowering-derived num_warps and skip when stage hook is set."""
    from triton.backends.compiler import ReplaceLowering

    backend = _get_mthreads_backend()
    with triton.knobs.musa.scope():
        triton.knobs.musa.pipeline_enhance = True
        opt = backend.parse_options({"num_warps": 4, "pipeline_wgmma_carry": True})

    # Stub lowering: make_llir updates metadata["num_warps"] from 4 to 8 (WS total warps).
    monkeypatch.setattr(backend, "make_ttgir", lambda mod, meta, o, arch, cap: mod)

    def _fake_make_llir(mod, meta, o, arch):
        meta["num_warps"] = 8
        return "define void @k() { ret void }"

    def _fake_make_mubin(src, meta, o, arch):
        meta["mubin_private_memory_bytes"] = 256 if o.pipeline_wgmma_carry else 0
        return b"mubin"

    monkeypatch.setattr(backend, "make_llir", _fake_make_llir)
    monkeypatch.setattr(backend, "make_mubin", _fake_make_mubin)

    fake_ttir = "module { tt.func public @k() { tt.return } }"
    meta = {"pipeline_wgmma_carry_applied": True, "num_warps": 8}

    with triton.knobs.runtime.scope():
        triton.knobs.runtime.add_stages_inspection_hook = None
        with pytest.raises(ReplaceLowering) as exc_info:
            backend._make_mubin_with_carry_guard(
                "llir",
                meta,
                opt,
                opt.arch,
                31,
                {"ttir": fake_ttir},
            )
        assert exc_info.value.metadata["pipeline_wgmma_carry"] is False
        assert exc_info.value.metadata["num_warps"] == 8

        # With a custom add_stages_inspection_hook installed, carry retry is skipped.
        triton.knobs.runtime.add_stages_inspection_hook = lambda *a, **kw: ("k", "h")
        res = backend._make_mubin_with_carry_guard(
            "llir",
            meta,
            opt,
            opt.arch,
            31,
            {"ttir": fake_ttir},
        )
        assert res == b"mubin"
