import math

import pytest
import torch
import triton
import triton.language as tl
from triton._common_ir import ENABLED
from triton._flagtree_backend import FLAGTREE_BACKEND

pytestmark = pytest.mark.skipif(FLAGTREE_BACKEND != "metax" or not ENABLED, reason="requires MetaX CommonIR")


@triton.jit
def _dot(A, B, D, SECOND_DOT: tl.constexpr = False):
    m = tl.arange(0, 64)
    k = tl.arange(0, 32)
    a = tl.load(A + m[:, None] * 32 + k[None, :])
    b = tl.load(B + k[:, None] * 64 + m[None, :])
    d = tl.dot(a, b, out_dtype=D.dtype.element_ty)
    if SECOND_DOT:
        d = tl.dot(a, tl.trans(a), acc=d)
    tl.store(D + m[:, None] * 64 + m[None, :], d)


def test_fp16_matmul_with_layout_tune():
    a = torch.randint(-4, 5, (64, 32), device="cuda", dtype=torch.float16)
    b = torch.randint(-4, 5, (32, 64), device="cuda", dtype=torch.float16)
    out = torch.empty((64, 64), device="cuda", dtype=torch.float32)
    tuned_dot = triton.layout_tune()(_dot)
    tuned_dot[(1, )](a, b, out, num_warps=4)
    torch.testing.assert_close(out, a.float() @ b.float(), rtol=1e-5, atol=1e-4)

    result, = tuned_dot.autolayout_results.values()
    elapsed = result["timings_ms"][result["selected"]]
    assert 0 < elapsed and math.isfinite(elapsed)


def _make_dot_module(capability, a_type, b_type, out_type="*fp32", second_dot=False):
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, make_backend

    src = ASTSource(_dot, {"A": a_type, "B": b_type, "D": out_type, "SECOND_DOT": "constexpr"},
                    {"SECOND_DOT": second_dot})
    backend = make_backend(GPUTarget("maca", capability, 64))
    options = backend.parse_options({"num_warps": 4})
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    return backend.make_ir(src, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)


def test_fp64_layout_candidates(tmp_path):
    from triton._C.libtriton import metax
    from triton.backends.metax.layout_tune import insert_dot_layout_candidate

    target = triton.runtime.driver.active.get_current_target()
    module = _make_dot_module(target.arch, "*fp64", "*fp64", "*fp64")
    domain, = metax.layout_tune.enumerate_dot_layout_plans(module, target.arch, 4)
    assert domain["plans"]

    # Give each K position a distinct, exactly representable contribution.
    a = (2.0**torch.arange(32, dtype=torch.float64)).expand(64, 32).contiguous()
    b = torch.ones((32, 64), dtype=torch.float64)
    expected = a @ b
    a, b = a.cuda(), b.cuda()
    out = torch.empty_like(expected, device="cuda")
    for plan in domain["plans"]:
        mma = str(plan["mma"])
        assert "elementsMNK = [1, 1, 1]" in mma, mma
        variant = insert_dot_layout_candidate(module.clone(), {domain["dot_id"]: plan})
        path = tmp_path / f"{plan['plan_id']}.ttir"
        path.write_text(variant.str())
        kernel = triton.compile(str(path), target=target, options={"num_warps": 4})
        out.fill_(float("nan"))
        kernel[(1, 1, 1)](a, b, out)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0, msg=lambda msg: f"{mma}\n{msg}")


@pytest.mark.parametrize("a_type,b_type", [("*fp8e4nv", "*fp8e5"), ("*fp8e5", "*fp8e4nv")])
def test_mixed_fp8_uses_ordinary_variant(a_type, b_type):
    """Mixed-FP8 dots must not enter the layout-tune domain."""
    from triton._C.libtriton import metax
    from triton.backends.metax.layout_tune import compose_kernel_candidates

    mod = _make_dot_module(86, a_type, b_type)
    domains = metax.layout_tune.enumerate_dot_layout_plans(mod, 86, 4)
    assert compose_kernel_candidates(domains) == [{}]


@pytest.mark.parametrize("a_type,b_type", [(torch.float8_e4m3fn, torch.float8_e5m2),
                                           (torch.float8_e5m2, torch.float8_e4m3fn)])
def test_mixed_fp8_matmul_on_device(a_type, b_type):
    rng = torch.Generator().manual_seed(1834)
    a = (torch.randint(-8, 9, (64, 32), generator=rng).float() / 4).to(a_type)
    b = (torch.randint(-8, 9, (32, 64), generator=rng).float() / 4).to(b_type)
    expected = a.float() @ b.float()
    a, b = a.cuda(), b.cuda()
    out = torch.full_like(expected, float("nan"), device="cuda")
    triton.layout_tune()(_dot)[(1, )](a, b, out, num_warps=4)
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-5)


def test_mixed_fp8_keeps_other_dot_tunable():
    """A mixed-FP8 dot must not suppress tuning for a co-located native dot."""
    from triton._C.libtriton import metax
    from triton.backends.metax.layout_tune import compose_kernel_candidates, insert_dot_layout_candidate

    mod = _make_dot_module(86, "*fp8e4nv", "*fp8e5", second_dot=True)
    domain, = metax.layout_tune.enumerate_dot_layout_plans(mod, 86, 4)
    assert domain["dot_id"].endswith("/dot/1")
    candidates = compose_kernel_candidates([domain])
    assert len(candidates) > 1
    insert_dot_layout_candidate(mod, candidates[0])
    assert mod.verify()
    ops = []
    mod.walk(ops.append)
    mixed, native = [op for op in ops if op.get_name() == "tt.dot"]
    hinted_values = {op.get_operand(0).id() for op in ops if op.get_name() == "tile.set_layout"}
    assert mixed.get_result(0).id() not in hinted_values
    assert native.get_result(0).id() in hinted_values


def test_tensor_descriptor_replay_preserves_aliases():
    from triton.runtime._commonir_layout_tune import _scratch_arguments
    from triton.tools.tensor_descriptor import TensorDescriptor

    tensor = torch.zeros((8, 16), device="cuda")
    view = tensor[:, 4:12]
    desc = TensorDescriptor.from_tensor(view, [4, 8], padding="nan")
    (trial_desc, trial_tensor), reset = _scratch_arguments((desc, tensor))

    assert trial_desc.shape == desc.shape
    assert trial_desc.strides == desc.strides
    assert trial_desc.block_shape == desc.block_shape
    assert trial_desc.padding == desc.padding
    for _ in range(3):
        reset()
        trial_desc.base.add_(1)
        assert torch.all(trial_tensor[:, 4:12] == 1)
        assert torch.count_nonzero(tensor) == 0
