# async load policy
"""HCU lowering tests that do not initialize a GPU or run the vendor assembler."""
import re

import pytest

import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

pytest.importorskip("triton.backends.hcu.compiler_hcu")
from triton.backends.hcu.compiler_hcu import HIPBackend


@triton.jit
def _async_load_policy_matmul(A, B, C, ASYNC_A: tl.constexpr, ASYNC_B: tl.constexpr, BLOCK_PTR: tl.constexpr,
                              STAGES: tl.constexpr):
    m = tl.arange(0, 64)
    n = tl.arange(0, 64)
    k = tl.arange(0, 64)
    if BLOCK_PTR:
        ap = tl.make_block_ptr(A, (1024, 1024), (1024, 1), (0, 0), (64, 64), (1, 0))
        bp = tl.make_block_ptr(B, (1024, 1024), (1024, 1), (0, 0), (64, 64), (1, 0))
    acc = tl.zeros((64, 64), tl.float32)
    for i in tl.range(0, 16, num_stages=STAGES):
        if BLOCK_PTR:
            if ASYNC_A is None:
                a = tl.load(ap, boundary_check=(0, 1), padding_option="zero")
            else:
                a = tle.load(ap, boundary_check=(0, 1), padding_option="zero", is_async=ASYNC_A)
            if ASYNC_B is None:
                b = tl.load(bp, boundary_check=(0, 1), padding_option="zero")
            else:
                b = tle.load(bp, boundary_check=(0, 1), padding_option="zero", is_async=ASYNC_B)
            ap = tl.advance(ap, (0, 64))
            bp = tl.advance(bp, (64, 0))
        else:
            a_ptr = A + m[:, None] * 1024 + (i * 64 + k[None, :])
            b_ptr = B + (i * 64 + k[:, None]) * 1024 + n[None, :]
            if ASYNC_A is None:
                a = tl.load(a_ptr)
            else:
                a = tle.load(a_ptr, is_async=ASYNC_A)
            if ASYNC_B is None:
                b = tl.load(b_ptr)
            else:
                b = tle.load(b_ptr, is_async=ASYNC_B)
        acc = tl.dot(a, b, acc)
    tl.store(C + m[:, None] * 1024 + n[None, :], acc)


class _LoweringFinished(Exception):
    pass


@triton.jit
def _async_load_policy_local_copy(A, C, POLICY: tl.constexpr, COPY: tl.constexpr):
    r = tl.broadcast_to(tl.arange(0, 16)[:, None], (16, 64))
    c = tl.broadcast_to(tl.arange(0, 64)[None, :], (16, 64))
    buf = tle.gpu.alloc((16, 64), dtype=tl.bfloat16, nv_mma_shared_layout=False)
    if COPY:
        tle.gpu.copy(A + r * 64 + c, buf, (16, 64))
    else:
        if POLICY == -1:
            value = tl.load(A + r * 64 + c)
        else:
            value = tle.load(A + r * 64 + c, is_async=POLICY == 1)
        buf.store(value)
    tl.store(C + r * 64 + c, buf.load())


def _async_load_policy_ttgir(monkeypatch, async_a, async_b, block_ptr, **options):
    captured = []

    def capture(mod, metadata, opts):
        captured.append(str(mod))
        raise _LoweringFinished

    monkeypatch.setattr(HIPBackend, "make_llir", staticmethod(capture))
    source = ASTSource(
        _async_load_policy_matmul,
        signature={"A": "*bf16", "B": "*bf16", "C": "*bf16"},
        constexprs={
            "ASYNC_A": async_a, "ASYNC_B": async_b, "BLOCK_PTR": block_ptr, "STAGES": options.get("num_stages", 2)
        },
        attrs={(i, ): [("tt.divisibility", 16), ("tt.pointer_range", 32)]
               for i in range(3)},
    )
    with pytest.raises(_LoweringFinished):
        triton.compile(source, target=GPUTarget("hip", options.pop("arch", "gfx936"), 64),
                       options={"num_warps": 4, "num_stages": 2, "optimize_epilogue": False, **options})
    return captured[0]


@pytest.mark.parametrize("layout", [2, 3, 4])
def test_unsupported_mmac_layout(monkeypatch, layout, capfd):
    with pytest.raises(RuntimeError):
        _async_load_policy_ttgir(monkeypatch, False, False, False, mmac_layout_force=layout)
    assert "require lit/lts support" in capfd.readouterr().err


@pytest.mark.parametrize("warp_m", [1, 2, 4])
def test_mmac_wave_partition(monkeypatch, warp_m):
    ir = _async_load_policy_ttgir(monkeypatch, False, False, False, mmac_warps_m=warp_m)
    assert f'#mma = #ttg.amd_mfma<{{version = 3, warpsPerCTA = [{warp_m}, {4 // warp_m}]' in ir


def test_mmac_wave_partition_geometry(monkeypatch, capfd):
    with pytest.raises(RuntimeError):
        _async_load_policy_ttgir(monkeypatch, False, False, False, num_warps=8, mmac_warps_m=8)
    assert "does not fit" in capfd.readouterr().err


@pytest.mark.parametrize("arch,warps,m", [("gfx936", 8, 3), ("gfx936", 4, 8), ("gfx938", 8, 4)])
def test_mmac_wave_partition_options(arch, warps, m):
    from triton.backends.hcu.compiler_hcu import HIPOptions
    with pytest.raises(ValueError, match="mmac_warps_m"):
        HIPOptions(arch=arch, num_warps=warps, mmac_warps_m=m)


# lds barrier order
from ._helpers import load_fixture
from triton._C.libtriton import hcu

_lds_barrier_order_BASE = '''
declare void @llvm.amdgcn.s.barrier()
declare void @llvm.amdgcn.wave.barrier()
declare i1 @input_pred()
define void @fixture() {
entry:
  %p = call i1 @input_pred()
  %v = load i32, ptr addrspace(3) poison
  call void @llvm.amdgcn.s.barrier()
  br i1 %p, label %use, label %exit
use:
  store i32 %v, ptr addrspace(1) poison
  br label %exit
exit:
  call void @llvm.amdgcn.wave.barrier()
  ret void
}
'''


def test_fence_before_cta_barrier_preserves_memory_operations(tmp_path):
    module, keep = load_fixture(tmp_path, _lds_barrier_order_BASE)
    before = str(module)
    assert hcu.preserve_lds_barrier_order(module, 'gfx936') == 1
    after = str(module)
    assert re.search(r'call void asm sideeffect "", "~\{memory\}"\(\)\n  call void @llvm.amdgcn.s.barrier', after)
    assert before.count('load i32') == after.count('load i32') == 1
    assert before.count('store i32') == after.count('store i32') == 1
    assert after.count('call void @llvm.amdgcn.wave.barrier') == 1
    assert before.count('call void @llvm.amdgcn.s.barrier') == after.count('call void @llvm.amdgcn.s.barrier') == 1


@pytest.mark.parametrize('arch', ['gfx928', 'gfx942', 'gfx950', 'gfx1250'])
def test_other_architectures_unchanged(tmp_path, arch):
    module, keep = load_fixture(tmp_path, _lds_barrier_order_BASE)
    before = str(module)
    assert hcu.preserve_lds_barrier_order(module, arch) == 0
    assert str(module) == before


def test_wave_barrier_only_unchanged(tmp_path):
    module, keep = load_fixture(tmp_path, _lds_barrier_order_BASE.replace('  call void @llvm.amdgcn.s.barrier()\n', ''))
    before = str(module)
    assert hcu.preserve_lds_barrier_order(module, 'gfx936') == 0
    assert str(module) == before
