# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Remote buffered-tensor local_ptr under CommonIR.

``tle.remote(buf, ...)`` marks a shared-memory buffer as living in a peer CTA.
``tle.gpu.local_ptr`` on such a buffer must materialize pointers for it instead
of rejecting the request; the Enflame GCU backend lowers the resulting pointer
chain through ``tle.remote_pointers`` (distributed shared memory).
"""

import pytest
import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton._common_ir import ENABLED as COMMON_IR_ENABLED
from triton.compiler import ASTSource


@triton.jit
def _remote_local_ptr_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr):
    idx = tl.arange(0, BLOCK)
    buf = tle.gpu.alloc([BLOCK], dtype=tl.float32, scope=tle.gpu.smem)
    local = tle.gpu.local_ptr(buf, (idx, ))
    tl.store(local, tl.load(x_ptr + idx))

    peer = tle.remote(buf, shard_id=0, space="cluster")
    remote = tle.gpu.local_ptr(peer, (idx, ))
    tl.store(remote, tl.load(x_ptr + idx))

    tl.store(out_ptr + idx, tl.load(local))


def _is_gcu() -> bool:
    try:
        return triton.runtime.driver.active.get_current_target().backend == "gcu"
    except Exception:
        return False


@pytest.mark.skipif(not COMMON_IR_ENABLED, reason="requires a CommonIR build")
@pytest.mark.skipif(not _is_gcu(), reason="remote local_ptr coverage for GCU; CUDA SM90+ has its own test")
def test_remote_local_ptr_lowers_to_remote_pointers():
    target = triton.runtime.driver.active.get_current_target()
    source = ASTSource(
        _remote_local_ptr_kernel,
        {"x_ptr": "*fp32", "out_ptr": "*fp32", "BLOCK": "constexpr"},
        constexprs={"BLOCK": 64},
    )
    kernel = triton.compile(source, target=target)
    ttgir = kernel.asm["ttgir"]
    assert "tle.local_pointers" in ttgir
    assert "tle.remote_pointers" in ttgir
    # The CommonIR bridge must be fully consumed by the lowering.
    assert "tile." not in ttgir


class _FakeModule:
    """Minimal stand-in for an MLIR module: the heuristic only inspects str()."""

    def __init__(self, text):
        self._text = text

    def __str__(self):
        return self._text


def _requires_flagcx(text):
    from triton.backends.enflame.compiler import _uses_tle_distributed as detect
    return detect(_FakeModule(text))


def _set_flagcx_available(monkeypatch, available):
    from triton.backends.enflame.distributed import flagcx_rt_conf
    monkeypatch.setattr(flagcx_rt_conf, "is_available", available)


@pytest.mark.skipif(not _is_gcu(), reason="Enflame backend heuristic")
def test_cluster_remote_pointer_does_not_require_flagcx(monkeypatch):
    _set_flagcx_available(monkeypatch, True)
    ttir = ('"tle.remote_pointers"(%p, %id) <{operandSegmentSizes = array<i32: 1, 0, 1, 0, 0, 0>, '
            'space = "cluster"}>')
    assert _requires_flagcx(ttir) is False


@pytest.mark.skipif(not _is_gcu(), reason="Enflame backend heuristic")
def test_node_remote_pointer_requires_flagcx(monkeypatch):
    _set_flagcx_available(monkeypatch, True)
    ttir = ('"tle.remote_pointers"(%p, %id) <{operandSegmentSizes = array<i32: 1, 0, 1, 0, 0, 0>, '
            'space = "node"}>')
    assert _requires_flagcx(ttir) is True


@pytest.mark.skipif(not _is_gcu(), reason="Enflame backend heuristic")
def test_remote_pointer_without_space_requires_flagcx(monkeypatch):
    _set_flagcx_available(monkeypatch, True)
    # Fail safe: an unknown form keeps pulling in libflagcx_device.bc.
    ttir = '"tle.remote_pointers"(%p, %id) : (!ttg.memdesc<64xf32>, i32) -> tensor<64x!tt.ptr<f32, 3>>'
    assert _requires_flagcx(ttir) is True


@pytest.mark.skipif(not _is_gcu(), reason="Enflame backend heuristic")
@pytest.mark.parametrize("op", ["remote_put", "remote_get", "distributed_barrier"])
def test_flagcx_ops_still_require_bitcode(monkeypatch, op):
    _set_flagcx_available(monkeypatch, True)
    assert _requires_flagcx(f'"tle.{op}"() : () -> ()') is True


@pytest.mark.skipif(not _is_gcu(), reason="Enflame backend heuristic")
def test_flagcx_ops_skip_bitcode_when_flagcx_unavailable(monkeypatch):
    _set_flagcx_available(monkeypatch, False)
    assert _requires_flagcx('"tle.node_put"(%a, %b) : (tensor<64x!tt.ptr<f32>>, i32) -> ()') is False
