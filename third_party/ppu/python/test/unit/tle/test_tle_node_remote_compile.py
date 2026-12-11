"""Compile-level coverage for inter-node ``tle.remote(space="node")`` on PPU.

Phase 6 opens plain node GET/PUT.  The fused ``tle.node_put`` /
``tle.node_get`` ops lower to the FlagCX net API in AS0 and are followed by a
``flagcxDevNetFlushS`` completion drain, because the PPU proxy transport only
enqueues put/get work.  Remote notification (put+signal) stays unsupported:
BAREX has no remote atomic and its ``iputSignal`` callback is NULL.
"""

import os
import shutil

import pytest

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget

pytest.importorskip("triton._C.libtriton.tle", reason="libtriton was built without FLAGTREE_TLE")


def _ppu_sdk_available() -> bool:
    sdk = os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME")
    return bool(sdk and os.path.isfile(os.path.join(sdk, "bin", "ppu-llc"))) or bool(shutil.which("ppu-llc"))


import triton.experimental.tle.language as tle  # noqa: E402
from triton.runtime import DistributedRtContext  # noqa: E402

_GPU_TARGET = GPUTarget("cuda", 80, 32)
_N = 64


@triton.jit
def _node_put(buf, ctx: tl.constexpr, peer: tl.constexpr, src_offset, dst_offset, N: tl.constexpr):
    offs = tl.arange(0, N)
    remote = tle.remote(ctx, space="node", dtype=tl.float32, shard_id=peer)
    values = tl.load(buf + src_offset + offs)
    tl.store(remote + dst_offset + offs, values)


@triton.jit
def _node_get(buf, ctx: tl.constexpr, peer: tl.constexpr, src_offset, dst_offset, N: tl.constexpr):
    offs = tl.arange(0, N)
    remote = tle.remote(ctx, space="node", dtype=tl.float32, shard_id=peer)
    values = tl.load(remote + src_offset + offs)
    tl.store(buf + dst_offset + offs, values)


@triton.jit
def _node_get_thread(buf, ctx: tl.constexpr, peer: tl.constexpr, src_offset, dst_offset, N: tl.constexpr):
    offs = tl.arange(0, N)
    remote = tle.remote(ctx, space="node", dtype=tl.float32, shard_id=peer, coopkind="thread")
    tl.store(buf + dst_offset + offs, tl.load(remote + src_offset + offs))


@triton.jit
def _node_get_context(buf, ctx: tl.constexpr, peer: tl.constexpr, src_offset, dst_offset, N: tl.constexpr):
    offs = tl.arange(0, N)
    remote = tle.remote(ctx, space="node", dtype=tl.float32, shard_id=peer, context_id=4)
    tl.store(buf + dst_offset + offs, tl.load(remote + src_offset + offs))


def _signature():
    return {
        "buf": "*fp32",
        "ctx": "constexpr",
        "peer": "constexpr",
        "src_offset": "i32",
        "dst_offset": "i32",
        "N": "constexpr",
    }


def _compile(fn, constexprs=None):
    source = triton.compiler.ASTSource(
        fn=fn,
        signature=_signature(),
        constexprs={"ctx": DistributedRtContext(0x1000, 0x2000), "peer": 1, "N": _N, **(constexprs or {})},
    )
    return triton.compile(source, target=_GPU_TARGET)


@pytest.mark.parametrize("fn,op,symbol,binding_prefix", [
    (_node_put, "tle.node_put", "flagcxDevNetPutS", "s"),
    (_node_get, "tle.node_get", "flagcxDevNetGetS", "d"),
])
def test_node_transfer_compiles_with_completion_flush(fn, op, symbol, binding_prefix):
    if not _ppu_sdk_available():
        pytest.skip("PPU SDK not available")
    compiled = _compile(fn)
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]

    assert op in ttgir
    assert "tle.remote_pointers" not in ttgir
    assert f"{symbol}" in llir
    assert "flagcxDevNetGetFromCommS" in llir
    assert "flagcxDevNetFlushS" in llir
    # AS0 ABI: handles are materialized with inttoptr and no address-space
    # cast appears on the FlagCX net path.
    assert "inttoptr (i64" in llir
    assert "addrspacecast" not in llir
    assert compiled.metadata.tle_node_buffer_bindings == f"{binding_prefix}:0:{0x1000}"


def test_node_get_context_id_out_of_range_is_rejected():
    with pytest.raises(NotImplementedError, match=r"context_id=4"):
        _compile(_node_get_context)


def test_node_get_thread_coop_is_rejected():
    with pytest.raises(NotImplementedError, match=r"coop_kind=0|only 'block' is supported"):
        _compile(_node_get_thread)
