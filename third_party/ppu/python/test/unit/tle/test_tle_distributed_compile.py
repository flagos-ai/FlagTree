"""Compile-level coverage for PPU TLE distributed primitives.

Covers ``tle.shard_id``, ``tle.remote`` (device direct/copy and node
GET/PUT), ``tle.signal``/``tle.signal_wait``, the FlagCX space barriers and
the grid/grid_axis barriers, including the PPU capability gates.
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


def _require_sdk():
    if not _ppu_sdk_available():
        pytest.skip("PPU SDK not available")


import triton.experimental.tle.language as tle  # noqa: E402
from triton.experimental.tle import is_tle_supported  # noqa: E402
from triton.runtime import DistributedRtContext  # noqa: E402

_GPU_TARGET = GPUTarget("cuda", 80, 32)
_DEVICE_MESH = tle.device_mesh(tle.MeshConfig(device=2))
_WORLD_MESH = tle.device_mesh(tle.MeshConfig(node=1, device=2))
_INTER_MESH = tle.device_mesh(tle.MeshConfig(node=2, device=2))
_BLOCK_MESH = tle.device_mesh({"block": [("block_x", 2)]})
_AXIS_MESH = _BLOCK_MESH.axis_group("block_x", group_shape=(1, ))


def _ctx():
    return DistributedRtContext(0x1000, 0x2000)


def _compile(fn, signature, constexprs, options=None):
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    return triton.compile(source, target=_GPU_TARGET, options=options)


def test_distributed_primitives_are_declared_supported():
    assert is_tle_supported(("shard_id", "remote", "signal", "signal_wait", "distributed_barrier"))


# --- shard_id --------------------------------------------------------------


@triton.jit
def _rank_axes(out, ctx: tl.constexpr, mesh: tl.constexpr):
    tl.store(out + 0, tle.shard_id(mesh, "device", device_dptr=ctx))
    tl.store(out + 1, tle.shard_id(mesh, "node", device_dptr=ctx))


@triton.jit
def _invalid_axis(out, mesh: tl.constexpr):
    tl.store(out, tle.shard_id(mesh, "missing_axis"))


def test_shard_id_rank_axes_compile_to_flagcx_accessors():
    _require_sdk()
    compiled = _compile(
        _rank_axes,
        {"out": "*i32", "ctx": "constexpr", "mesh": "constexpr"},
        {"ctx": _ctx(), "mesh": tle.device_mesh(tle.MeshConfig(node=2, device=2))},
    )
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "get_device_id" in ttgir
    assert "get_world_rank" in ttgir
    assert "get_num_pes" in ttgir
    assert "inttoptr (i64" in llir
    assert "PpuPlatform" in llir
    assert "hgbin" in compiled.asm


def test_shard_id_rejects_unknown_axis():
    mesh = tle.device_mesh({"block": [("block_x", 2)]})
    with pytest.raises(Exception, match="unknown mesh axis"):
        _compile(_invalid_axis, {"out": "*i32", "mesh": "constexpr"}, {"mesh": mesh})


# --- tle.remote ------------------------------------------------------------


@triton.jit
def _remote_device(out, ctx: tl.constexpr, peer: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    remote_read = tle.remote(ctx, space="device", dtype=tl.float32, shard_id=peer, offset=0)
    remote_write = tle.remote(ctx, space="device", dtype=tl.float32, shard_id=peer, offset=BLOCK)
    values = tl.load(remote_read + offs)
    tl.store(out + offs, values)
    tl.store(remote_write + offs, values + 1.0)


@triton.jit
def _remote_device_no_offset(out, ctx: tl.constexpr, peer: tl.constexpr):
    remote = tle.remote(ctx, space="device", dtype=tl.float32, shard_id=peer)
    tl.store(out, tl.load(remote))


def test_remote_device_lowering_uses_ppu_pointer_abi():
    _require_sdk()
    compiled = _compile(
        _remote_device,
        {"out": "*fp32", "ctx": "constexpr", "peer": "constexpr", "BLOCK": "constexpr"},
        {"ctx": _ctx(), "peer": 1, "BLOCK": 64},
    )
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "remote_pointers" in ttgir
    assert "flagcxGetIntraPointerC" in llir
    assert "addrspacecast" in llir
    assert "inttoptr (i64" in llir
    assert "hgbin" in compiled.asm


def test_remote_device_direct_requires_offset():
    with pytest.raises(Exception, match="device space remote pointers require an offset"):
        _compile(_remote_device_no_offset, {"out": "*fp32", "ctx": "constexpr", "peer": "constexpr"},
                 {"ctx": _ctx(), "peer": 1})


@triton.jit
def _remote_copy(buf, ctx: tl.constexpr, peer: tl.constexpr, N: tl.constexpr, SPACE: tl.constexpr, COOP: tl.constexpr):
    offs = tl.arange(0, N)
    remote = tle.remote(ctx, shard_id=peer, space=SPACE, dtype=tl.float32, mode="copy", coopkind=COOP)
    tl.store(remote + 2 * N + offs, tl.load(buf + offs))
    tl.store(buf + 4 * N + offs, tl.load(remote + 3 * N + offs))


@pytest.mark.parametrize(("space", "team_symbol"), [("device", "tle.remote_pointers"), ("node", "tle.remote_pointers")])
def test_remote_copy_fuses_to_put_get_with_completion_flush(space, team_symbol):
    _require_sdk()
    compiled = _compile(
        _remote_copy,
        {
            "buf": "*fp32", "ctx": "constexpr", "peer": "constexpr", "N": "constexpr", "SPACE": "constexpr", "COOP":
            "constexpr"
        },
        {"ctx": _ctx(), "peer": 1, "N": 16, "SPACE": space, "COOP": "block"},
    )
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "tle.remote_put" in ttgir
    assert "tle.remote_get" in ttgir
    assert "tle.remote_pointers" not in ttgir
    assert "flagcxDevPut" in llir
    assert "flagcxDevGet" in llir
    assert "flagcxDevFlush" in llir
    assert "inttoptr (i64" in llir
    assert "addrspacecast" not in llir
    assert compiled.metadata.tle_remote_buffer_bindings == f"d:0:{_ctx().comm_ptr}, s:0:{_ctx().comm_ptr}"


@triton.jit
def _remote_node(out, ctx: tl.constexpr, peer: tl.constexpr, CONTEXT: tl.constexpr, COOP: tl.constexpr):
    offs = tl.arange(0, 64)
    remote = tle.remote(ctx, space="node", dtype=tl.float32, shard_id=peer, context_id=CONTEXT, coopkind=COOP)
    tl.store(out + offs, tl.load(remote + offs))


def test_remote_node_rejects_bad_context_and_coop():
    with pytest.raises(NotImplementedError, match=r"context_id=4"):
        _compile(_remote_node,
                 {"out": "*fp32", "ctx": "constexpr", "peer": "constexpr", "CONTEXT": "constexpr", "COOP": "constexpr"},
                 {"ctx": _ctx(), "peer": 1, "CONTEXT": 4, "COOP": "block"})
    with pytest.raises(NotImplementedError, match=r"only 'block' is supported"):
        _compile(_remote_node,
                 {"out": "*fp32", "ctx": "constexpr", "peer": "constexpr", "CONTEXT": "constexpr", "COOP": "constexpr"},
                 {"ctx": _ctx(), "peer": 1, "CONTEXT": 0, "COOP": "thread"})


def test_remote_copy_rejects_non_block_coop():
    with pytest.raises(NotImplementedError, match=r"only 'block' is supported"):
        _compile(
            _remote_copy, {
                "buf": "*fp32", "ctx": "constexpr", "peer": "constexpr", "N": "constexpr", "SPACE": "constexpr", "COOP":
                "constexpr"
            }, {"ctx": _ctx(), "peer": 1, "N": 16, "SPACE": "device", "COOP": "thread"})


# --- tle.signal / tle.signal_wait ------------------------------------------


@triton.jit
def _signal_ops(out, ctx: tl.constexpr, peer: tl.constexpr):
    tle.signal(ctx, peer, slot_id=0, op="inc", space="intra_node", group_kind="block")
    tle.signal(ctx, peer, slot_id=1, value=2, op="add", space="intra_node", group_kind="block")
    tle.signal(ctx, peer, slot_id=2, op="inc", space="intra_node", group_kind="block")
    tle.signal(ctx, peer, slot_id=3, op="inc", space="world", group_kind="block")
    tle.signal(ctx, peer, slot_id=6, op="inc", space="intra_node", group_kind="warp", scope="device")
    tle.signal_wait(ctx, slot_id=0, wait_kind="signal", target=1, group_kind="block", order="acquire")
    tle.signal_wait(ctx, slot_id=4, wait_kind="counter", target=1, group_kind="block", order="relaxed")
    tle.signal_wait(ctx, slot_id=5, wait_kind="shadow", group_kind="block", order="acquire")
    tle.signal_wait(ctx, slot_id=7, wait_kind="signal", target=2, group_kind="warp", order="relaxed")
    tl.store(out, 1)


@triton.jit
def _signal_inter(out, ctx: tl.constexpr, peer: tl.constexpr):
    tle.signal(ctx, peer, slot_id=0, op="inc", space="inter_node", group_kind="block")
    tl.store(out, 1)


@triton.jit
def _signal_thread(out, ctx: tl.constexpr, peer: tl.constexpr):
    tle.signal(ctx, peer, slot_id=0, op="inc", space="intra_node", group_kind="thread")
    tl.store(out, 1)


def _compile_signal(fn):
    return _compile(fn, {"out": "*i32", "ctx": "constexpr", "peer": "constexpr"}, {"ctx": _ctx(), "peer": 1})


def test_signal_wait_lowering_reaches_as0_device_calls():
    _require_sdk()
    compiled = _compile_signal(_signal_ops)
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "tle.signal" in ttgir
    assert "tle.signal_wait" in ttgir
    for symbol in ("flagcxDevSignalInc", "flagcxDevSignalAdd", "flagcxDevWaitSignal", "flagcxDevWaitCounter",
                   "flagcxDevWaitSignalMeetShadow"):
        assert symbol in llir, symbol
    assert "inttoptr (i64" in llir
    assert "addrspacecast" not in llir
    assert "ppu.atom.add.release.sys" in llir
    assert "ppu.atom.add.acq_rel.sys" in llir
    assert "ppu.fence.sc.sys" in llir
    assert "hgbin" in compiled.asm


def test_signal_gate_and_collective_fence():
    with pytest.raises(NotImplementedError, match=r"space='inter'"):
        _compile_signal(_signal_inter)
    _require_sdk()
    assert "ppu.fence.sc.sys" in _compile_signal(_signal_ops).asm["llir"]
    # A thread-group signal is emitted per thread, so no group fence is added.
    llir = _compile_signal(_signal_thread).asm["llir"]
    assert "ppu.fence.sc.sys" not in llir
    assert "ppu.atom.add.release.sys" in llir


# --- space / grid barriers -------------------------------------------------


@triton.jit
def _barrier_ops(out, ctx: tl.constexpr, device_mesh: tl.constexpr, world_mesh: tl.constexpr):
    tle.distributed_barrier(device_mesh, device_dptr=ctx, space="device", barrier_kind="sync", group_kind="block",
                            index=0, context_id=0)
    tle.distributed_barrier(device_mesh, device_dptr=ctx, space="device", barrier_kind="arrive", group_kind="warp",
                            index=1, context_id=1)
    tle.distributed_barrier(device_mesh, device_dptr=ctx, space="device", barrier_kind="wait", group_kind="warp",
                            index=1, context_id=1)
    tle.distributed_barrier(world_mesh, device_dptr=ctx, space="world", barrier_kind="sync", group_kind="block",
                            index=2, context_id=0)
    tl.store(out, 1)


@triton.jit
def _barrier_variant(out, ctx: tl.constexpr, mesh: tl.constexpr, SPACE: tl.constexpr, GROUP: tl.constexpr,
                     INDEX: tl.constexpr, CONTEXT: tl.constexpr):
    tle.distributed_barrier(mesh, device_dptr=ctx, space=SPACE, barrier_kind="sync", group_kind=GROUP, index=INDEX,
                            context_id=CONTEXT)
    tl.store(out, 1)


@triton.jit
def _barrier_grid(out, mesh: tl.constexpr):
    tle.distributed_barrier(mesh)
    tl.store(out, 1)


def _compile_barrier(space, group, index=0, context=0, mesh=None, options=None):
    mesh = mesh or _DEVICE_MESH
    return _compile(
        _barrier_variant,
        {
            "out": "*i32", "ctx": "constexpr", "mesh": "constexpr", "SPACE": "constexpr", "GROUP": "constexpr", "INDEX":
            "constexpr", "CONTEXT": "constexpr"
        },
        {"ctx": _ctx(), "mesh": mesh, "SPACE": space, "GROUP": group, "INDEX": index, "CONTEXT": context},
        options=options,
    )


def test_barrier_space_lowering_uses_as0_device_api():
    _require_sdk()
    compiled = _compile(
        _barrier_ops,
        {"out": "*i32", "ctx": "constexpr", "device_mesh": "constexpr", "world_mesh": "constexpr"},
        {"ctx": _ctx(), "device_mesh": _DEVICE_MESH, "world_mesh": _WORLD_MESH},
        options={"num_warps": 1},
    )
    ttgir = compiled.asm["ttgir"]
    llir = compiled.asm["llir"]
    assert "distributed_barrier" in ttgir
    for symbol in ("flagcxDevBarrierSync", "flagcxDevBarrierArrive", "flagcxDevBarrierWait"):
        assert symbol in llir, symbol
    assert "inttoptr (i64" in llir
    assert "addrspacecast" not in llir
    assert "ppu.fence.sc.sys" in llir
    assert "hgbin" in compiled.asm


def test_barrier_gates_reject_unsupported_configurations(monkeypatch):
    with pytest.raises(NotImplementedError, match=r"group_kind='thread'.*UNVERIFIED"):
        _compile_barrier("device", "thread", index=7, context=3)
    with pytest.raises(NotImplementedError, match=r"space='inter'"):
        _compile_barrier("inter", "block", mesh=_INTER_MESH)
    with pytest.raises(NotImplementedError, match=r"index=8"):
        _compile_barrier("device", "block", index=8)
    with pytest.raises(NotImplementedError, match=r"context_id=4"):
        _compile_barrier("device", "block", context=4)
    with pytest.raises(NotImplementedError, match=r"group_kind='warp'\).*num_warps=1"):
        _compile_barrier("device", "warp")
    with pytest.raises(NotImplementedError, match=r"space='world', group_kind='warp'.*UNVERIFIED"):
        _compile_barrier("world", "warp", mesh=_WORLD_MESH, options={"num_warps": 1})
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    with pytest.raises(NotImplementedError, match=r"\(space='world'\) on multi-node"):
        _compile_barrier("world", "block", mesh=_WORLD_MESH)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    _require_sdk()
    assert "flagcxDevBarrierSync" in _compile_barrier("world", "block", mesh=_WORLD_MESH).asm["llir"]


def test_grid_barriers_compile_with_cooperative_metadata():
    _require_sdk()
    compiled = _compile(_barrier_grid, {"out": "*i32", "mesh": "constexpr"}, {"mesh": _BLOCK_MESH})
    assert "distributed_barrier" in compiled.asm["ttir"]
    assert compiled.metadata.launch_cooperative_grid is True
    assert compiled.metadata.global_scratch_size == 4
    assert compiled.metadata.global_scratch_align == 4
    llir = compiled.asm["llir"]
    assert "atom.add.release.gpu.u32" in llir
    assert "ld.acquire.gpu.u32" in llir
    assert "hgbin" in compiled.asm

    compiled = _compile(_barrier_grid, {"out": "*i32", "mesh": "constexpr"}, {"mesh": _AXIS_MESH})
    assert compiled.metadata.launch_cooperative_grid is True
    assert compiled.metadata.global_scratch_size == 8
    assert "atom.add.release.gpu.u32" in compiled.asm["llir"]
