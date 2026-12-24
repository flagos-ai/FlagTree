import os
import re
from types import SimpleNamespace

import pytest
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend
from triton.compiler.errors import CompilationError
from triton.runtime import DistributedRtContext, driver
from triton.runtime._distributed import validate_remote_launch_bindings
from triton.runtime.jit import compute_cache_key

pytestmark = pytest.mark.skipif("nvidia" not in backends, reason="requires the NVIDIA compiler")


@pytest.fixture(params=(80, 90, 100), ids=lambda arch: f"sm{arch}")
def target(request, monkeypatch):
    monkeypatch.delenv("FLAGCX_LOAD", raising=False)
    return GPUTarget("cuda", request.param, 32)


@triton.jit
def _transfer(buffer, peer, src_offset, dst_offset, valid_n, ctx: tl.constexpr, SPACE: tl.constexpr, MODE: tl.constexpr,
              IS_PUT: tl.constexpr, CONTEXT_ID: tl.constexpr, BLOCK_SIZE: tl.constexpr, STRIDE: tl.constexpr = 1,
              ORDER: tl.constexpr = None):
    if CONTEXT_ID is not None:
        remote = tle.remote(ctx, peer, None, SPACE, tl.float32, None, None, CONTEXT_ID, MODE, order=ORDER)
    elif ORDER is None:
        remote = tle.remote(ctx, shard_id=peer, space=SPACE, dtype=tl.float32, mode=MODE)
    else:
        remote = tle.remote(ctx, shard_id=peer, space=SPACE, dtype=tl.float32, mode=MODE, order=ORDER)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < valid_n
    copy_offsets = offsets * STRIDE
    if IS_PUT:
        values = tl.load(buffer + src_offset + copy_offsets, mask=mask)
        tl.store(remote + dst_offset + copy_offsets, values, mask=mask)
    else:
        values = tl.load(remote + src_offset + copy_offsets, mask=mask)
        tl.store(buffer + dst_offset + copy_offsets, values, mask=mask)


@triton.jit
def _remote_access(buffer, ctx: tl.constexpr, SPACE: tl.constexpr, MODE: tl.constexpr, OFFSET: tl.constexpr,
                   ORDER: tl.constexpr = None):
    remote = tle.remote(ctx, shard_id=1, space=SPACE, dtype=tl.float32, offset=OFFSET, mode=MODE, order=ORDER)
    value = tl.load(remote)
    tl.store(buffer, value + 1)


@triton.jit
def _put_and_get(buffer, peer, ctx: tl.constexpr):
    remote = tle.remote(ctx, shard_id=peer, space="device", dtype=tl.float32, mode="copy")
    offsets = tl.arange(0, 16)
    # Keep both source regions immutable while the two ranks exchange data.
    tl.store(remote + 16 + offsets, tl.load(buffer + offsets))
    tl.store(buffer + 48 + offsets, tl.load(remote + 32 + offsets))


@triton.jit
def _mesh_put(buffer, ctx: tl.constexpr, scope: tl.constexpr, peer: tl.constexpr, mode: tl.constexpr,
              offset: tl.constexpr):
    remote = tle.remote(ctx, shard_id=peer, scope=scope, space="device", dtype=tl.float32, mode=mode, offset=offset)
    tl.store(remote, tl.load(buffer))


def _mock_context():
    ctx = DistributedRtContext()
    # The runtime packs the registered-memory handle before the communicator.
    ctx._comm_ptr = 0x2000
    ctx._mem_ptr = 0x1000
    return ctx


def _compile(kernel, signature, *, target, emit_llir=False, ctx=None, **constants):
    backend = make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    if ctx is None:
        ctx = _mock_context()
    source = ASTSource(kernel, signature, constexprs={"ctx": ctx, **constants})
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                            context)
    metadata = {}
    module = backend.make_ttir(module, metadata, options, target.arch)
    module = backend.make_ttgir(module, metadata, options, target.arch)
    asm = {"ttgir": str(module)}
    if emit_llir:
        asm["llir"] = backend.make_llir(module, metadata, options, target.arch)
    return asm, metadata


@pytest.mark.parametrize("space,mode,flagcx_load,context_id,order,order_value", [
    ("device", "copy", None, None, None, 1),
    ("device", "copy", "OFF", 2, tle.MemoryOrder.RELEASE, 3),
    ("device", None, "ON", None, None, 1),
    ("node", None, "ON", 3, "acquire", 2),
    ("node", "copy", None, 1, "acq_rel", 4),
])
@pytest.mark.parametrize("is_put", [True, False], ids=["put", "get"])
def test_transfer_fusion(target, space, mode, flagcx_load, context_id, order, order_value, is_put, monkeypatch):
    from triton.backends.nvidia.distributed import flagcx_rt_conf

    if flagcx_load is not None:
        monkeypatch.setenv("FLAGCX_LOAD", flagcx_load)
    # Inspect the call before the FlagCX bitcode can be linked and inlined.
    monkeypatch.setattr(flagcx_rt_conf, "is_available", False)
    asm, metadata = _compile(
        _transfer, {"buffer": "*fp32", "peer": "i32", "src_offset": "i64", "dst_offset": "i64", "valid_n": "i32"},
        target=target, emit_llir=True, SPACE=space, MODE=mode, IS_PUT=is_put, CONTEXT_ID=context_id, BLOCK_SIZE=16,
        STRIDE=1, ORDER=order)

    ttgir = asm["ttgir"]
    direction = "put" if is_put else "get"
    assert f'"tle.remote_{direction}"' in ttgir
    if space == "device":
        assert "team_kind = 0 : i32" in ttgir
    assert f"context_id = {context_id or 0} : i32" in ttgir
    assert "elem_bytes = 4 : i64" in ttgir
    assert "tt.load" not in ttgir
    assert "tt.store" not in ttgir
    assert metadata["tle_remote_buffer_bindings"] == ("s:0:8192" if is_put else "d:0:8192")
    assert re.search(rf"\bcall void @flagcxDev{direction.title()}\([^\n]*, i32 {order_value}\)", asm["llir"])


def test_device_put_and_get_in_one_kernel(target, monkeypatch):
    from triton.backends.nvidia.distributed import flagcx_rt_conf

    monkeypatch.setattr(flagcx_rt_conf, "is_available", False)
    ctx = _mock_context()
    buffer = SimpleNamespace(data_ptr=lambda: 0x3000)
    ctx.register_buffer(buffer)
    asm, metadata = _compile(_put_and_get, {"buffer": "*fp32", "peer": "i32"}, target=target, emit_llir=True, ctx=ctx)
    for direction in ("put", "get"):
        assert asm["ttgir"].count(f'"tle.remote_{direction}"') == 1
        assert asm["llir"].count(f"call void @flagcxDev{direction.title()}(") == 1
    assert "tle.remote_pointers" not in asm["ttgir"]
    bindings = metadata["tle_remote_buffer_bindings"]
    assert {entry.strip() for entry in bindings.split(",")} == {"s:0:8192", "d:0:8192"}

    # Exercise the same validation as JITFunction.run with the compiler's actual metadata.
    kernel = SimpleNamespace(name="put_and_get", metadata=SimpleNamespace(**metadata))
    args = {"buffer": buffer, "peer": 1, "ctx": ctx}
    specialization = [("*fp32", None), ("i32", None), ("constexpr", ctx)]
    validate_remote_launch_bindings(kernel, args, specialization)
    with pytest.raises(ValueError, match="does not match its context buffer"):
        validate_remote_launch_bindings(kernel, dict(args, buffer=0x4000), specialization)


def test_legacy_remote_bindings_validate_second_buffer():
    ctx = _mock_context()
    buffer = SimpleNamespace(data_ptr=lambda: 0x3000)
    ctx.register_buffer(buffer)
    metadata = SimpleNamespace(tle_node_buffer_bindings="d:0:8192, s:1:8192")
    kernel = SimpleNamespace(name="legacy_bindings", metadata=metadata)
    args = {"dst": buffer, "src": buffer, "ctx": ctx}
    specialization = [("*fp32", None), ("*fp32", None), ("constexpr", ctx)]
    validate_remote_launch_bindings(kernel, args, specialization)
    with pytest.raises(ValueError, match="source buffer argument 'src'"):
        validate_remote_launch_bindings(kernel, dict(args, src=0x4000), specialization)


@pytest.mark.parametrize("mode,offset", [(None, 0), ("copy", None)])
@pytest.mark.parametrize("scope,peer,expected", [
    (tle.device_mesh({"device": 4})[2:4], (0, ), 2),
    (tle.device_mesh({"node": 2, "device": 4})[1, 2:4], (0, ), 2),
    (tle.device_mesh({"device": [("row", 2), ("col", 2)]})[:, 1].flatten(), (1, ), 3),
    (tle.device_mesh({"node": 2, "device": 4, "block": 2})[1, 2:, 1], (0, ), 2),
    (tle.device_mesh({"device": 4})[2:4], 1, 1),
], ids=["slice", "node-local", "flattened", "block-stride", "integer-rank"])
def test_device_mesh_peer(target, monkeypatch, scope, peer, expected, mode, offset):
    from triton.backends.nvidia.distributed import flagcx_rt_conf

    monkeypatch.setattr(flagcx_rt_conf, "is_available", False)
    asm, _ = _compile(_mesh_put, {"buffer": "*fp32"}, target=target, emit_llir=True, scope=scope, peer=peer, mode=mode,
                      offset=offset)
    if mode == "copy":
        assert re.search(rf"call void @flagcxDevPut\([^\n]*, i64 4, i32 0, i32 {expected},", asm["llir"])
    else:
        assert re.search(rf"call ptr @flagcxGetIntraPointerC\([^\n]*, i32 {expected}\)", asm["llir"])


def test_device_mesh_slices_have_distinct_cache_keys():
    mesh = tle.device_mesh({"device": 4})
    keys = {}

    def key(scope):
        return compute_cache_key(keys, [("constexpr", scope)], {})

    assert key(mesh[:2]) != key(mesh[2:])
    assert key(mesh[2:]) == key(tle.device_mesh({"device": 4})[2:4])


@pytest.mark.parametrize("flagcx_load", [None, "OFF"])
def test_default_device_mode_keeps_pointer_access(target, flagcx_load, monkeypatch):
    if flagcx_load is not None:
        monkeypatch.setenv("FLAGCX_LOAD", flagcx_load)
    asm, metadata = _compile(_remote_access, {"buffer": "*fp32"}, target=target, SPACE="device", MODE=None, OFFSET=2)
    ttgir = asm["ttgir"]
    assert 'space = "device"' in ttgir
    assert "tt.load" in ttgir
    assert "tt.store" in ttgir
    assert not metadata.get("tle_remote_buffer_bindings")


def test_flagcx_load_separates_jit_cache_entries(target, monkeypatch):
    monkeypatch.setattr(
        driver, "_active",
        SimpleNamespace(get_current_device=lambda: 0, get_current_stream=lambda _: None,
                        get_current_target=lambda: target))

    def compile_stub(src, *, target, options):
        return SimpleNamespace(metadata=SimpleNamespace(flagcx_load=options["flagcx_load"]))

    monkeypatch.setattr(triton.compiler, "compile", compile_stub)

    @triton.jit
    def kernel():
        pass

    direct = kernel.warmup(grid=(1, ))
    assert direct.metadata.flagcx_load is False
    monkeypatch.setenv("FLAGCX_LOAD", "ON")
    transfer = kernel.warmup(grid=(1, ))
    assert transfer.metadata.flagcx_load is True
    monkeypatch.setenv("FLAGCX_LOAD", "OFF")
    assert kernel.warmup(grid=(1, )) is direct


@pytest.mark.parametrize("space,mode,offset,order,error", [
    ("device", "pointer", None, None, 'mode must be None or "copy"'),
    ("device", "transfer", None, None, 'mode must be None or "copy"'),
    ("device", "direct", None, None, 'mode must be None or "copy"'),
    ("cluster", "copy", None, None, "cluster space does not support"),
    ("device", "copy", 0, None, "in copy mode does not accept offset"),
    ("device", None, 2, "release", r"does not accept copy-only argument\(s\): order"),
    ("node", None, None, "invalid", "order must be"),
])
def test_invalid_remote_mode_arguments(target, space, mode, offset, order, error):
    with pytest.raises(CompilationError, match=error):
        _compile(_remote_access, {"buffer": "*fp32"}, target=target, SPACE=space, MODE=mode, OFFSET=offset, ORDER=order)


def test_device_transfer_requires_a_paired_copy(target, capfd):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _compile(_remote_access, {"buffer": "*fp32"}, target=target, SPACE="device", MODE="copy", OFFSET=None)
    assert "could not fuse device remote pointer" in capfd.readouterr().err


def test_device_transfer_rejects_strided_copy(target, capfd):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _compile(_transfer,
                 {"buffer": "*fp32", "peer": "i32", "src_offset": "i64", "dst_offset": "i64", "valid_n": "i32"},
                 target=target, SPACE="device", MODE="copy", IS_PUT=True, CONTEXT_ID=None, BLOCK_SIZE=16, STRIDE=2)
    assert "must use a scalar offset plus a contiguous" in capfd.readouterr().err


def _run_two_gpu_test():
    """Run test_tle_remote_transfer.sh on two P2P-capable NVIDIA GPUs."""
    import torch
    import torch.distributed as dist

    if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["LOCAL_WORLD_SIZE"]) != 2:
        raise RuntimeError("this test requires two ranks on one node")
    if torch.cuda.device_count() < 2:
        raise RuntimeError("this test requires two visible CUDA devices")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    peer = 1 - local_rank

    def check_result(actual, expected, operation):
        matches = (actual == expected).all().to(torch.int32)
        dist.all_reduce(matches, op=dist.ReduceOp.MIN)
        if matches.item() != 1:
            raise AssertionError(f"node-local {operation} copied incorrect data")
        if local_rank == 0:
            print(f"PASSED: node-local {operation}", flush=True)

    src_offset, dst_offset, valid_n, block_size = 3, 21, 9, 16
    try:
        pool = tle.get_mem_pool()
        if pool is None:
            raise RuntimeError("Failed to initialize the FlagCX memory pool")
        with torch.cuda.use_mem_pool(pool):
            buffer = torch.empty(64, dtype=torch.float32, device="cuda")
        ctx = tle.create_dist_tensor(buffer)
        payload = torch.arange(16, device="cuda", dtype=torch.float32)
        for is_put, order in ((True, "release"), (False, "acquire")):
            buffer.fill_(-1)
            buffer[:16] = payload + 100 * local_rank
            torch.cuda.synchronize()
            dist.barrier()

            _transfer[(1, )](buffer, peer, src_offset, dst_offset, valid_n, ctx, SPACE="device", MODE="copy",
                             IS_PUT=is_put, CONTEXT_ID=None, BLOCK_SIZE=block_size, ORDER=order)
            torch.cuda.synchronize()
            dist.barrier()

            expected = torch.full_like(buffer, -1)
            expected[:16] = payload + 100 * local_rank
            expected[dst_offset:dst_offset + valid_n] = payload[src_offset:src_offset + valid_n] + 100 * peer
            check_result(buffer, expected, "PUT" if is_put else "GET")

        buffer.fill_(-1)
        buffer[:16] = payload + 100 * local_rank
        buffer[32:48] = payload + 100 * local_rank + 32
        torch.cuda.synchronize()
        dist.barrier()
        _put_and_get[(1, )](buffer, peer, ctx)
        torch.cuda.synchronize()
        dist.barrier()

        expected = torch.cat([
            payload + 100 * local_rank, payload + 100 * peer, payload + 100 * local_rank + 32, payload + 100 * peer + 32
        ])
        check_result(buffer, expected, "PUT + GET in one kernel")
    finally:
        tle.cleanup_communicator()


if __name__ == "__main__":
    _run_two_gpu_test()
