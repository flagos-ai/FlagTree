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
from triton.compiler.compiler import ASTSource, CompiledKernel, make_backend
from triton.compiler.errors import CompilationError
from triton.runtime import DistributedRtContext, driver
from triton.runtime._distributed import lite_launch_args, validate_remote_launch_bindings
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
def _direct_access(buffer, peer, base, count, ctx: tl.constexpr, READ: tl.constexpr, WRITE: tl.constexpr):
    remote = tle.remote(ctx, shard_id=peer, space="device", dtype=buffer.dtype.element_ty, offset=base)
    lanes = tl.arange(0, 16)
    active = lanes < count
    if READ:
        tl.store(buffer + lanes, tl.load(remote + lanes, mask=active), mask=active)
    if WRITE:
        tl.store(remote + lanes, tl.load(buffer + lanes, mask=active) + 1, mask=active)


@triton.jit
def _transposed_access(buffer, peer, base, count, ctx: tl.constexpr, READ: tl.constexpr, WRITE: tl.constexpr):
    remote = tle.remote(ctx, shard_id=peer, space="device", dtype=tl.float32, offset=base)
    rows = tl.arange(0, 4)
    cols = tl.arange(0, 8)
    offsets = rows[:, None] * 8 + cols[None, :]
    # The last two rows become the last two columns after the transpose.
    ptrs = tl.trans(tl.where(offsets >= 16, remote + offsets, buffer + offsets))
    out = buffer + 32 + cols[:, None] * 4 + rows[None, :]
    active = rows[None, :] < count
    if READ:
        tl.store(out, tl.load(ptrs, mask=active, other=-1.0))
    if WRITE:
        tl.store(ptrs, tl.load(out), mask=active)


@triton.jit
def _optional_load(buffer, peer, base, ctx: tl.constexpr):
    remote = tle.remote(ctx, shard_id=peer, space="device", dtype=tl.float32, offset=base)
    # An invalid base is allowed if only the local fallback is dereferenced.
    chosen = tl.where(tl.cast(remote, tl.uint64) != 0, remote, buffer)
    tl.store(buffer + 1, tl.load(chosen))


@triton.jit
def _checked_store(buffer, peer, base, ctx: tl.constexpr):
    remote = tle.remote(ctx, shard_id=peer, space="device", dtype=tl.float32, offset=base)
    if tl.cast(remote, tl.uint64) != 0:
        tl.store(remote, tl.load(buffer))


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


@pytest.mark.parametrize("read,write,intent", [(True, False, 2), (False, True, 1), (True, True, 0)])
@pytest.mark.parametrize("dtype", ["i8", "i16", "fp32", "fp64"])
def test_direct_access_intent(target, monkeypatch, read, write, intent, dtype):
    from triton.backends.nvidia.distributed import flagcx_rt_conf

    monkeypatch.setattr(flagcx_rt_conf, "is_available", False)
    asm, _ = _compile(_direct_access, {"buffer": "*" + dtype, "peer": "i32", "base": "i64", "count": "i32"},
                      target=target, emit_llir=True, READ=read, WRITE=write)
    llir = asm["llir"]
    assert re.findall(r"call ptr @flagcxGetIntraPointerWithAccessC\([^\n]*, i32 (\d+)\)", llir) == [str(intent)]
    assert "flagcxDevPut" not in llir and "flagcxDevGet" not in llir
    assert "invalid FlagCX peer mapping" in llir


@pytest.mark.parametrize("read,write,intent", [(True, False, 2), (False, True, 1), (True, True, 0)])
def test_transposed_pointer_intent(target, monkeypatch, read, write, intent):
    from triton.backends.nvidia.distributed import flagcx_rt_conf

    monkeypatch.setattr(flagcx_rt_conf, "is_available", False)
    asm, _ = _compile(_transposed_access, {"buffer": "*fp32", "peer": "i32", "base": "i64", "count": "i32"},
                      target=target, emit_llir=True, READ=read, WRITE=write)
    assert re.search(r"tt\.trans .*tensor<4x8x!tt\.ptr<", asm["ttgir"])
    assert re.findall(r"call ptr @flagcxGetIntraPointerWithAccessC\([^\n]*, i32 (\d+)\)", asm["llir"]) == [str(intent)]
    assert "invalid FlagCX peer mapping" in asm["llir"]


def test_optional_load_preserves_read_intent(target, monkeypatch):
    from triton.backends.nvidia.distributed import flagcx_rt_conf

    monkeypatch.setattr(flagcx_rt_conf, "is_available", False)
    asm, _ = _compile(_optional_load, {"buffer": "*fp32", "peer": "i32", "base": "i64"}, target=target, emit_llir=True)
    assert "arith.select" in asm["ttgir"]
    assert re.search(r"call ptr @flagcxGetIntraPointerWithAccessC\([^\n]*, i32 2\)", asm["llir"])


def test_null_check_does_not_require_read_access(target, monkeypatch):
    from triton.backends.nvidia.distributed import flagcx_rt_conf

    monkeypatch.setattr(flagcx_rt_conf, "is_available", False)
    asm, _ = _compile(_checked_store, {"buffer": "*fp32", "peer": "i32", "base": "i64"}, target=target, emit_llir=True)
    assert re.search(r"call ptr @flagcxGetIntraPointerWithAccessC\([^\n]*, i32 1\)", asm["llir"])


@pytest.mark.parametrize("offset", [-1, 1 << 62])
def test_direct_offset_overflow(target, offset):
    with pytest.raises(CompilationError, match="outside the FlagCX byte range"):
        _compile(_remote_access, {"buffer": "*fp32"}, target=target, SPACE="device", MODE=None, OFFSET=offset)


def test_direct_offset_uses_i64_bytes(target, monkeypatch):
    from triton.backends.nvidia.distributed import flagcx_rt_conf

    monkeypatch.setattr(flagcx_rt_conf, "is_available", False)
    asm, _ = _compile(_remote_access, {"buffer": "*fp32"}, target=target, emit_llir=True, SPACE="device", MODE=None,
                      OFFSET=1 << 32)
    assert re.search(r"call ptr @flagcxGetIntraPointerWithAccessC\([^\n]*i64 17179869184, i32 1, i32 2\)", asm["llir"])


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


def test_lite_launch_binds_memory_before_communicator(monkeypatch):
    monkeypatch.setattr(DistributedRtContext, "_init_count", 1)
    monkeypatch.setenv("FLAGTREE_LITE_DIST", "1")
    ctx = _mock_context()
    assert lite_launch_args([ctx, 3, ctx]) == (0x2000, 0x1000)
    with pytest.raises(ValueError, match="registered FlagCX"):
        lite_launch_args([3])
    with pytest.raises(ValueError, match="single FlagCX context"):
        lite_launch_args([ctx, _mock_context()])
    monkeypatch.delenv("FLAGTREE_LITE_DIST")
    assert lite_launch_args([3], [ctx]) == (0x2000, 0x1000)
    with pytest.raises(ValueError, match="registered FlagCX"):
        lite_launch_args([DistributedRtContext()])


def test_context_release_is_idempotent(monkeypatch):
    monkeypatch.setattr(DistributedRtContext, "_init_count", 0)
    monkeypatch.setenv("FLAGTREE_LITE_DIST", "1")
    first = DistributedRtContext(0x2000, 0x1000)
    second = DistributedRtContext(0x3000, 0x1000)
    assert not first.is_lite_mode
    first.release()
    first.release()
    assert second.is_lite_mode
    with pytest.raises(ValueError, match="registered FlagCX"):
        lite_launch_args([first])
    second.release()
    assert DistributedRtContext._init_count == 0


@triton.jit
def _ordinary_kernel(buffer):
    tl.store(buffer, tl.load(buffer) + 1)


def test_lite_ordinary_kernel_keeps_signature(target, monkeypatch):
    monkeypatch.setattr(DistributedRtContext, "_init_count", 1)
    monkeypatch.setenv("FLAGTREE_LITE_DIST", "1")
    backend = make_backend(target)
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = ASTSource(_ordinary_kernel, {"buffer": "*fp32"})
    mod = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(),
                         context)
    metadata = {}
    mod = backend.make_ttir(mod, metadata, options, target.arch)
    backend.make_ttgir(mod, metadata, options, target.arch)
    assert not metadata["flagcx_implicit_args"]


def test_lite_cache_keys_follow_effective_mode(monkeypatch):
    from triton.runtime.cache import get_cache_key

    monkeypatch.setenv("FLAGTREE_LITE_DIST", "1")
    cached = {}
    part = SimpleNamespace(hash=lambda: "same")

    def keys(contexts):
        monkeypatch.setattr(DistributedRtContext, "_init_count", contexts)
        return compute_cache_key(cached, [("i32", None)], {}), get_cache_key(part, part, part, {})

    regular = keys(0)
    lite = keys(1)
    assert regular[0] != lite[0] and regular[1] != lite[1]
    assert keys(2) == regular
    assert keys(1) == lite


@pytest.mark.parametrize("lite", [False, True])
def test_lite_launcher_signature(monkeypatch, lite):
    from triton.backends.nvidia import driver as cuda

    monkeypatch.setattr(DistributedRtContext, "_init_count", 1)
    monkeypatch.setenv("FLAGTREE_LITE_DIST", "1" if lite else "0")
    monkeypatch.setattr(cuda, "library_dirs", lambda: [])
    monkeypatch.setattr(cuda, "make_tensordesc_arg", lambda desc, meta: [desc + "_expanded"])
    generated = {}

    def capture(src, **kwargs):
        generated["source"] = src
        return SimpleNamespace(launch=lambda *args: generated.update(args=args))

    monkeypatch.setattr(cuda, "compile_module_from_src", capture)
    metadata = SimpleNamespace(tensordesc_meta=[{}], global_scratch_size=0, global_scratch_align=1,
                               profile_scratch_size=0, profile_scratch_align=1, launch_cooperative_grid=False,
                               launch_pdl=False, flagcx_implicit_args=lite)
    # Change the effective mode before constructing the launcher. The compiled
    # signature must survive a delayed launch and a disk cache reload.
    monkeypatch.setattr(DistributedRtContext, "_init_count", 2 if lite else 1)
    monkeypatch.setenv("FLAGTREE_LITE_DIST", "1")
    ctx = _mock_context()
    src = SimpleNamespace(signature={0: "i32", 1: "tensordesc<fp32[16]>"}, constants={(2, ): ctx})
    launcher = cuda.CudaLauncher(src, metadata)
    prefix = (0x2000, 0x1000) if lite else ()
    fmt = cuda._BASE_ARGS_FORMAT + "O" * len(prefix) + "iOiL"
    assert f'PyArg_ParseTuple(args, "{fmt}"' in generated["source"]
    kernel = SimpleNamespace(_init_handles=lambda: None, launch_metadata=lambda *args: None, run=launcher,
                             function=None, packed_metadata=None)
    runner = CompiledKernel.__getitem__(kernel, (1, 1, 1))
    runner(3, "desc", stream=0)
    assert generated["args"][cuda._BASE_ARGS_FORMAT_LEN:] == prefix + (3, "desc_expanded")
    launcher(1, 1, 1, 0, None, None, None, None, None, 3, "desc")
    assert generated["args"][cuda._BASE_ARGS_FORMAT_LEN:] == prefix + (3, "desc_expanded")
    assert launcher.user_arg_count == 2


@pytest.mark.parametrize("lite", [False, True])
def test_compiled_launch_checks_bound_buffer(monkeypatch, lite):
    from triton.backends.nvidia import driver as cuda
    ctx = _mock_context()
    ctx.register_buffer(SimpleNamespace(data_ptr=lambda: 0x3000))
    calls = []
    monkeypatch.setattr(cuda, "library_dirs", lambda: [])
    monkeypatch.setattr(cuda, "compile_module_from_src",
                        lambda **kw: SimpleNamespace(launch=lambda *args: calls.append(args)))
    meta = SimpleNamespace(global_scratch_size=0, global_scratch_align=1, profile_scratch_size=0,
                           profile_scratch_align=1, launch_cooperative_grid=False, launch_pdl=False,
                           flagcx_implicit_args=lite, tle_remote_buffer_bindings="s:0:0" if lite else "s:0:8192")
    src = SimpleNamespace(signature={0: "constexpr", 1: "*fp32"}, constants={(0, ): ctx})
    launcher = cuda.CudaLauncher(src, meta)
    kernel = SimpleNamespace(_init_handles=lambda: None, launch_metadata=lambda *args: None, run=launcher,
                             function=None, packed_metadata=None)
    runner = CompiledKernel.__getitem__(kernel, (1, 1, 1))
    with pytest.raises(ValueError, match="does not match"):
        runner(ctx, 0x4000, stream=0)
    assert not calls
    runner(ctx, 0x3000, stream=0)
    assert len(calls) == 1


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
        assert re.search(rf"call ptr @flagcxGetIntraPointerWithAccessC\([^\n]*, i32 {expected}, i32 1\)", asm["llir"])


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


@triton.jit
def _world_put(buffer, ctx: tl.constexpr, peer: tl.constexpr, generation: tl.constexpr):
    remote = tle.remote(ctx, shard_id=peer, space="node", dtype=tl.float32, mode="copy", order="release")
    offsets = tl.arange(0, 16)
    tl.store(remote + 32 + offsets, tl.load(buffer + offsets))
    # Use the same network context for the write and its following notification.
    tle.signal(ctx, peer, slot_id=0, space="world")
    tle.signal_wait(ctx, slot_id=0, wait_kind="signal", target=generation, order="acquire")


def test_world_put_notifies_after_copy(target, monkeypatch):
    from triton.backends.nvidia.distributed import flagcx_rt_conf

    monkeypatch.setattr(flagcx_rt_conf, "is_available", False)
    asm, _ = _compile(_world_put, {"buffer": "*fp32"}, target=target, emit_llir=True, peer=1, generation=3)
    calls = re.findall(r"call void @flagcxDev(Put|SignalInc|WaitSignal)\(", asm["llir"])
    assert calls == ["Put", "SignalInc", "WaitSignal"]


def _run_world_test():
    """Use torchrun with one rank on each of two nodes and a NET backend supporting signals."""
    import torch
    import torch.distributed as dist

    if int(os.environ["WORLD_SIZE"]) != 2 or int(os.environ["LOCAL_WORLD_SIZE"]) != 1:
        raise RuntimeError("WORLD test requires two nodes with one rank each")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    try:
        pool = tle.get_mem_pool()
        if pool is None:
            raise RuntimeError("Failed to initialize the FlagCX memory pool")
        rank = dist.get_rank()
        with torch.cuda.use_mem_pool(pool):
            buffer = torch.empty(64, dtype=torch.float32, device="cuda")
        ctx = tle.create_dist_tensor(buffer)
        payload = torch.arange(16, dtype=torch.float32, device="cuda")
        for generation in range(1, 5):
            buffer.fill_(-1)
            buffer[:16] = payload + rank * 100 + generation * 1000
            expected = buffer.clone()
            expected[32:48] = payload + (1 - rank) * 100 + generation * 1000
            torch.cuda.synchronize()
            dist.barrier()
            _world_put[(1, )](buffer, ctx, 1 - rank, generation)
            torch.cuda.synchronize()
            # Acknowledge consumption before either peer can recycle its slot.
            ok = (buffer == expected).all().to(torch.int32)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            assert ok.item() == 1, f"WORLD put failed at generation {generation}"
    finally:
        tle.cleanup_communicator()


@triton.jit
def _bench_put(buffer, peer, ctx: tl.constexpr, COPY: tl.constexpr, N: tl.constexpr):
    offsets = tl.arange(0, N)
    if COPY:
        remote = tle.remote(ctx, shard_id=peer, space="device", dtype=tl.float32, mode="copy")
        tl.store(remote + N + offsets, tl.load(buffer + offsets))
    else:
        remote = tle.remote(ctx, shard_id=peer, space="device", dtype=tl.float32, offset=N)
        tl.store(remote + offsets, tl.load(buffer + offsets))


def _benchmark_put(buffer, peer, ctx):
    """Compare the same one-block write with disjoint input and output views."""
    import torch
    import torch.distributed as dist

    n, iterations = 2048, 100
    for copy in (False, True):
        buffer[:n].fill_(dist.get_rank() + 1)
        buffer[n:].zero_()
        torch.cuda.synchronize()
        dist.barrier()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        _bench_put[(1, )](buffer, peer, ctx, copy, n, num_warps=4)
        torch.cuda.synchronize()
        dist.barrier()
        start.record()
        for _ in range(iterations):
            _bench_put[(1, )](buffer, peer, ctx, copy, n, num_warps=4)
        end.record()
        end.synchronize()
        dist.barrier()
        elapsed_us = start.elapsed_time(end) * 1000 / iterations
        ok = (buffer[n:] == peer + 1).all().to(torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        assert ok.item() == 1
        mode = "copy" if copy else "direct"
        print(
            f"rank={dist.get_rank()} {mode} {elapsed_us:.3f} us/launch "
            f"{n * buffer.element_size() / elapsed_us / 1000:.3f} GB/s", flush=True)


def _run_two_gpu_test(benchmark=False):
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
            buffer = torch.empty(4096 if benchmark else 64, dtype=torch.float32, device="cuda")
        ctx = tle.create_dist_tensor(buffer)
        if benchmark:
            _benchmark_put(buffer, peer, ctx)
            return
        payload = torch.arange(16, device="cuda", dtype=torch.float32)
        for base in (-3, 8):
            buffer.fill_(-1)
            buffer[0] = 10 + local_rank
            buffer[8] = 20 + local_rank
            torch.cuda.synchronize()
            dist.barrier()
            _optional_load[(1, )](buffer, peer, base, ctx)
            torch.cuda.synchronize()
            dist.barrier()
            expected = 10 + local_rank if base < 0 else 20 + peer
            check_result(buffer[1], expected, "optional peer read")

        # With an invalid peer mapping, either no lanes or only local lanes
        # participate. A valid mapping also exercises the transposed peer lanes.
        tile = torch.arange(32, device="cuda", dtype=torch.float32).view(4, 8)
        for base, count in ((-1, 0), (-1, 2), (0, 3)):
            buffer[:32].copy_(tile.flatten() + 100 * local_rank)
            buffer[32:].fill_(-2)
            torch.cuda.synchronize()
            dist.barrier()
            _transposed_access[(1, )](buffer, peer, base, count, ctx, READ=True, WRITE=False)
            torch.cuda.synchronize()
            dist.barrier()
            expected = tile + 100 * local_rank
            expected[2:] = tile[2:] + 100 * peer
            expected[count:] = -1
            check_result(buffer[32:].view(8, 4), expected.T, "masked transposed peer read")

        # Alternate directions and payload generations. A full-buffer comparison
        # catches stores into the inactive tail and the guard regions.
        for generation in range(4):
            read = generation % 2 == 0
            base = generation * 1000
            buffer.fill_(-1)
            first = dst_offset if read else 0
            buffer[first:first + 16] = payload + base + 100 * local_rank
            torch.cuda.synchronize()
            dist.barrier()
            _direct_access[(1, )](buffer, peer, dst_offset, valid_n, ctx, READ=read, WRITE=not read)
            torch.cuda.synchronize()
            dist.barrier()
            expected = torch.full_like(buffer, -1)
            expected[first:first + 16] = payload + base + 100 * local_rank
            dest = 0 if read else dst_offset
            expected[dest:dest + valid_n] = payload[:valid_n] + base + 100 * peer + (0 if read else 1)
            check_result(buffer, expected, "direct read" if read else "direct write")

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
    import argparse

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--world", action="store_true", help="Run WORLD Put on two nodes with one rank each")
    mode.add_argument("--benchmark", action="store_true", help="Compare direct and fused 8 KiB peer writes")
    args = parser.parse_args()

    from triton._C.libtriton import llvm
    from triton.backends.nvidia.distributed import flagcx_rt_conf
    from triton.experimental._flagcx_config import validate_link

    if not flagcx_rt_conf.is_available:
        raise RuntimeError("The device test needs a complete NVIDIA FlagCX installation")
    validate_link("nvidia", flagcx_rt_conf, flagcx_rt_conf.bitcode_path, llvm)
    if args.world:
        _run_world_test()
    else:
        _run_two_gpu_test(benchmark=args.benchmark)
