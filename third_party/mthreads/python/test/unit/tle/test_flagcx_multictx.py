"""MUSA FlagCX compiler and launch tests. No device or device bitcode required."""

import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton._C.libtriton import ir
from triton.compiler import ASTSource
from triton.runtime import DistributedRtContext, driver
from test_tle_utils import mthreads_backend, musa_target, require_mthreads_libtriton
from flagcx_multictx_node import exchange, plain

require_mthreads_libtriton()
from triton.backends.mthreads import compiler, driver as musa_driver
from triton.backends.mthreads.distributed import flagcx_launch_args


@pytest.fixture(autouse=True)
def lite(monkeypatch):
    monkeypatch.setenv("FLAGTREE_LITE_DIST", "1")
    monkeypatch.setattr(DistributedRtContext, "_init_count", 0)
    # Inspect the actual device calls before the linker can inline them.
    monkeypatch.setattr(compiler, "link_flagcx", None)
    monkeypatch.setattr(compiler, "_select_tool_path", lambda *args: None)


def _compile(fn, signature, **constants):
    target, backend = mthreads_backend()
    options = backend.parse_options({})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    src = ASTSource(fn, signature, constexprs=constants)
    mod = src.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context)
    metadata = {}
    capability = compiler.musa_capability_from_arch(options.arch)
    mod = backend.make_ttir(mod, metadata, options, capability)
    mod = backend.make_ttgir(mod, metadata, options, options.arch, capability)
    ttgir = str(mod)
    llir = backend.make_llir(mod, metadata, options, options.arch)
    return metadata, ttgir, llir


@triton.jit
def _single(a, peer, ctx: tl.constexpr, PUT: tl.constexpr, GET: tl.constexpr):
    remote = tle.remote(ctx, peer, space="node", dtype=tl.float32)
    if PUT:
        tl.store(remote + 16, tl.load(a))
    if GET:
        tl.store(a + 32, tl.load(remote + 48))


@triton.jit
def _mixed(a, b, peer, ctx_b: tl.constexpr, ctx_a: tl.constexpr, DIRECT: tl.constexpr):
    ra = tle.remote(ctx_a, peer, space="node", dtype=tl.float32)
    tl.store(ra + 16, tl.load(a))
    if DIRECT:
        rb = tle.remote(ctx_b, peer, space="device", dtype=tl.float32, offset=0)
    else:
        rb = tle.remote(ctx_b, peer, space="device", dtype=tl.float32, mode="copy")
    tl.store(b + 16, tl.load(rb))


@triton.jit
def _direct(dst, peer, ctx_b: tl.constexpr, ctx_a: tl.constexpr):
    a = tle.remote(ctx_a, peer, space="device", dtype=tl.float32, offset=0)
    b = tle.remote(ctx_b, peer, space="device", dtype=tl.float32, offset=1)
    tl.store(dst, tl.load(a) + tl.load(b))


@triton.jit
def _ranks(dst, ctx: tl.constexpr, mesh: tl.constexpr):
    tle.distributed_barrier(mesh, device_dptr=ctx, space="device")
    tl.store(dst, tle.shard_id(None, "device", device_dptr=ctx))
    tl.store(dst + 1, tle.shard_id(None, "node", device_dptr=ctx))


@pytest.mark.parametrize("put,get", [(True, False), (False, True), (True, True)])
def test_single(put, get):
    meta, ttgir, _ = _compile(_single, {"a": "*fp32", "peer": "i32"}, ctx=DistributedRtContext(8192, 4096), PUT=put,
                              GET=get)
    assert meta["flagcx_handles"] == [8192, 4096]
    assert ttgir.count('"tle.remote_put"(%arg0, %arg0, %arg1,') == int(put)
    assert ttgir.count('"tle.remote_get"(%arg0, %arg0, %arg1,') == int(get)


def _exchange_ir(a, b, c, a_put=True, b_put=False, use_c=False):
    return _compile(exchange, {"a": "*fp32", "b": "*fp32", "c": "*fp32", "peer": "i32"}, ctx_c=c, ctx_b=b, ctx_a=a,
                    A_PUT=a_put, B_PUT=b_put, USE_C=use_c, BLOCK=64)


@pytest.mark.parametrize("a_put,b_put,use_c", [(True, False, False), (True, True, False), (False, False, False),
                                               (True, False, True)])
def test_exchange(a_put, b_put, use_c):
    a, b, c = [DistributedRtContext(mem, 4096) for mem in (8192, 12288, 16384)]
    meta, ttgir, llir = _exchange_ir(a, b, c, a_put, b_put, use_c)
    assert meta["flagcx_handles"] == [8192, 4096, 12288] + ([16384] if use_c else [])
    bindings = set(meta["tle_remote_buffer_bindings"].split(", "))
    expected = set()
    transfers = [(0, a_put, a), (2, b_put, b)]
    if use_c:
        transfers.append((3, False, c))
    for ordinal, (slot, put, ctx) in enumerate(transfers):
        op = "put" if put else "get"
        expected.add(f"{'s' if put else 'd'}:{ordinal}:{ctx[0]}")
        assert f'"tle.remote_{op}"(%arg{slot}, %arg{slot}, %arg1,' in ttgir
    assert bindings == expected
    for handle in meta["flagcx_handles"]:
        assert f"arith.constant {handle} : i64" not in ttgir
        assert f"i64 {handle}" not in llir
    # Follow the two inttoptr operands all the way into each call.
    pointers = dict(re.findall(r"(%\w+) = inttoptr i64 (%\w+) to ptr", llir))
    calls = re.findall(r"call void @flagcxDev(Put|Get)\(ptr (%\w+), ptr (%\w+), i64 [^,]+, ptr (%\w+),", llir)
    assert len(calls) == len(transfers)
    for (op, comm, mem, other), (slot, put, _) in zip(calls, transfers):
        assert op == ("Put" if put else "Get")
        assert pointers[comm] == "%1"
        assert pointers[mem] == pointers[other] == f"%{slot}"


def test_repeated_context_and_mismatched_communicator(capfd):
    a = DistributedRtContext(8192, 4096)
    unused = DistributedRtContext(12288, 2048)
    meta, ttgir, _ = _exchange_ir(a, a, unused)
    assert meta["flagcx_handles"] == [8192, 4096]
    assert ttgir.count("(%arg0, %arg0, %arg1,") == 2
    with pytest.raises(RuntimeError):
        _exchange_ir(a, unused, a)
    assert "shared FlagCX communicator" in capfd.readouterr().err


@pytest.mark.parametrize("direct", [False, True])
def test_device_and_node(direct):
    meta, ttgir, llir = _compile(_mixed, {"a": "*fp32", "b": "*fp32", "peer": "i32"},
                                 ctx_a=DistributedRtContext(8192, 4096), ctx_b=DistributedRtContext(12288, 4096),
                                 DIRECT=direct)
    assert meta["flagcx_handles"] == [8192, 4096, 12288]
    assert '"tle.remote_put"(%arg0, %arg0, %arg1,' in ttgir
    if direct:
        assert '"tle.remote_pointers"(%arg2,' in ttgir
        assert "@flagcxGetIntraPointerC" in llir
    else:
        assert '"tle.remote_get"(%arg2, %arg2, %arg1,' in ttgir
        assert "team_kind = 0 : i32" in ttgir
    assert "i64 12288" not in llir


def test_direct_device_handles():
    a, b = DistributedRtContext(8192, 4096), DistributedRtContext(12288, 4096)
    meta, ttgir, llir = _compile(_direct, {"dst": "*fp32", "peer": "i32"}, ctx_a=a, ctx_b=b)
    assert meta["flagcx_handles"] == [8192, 0, 12288]
    kernel = SimpleNamespace(name="direct", metadata=SimpleNamespace(**meta))
    assert flagcx_launch_args(kernel, {"b": b, "a": a}, []) == [8192, 4096, 12288]
    with pytest.raises(ValueError, match="shared FlagCX communicator"):
        flagcx_launch_args(kernel, {"b": DistributedRtContext(12288, 2048), "a": a}, [])
    for slot in (0, 2):
        assert f'"tle.remote_pointers"(%arg{slot},' in ttgir
        ptr = re.search(rf"(%\w+) = inttoptr i64 %{slot} to ptr", llir).group(1)
        assert f"@flagcxGetIntraPointerC(ptr {ptr}," in llir


def test_comm_only_and_plain():
    ctx = DistributedRtContext(8192, 4096)
    meta, ttgir, llir = _compile(_ranks, {"dst": "*i32"}, ctx=ctx, mesh=tle.device_mesh({"device": 2}))
    assert meta["flagcx_handles"] == [0, 4096]
    assert '"tle.get_device_id"(%arg1)' in ttgir
    assert '"tle.distributed_barrier"(%arg1)' in ttgir
    assert "i64 4096" not in llir
    kernel = SimpleNamespace(name="ranks", metadata=SimpleNamespace(**meta))
    assert flagcx_launch_args(kernel, {"ctx": ctx}, []) == (0, 4096)
    meta, ttgir, _ = _compile(plain, {"x": "*fp32"}, BLOCK=64)
    assert not meta["flagcx_handles"]
    assert "device_mem_ptr" not in ttgir


def test_jit_cache_and_bindings(monkeypatch, fresh_triton_cache):
    # Run the JIT and real compiler through LLIR, including metadata JSON on disk.
    active = Mock()
    active.get_current_target.return_value = musa_target()
    active.get_current_device.return_value = 0
    monkeypatch.setattr(driver, "_active", active)

    def make_mubin(llir, metadata, options, arch):
        metadata["name"] = "kernel"
        return b"test"

    def init_handles(kernel):
        if kernel.module is None:
            kernel.module = 1
            kernel.function = 2
            kernel._run = Mock()

    codegen = Mock(side_effect=make_mubin)
    monkeypatch.setattr(compiler.MUSABackend, "make_mubin", staticmethod(codegen))
    monkeypatch.setattr(triton.compiler.CompiledKernel, "_init_handles", init_handles)

    @triton.jit
    def kernel(a, ctx_b: tl.constexpr, b, ctx_a: tl.constexpr):
        ra = tle.remote(ctx_a, 1, space="node", dtype=tl.float32)
        rb = tle.remote(ctx_b, 1, space="node", dtype=tl.float32)
        tl.store(ra + 16, tl.load(a))
        tl.store(b + 16, tl.load(rb))

    @triton.jit
    def ordinary(x):
        tl.store(x, 1.0)

    def buffer(ptr):
        return SimpleNamespace(dtype=tl.float32, data_ptr=lambda: ptr)

    x, y, wrong = buffer(0x3000), buffer(0x4000), buffer(0x5000)
    plain_kernel = ordinary[(1, )](x)
    a, b = DistributedRtContext(8192, 4096), DistributedRtContext(12288, 4096)
    a.register_buffer(x)
    b.register_buffer(y)
    with pytest.raises(ValueError, match="does not match its context buffer"):
        kernel[(1, )](wrong, b, y, a)
    compiled = kernel[(1, )](x, b, y, a)
    assert compiled.run.call_args.args[9:] == (8192, 4096, 12288, x, b, y, a)
    with pytest.raises(ValueError, match="does not match its context buffer"):
        kernel[(1, )](x, b, wrong, a)
    compiled.run.assert_called_once()
    assert ordinary[(1, )](x) is plain_kernel
    assert plain_kernel.run.call_args.args[9:] == (x, )

    kernel.device_caches.clear()
    cached = kernel[(1, )](x, b, y, a)
    assert cached.hash == compiled.hash
    assert codegen.call_count == 2
    cached[(1, 1, 1)](x, b, y, a)
    assert cached.run.call_args.args[9:] == (8192, 4096, 12288, x, b, y, a)
    with pytest.raises(ValueError, match="does not match its context buffer"):
        cached[(1, 1, 1)](wrong, b, y, a)
    with pytest.raises(ValueError, match="FlagCX context changed"):
        cached[(1, 1, 1)](x, a, y, b)
    swapped = kernel[(1, )](y, a, x, b)
    assert swapped.run.call_args.args[9:12] == (12288, 4096, 8192)
    assert swapped.hash != compiled.hash
    assert codegen.call_count == 3

    # Equal handle values on a newly constructed context may reuse both caches.
    replacement = DistributedRtContext(8192, 4096)
    replacement.register_buffer(wrong)
    with pytest.raises(ValueError, match="does not match its context buffer"):
        kernel[(1, )](x, b, y, replacement)
    assert kernel[(1, )](wrong, b, y, replacement) is cached
    assert codegen.call_count == 3


@pytest.mark.parametrize("layout", [[], [8192, 4096], [8192, 4096, 12288], [8192, 4096, 12288, 16384]])
def test_launcher_expansion(monkeypatch, layout):
    module = Mock()
    make_launcher = Mock(return_value="")
    monkeypatch.setattr(musa_driver, "compile_module_from_src", lambda **kwargs: module)
    monkeypatch.setattr(musa_driver, "_musa_include_dirs", lambda: [])
    monkeypatch.setattr(musa_driver, "_library_dirs", lambda: [])
    monkeypatch.setattr(musa_driver, "make_launcher", make_launcher)
    src = SimpleNamespace(
        fn=SimpleNamespace(arg_names=["a", "ctx", "pair", "desc"], constexprs=[1]), constants={(1, ): 42, (2, 1): 17},
        signature={"a": "*fp32", "ctx": "constexpr", "pair": ("i32", "constexpr"), "desc": "tensordesc<fp32[16,16]>"})
    launcher = musa_driver.MusaLauncher(src, SimpleNamespace(flagcx_handles=layout, tensordesc_meta=[{}]))
    constants, signature, ids, _ = make_launcher.call_args.args
    n = len(layout)
    assert list(signature.values()
                ) == ["*i64"] * n + ["*fp32", "constexpr", "i32", "constexpr", "mtTmeDesc", "i32", "i32", "i64", "i64"]
    assert constants == {n + 1: 42, n + 3: 17}
    assert ids == {"ids_of_const_exprs": (n + 1, )}
    assert launcher.user_arg_count == 4
    monkeypatch.setattr(launcher, "_expand_tensordesc_arg", lambda *args: (["tme", 1, 2, 3, 4], None))
    launcher(*([1] * 9), *layout, 123, 42, (5, 17), "descriptor")
    assert module.launch.call_args.args[9:] == (*layout, 123, 42, 5, 17, "tme", 1, 2, 3, 4)
