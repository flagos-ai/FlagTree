"""MUSA remote pointers and network PUTs. No device or registered allocation is needed."""

import re
from pathlib import Path

import pytest
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton._C import libtriton
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource, make_backend
from triton.compiler.errors import CompilationError

pytestmark = pytest.mark.skipif(not hasattr(libtriton, "mthreads"), reason="requires the MUSA compiler")


@triton.jit
def _packet(buffer, mem, comm, local, peer, size, slot, SPACE: tl.constexpr, IS_PUT: tl.constexpr, SIGNAL: tl.constexpr,
            SEPARATE: tl.constexpr, ORDER: tl.constexpr):
    remote = tle.remote((mem, comm), shard_id=peer, space=SPACE, mode="copy", dtype=tl.int64, coopkind="thread",
                        context_id=3, order=ORDER, signal_slot=slot if SIGNAL else None,
                        local_mem=local if SEPARATE else None)
    offsets = tl.arange(0, 32)
    mask = offsets < size
    if IS_PUT:
        tl.store(remote + 5 + offsets, tl.load(buffer + 2 + offsets, mask), mask)
    else:
        tl.store(buffer + 2 + offsets, tl.load(remote + 5 + offsets, mask), mask)


@triton.jit
def _peer_store(buffer, mem, comm, peer):
    remote = tle.remote((mem, comm), shard_id=peer, space="device", dtype=tl.int64, offset=3)
    tl.store(remote, tl.load(buffer) + 1)


def _lower(monkeypatch, kernel, signature, **constants):
    from triton.backends.mthreads import compiler

    if not hasattr(libtriton.mthreads, "tle"):
        pytest.skip("requires MUSA built with TLE and FlagCX")

    # Inspect the actual transport call before device bitcode is linked and inlined.
    monkeypatch.setattr(compiler, "link_flagcx", None)
    target = GPUTarget("musa", 31, 32)
    backend = make_backend(target)
    options = backend.parse_options({})
    ctx = libtriton.ir.context()
    libtriton.ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    source = ASTSource(kernel, signature, constexprs=constants)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
    metadata = {}
    module = backend.make_ttir(module, metadata, options, target.arch)
    module = backend.make_ttgir(module, metadata, options, options.arch, target.arch)
    ttgir = str(module)
    return ttgir, backend.make_llir(module, metadata, options, options.arch)


def _lower_packet(monkeypatch, space="node", put=True, signal=True, separate=True, order=None, **types):
    signature = dict(buffer="*i64", mem="u64", comm="u64", local="u64", peer="i32", size="i32", slot="i32")
    signature.update(types)
    return _lower(monkeypatch, _packet, signature, SPACE=space, IS_PUT=put, SIGNAL=signal, SEPARATE=separate,
                  ORDER=order)


def _call(llir, symbol):
    calls = [line for line in llir.splitlines() if re.search(rf"\bcall\b.*@{symbol}\(", line)]
    assert len(calls) == 1
    return calls[0]


def _packet_args(ttgir):
    # MLIR may print either source names or generated SSA identifiers.
    signature = next(line for line in ttgir.splitlines() if "tt.func " in line)
    return re.findall(r"(%[\w.$]+)\s*:", signature)[:7]


def test_put_with_receiver_increment(monkeypatch):
    ttgir, llir = _lower_packet(monkeypatch)
    put = next(line for line in ttgir.splitlines() if '"tle.remote_put"' in line)
    _, mem, comm, local, peer, _, slot = _packet_args(ttgir)
    assert f"({local}, {mem}, {comm}, {peer}," in put
    assert f", {slot})" in put
    assert "tt.load" not in ttgir and "tt.store" not in ttgir
    assert "i32 3)" in _call(llir, "flagcxDevNetGetFromCommS")
    call = _call(llir, "flagcxDevNetPutS_RSigInc")
    # WORLD rank, destination at five words, source at two words, then thread cooperation and the slot.
    assert re.search(r"i32 2, i32 %[^,]+, ptr %[^,]+, i64 40, ptr %[^,]+, i64 16, i64 %[^,]+, i32 0, i32 %", call)
    assert "@flagcxDevPut(" not in llir and "@flagcxDevNetSignalSigIncS(" not in llir


@pytest.mark.parametrize("space,separate", [("node", False), ("node", True), ("device", False)])
@pytest.mark.parametrize("put", [True, False])
def test_plain_copy(monkeypatch, space, separate, put):
    ttgir, llir = _lower_packet(monkeypatch, space, put, False, separate, "release" if put else "acquire")
    op = "put" if put else "get"
    transfer = next(line for line in ttgir.splitlines() if f'"tle.remote_{op}"' in line)
    _, mem, comm, local, peer, _, _ = _packet_args(ttgir)
    local = local if separate else mem
    first, second = (local, mem) if put else (mem, local)
    assert f"({first}, {second}, {comm}, {peer}," in transfer
    assert f"team_kind = {0 if space == 'device' else 2} : i32" in transfer
    call = _call(llir, "flagcxDevPut" if put else "flagcxDevGet")
    assert f"i32 {2 if put else 1})" in call
    assert "@flagcxDevNetPutS_RSigInc(" not in llir
    assert "@flagcxDevNetGetFromCommS(" not in llir


def test_device_pointer_is_not_a_network_copy(monkeypatch):
    ttgir, llir = _lower(monkeypatch, _peer_store, {"buffer": "*i64", "mem": "u64", "comm": "u64", "peer": "i32"})
    assert "tle.remote_put" not in ttgir
    assert "i64 24," in _call(llir, "flagcxGetIntraPointerC")
    assert "addrspace(1)" in llir
    assert "@flagcxDevNetPutS_RSigInc(" not in llir


@pytest.mark.parametrize("kwargs,diagnostic", [
    ({"space": "device"}, "require node space"),
    ({"space": "device", "signal": False}, "require node space"),
    ({"mem": "i32"}, "scalar 64-bit integer handles"),
    ({"comm": "i32"}, "scalar 64-bit integer handles"),
    ({"local": "i32"}, "local_mem must be a scalar 64-bit"),
    ({"slot": "fp32"}, "signal_slot must be an integer scalar"),
    ({"slot": "i64"}, "without truncation"),
    ({"order": "release"}, "requires relaxed order"),
])
def test_invalid_arguments(monkeypatch, kwargs, diagnostic):
    with pytest.raises(CompilationError, match=diagnostic):
        _lower_packet(monkeypatch, **kwargs)


def test_get_with_signal_is_rejected(monkeypatch, capfd):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _lower_packet(monkeypatch, put=False)
    assert "signal_slot is only supported on node puts" in capfd.readouterr().err


@triton.jit
def _single_word(buffer, mem, comm, peer, SLOT: tl.constexpr):
    remote = tle.remote((mem, comm), peer, space="node", dtype=tl.int64, signal_slot=SLOT)
    tl.store(remote, tl.load(buffer))


@pytest.mark.parametrize("slot", [0, 1])
def test_constant_slot(monkeypatch, slot):
    _, llir = _lower(monkeypatch, _single_word, dict(buffer="*i64", mem="u64", comm="u64", peer="i32"), SLOT=slot)
    call = _call(llir, "flagcxDevNetPutS_RSigInc")
    assert f"i64 8, i32 2, i32 {slot})" in call


@pytest.mark.parametrize("slot,error", [(-1, "must be >= 0"), (True, "integer scalar"), (2**31, "exceeds")])
def test_invalid_constant_slot(monkeypatch, slot, error):
    with pytest.raises(CompilationError, match=error):
        _lower(monkeypatch, _single_word, dict(buffer="*i64", mem="u64", comm="u64", peer="i32"), SLOT=slot)


@pytest.mark.parametrize("source", ["env", "wheel"])
def test_bitcode_without_host_bindings(monkeypatch, tmp_path, source):
    from triton.backends.mthreads import distributed

    for key in ("FLAGCX_MODULE_PATH", "FLAGCX_PATH", "FLAGCX_BITCODE_PATH", "USE_FLAGCX", "USE_DIST", "USE_DISTRIBUTED",
                "USE_TLE_DIST", "USE_TLE_DISTRIBUTED"):
        monkeypatch.delenv(key, raising=False)
    if source == "wheel":
        package = tmp_path / "flagcx"
        (package / "lib").mkdir(parents=True)
        (package / "__init__.py").touch()
        monkeypatch.syspath_prepend(str(tmp_path))
        bitcode = package / "lib" / "libflagcx_device.bc"
    else:
        bitcode = tmp_path / "device.bc"
        monkeypatch.setenv("FLAGCX_BITCODE_PATH", str(bitcode))
    bitcode.touch()
    lib = tmp_path / "libflagcx.so"
    lib.touch()
    monkeypatch.setenv("FLAGCX_LIB_PATH", str(lib))
    monkeypatch.setenv("FLAGCX_INCLUDE_PATH", str(tmp_path))
    monkeypatch.setattr(distributed.FlagcxRuntimeConfig, "triton_path", tmp_path)
    config = distributed.FlagcxRuntimeConfig()
    monkeypatch.setattr(distributed, "flagcx_rt_conf", config)
    assert not config.is_available
    assert distributed.Distributed().get_extern_libs() == {"flagcx": str(bitcode)}


def test_flagcx_codegen_level():
    from triton.backends.mthreads.compiler import _codegen_opt_level

    backend = make_backend(GPUTarget("musa", 31, 32))
    options = backend.parse_options({"llc_options": ""})
    transfer = {"uses_flagcx": True, "flagcx_system_i64_load": True}
    assert _codegen_opt_level(options, transfer, 31, 14) == "-O2"
    assert _codegen_opt_level(options, transfer, 31, 20) == "-O0"
    assert _codegen_opt_level(options, transfer, 22, 14) == "-O0"
    assert _codegen_opt_level(options, {"uses_flagcx": True}, 31, 14) == "-O0"
    assert _codegen_opt_level(options, {}, 31, 14) == "-O2"
    custom = backend.parse_options({"llc_options": "-O1"})
    assert _codegen_opt_level(custom, transfer, 31, 14) == "-O1"


def test_flagcx_codegen_uses_each_llc_version(monkeypatch):
    from triton.backends.mthreads import compiler

    commands = {}

    def record_command(name, cmd, **kwargs):
        commands[name] = cmd
        Path(cmd[cmd.index("-o") + 1]).touch()

    monkeypatch.setattr(compiler, "_resolve_toolchain_paths", lambda opt: ("llc20", "ld.lld", "llc14"))
    monkeypatch.setattr(compiler, "_detect_llvm_major_version", {"llc20": 20, "llc14": 14}.__getitem__)
    monkeypatch.setattr(compiler, "_run_tool_command", record_command)
    backend = make_backend(GPUTarget("musa", 31, 32))
    options = backend.parse_options({"llc_options": ""})
    metadata = {"uses_flagcx": True, "flagcx_system_i64_load": True}
    backend.make_mubin("define void @kernel() { ret void }", metadata, options, options.arch)
    assert "-O0" in commands["llc"]
    assert "-O2" in commands["llc-asm"]
