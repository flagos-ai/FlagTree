# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Compiler contracts with the native frontend and simulated SDK tool calls.

No SDK or device is required. These tests cover metadata at the lowering
boundary, generated C++ entry signatures, collision-free auxiliary files and
local MM scalar helpers compiled with a host C++ compiler.
"""

import json
import os
import struct
from types import SimpleNamespace

import pytest
from triton.backends.compiler import GPUTarget
from triton.backends.evas import compiler


@pytest.mark.skipif(not os.environ.get("EVAS_SDK_ROOT"), reason="requires an explicitly configured EVAS SDK")
def test_sdk_incbin_embeds_exact_aligned_constants_with_spaced_paths(tmp_path):
    blobs = {
        "evas_constant_a": struct.pack("<iii", 3, -7, 16777217),
        "evas_constant_b": struct.pack("<iiiii", 0, -2147483648, 2147483647, 19, -23),
    }
    declarations, copies = [], []
    for index, (name, data) in enumerate(blobs.items()):
        path = tmp_path / f"constant {index}.bin"
        path.write_bytes(data)
        declarations.append(f"INCBIN({name}, {json.dumps(str(path))}, .data, 6)")
        copies.extend([
            f"  EXTERN({name}, int32_t, {len(data) // 4});",
            f"  auto source_{index} = ddr_ptr({name});",
            f"  auto target_{index} = mm_ptr((int32_t*){256 + 128 * index});",
            f"  line_copy<TE,1,{len(data) // 4},65535,65535,NO_REDUCE,0U>(source_{index},target_{index});",
        ])
    source = ("\n".join(declarations) + "\nMCU void kernel(int32_t gx, int32_t gy, int32_t gz) {\n"
              "  int32_t step = 16;\n"
              "  int32_t cores = 4;\n"
              "  size_t core = EvamindId();\n"
              "  size_t cluster = ClusterId();\n"
              "  for (int32_t pid = (int32_t) cluster * cores + (int32_t) core;\n"
              "       pid < ((gx * gy) * gz); pid += step) {\n" + "\n".join(copies) + "\n  }\n}\n")
    adapted = compiler.adapt_sdk_cpp(source, {"name": "constant_probe"})
    binary = compiler.compile_device_cpp(adapted.encode(), {})
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", binary)
    assert header[0][:6] == b"\x7fELF\x02\x01" and header[2] == 243  # ELF64 little-endian RISC-V
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", binary, header[6] + index * header[11]) for index in range(header[12])
    ]
    found = set()
    for section in sections:
        if section[1] != 2:  # SHT_SYMTAB
            continue
        strings = sections[section[6]]
        names = binary[strings[4]:strings[4] + strings[5]]
        for offset in range(section[4], section[4] + section[5], section[9]):
            symbol = struct.unpack_from("<IBBHQQ", binary, offset)
            name = names[symbol[0]:].split(b"\0", 1)[0].decode()
            if name not in blobs:
                continue
            data_section = sections[symbol[3]]
            file_offset = data_section[4] + symbol[4] - data_section[3]
            assert symbol[4] % 64 == 0
            assert binary[file_offset:file_offset + len(blobs[name])] == blobs[name]
            found.add(name)
    assert found == blobs.keys()


@pytest.mark.parametrize("as_text", [False, True])
def test_lowering_analyzes_actual_ttir_instead_of_stale_metadata(as_text):
    source = """module {
      tt.func public @writer(%out: !tt.ptr<f32>) {
        %value = arith.constant 1.0 : f32
        tt.store %out, %value : !tt.ptr<f32>
        tt.return
      }
    }"""
    context = compiler.ir.context()
    compiler.ir.load_dialects(context)
    compiler.libtriton.evas.load_dialects(context)
    module = compiler.libtriton.evas.parse_module(source, context)
    metadata = dict(name="old_reader", buffer_access=dict(supported=True, roles=["r"], reasons=[]))
    compiler._lower_ttir_to_linalg(source if as_text else module, metadata)
    assert metadata["name"] == "writer"
    assert metadata["buffer_access"] == dict(supported=True, roles=["w"], reasons=[])


def test_lowering_tolerates_kernel_dump_when_metadata_has_no_hash(monkeypatch):
    monkeypatch.setenv("TRITON_KERNEL_DUMP", "1")
    source = """module {
      tt.func public @writer(%out: !tt.ptr<f32>) {
        %value = arith.constant 1.0 : f32
        tt.store %out, %value : !tt.ptr<f32>
        tt.return
      }
    }"""
    metadata = dict(name="writer")
    linalg = compiler._lower_ttir_to_linalg(source, metadata)
    assert "func.func @writer" in linalg


def test_entry_rename_does_not_silently_select_a_different_function():
    source = "func.func private @helper() { return }"
    with pytest.raises(ValueError, match="missing"):
        compiler._rename_sdk_entry(source, {"name": "missing"})


def test_entry_rename_preserves_symbol_references_and_longer_names():
    source = """func.func @writer() { func.call @writer() : () -> ()
      func.call @writer_extra() : () -> ()
      return
    }
    func.func private @writer_extra() { return }"""
    renamed = compiler._rename_sdk_entry(source, {"name": "writer"})
    assert "func.func @kernel()" in renamed
    assert "call @kernel()" in renamed
    assert "call @writer_extra()" in renamed


def test_entry_rename_rejects_an_existing_kernel_symbol():
    with pytest.raises(ValueError, match="kernel.*exists"):
        compiler._rename_sdk_entry("func.func @writer() { return }\nfunc.func private @kernel() { return }",
                                   {"name": "writer"})


def _sdk_scheduled_kernel(params, body=""):
    grid = "int32_t gx, int32_t gy, int32_t gz"
    signature = f"{params}, {grid}" if params else grid
    return (f"MCU void kernel({signature}) {{\n"
            "  int32_t step = 16;\n"
            "  int32_t cores = 4;\n"
            "  size_t core = EvamindId();\n"
            "  size_t cluster = ClusterId();\n"
            "  for (int32_t pid = (int32_t) cluster * cores + (int32_t) core;\n"
            "       pid < ((gx * gy) * gz); pid += step) {\n"
            f"    {body}\n"
            "  }\n"
            "}")


def test_header_preserves_array_qualifiers_and_nested_template_arguments():
    source = """MCU void kernel(const Tuple<float, Pair<int, int>>& values,
      float out[4], const uint32_t* __restrict__ indices) {
      out[0] = values.first;
    }"""
    renamed, args = compiler._rename_cpp_kernel_and_get_parameters(source)
    assert "void kernel_block(" in renamed
    assert [decl for decl, _ in args] == [
        "const Tuple<float, Pair<int, int>>& values",
        "float out[4]",
        "const uint32_t* __restrict__ indices",
    ]
    assert [name for _, name in args] == ["values", "out", "indices"]


def test_header_finds_definition_after_comments_literals_and_prototype():
    source = ('''// void kernel(int fake) {}
    const char* text = "void kernel(int literal) {}";
    void kernel(float* out, int32_t gx, int32_t gy, int32_t gz);
    ''' + _sdk_scheduled_kernel("float* out", "out[0] = 1;"))
    packed = compiler.adapt_sdk_cpp(source, {"name": "writer"})
    assert 'extern "C" __global__ void writer(float* out, int32_t gx, int32_t gy, int32_t gz)' in packed
    assert "void kernel_block(float* out, int32_t gx, int32_t gy, int32_t gz);" in packed
    assert "__device__ void kernel_block(float* out, int32_t gx, int32_t gy, int32_t gz)" in packed
    assert '"void kernel(int literal) {}"' in packed
    assert "// void kernel(int fake) {}" in packed


@pytest.mark.parametrize("parameters", ["", "void"])
def test_header_supports_a_parameterless_kernel(parameters):
    renamed, args = compiler._rename_cpp_kernel_and_get_parameters(f"void kernel({parameters}) {{}}")
    assert "void kernel_block(" in renamed and args == []


def test_incbin_uses_full_compilation_identity(monkeypatch):
    monkeypatch.setattr(compiler, "sdk_compiler_paths", lambda: ("fc-opt", "fc-translate"))
    keys = []

    def cache(key):
        keys.append(key)
        return SimpleNamespace(cache_dir="/tmp/incbin")

    monkeypatch.setattr(compiler, "get_cache_manager", cache)
    compiler.fc_opt_command("in", "out", {"hash": "a" * 64})
    compiler.fc_opt_command("in", "out", {"hash": "a" * 63 + "b"})
    assert keys[0] != keys[1]


def test_incbin_path_is_quoted_for_the_mlir_option_parser(monkeypatch):
    directory = '/tmp/cache with spaces/"quoted"'
    monkeypatch.setattr(compiler, "sdk_compiler_paths", lambda: ("fc-opt", "fc-translate"))
    monkeypatch.setattr(compiler, "get_cache_manager", lambda _: SimpleNamespace(cache_dir=directory))
    command = compiler.fc_opt_command("in", "out", {"hash": "a" * 64})
    assert f"visa-incbin-dir={json.dumps(directory)}" in command[1]


def test_frontend_only_options_skip_sdk(monkeypatch):
    monkeypatch.setattr(compiler, "sdk_toolchain_key",
                        lambda: pytest.fail("frontend-only options must not resolve SDK"))
    backend = compiler.EvasBackend(GPUTarget("evaca", "epoch100", 0))
    options = backend.parse_options({"to_ttsharedir": True})
    assert options.arch == "epoch100"
    assert options.to_ttsharedir and options.toolchain_key == ""


def test_evas_backend_validates_evaca_target_and_epoch100_arch():
    assert compiler.EvasBackend.supports_target(GPUTarget("evaca", "epoch100", 0))
    assert not compiler.EvasBackend.supports_target(GPUTarget("evas", "epoch100", 0))
    with pytest.raises(AssertionError):
        compiler.EvasBackend(GPUTarget("evas", "epoch100", 0))
    for bad_arch in (0, "epoch200", ""):
        with pytest.raises(ValueError, match="Unsupported EVAS target arch"):
            compiler.EvasBackend(GPUTarget("evaca", bad_arch, 0))


def scalar_bridge_helpers():
    packed = compiler.adapt_sdk_cpp(_sdk_scheduled_kernel(""), {"name": "probe"})
    return packed[packed.index("template <typename T>"):packed.
                  index("[[maybe_unused]] static __device__ inline int32_t __evas_bitcast_f32_i32")]


def run_cpp_probe(tmp_path, source):
    import shutil
    import subprocess
    cc = shutil.which("c++")
    if cc is None:
        pytest.skip("a host C++ compiler is required for the scalar bridge probe")
    path = tmp_path / "scalar.cc"
    path.write_text(source)
    binary = path.with_suffix("")
    subprocess.run(
        [cc, "-std=c++17", "-O2", "-ffast-math", "-Wall", "-Werror",
         str(path), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_local_scalar_bridges_preserve_bits_offsets_and_neighbors(tmp_path):
    helpers = scalar_bridge_helpers()
    assert "__atomic_thread_fence(__ATOMIC_SEQ_CST)" in helpers
    run_cpp_probe(
        tmp_path, """#include <stdint.h>
#include <limits.h>
#include <initializer_list>
#include <string.h>
#define __device__
#define EVAMIND_MM_BASE 0
static int fences = 0;
#define FENCE_ALL() (++fences)
""" + helpers + """
template <typename T> bool check(T value, T replacement) {
  T local[] = {T(19), value, T(23)};
  int64_t descriptor[] = {static_cast<int64_t>(reinterpret_cast<uintptr_t>(local)), sizeof(T), 0};
  T actual = __evas_read_local_scalar<T>(descriptor);
  if (memcmp(&actual, &value, sizeof(T))) return false;
  __evas_write_local_scalar<T>(descriptor, replacement);
  return !memcmp(&local[1], &replacement, sizeof(T)) && local[0] == T(19) && local[2] == T(23);
}
int main() {
  if (!check<int8_t>(INT8_MIN, INT8_MAX)) return 1;
  if (!check<int16_t>(INT16_MIN, INT16_MAX)) return 2;
  for (int32_t value : {0, -1, 16777217, -16777217, INT32_MIN, INT32_MAX}) {
    if (!check<int32_t>(value, value ^ -1)) return 3;
  }
  uint32_t bits = 0x7fc001a5;
  float nan;
  memcpy(&nan, &bits, sizeof(nan));
  if (!check<float>(-0.0f, nan)) return 4;
  if (!check<double>(0.25, -0.0)) return 5;
  uint32_t flag[] = {0, 0x3f800000};
  int64_t desc[] = {static_cast<int64_t>(reinterpret_cast<uintptr_t>(flag)), 0, 0};
  if (__evas_read_mask_predicate(desc)) return 6;
  desc[1] = sizeof(uint32_t);
  if (!__evas_read_mask_predicate(desc)) return 7;
  int32_t word = 16777217;
  int64_t scalar[] = {static_cast<int64_t>(reinterpret_cast<uintptr_t>(&word)), 0, 0};
  if (__evas_read_scalar_i32(scalar) != word) return 8;
  return fences == 36 ? 0 : 9;
}
""")


def test_local_scalar_bridge_waits_before_read_and_scratch_reuse(tmp_path):
    run_cpp_probe(
        tmp_path, """#include <stdint.h>
#define __device__
#define EVAMIND_MM_BASE 0
static int32_t local = 1;
static int32_t observed = 0;
static int pending = 0;
static void complete_engine_work() {
  if (pending == 1) {
    local = 16777217;
    pending = 3;
    return;
  }
  // Model a later engine reuse of the read's scratch slot. The returned
  // scalar must already have been captured when this work completes.
  if (pending == 3) local = -7;
  if (pending == 2) observed = local;
  pending = 0;
}
#define FENCE_ALL() complete_engine_work()
""" + scalar_bridge_helpers() + """
int main() {
  int64_t descriptor[] = {static_cast<int64_t>(reinterpret_cast<uintptr_t>(&local)), 0, 0};
  pending = 1;
  if (__evas_read_local_scalar<int32_t>(descriptor) != 16777217 || local != -7) return 1;
  pending = 2;
  __evas_write_local_scalar<int32_t>(descriptor, -1);
  return observed == -7 && local == -1 ? 0 : 2;
}
""")


def test_dynamic_modulo_uses_sdk_pointer_deduction():
    source = _sdk_scheduled_kernel("int32_t* out, int32_t* x, int32_t* y",
                                   "mod_mm<CORE0, /*CT*/int32_t>(out, x, y, 1, 16, 16, 16, 16);")
    packed = compiler.adapt_sdk_cpp(source, {"name": "kernel"})
    assert "mod_mm<CORE0>(out, x, y, 1, 16, 16, 16, 16)" in packed


def test_fence_sdk_transfers_wraps_braces_and_collapses_duplicates(tmp_path):
    source = """void kernel(int cond) {
  if (cond)
    line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(a, b);
  FENCE_ALL();
  line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(c, d);
}"""
    fenced = compiler._fence_sdk_transfers(source)
    assert fenced.count("FENCE_ALL();") == 4
    # Compile and execute under real C++ to verify unbraced `if (cond)` stays sound
    # and duplicate leading FENCE_ALL() before a fenced transfer collapses.
    probe_body = compiler._fence_sdk_transfers("""void run_probe(int cond) {
  if (cond)
    line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(0, 0);
}
void run_dedup() {
  FENCE_ALL();
  line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(0, 0);
}""")
    run_cpp_probe(
        tmp_path, f"""static int fences = 0;
static int copies = 0;
enum {{ TE = 0, NO_REDUCE = 0 }};
#define FENCE_ALL() (++fences)
template <int, int, int, int, int, int, unsigned>
static void line_copy(int, int) {{ ++copies; }}
{probe_body}
int main() {{
  run_probe(0);
  if (fences != 0 || copies != 0) return 1;
  run_probe(1);
  if (fences != 2 || copies != 1) return 2;
  fences = copies = 0;
  run_dedup();
  if (fences != 2 || copies != 1) return 3;
  return 0;
}}
""")


@pytest.mark.parametrize("body", [
    "tt.call @helper(%p) : (!tt.ptr<f32>) -> ()",
    "func.call @func_helper(%p) : (!tt.ptr<f32>) -> ()",
    "%one = arith.constant 1.0 : f32\n    %old = tt.atomic_rmw fadd, relaxed, gpu, %p, %one : (!tt.ptr<f32>, f32) -> f32",
    "%z = arith.constant 0 : i32\n    %o = arith.constant 1 : i32\n    %ip = tt.bitcast %p : !tt.ptr<f32> -> !tt.ptr<i32>\n    %cas = tt.atomic_cas acq_rel, gpu, %ip, %z, %o : (!tt.ptr<i32>, i32, i32) -> i32",
])
def test_export_local_access_rejects_calls_and_atomics(tmp_path, body):
    import shutil
    import subprocess

    tool = shutil.which("triton-opt")
    if tool is None:
        pytest.skip("put the EVAS build's bin directory on PATH")
    src = tmp_path / "kernel.mlir"
    out = tmp_path / "graph.json"
    src.write_text(f"""module {{
  tt.func private @helper(%p: !tt.ptr<f32>) {{ tt.return }}
  func.func private @func_helper(%p: !tt.ptr<f32>)
  tt.func public @entry(%p: !tt.ptr<f32>) {{
    {body}
    tt.return
  }}
}}
""")
    result = subprocess.run([tool, str(src), f"--evas-export-local-access=output={out}"], capture_output=True,
                            text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    graph = json.loads(out.read_text())
    assert graph["supported"] is False and graph["reason"]


def test_fence_sdk_transfers_handles_else_for_and_ignores_comments_and_strings(tmp_path):
    raw = '''void run_control(int cond, int n) {
  // line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(0, 0);
  const char *literal = "line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(0, 0);";
  (void)literal;
  if (cond)
    line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(1, 1);
  else
    line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(2, 2);
  for (int i = 0; i < n; ++i)
    line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(3, 3);
}'''
    fenced = compiler._fence_sdk_transfers(raw)
    assert '"line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(0, 0);"' in fenced
    assert '// line_copy<TE, 1, 4, 1, 1, NO_REDUCE, 0U>(0, 0);' in fenced
    run_cpp_probe(
        tmp_path, f"""static int fences = 0;
static int copies = 0;
static int last_tag = 0;
enum {{ TE = 0, NO_REDUCE = 0 }};
#define FENCE_ALL() (++fences)
template <int, int, int, int, int, int, unsigned>
static void line_copy(int tag, int) {{ ++copies; last_tag = tag; }}
{fenced}
int main() {{
  run_control(0, 0);
  if (fences != 2 || copies != 1 || last_tag != 2) return 1;
  fences = copies = last_tag = 0;
  run_control(1, 3);
  if (fences != 8 || copies != 4 || last_tag != 3) return 2;
  return 0;
}}
""")


def test_run_command_logs_success_at_debug_without_printing_to_stdout(capsys, caplog):
    import logging
    import sys
    from triton.backends.evas import utils

    with caplog.at_level(logging.DEBUG, logger=utils.__name__):
        utils.run_command([sys.executable, "-c", "pass"])
    captured = capsys.readouterr()
    assert captured.out == ""
    assert any("executed successfully" in record.getMessage() for record in caplog.records)


def test_masked_scatter_compacts_within_free_mm_budget(tmp_path):
    packed = compiler.adapt_sdk_cpp(_sdk_scheduled_kernel(""), {"name": "probe"})
    start = packed.index("namespace visa::te {")
    end_marker = "}  // namespace visa::te"
    end_pos = packed.index(end_marker, start) + len(end_marker)
    masked_cpp = packed[start:end_pos]
    assert "EVAMIND_MM_BASE" in masked_cpp
    assert "+ 63u" not in masked_cpp

    run_cpp_probe(
        tmp_path, """#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <vector>
#define MCU_FN static inline
#define EVAMIND_MM_BASE 0
enum ENGINE { TE = 0 };
enum TE_OP { SCATTER_MD = 1, GATHER_DM = 2 };
enum REDUCE_MODE { NO_REDUCE = 0 };
enum CHN_priority_t { CHN_PRIORITY_0 = 0 };
static constexpr uint32_t CALCULATE_BC_BITMAP() { return 0; }
namespace target::evamind::memory { enum Scope { MM = 3, DDR = 1 }; }
template <int S> constexpr int SCOPE(int) { return S; }
constexpr int SCOPE(int s) { return s; }
template <typename T> struct PtrWrap {
  static constexpr int scope_id = target::evamind::memory::MM;
  using elem_t = T;
  T *ptr;
};
template <typename T> using ETYPE = typename T::elem_t;
template <typename T> static inline auto get_ptr(T w) { return w.ptr; }
template <typename T> constexpr int get_am_policy() { return 0; }
static int g_fences = 0, g_bsyncs = 0, g_calls = 0;
static void fence_mtv() { ++g_fences; }
static void bsync(int) { ++g_bsyncs; }
namespace visa {
struct tuple { int h; int w; };
static inline tuple make_tuple(int h, int w) { return {h, w}; }
}
static int g_last_h = -1, g_last_w = -1;
static std::vector<uint32_t> g_seen_idx;
static std::vector<uint8_t> g_seen_src_bytes;
namespace visa::te {
template <ENGINE E, TE_OP te_op, int SRC_SCOPE, int DST_SCOPE, int IDX_SCOPE,
          int HALF_INDEXRAM, REDUCE_MODE SHARED_REDUCE_MODE, uint32_t BROADCAST_DIR,
          bool IS_CROSS_CLUSTER, int AM_POLICY, bool SRC_BANK_UNALIGN,
          bool DST_BANK_UNALIGN, CHN_priority_t ddr_qos,
          typename SrcT, typename DstT, typename IdxT>
static inline void gather_scatter_pingpong(SrcT *src, DstT *dst, IdxT *idx,
                                           uint64_t, visa::tuple shape,
                                           bool, int) {
  ++g_calls;
  g_last_h = shape.h;
  g_last_w = shape.w;
  g_seen_idx.assign(idx, idx + shape.h);
  if constexpr (te_op == SCATTER_MD) {
    const uint8_t *raw = reinterpret_cast<const uint8_t *>(src);
    g_seen_src_bytes.assign(raw, raw + (size_t)shape.h * shape.w * sizeof(SrcT));
  }
  (void)dst;
}
}
""" + masked_cpp + """
int main() {
  // Exact EvoFC free_mm size for H=4, W=1, float: (2*4 + 1)*4 + 4*4 + 4*4 = 68 bytes.
  alignas(8) uint8_t guarded_mm[68 + 16];
  memset(guarded_mm, 0xA5, sizeof(guarded_mm));
  float src_f32[4] = {10.0f, 20.0f, 30.0f, 40.0f};
  float dst_f32[8] = {};
  uint32_t idx_4[4] = {7, 2, 5, 1};
  uint8_t mask_4[4] = {0, 1, 0, 1};
  visa::te::gather_scatter_pingpong_masked<TE, SCATTER_MD, 4, 4, 1>(
      PtrWrap<float>{src_f32}, PtrWrap<float>{dst_f32},
      PtrWrap<uint32_t>{idx_4}, PtrWrap<uint8_t>{mask_4}, guarded_mm);
  if (g_calls != 1 || g_last_h != 2 || g_last_w != 1) return 1;
  if (g_seen_idx.size() != 2 || g_seen_idx[0] != 2 || g_seen_idx[1] != 1) return 2;
  float compacted[2];
  memcpy(compacted, g_seen_src_bytes.data(), sizeof(compacted));
  if (compacted[0] != 20.0f || compacted[1] != 40.0f) return 3;
  // Guard bytes immediately past byte 68 must be completely untouched.
  for (size_t i = 68; i < sizeof(guarded_mm); ++i) {
    if (guarded_mm[i] != 0xA5) return 4;
  }

  // H_eff == 0 must return early without invoking gather_scatter_pingpong.
  uint8_t zero_mask[4] = {0, 0, 0, 0};
  visa::te::gather_scatter_pingpong_masked<TE, SCATTER_MD, 4, 4, 1>(
      PtrWrap<float>{src_f32}, PtrWrap<float>{dst_f32},
      PtrWrap<uint32_t>{idx_4}, PtrWrap<uint8_t>{zero_mask}, guarded_mm);
  if (g_calls != 1) return 5;

  // Byte element scatter with odd H=5 fits within (2*5+1)*4 + 5*1 + 5*4 = 69 bytes.
  alignas(8) uint8_t guarded_i8[69 + 16];
  memset(guarded_i8, 0x5A, sizeof(guarded_i8));
  uint8_t src_u8[5] = {11, 22, 33, 44, 55};
  uint8_t dst_u8[8] = {};
  uint32_t idx_5[5] = {0, 1, 2, 3, 4};
  uint8_t mask_5[5] = {1, 0, 1, 0, 1};
  visa::te::gather_scatter_pingpong_masked<TE, SCATTER_MD, 5, 5, 1>(
      PtrWrap<uint8_t>{src_u8}, PtrWrap<uint8_t>{dst_u8},
      PtrWrap<uint32_t>{idx_5}, PtrWrap<uint8_t>{mask_5}, guarded_i8);
  if (g_calls != 2 || g_last_h != 3 || g_seen_src_bytes.size() != 3) return 6;
  if (g_seen_src_bytes[0] != 11 || g_seen_src_bytes[1] != 33 || g_seen_src_bytes[2] != 55) return 7;
  for (size_t i = 69; i < sizeof(guarded_i8); ++i) {
    if (guarded_i8[i] != 0x5A) return 8;
  }

  // Non-scatter path (GATHER_DM) compacts indices only.
  visa::te::gather_scatter_pingpong_masked<TE, GATHER_DM, 4, 4, 1>(
      PtrWrap<float>{src_f32}, PtrWrap<float>{dst_f32},
      PtrWrap<uint32_t>{idx_4}, PtrWrap<uint8_t>{mask_4}, guarded_mm);
  if (g_calls != 3 || g_last_h != 2 || g_seen_idx[0] != 2 || g_seen_idx[1] != 1) return 9;
  return (g_fences == 3 && g_bsyncs == 3) ? 0 : 10;
}
""")
