# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Native scalar DDR lowering contracts; device cache behavior is not simulated."""

import re
import shutil
import subprocess

import pytest


@pytest.fixture
def lower(tmp_path):
    tool = shutil.which("triton-opt")
    if tool is None:
        pytest.skip("put the EVAS build's bin directory on PATH")

    def run(source, expected=0):
        path = tmp_path / "scalar.mlir"
        path.write_text(source)
        process = subprocess.run([tool, str(path), "--triton-to-evas"], capture_output=True, text=True, timeout=30)
        assert process.returncode == expected, process.stderr
        return process.stdout if expected == 0 else process.stderr

    return run


@pytest.mark.parametrize("element", ["i8", "i16", "i32", "f16", "bf16", "f32", "f64"])
@pytest.mark.parametrize("masked", [False, True])
def test_scalar_io_uses_exact_single_element_dma(lower, element, masked):
    value = "-1.0" if "f" in element else "-1"
    mask = ", %active, %other" if masked else ""
    store_mask = ", %active" if masked else ""
    text = lower(f"""module {{
      tt.func @scalar(%input: !tt.ptr<{element}>, %output: !tt.ptr<{element}>, %active: i1) {{
        %other = arith.constant {value} : {element}
        %value = tt.load %input{mask} : !tt.ptr<{element}>
        tt.store %output, %value{store_mask} : !tt.ptr<{element}>
        tt.return
      }}
    }}""")
    assert "affine.load" not in text and "affine.store" not in text
    assert "memref.load" not in text and "memref.store" not in text
    assert len(re.findall(r"\bmemref.copy\b", text)) == 2
    assert f"memref<1x{element}, 3>" in text
    assert '__evas_read_local_scalar' in text and '__evas_write_local_scalar' in text
    loaded = text.index('emitc.call_opaque "__evas_read_local_scalar"')
    copied_in = text.index('memref.copy')
    waited_in = text.index('emitc.call_opaque "FENCE_ALL"')
    assert waited_in < copied_in < loaded
    write = text.index('emitc.call_opaque "__evas_write_local_scalar"')
    copied = text.index('memref.copy', write)
    waited = text.index('emitc.call_opaque "FENCE_TE"', copied)
    assert write < copied < waited
    if masked:
        first_guard = text.index("scf.if")
        assert "memref.copy" not in text[:first_guard]
        assert text.index("memref.copy") > first_guard


@pytest.mark.parametrize("element,message", [("i64", "does not preserve i64 scalar memory"),
                                             ("i1", "does not support scalar i1 pointer storage")])
@pytest.mark.parametrize("store", [False, True])
def test_unsupported_scalar_storage_reports_before_flir(lower, element, message, store):
    access = f"tt.store %pointer, %value : !tt.ptr<{element}>" if store else (
        f"%loaded = tt.load %pointer : !tt.ptr<{element}>\n"
        f"tt.store %pointer, %loaded : !tt.ptr<{element}>")
    stderr = lower(
        f"""module {{
      tt.func @unsupported(%pointer: !tt.ptr<{element}>, %value: {element}) {{
        {access}
        tt.return
      }}
    }}""", expected=1)
    assert message in stderr


@pytest.mark.parametrize("store", [False, True])
def test_unsupported_tensor_i64_storage_reports_before_flir(lower, store):
    body = ("%zero = arith.constant dense<0> : tensor<4xi64>\n"
            "tt.store %ptrs, %zero : tensor<4x!tt.ptr<i64>>"
            if store else "%loaded = tt.load %ptrs : tensor<4x!tt.ptr<i64>>\n"
            "%narrow = arith.trunci %loaded : tensor<4xi64> to tensor<4xi32>\n"
            "%out_base = tt.splat %out : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>\n"
            "%out_ptrs = tt.addptr %out_base, %range : tensor<4x!tt.ptr<i32>>, tensor<4xi32>\n"
            "tt.store %out_ptrs, %narrow : tensor<4x!tt.ptr<i32>>")
    stderr = lower(
        f"""module {{
      tt.func @unsupported_tensor(%pointer: !tt.ptr<i64>, %out: !tt.ptr<i32>) {{
        %range = tt.make_range {{start = 0 : i32, end = 4 : i32}} : tensor<4xi32>
        %base = tt.splat %pointer : !tt.ptr<i64> -> tensor<4x!tt.ptr<i64>>
        %ptrs = tt.addptr %base, %range : tensor<4x!tt.ptr<i64>>, tensor<4xi32>
        {body}
        tt.return
      }}
    }}""", expected=1)
    assert "does not preserve i64 tensor memory" in stderr


def test_partial_singleton_control_read_materializes_real_mm(lower):
    text = lower("""module {
      tt.func @read(%input: !tt.ptr<i32>) -> i32 {
        %offset = tt.make_range {start = 0 : i32, end = 1 : i32} : tensor<1xi32>
        %base = tt.splat %input : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
        %ptr = tt.addptr %base, %offset : tensor<1x!tt.ptr<i32>>, tensor<1xi32>
        %value = tt.load %ptr : tensor<1x!tt.ptr<i32>>
        %zero = arith.constant 0 : index
        %result = tensor.extract %value[%zero] : tensor<1xi32>
        tt.return %result : i32
      }
    }""")
    assert "memref.alloc()" in text and "memref<1xi32, 3>" in text
    materialize = text.index("bufferization.materialize_in_destination")
    wait = text.index('emitc.call_opaque "FENCE_ALL"')
    assert wait < materialize < text.index("__evas_read_scalar_i32")
    assert "__evas_read_scalar_i32" in text
    assert "bufferization.to_buffer" not in text


# A loaded loop bound must remain scalar and exercises the MCU bridge rather
# than the separate tensor<1> structured-copy path.
def scalar_offset_kernel(expression):
    return f"""module {{
      tt.func @offset(%input: !tt.ptr<i32>, %output: !tt.ptr<i32>, %offset: i32, %unknown: i64) {{
        {expression}
        %pointer = tt.addptr %input, %wide : !tt.ptr<i32>, i64
        %value = tt.load %pointer : !tt.ptr<i32>
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        scf.for %i = %zero to %value step %one : i32 {{
          tt.store %output, %value : !tt.ptr<i32>
        }}
        tt.return
      }}
    }}"""


@pytest.mark.parametrize("extension,width", [("extsi", 1), ("extsi", 32), ("extui", 1), ("extui", 8), ("extui", 16),
                                             ("extui", 32)])
def test_scalar_address_extension_preserves_signedness(lower, extension, width):
    source = scalar_offset_kernel(f"%wide = arith.{extension} %offset : i{width} to i64")
    text = lower(source.replace("%offset: i32", f"%offset: i{width}"))
    if width == 1:
        assert "arith.select %arg2" in text
        assert f"{1 if extension == 'extui' else -1} : index" in text
    else:
        assert f"arith.index_cast %arg2 : i{width} to index" in text
    if extension == "extui" and width != 1:
        assert f"{1 << width} : index" in text
        assert re.search(r"arith.select .* : index", text)
    assert "arith.index_castui" not in text  # Not supported by the release SDK.
    assert not re.search(r"arith.ext[su]i.*to i64", text)
    assert "__evas_read_local_scalar" in text


def test_scalar_address_keeps_wide_constant(lower):
    text = lower(scalar_offset_kernel("%wide = arith.constant 8589934592 : i64"))
    assert "offset: [8589934592]" in text
    assert "8589934592 : i64" not in text


def test_scalar_address_arithmetic_uses_index_width(lower):
    text = lower(
        scalar_offset_kernel("""
      %ext = arith.extsi %offset : i32 to i64
      %factor = arith.constant 4 : i64
      %product = arith.muli %ext, %factor : i64
      %end = arith.constant 8589934592 : i64
      %sum = arith.addi %product, %end : i64
      %wide = arith.subi %sum, %factor : i64
    """))
    assert "8589934588 : index" in text
    assert re.search(r"arith.muli .* : index", text)
    assert re.search(r"arith.addi .* : index", text)
    assert not re.search(r"arith.(?:muli|addi|subi) .* : i64", text)


def test_unknown_wide_scalar_address_fails_instead_of_truncating(lower):
    text = lower(scalar_offset_kernel("%wide = arith.addi %unknown, %unknown : i64"), expected=1)
    assert "cannot preserve a wide scalar address offset" in text


def test_alias_reads_and_writes_remain_ordered_inside_loop(lower):
    text = lower("""module {
      tt.func @aliases(%input: !tt.ptr<i32>, %alias: !tt.ptr<i32>, %result: !tt.ptr<i32>, %count: i32) {
        %zero = arith.constant 0 : i32
        %one = arith.constant 1 : i32
        scf.for %i = %zero to %count step %one : i32 {
          %old = tt.load %input : !tt.ptr<i32>
          %next = arith.addi %old, %one : i32
          tt.store %alias, %next : !tt.ptr<i32>
          %after = tt.load %input : !tt.ptr<i32>
          tt.store %result, %after : !tt.ptr<i32>
        }
        tt.return
      }
    }""")
    loop = text[text.index("scf.for"):]
    calls = re.findall(r'emitc.call_opaque "([^"\n]+)"', loop)
    assert calls == [
        "FENCE_ALL", "__evas_read_local_scalar", "__evas_write_local_scalar", "FENCE_TE", "FENCE_ALL",
        "__evas_read_local_scalar", "__evas_write_local_scalar", "FENCE_TE"
    ]
    assert loop.count("memref.copy") == 4
    assert "affine.load" not in text and "affine.store" not in text
