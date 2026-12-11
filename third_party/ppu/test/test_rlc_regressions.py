"""Compiler-only regressions; run with a PPU-built libtriton (no device needed)."""

import re

import pytest

libtriton = pytest.importorskip("triton._C.libtriton")
if not hasattr(libtriton, "ppu"):
    pytest.skip("requires a PPU compiler build", allow_module_level=True)


def run_rlc(tmp_path, source, enhance):
    ir = libtriton.ir
    context = ir.context()
    ir.load_dialects(context)
    libtriton.ppu.load_dialects(context)
    path = tmp_path / "input.mlir"
    path.write_text(source)
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    pm = ir.pass_manager(context)
    libtriton.ppu.passes.ttgpuir.add_remove_layout_conversions(
        pm, enhance,
        enable_rlc_enhance_cost_based=False,
        enable_rlc_enhance_backward_propagation=False,
        enable_rlc_enhance_small_component_solving=False,
        enable_rlc_enhance_store_layout_remat=False,
    )
    pm.run(module)
    return str(module)


def test_replication_cost_obeys_master_switch(tmp_path):
    source = '''
#src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#dst = #ttg.blocked<{sizePerThread = [16], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @replicated_division() -> tensor<128xi32, #dst> {
    %r = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32, #src>
    %three = arith.constant dense<3> : tensor<128xi32, #src>
    %q = arith.divsi %r, %three : tensor<128xi32, #src>
    %c = ttg.convert_layout %q : tensor<128xi32, #src> -> tensor<128xi32, #dst>
    tt.return %c : tensor<128xi32, #dst>
  }
}
'''
    disabled = run_rlc(tmp_path, source, False)
    enabled = run_rlc(tmp_path, source, True)
    assert "arith.divsi" in disabled
    assert "ttg.convert_layout" not in disabled
    assert "ttg.convert_layout" in enabled


def test_reduce_pruning_preserves_explicit_layout(tmp_path):
    # Two incoming anchors reach the add. The explicit one uses MORE warps on
    # the reduction axis and must survive the performance candidate pruning.
    source = '''
#low = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#hard = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 4], order = [1, 0]}>
#out = #ttg.slice<{dim = 1, parent = #hard}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "ppu:80", "ttg.threads-per-warp" = 32 : i32} {
  tt.func @hard_reduce(%x: tensor<32x128xf32, #low>, %y: tensor<32x128xf32, #low>) -> tensor<32xf32, #out> {
    %a = ttg.convert_layout %x : tensor<32x128xf32, #low> -> tensor<32x128xf32, #hard>
    %h = ttg.convert_layout %y {tle.explicit_encoding.0 = #hard} : tensor<32x128xf32, #low> -> tensor<32x128xf32, #hard>
    %z = arith.addf %a, %h : tensor<32x128xf32, #hard>
    %r = "tt.reduce"(%z) <{axis = 1 : i32}> ({
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    }) : (tensor<32x128xf32, #hard>) -> tensor<32xf32, #out>
    tt.return %r : tensor<32xf32, #out>
  }
}
'''
    # This case needs cost-based resolution to exercise candidate pruning.
    context = libtriton.ir.context()
    libtriton.ir.load_dialects(context)
    libtriton.ppu.load_dialects(context)
    path = tmp_path / "hard.mlir"
    path.write_text(source)
    module = libtriton.ir.parse_mlir_module(str(path), context)
    module.context = context
    pm = libtriton.ir.pass_manager(context)
    libtriton.ppu.passes.ttgpuir.add_remove_layout_conversions(
        pm, True, enable_rlc_enhance_backward_propagation=False,
        enable_rlc_enhance_small_component_solving=False,
        enable_rlc_enhance_store_layout_remat=False,
    )
    pm.run(module)
    output = str(module)
    hard = re.search(r"(#\w+) = #ttg.blocked<\{[^\n]*warpsPerCTA = \[1, 4\]", output)
    assert hard, output
    assert re.search(r"arith.addf[^\n]*tensor<32x128xf32, " + re.escape(hard[1]) + ">", output)
