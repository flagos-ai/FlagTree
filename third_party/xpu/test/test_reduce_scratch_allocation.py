"""Check the KL3 scratch allocator without compiling or launching a device binary."""
import pytest


def scratch_bytes(native, path, cols, *, cross_core=False, loop_cache=None, operands=1):
    cores = "[64, 1]" if cross_core else "[1, 64]"
    rows = 8 if cross_core else 1
    cache = "" if loop_cache is None else " {loopCache = " + str(loop_cache).lower() + "}"
    src_ty = f"tensor<{rows}x{cols}xf32, #src>"
    dst_ty = f"tensor<{cols}xf32, #dst>"
    arg_list = ", ".join(["%x"] * operands + ["%i"])
    types = ", ".join([src_ty] * operands + ["i32"])
    dst = "(" + ", ".join([dst_ty] * operands) + ")" if operands > 1 else dst_ty
    block_args = ", ".join(f"%{side}{k}: f32" for side in "ab" for k in range(operands))
    sums = "\n      ".join(f"%sum{k} = arith.addf %a{k}, %b{k} : f32" for k in range(operands))
    returns = ", ".join(f"%sum{k}" for k in range(operands))
    values = ", ".join(["f32"] * operands)
    name = "%result" if operands == 1 else f"%result:{operands}"
    path.write_text(f"""
#src = #triton_xpu.cluster<{{sizePerCore = [1, 1], coresPerGroup = {cores},
                            groupsPerCluster = [1, 1], order = [0, 1]}}>
#dst = #ttg.slice<{{dim = 0, parent = #src}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
                   "ttg.threads-per-warp" = 64 : i32, triton_xpu.target = "xpu:3"}} {{
  tt.func public @scratch(%x: tensor<{rows}x{cols}xf32, #src>, %i: i32) {{
    {name} = "triton_xpu.reduce"({arg_list}) <{{axis = 0 : i32, loopNum = 8 : i32}}> ({{
    ^bb0({block_args}):
      {sums}
      triton_xpu.reduce.return {returns} : {values}
    }}){cache} : ({types}) -> {dst}
    tt.return
  }}
}}
""")
    ctx = native.ir.context()
    native.ir.load_dialects(ctx)
    native.xpu.load_dialects(ctx)
    module = native.ir.parse_mlir_module(str(path), ctx)
    pm = native.ir.pass_manager(ctx)
    native.xpu.passes.ttxpuir.add_allocate_xpu_shared_memory(pm)
    pm.run(module, "test_xpu_reduction_scratch")
    return module.get_int_attr("ttg.shared")


@pytest.mark.parametrize("cols,cross_core,loop_cache,operands,expected", [
    (1024, False, None, 1, 64 * 16 * 4),
    (2048, False, True, 1, 64 * 32 * 4),
    (1025, False, True, 1, 64 * 17 * 4),
    (128, True, True, 1, 64 * 128 * 4),
    (128, False, False, 1, 64 * 128 * 4),
    (128, False, True, 2, 64 * 128 * 8),
])
def test_reduction_scratch_bytes(tmp_path, cols, cross_core, loop_cache, operands, expected):
    from triton._C import libtriton

    # The loop index requires one extra cached FP32 value per operand.
    expected += 4 * operands
    assert scratch_bytes(libtriton, tmp_path / "tile.mlir", cols, cross_core=cross_core, loop_cache=loop_cache,
                         operands=operands) == expected
