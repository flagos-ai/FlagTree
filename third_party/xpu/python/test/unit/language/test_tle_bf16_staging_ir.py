import pytest

from triton._C.libtriton import ir, xpu


def convert_tile(tmp_path, variant):
    # The column permutation covers the same addresses in a different order.
    # A descriptor replacement would silently swap each pair of BF16 values.
    align = 2 if variant == "unaligned" else 16
    stride = 2048 if variant == "pitched" else 1024
    cols = "%permuted" if variant == "permuted" else "%cols"
    suffix = {
        "masked": ", %mask",
        "cache": " cacheModifier = cg",
        "evict": " evictionPolicy = evict_last",
    }.get(variant, "")
    space = "#triton_xpu.smem" if variant == "typed_shared" else "#ttg.shared_memory"
    order = "[0, 1]" if variant == "column_major" else "[1, 0]"
    scope = ' {xpu.mem_scope = "smem"}' if variant == "cluster_shared" else ""
    alloc = f"%tile = ttg.local_alloc{scope} : () -> !ttg.memdesc<4x1024xbf16, #shared, #lm, mutable>"
    if variant == "immutable":
        alloc = ("%init = arith.constant dense<1.0> : tensor<4x1024xbf16>\n"
                 "    %tile = ttg.local_alloc %init : (tensor<4x1024xbf16>)"
                 " -> !ttg.memdesc<4x1024xbf16, #shared, #lm>")
    path = tmp_path / "tile.ttir"
    path.write_text(f"""
#shared = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = {order}}}>
#lm = {space}
module {{
  tt.func public @tile(%out: !tt.ptr<bf16> {{tt.divisibility = {align} : i32}}) {{
    {alloc}
    %four = arith.constant 4 : i32
    %stride = arith.constant dense<{stride}> : tensor<4x1xi32>
    %pid = tt.get_program_id x : i32
    %origin = arith.muli %pid, %four : i32
    %tile_row = tt.splat %origin : i32 -> tensor<4x1xi32>
    %i = tt.make_range {{end = 4 : i32, start = 0 : i32}} : tensor<4xi32>
    %row = tt.expand_dims %i {{axis = 1 : i32}} : tensor<4xi32> -> tensor<4x1xi32>
    %rows = arith.addi %tile_row, %row : tensor<4x1xi32>
    %offset = arith.muli %rows, %stride : tensor<4x1xi32>
    %base = tt.splat %out : !tt.ptr<bf16> -> tensor<4x1x!tt.ptr<bf16>>
    %start = tt.addptr %base, %offset : tensor<4x1x!tt.ptr<bf16>>, tensor<4x1xi32>
    %ptrs = tt.broadcast %start : tensor<4x1x!tt.ptr<bf16>> -> tensor<4x1024x!tt.ptr<bf16>>
    %j = tt.make_range {{end = 1024 : i32, start = 0 : i32}} : tensor<1024xi32>
    %col = tt.expand_dims %j {{axis = 0 : i32}} : tensor<1024xi32> -> tensor<1x1024xi32>
    %cols = tt.broadcast %col : tensor<1x1024xi32> -> tensor<4x1024xi32>
    %ones = arith.constant dense<1> : tensor<4x1024xi32>
    %permuted = arith.xori %cols, %ones : tensor<4x1024xi32>
    %addresses = tt.addptr %ptrs, {cols} : tensor<4x1024x!tt.ptr<bf16>>, tensor<4x1024xi32>
    %mask = arith.cmpi sgt, %cols, %ones : tensor<4x1024xi32>
    %values = tt.load %addresses{suffix} : tensor<4x1024x!tt.ptr<bf16>>
    tt.store %addresses, %values{suffix} : tensor<4x1024x!tt.ptr<bf16>>
    tt.return
  }}
}}
""")
    ctx = ir.context()
    ir.load_dialects(ctx)
    xpu.load_dialects(ctx)
    module = ir.parse_mlir_module(str(path), ctx)
    pm = ir.pass_manager(ctx)
    xpu.passes.ttxpuir.add_convert_triton_to_tritonxpu_pass(pm, 3, 512, 64, isTLE=True)
    pm.run(module, "test_tle_bf16_staging")
    names = []
    module.walk(lambda op: names.append(op.get_name()))
    assert "tt.load" in names and "tt.store" in names
    return names


@pytest.mark.parametrize("variant", [
    "dense",
    "permuted",
    "pitched",
    "unaligned",
    "masked",
    "cache",
    "evict",
    "immutable",
    "column_major",
    "cluster_shared",
    "typed_shared",
])
def test_descriptor_staging_scope(tmp_path, variant):
    output = convert_tile(tmp_path, variant)
    for op in ("triton_xpu.tle_copy_g2l", "triton_xpu.tle_copy_l2g"):
        assert output.count(op) == int(variant == "dense")
