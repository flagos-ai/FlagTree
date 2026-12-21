import pytest

from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.backends import backends


@pytest.mark.skipif("nvidia" not in backends, reason="requires the NVIDIA backend")
def test_final_layout_cleanup_preserves_real_conversions(tmp_path):
    from triton._C.libtriton import nvidia

    if not hasattr(nvidia.passes, "tle_raw"):
        pytest.skip("requires a TLE-enabled NVIDIA backend")

    backend = backends["nvidia"].compiler(GPUTarget("cuda", 90, 32))
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    source = tmp_path / "layouts.ttgir"
    source.write_text('''
#src = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#dst = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.target" = "cuda:90", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
                   "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @finalize(%arg0: tensor<256xi32, #src>) -> tensor<256xi32, #dst> {
    %same = ttg.convert_layout %arg0 {tle.explicit_encoding.0 = #src} : tensor<256xi32, #src> -> tensor<256xi32, #src>
    %different = ttg.convert_layout %same {tle.explicit_encoding.0 = #dst} : tensor<256xi32, #src> -> tensor<256xi32, #dst>
    tt.return %different : tensor<256xi32, #dst>
  }
}
''')
    module = ir.parse_mlir_module(str(source), context)
    nvidia.passes.ttnvgpuir.fold_identity_layout_conversions(module)

    conversions = []

    def record_conversion(op):
        if op.get_name() == "ttg.convert_layout":
            conversions.append((str(op.get_operand(0).get_type()), str(op.get_result(0).get_type())))

    module.walk(record_conversion)
    assert len(conversions) == 1
    assert conversions[0][0] != conversions[0][1]
