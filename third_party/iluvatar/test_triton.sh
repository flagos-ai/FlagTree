#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLAGTREE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${SCRIPT_DIR}"
DATE=`date +%Y%m%d%H%M%S`
LOG_DIR="logs/${DATE}"
mkdir -p ${LOG_DIR}
export TRITON_CACHE_DIR=".triton/${DATE}"

TIMEOUT=7200
EXIT_STATUS=0
check_status()
{
    if ((${PIPESTATUS[0]} != 0)); then
        EXIT_STATUS=1
    fi
}
iluvatar_tle_enabled()
{
    case "${FLAGTREE_ILUVATAR_TLE:-}" in
        1|ON|on|true|TRUE) return 0 ;;
        *) return 1 ;;
    esac
}
device_count()
{
    ixsmi -L 2>/dev/null | grep -c "^GPU"
}
log_banner()
{
    echo "==================== $1 ====================" >> "${LOG_DIR}/$2.log"
}
run_distributed_test()
{
    local name=$1
    shift
    "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"
    if ((${PIPESTATUS[0]} != 0)); then
        EXIT_STATUS=1
        log_banner "1 failed" "${name}"
    else
        log_banner "1 passed" "${name}"
    fi
}
export CUDA_VISIBLE_DEVICES=0

for pkg in pytest hypothesis absl-py scipy lit pytest-forked expecttest llnl-hatchet jinja2; do
    pip3 show "$pkg" >/dev/null 2>&1 || pip3 install "$pkg" 'numpy>=1.26,<2'
done
FC_DIR=$(python3 -c 'import os, triton; print(os.path.dirname(triton.__file__))' 2>/dev/null || true)
if [[ -x "${FC_DIR}/FileCheck" ]] && "${FC_DIR}/FileCheck" --version >/dev/null 2>&1; then
    export PATH="${FC_DIR}:${PATH}"
else
    echo "WARNING: usable FileCheck not found in triton package (${FC_DIR:-<import failed>}/FileCheck)" >&2
fi

# Preload libgomp.so on arm to prevent TLS allocation errors: "ImportError: /lib64/libgomp.so.1: cannot allocate memory in static TLS block"
if [[ "$(uname -m)" == "aarch64" ]]; then
    libgomp_path=$(find /usr/lib /usr/lib64 /lib /lib64 -type f -name 'libgomp.so*' 2>/dev/null | head -n 1)
    if [[ -n "$libgomp_path" ]]; then
        export LD_PRELOAD="$libgomp_path${LD_PRELOAD:+:$LD_PRELOAD}"
    fi
fi

UMD_CUDAMODULELOADING=0 TRITON_ILU_ASM_ALL_ARCH=1 timeout ${TIMEOUT} pytest -v python/test/unit/language/test_core.py -o junit_suite_name="test_core" --junitxml=${LOG_DIR}_xml/___test_core_mr.xml 2>&1 | tee ${LOG_DIR}/test_core.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_annotations.py -o junit_suite_name="test_annotations" --junitxml=${LOG_DIR}_xml/___test_annotations.xml 2>&1 | tee ${LOG_DIR}/test_annotations.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_block_pointer.py -o junit_suite_name="test_block_pointer" --junitxml=${LOG_DIR}_xml/___test_block_pointer.xml 2>&1 | tee ${LOG_DIR}/test_block_pointer.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_compile_errors.py -o junit_suite_name="test_compile_errors" --junitxml=${LOG_DIR}_xml/___test_compile_errors.xml 2>&1 | tee ${LOG_DIR}/test_compile_errors.log; check_status
# timeout ${TIMEOUT} pytest -v python/test/unit/language/test_compile_only.py -o junit_suite_name="test_compile_only" --junitxml=${LOG_DIR}_xml/___test_compile_only.xml 2>&1 | tee ${LOG_DIR}/test_compile_only.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_conversions.py -o junit_suite_name="test_conversions" --junitxml=${LOG_DIR}_xml/___test_conversions.xml 2>&1 | tee ${LOG_DIR}/test_conversions.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_decorator.py -o junit_suite_name="test_decorator" --junitxml=${LOG_DIR}_xml/___test_decorator.xml 2>&1 | tee ${LOG_DIR}/test_decorator.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_frontend.py -o junit_suite_name="test_frontend" --junitxml=${LOG_DIR}_xml/___test_frontend.xml 2>&1 | tee ${LOG_DIR}/test_frontend.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_libdevice.py -o junit_suite_name="test_libdevice" --junitxml=${LOG_DIR}_xml/___test_libdevice.xml 2>&1 | tee ${LOG_DIR}/test_libdevice.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_iluvatar_math_fp16_bf16.py -o junit_suite_name="test_iluvatar_math_fp16_bf16" --junitxml=${LOG_DIR}_xml/___test_iluvatar_math_fp16_bf16.xml 2>&1 | tee ${LOG_DIR}/test_iluvatar_math_fp16_bf16.log; check_status
TRITON_ILU_ASM_ALL_ARCH=1 timeout ${TIMEOUT} pytest -v python/test/unit/language/test_iluvatar_packed_half_elementwise.py -o junit_suite_name="test_iluvatar_packed_half_elementwise" --junitxml=${LOG_DIR}_xml/___test_iluvatar_packed_half_elementwise.xml 2>&1 | tee ${LOG_DIR}/test_iluvatar_packed_half_elementwise.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_iluvatar_int8_upcast_dot_pipeline.py -o junit_suite_name="test_iluvatar_int8_upcast_dot_pipeline" --junitxml=${LOG_DIR}_xml/___test_iluvatar_int8_upcast_dot_pipeline.xml 2>&1 | tee ${LOG_DIR}/test_iluvatar_int8_upcast_dot_pipeline.log; check_status
# timeout ${TIMEOUT} pytest -v python/test/unit/language/test_line_info.py -o junit_suite_name="test_line_info" --junitxml=${LOG_DIR}_xml/___test_line_info.xml 2>&1 | tee ${LOG_DIR}/test_line_info.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_matmul.py -o junit_suite_name="test_matmul" --junitxml=${LOG_DIR}_xml/___test_matmul.xml 2>&1 | tee ${LOG_DIR}/test_matmul.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_mxfp.py -o junit_suite_name="test_mxfp" --junitxml=${LOG_DIR}_xml/___test_mxfp.xml 2>&1 | tee ${LOG_DIR}/test_mxfp.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_pipeliner.py -o junit_suite_name="test_pipeliner.py" --junitxml=${LOG_DIR}_xml/___test_pipeliner.xml 2>&1 | tee ${LOG_DIR}/test_pipeliner.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_random.py -o junit_suite_name="test_random" --junitxml=${LOG_DIR}_xml/___test_random.xml 2>&1 | tee ${LOG_DIR}/test_random.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_reproducer.py -o junit_suite_name="test_reproducer" --junitxml=${LOG_DIR}_xml/___test_reproducer.xml 2>&1 | tee ${LOG_DIR}/test_reproducer.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_standard.py -o junit_suite_name="test_standard" --junitxml=${LOG_DIR}_xml/___test_standard.xml 2>&1 | tee ${LOG_DIR}/test_standard.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_subprocess.py -o junit_suite_name="test_subprocess" --junitxml=${LOG_DIR}_xml/___test_subprocess.xml 2>&1 | tee ${LOG_DIR}/test_subprocess.log; check_status
UMD_CUDAMODULELOADING=0 timeout ${TIMEOUT} pytest -v python/test/unit/language/test_tensor_descriptor.py -o junit_suite_name="test_tensor_descriptor" --junitxml=${LOG_DIR}_xml/___test_tensor_descriptor.xml 2>&1 | tee ${LOG_DIR}/test_tensor_descriptor.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_tuple.py -o junit_suite_name="test_tuple" --junitxml=${LOG_DIR}_xml/___test_tuple.xml 2>&1 | tee ${LOG_DIR}/test_tuple.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/language/test_warp_specialization.py -o junit_suite_name="test_warp_specialization" --junitxml=${LOG_DIR}_xml/___test_warp_specialization.xml 2>&1 | tee ${LOG_DIR}/test_warp_specialization.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/operators/test_blocksparse.py -o junit_suite_name="test_blocksparse" --junitxml=${LOG_DIR}_xml/___test_blocksparse.xml 2>&1 | tee ${LOG_DIR}/test_blocksparse.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/operators/test_cross_entropy.py -o junit_suite_name="test_cross_entropy" --junitxml=${LOG_DIR}_xml/___test_cross_entropy.xml 2>&1 | tee ${LOG_DIR}/test_cross_entropy.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/operators/test_dot_trans.py -o junit_suite_name="test_dot_trans" --junitxml=${LOG_DIR}_xml/___test_dot_trans.xml 2>&1 | tee ${LOG_DIR}/test_dot_trans.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/operators/test_extf_f32_dot_sme.py -o junit_suite_name="test_extf_f32_dot_sme" --junitxml=${LOG_DIR}_xml/___test_extf_f32_dot_sme.xml 2>&1 | tee ${LOG_DIR}/test_extf_f32_dot_sme.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/operators/test_flash_attention.py -o junit_suite_name="test_flash_attention" --junitxml=${LOG_DIR}_xml/___test_flash_attention.xml 2>&1 | tee ${LOG_DIR}/test_flash_attention.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/operators/test_flash_attention_forward.py -o junit_suite_name="test_flash_attention_forward" --junitxml=${LOG_DIR}_xml/___test_flash_attention_forward.xml 2>&1 | tee ${LOG_DIR}/test_flash_attention_forward.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/operators/test_inductor.py -o junit_suite_name="test_inductor" --junitxml=${LOG_DIR}_xml/___test_inductor.xml 2>&1 | tee ${LOG_DIR}/test_inductor.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/operators/test_matmul.py -o junit_suite_name="test_matmul" --junitxml=${LOG_DIR}_xml/___test_matmul.xml 2>&1 | tee ${LOG_DIR}/test_matmul.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/operators/test_triton_gluon_fp8.py -o junit_suite_name="test_triton_gluon_fp8" --junitxml=${LOG_DIR}_xml/___test_triton_gluon_fp8.xml 2>&1 | tee ${LOG_DIR}/test_triton_gluon_fp8.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/operators/test_sme.py -o junit_suite_name="test_sme" --junitxml=${LOG_DIR}_xml/___test_sme.xml 2>&1 | tee ${LOG_DIR}/test_sme.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_autotuner.py -o junit_suite_name="test_autotuner" --junitxml=${LOG_DIR}_xml/___test_autotuner.xml 2>&1 | tee ${LOG_DIR}/test_autotuner.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_bindings.py -o junit_suite_name="test_bindings" --junitxml=${LOG_DIR}_xml/___test_bindings.xml 2>&1 | tee ${LOG_DIR}/test_bindings.log; check_status
# timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_blaslt.py -o junit_suite_name="test_blaslt" --junitxml=${LOG_DIR}_xml/___test_blaslt.xml 2>&1 | tee ${LOG_DIR}/test_blaslt.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_build.py -o junit_suite_name="test_build" --junitxml=${LOG_DIR}_xml/___test_build.xml 2>&1 | tee ${LOG_DIR}/test_build.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_cache.py -o junit_suite_name="test_cache" --junitxml=${LOG_DIR}_xml/___test_cache.xml 2>&1 | tee ${LOG_DIR}/test_cache.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_compilation_listener.py -o junit_suite_name="test_compilation_listener" --junitxml=${LOG_DIR}_xml/___test_compilation_listener.xml 2>&1 | tee ${LOG_DIR}/test_compilation_listener.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_driver.py -o junit_suite_name="test_driver" --junitxml=${LOG_DIR}_xml/___test_driver.xml 2>&1 | tee ${LOG_DIR}/test_driver.log; check_status
USE_FLAGCX=0 timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_launch.py -o junit_suite_name="test_launch" --junitxml=${LOG_DIR}_xml/___test_launch.xml 2>&1 | tee ${LOG_DIR}/test_launch.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_specialize.py -o junit_suite_name="test_specialize" --junitxml=${LOG_DIR}_xml/___test_specialize.xml 2>&1 | tee ${LOG_DIR}/test_specialize.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_subproc.py -o junit_suite_name="test_subproc" --junitxml=${LOG_DIR}_xml/___test_subproc.xml 2>&1 | tee ${LOG_DIR}/test_subproc.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/runtime/test_iluvatar_loop_unroll_warning.py -o junit_suite_name="test_iluvatar_loop_unroll_warning" --junitxml=${LOG_DIR}_xml/___test_iluvatar_loop_unroll_warning.xml 2>&1 | tee ${LOG_DIR}/test_iluvatar_loop_unroll_warning.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/instrumentation/test_gpuhello.py -o junit_suite_name="test_gpuhello" --junitxml=${LOG_DIR}_xml/___test_gpuhello.xml 2>&1 | tee ${LOG_DIR}/test_gpuhello.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/tools/test_aot.py -o junit_suite_name="test_aot" --junitxml=${LOG_DIR}_xml/___test_aot.xml 2>&1 | tee ${LOG_DIR}/test_aot.log; check_status
# timeout ${TIMEOUT} pytest -v python/test/unit/tools/test_disasm.py -o junit_suite_name="test_disasm" --junitxml=${LOG_DIR}_xml/___test_disasm.xml 2>&1 | tee ${LOG_DIR}/test_disasm.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/tools/test_irsource.py -o junit_suite_name="test_irsource" --junitxml=${LOG_DIR}_xml/___test_irsource.xml 2>&1 | tee ${LOG_DIR}/test_irsource.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/tools/test_linear_layout.py -o junit_suite_name="test_linear_layout" --junitxml=${LOG_DIR}_xml/___test_linear_layout.xml 2>&1 | tee ${LOG_DIR}/test_linear_layout.log; check_status
# timeout ${TIMEOUT} pytest -v python/test/unit/tools/test_triton_to_gluon.py -o junit_suite_name="test_triton_to_gluon" --junitxml=${LOG_DIR}_xml/___test_triton_to_gluon.xml 2>&1 | tee ${LOG_DIR}/test_triton_to_gluon.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/test_debug_dump.py -o junit_suite_name="test_debug_dump" --junitxml=${LOG_DIR}_xml/___test_debug_dump.xml 2>&1 | tee ${LOG_DIR}/test_debug_dump.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/test_debug.py -o junit_suite_name="test_debug" --junitxml=${LOG_DIR}_xml/___test_debug.xml 2>&1 | tee ${LOG_DIR}/test_debug.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/test_debuginfo.py -o junit_suite_name="test_debuginfo" --junitxml=${LOG_DIR}_xml/___test_debuginfo.xml 2>&1 | tee ${LOG_DIR}/test_debuginfo.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/test_filecheck.py -o junit_suite_name="test_filecheck" --junitxml=${LOG_DIR}_xml/___test_filecheck.xml 2>&1 | tee ${LOG_DIR}/test_filecheck.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/test_knobs.py -o junit_suite_name="test_knobs" --junitxml=${LOG_DIR}_xml/___test_knobs.xml 2>&1 | tee ${LOG_DIR}/test_knobs.log; check_status
UMD_CUDAMODULELOADING=0 timeout ${TIMEOUT} pytest -v python/test/unit/test_link.py -o junit_suite_name="test_link" --junitxml=${LOG_DIR}_xml/___test_link.xml 2>&1 | tee ${LOG_DIR}/test_link.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/test_perf_warning.py -o junit_suite_name="test_perf_warning" --junitxml=${LOG_DIR}_xml/___test_perf_warning.xml 2>&1 | tee ${LOG_DIR}/test_perf_warning.log; check_status
timeout ${TIMEOUT} pytest -v python/test/regression/test_cast_matmul.py -o junit_suite_name="test_cast_matmul" --junitxml=${LOG_DIR}_xml/___test_cast_matmul.xml 2>&1 | tee ${LOG_DIR}/test_cast_matmul.log; check_status
timeout ${TIMEOUT} pytest -v python/test/regression/test_functional_regressions.py -o junit_suite_name="test_functional_regressions" --junitxml=${LOG_DIR}_xml/___test_functional_regressions.xml 2>&1 | tee ${LOG_DIR}/test_functional_regressions.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/integrations/vllm/chunk_o/test_chunk_fwd_kernel_o.py -o junit_suite_name="test_chunk_o" --junitxml=${LOG_DIR}_xml/___test_chunk_o.xml 2>&1 | tee ${LOG_DIR}/test_chunk_o.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/integrations/vllm/chunk_h/test_chunk_fwd_kernel_h.py -o junit_suite_name="test_chunk_h" --junitxml=${LOG_DIR}_xml/___test_chunk_h.xml 2>&1 | tee ${LOG_DIR}/test_chunk_h.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/integrations/vllm/wy_fast/test_recompute_w_u.py -o junit_suite_name="test_recompute_w_u" --junitxml=${LOG_DIR}_xml/___test_recompute_w_u.xml 2>&1 | tee ${LOG_DIR}/test_recompute_w_u.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/integrations/fbgemm/test_jagged_flash_attention_bwd_basic_min.py -o junit_suite_name="test_jagged_flash_attention_bwd_basic_min" --junitxml=${LOG_DIR}_xml/___test_jagged_flash_attention_bwd_basic_min.xml 2>&1 | tee ${LOG_DIR}/test_jagged_flash_attention_bwd_basic_min.log; check_status
PUNICA_TEST_LEVEL=quick timeout ${TIMEOUT} pytest -v python/test/unit/integrations/vllm/punica_lora/test_punica_ops.py -o junit_suite_name="test_punica_lora" --junitxml=${LOG_DIR}_xml/___test_punica_lora.xml 2>&1 | tee ${LOG_DIR}/test_punica_lora.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/integrations/sglang/flash_mla/test_flash_mla_ut.py -o junit_suite_name="test_flash_mla" --junitxml=${LOG_DIR}_xml/___test_flash_mla.xml 2>&1 | tee ${LOG_DIR}/test_flash_mla.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/integrations/inductor/test_bucketize_matmul.py -o junit_suite_name="test_bucketize_matmul" --junitxml=${LOG_DIR}_xml/___test_bucketize_matmul.xml 2>&1 | tee ${LOG_DIR}/test_bucketize_matmul.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/integrations/inductor/test_swfw3103_flex_attention_precision.py -o junit_suite_name="test_swfw3103_flex_attention_precision" --junitxml=${LOG_DIR}_xml/___test_swfw3103_flex_attention_precision.xml 2>&1 | tee ${LOG_DIR}/test_swfw3103_flex_attention_precision.log; check_status
timeout ${TIMEOUT} pytest -v python/test/unit/integrations/inductor/test_swfw3436_var_mean_reshape_reduce.py -o junit_suite_name="test_swfw3436_var_mean_reshape_reduce" --junitxml=${LOG_DIR}_xml/___test_swfw3436_var_mean_reshape_reduce.xml 2>&1 | tee ${LOG_DIR}/test_swfw3436_var_mean_reshape_reduce.log; check_status

timeout ${TIMEOUT} pytest -v python/test/gluon/test_gluon_core.py -o junit_suite_name="test_gluon_core" --junitxml=${LOG_DIR}_xml/___test_gluon_core.xml 2>&1 | tee ${LOG_DIR}/test_gluon_core.log; check_status
timeout ${TIMEOUT} pytest -v python/test/gluon/test_lowerings.py -o junit_suite_name="test_gluon_lowerings" --junitxml=${LOG_DIR}_xml/___test_gluon_lowerings.xml 2>&1 | tee ${LOG_DIR}/test_gluon_lowerings.log; check_status
timeout ${TIMEOUT} pytest -v python/test/gluon/test_frontend.py -o junit_suite_name="test_gluon_frontend" --junitxml=${LOG_DIR}_xml/___test_gluon_frontend.xml 2>&1 | tee ${LOG_DIR}/test_gluon_frontend.log; check_status

if iluvatar_tle_enabled; then
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/integration/test_tle_local_store.py -o junit_suite_name="test_tle_local_store" --junitxml=${LOG_DIR}_xml/___test_tle_local_store.xml 2>&1 | tee ${LOG_DIR}/test_tle_local_store.log; check_status
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/unit/test_tle_gpu_local_ptr.py -o junit_suite_name="test_tle_gpu_local_ptr" --junitxml=${LOG_DIR}_xml/___test_tle_gpu_local_ptr.xml 2>&1 | tee ${LOG_DIR}/test_tle_gpu_local_ptr.log; check_status
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/unit/test_extract_tile_static_index.py -o junit_suite_name="test_extract_tile_static_index" --junitxml=${LOG_DIR}_xml/___test_extract_tile_static_index.xml 2>&1 | tee ${LOG_DIR}/test_extract_tile_static_index.log; check_status
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/unit/test_extract_tile_dynamic_index.py -o junit_suite_name="test_extract_tile_dynamic_index" --junitxml=${LOG_DIR}_xml/___test_extract_tile_dynamic_index.xml 2>&1 | tee ${LOG_DIR}/test_extract_tile_dynamic_index.log; check_status
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/unit/test_insert_tile_static_index.py -o junit_suite_name="test_insert_tile_static_index" --junitxml=${LOG_DIR}_xml/___test_insert_tile_static_index.xml 2>&1 | tee ${LOG_DIR}/test_insert_tile_static_index.log; check_status
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/unit/test_insert_tile_dynamic_index.py -o junit_suite_name="test_insert_tile_dynamic_index" --junitxml=${LOG_DIR}_xml/___test_insert_tile_dynamic_index.xml 2>&1 | tee ${LOG_DIR}/test_insert_tile_dynamic_index.log; check_status
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/unit/test_tle.py -o junit_suite_name="test_tle" --junitxml=${LOG_DIR}_xml/___test_tle.xml 2>&1 | tee ${LOG_DIR}/test_tle.log; check_status
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/unit/test_tle_distributed.py -o junit_suite_name="test_tle_distributed_shared" --junitxml=${LOG_DIR}_xml/___test_tle_distributed_shared.xml 2>&1 | tee ${LOG_DIR}/test_tle_distributed_shared.log; check_status
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/unit/test_tle_raw_cache_key.py --deselect python/test/tle/unit/test_tle_raw_cache_key.py::test_mlir_dialect_cache_key_changes_with_edsl_source -o junit_suite_name="test_tle_raw_cache_key" --junitxml=${LOG_DIR}_xml/___test_tle_raw_cache_key.xml 2>&1 | tee ${LOG_DIR}/test_tle_raw_cache_key.log; check_status
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/unit/test_tle_gpu_slot.py -o junit_suite_name="test_tle_gpu_slot" --junitxml=${LOG_DIR}_xml/___test_tle_gpu_slot.xml 2>&1 | tee ${LOG_DIR}/test_tle_gpu_slot.log; check_status
    timeout ${TIMEOUT} pytest -v ${FLAGTREE_ROOT}/python/test/tle/integration/test_tle_gemm.py -o junit_suite_name="test_tle_gemm" --junitxml=${LOG_DIR}_xml/___test_tle_gemm.xml 2>&1 | tee ${LOG_DIR}/test_tle_gemm.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_gemm.py -o junit_suite_name="test_tle_gemm_sme" --junitxml=${LOG_DIR}_xml/___test_tle_gemm_sme.xml 2>&1 | tee ${LOG_DIR}/test_tle_gemm_sme.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_alloc.py -o junit_suite_name="test_tle_alloc" --junitxml=${LOG_DIR}_xml/___test_tle_alloc.xml 2>&1 | tee ${LOG_DIR}/test_tle_alloc.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_copy.py -o junit_suite_name="test_tle_copy" --junitxml=${LOG_DIR}_xml/___test_tle_copy.xml 2>&1 | tee ${LOG_DIR}/test_tle_copy.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_async_load.py -o junit_suite_name="test_tle_async_load" --junitxml=${LOG_DIR}_xml/___test_tle_async_load.xml 2>&1 | tee ${LOG_DIR}/test_tle_async_load.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_memory_space.py -o junit_suite_name="test_tle_memory_space" --junitxml=${LOG_DIR}_xml/___test_tle_memory_space.xml 2>&1 | tee ${LOG_DIR}/test_tle_memory_space.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_cumsum.py -o junit_suite_name="test_tle_cumsum" --junitxml=${LOG_DIR}_xml/___test_tle_cumsum.xml 2>&1 | tee ${LOG_DIR}/test_tle_cumsum.log; check_status
    ILU_ENABLE_TLE_PIPE_WS=1 timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_warp_specialize.py -o junit_suite_name="test_tle_warp_specialize" --junitxml=${LOG_DIR}_xml/___test_tle_warp_specialize.xml 2>&1 | tee ${LOG_DIR}/test_tle_warp_specialize.log; check_status
    ILU_ENABLE_TLE_PIPE_WS=1 timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_pipe.py -o junit_suite_name="test_tle_pipe" --junitxml=${LOG_DIR}_xml/___test_tle_pipe.xml 2>&1 | tee ${LOG_DIR}/test_tle_pipe.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_get_device_id.py -o junit_suite_name="test_tle_get_device_id" --junitxml=${LOG_DIR}_xml/___test_tle_get_device_id.xml 2>&1 | tee ${LOG_DIR}/test_tle_get_device_id.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_distributed.py -o junit_suite_name="test_tle_distributed_iluvatar" --junitxml=${LOG_DIR}_xml/___test_tle_distributed_iluvatar.xml 2>&1 | tee ${LOG_DIR}/test_tle_distributed_iluvatar.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_n_pes.py -o junit_suite_name="test_tle_n_pes" --junitxml=${LOG_DIR}_xml/___test_tle_n_pes.xml 2>&1 | tee ${LOG_DIR}/test_tle_n_pes.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_distributed_barrier.py -o junit_suite_name="test_tle_distributed_barrier" --junitxml=${LOG_DIR}_xml/___test_tle_distributed_barrier.xml 2>&1 | tee ${LOG_DIR}/test_tle_distributed_barrier.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_remote_pointers.py -o junit_suite_name="test_tle_remote_pointers" --junitxml=${LOG_DIR}_xml/___test_tle_remote_pointers.xml 2>&1 | tee ${LOG_DIR}/test_tle_remote_pointers.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_raw.py -o junit_suite_name="test_tle_raw" --junitxml=${LOG_DIR}_xml/___test_tle_raw.xml 2>&1 | tee ${LOG_DIR}/test_tle_raw.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_raw_deferred_tutorial.py -o junit_suite_name="test_tle_raw_deferred_tutorial" --junitxml=${LOG_DIR}_xml/___test_tle_raw_deferred_tutorial.xml 2>&1 | tee ${LOG_DIR}/test_tle_raw_deferred_tutorial.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_set_layout.py -o junit_suite_name="test_tle_set_layout" --junitxml=${LOG_DIR}_xml/___test_tle_set_layout.xml 2>&1 | tee ${LOG_DIR}/test_tle_set_layout.log; check_status
    timeout ${TIMEOUT} pytest -v ./python/test/unit/tle/test_tle_set_layout_passes.py -o junit_suite_name="test_tle_set_layout_passes" --junitxml=${LOG_DIR}_xml/___test_tle_set_layout_passes.xml 2>&1 | tee ${LOG_DIR}/test_tle_set_layout_passes.log; check_status
    if (( $(device_count) >= 2 )); then
        DIST_ENV="CUDA_VISIBLE_DEVICES=0,1 UMD_CUDAMODULELOADING=0 FLAGCX_MEM_ENABLE=1 NCCL_CUMEM_ENABLE=0 FLAGCX_USE_HETERO_COMM=1"
        run_distributed_test test_tle_get_local_pe \
            env ${DIST_ENV} \
            timeout ${TIMEOUT} torchrun --nproc_per_node=2 --master_port=29531 \
            ${FLAGTREE_ROOT}/python/test/tle/unit/test_tle_get_local_pe.py
        run_distributed_test test_tle_get_device_id_multi_gpu \
            env ${DIST_ENV} \
            timeout ${TIMEOUT} torchrun --nproc_per_node=2 --master_port=29532 \
            ./python/test/unit/tle/test_tle_get_device_id_multi_gpu.py
        run_distributed_test test_tle_n_pes_multi_gpu \
            env ${DIST_ENV} \
            timeout ${TIMEOUT} torchrun --nproc_per_node=2 --master_port=29533 \
            ./python/test/unit/tle/test_tle_n_pes_multi_gpu.py
        run_distributed_test test_tle_distributed_barrier_multi_gpu \
            env ${DIST_ENV} \
            timeout ${TIMEOUT} torchrun --nproc_per_node=2 --master_port=29534 \
            ./python/test/unit/tle/test_tle_distributed_barrier_multi_gpu.py
        run_distributed_test test_tle_remote_pointers_multi_gpu \
            env ${DIST_ENV} \
            timeout ${TIMEOUT} torchrun --nproc_per_node=2 --master_port=29535 \
            ./python/test/unit/tle/test_tle_remote_pointers_multi_gpu.py
        run_distributed_test test_tle_distributed_d2d \
            env ${DIST_ENV} \
            timeout ${TIMEOUT} torchrun --nproc_per_node=2 --master_port=29536 \
            ${FLAGTREE_ROOT}/python/test/tle/unit/test_tle_distributed_d2d.py
    else
        echo "Skip TLE distributed tests: Need at least 2 GPUs."
    fi

    # tle tutorials
    python3 ${FLAGTREE_ROOT}/python/tutorials/tle/raw/cuda/01-vector-add.py
    python3 ./python/tutorials/tle/raw/cuda/02-fused-softmax.py
    python3 ${FLAGTREE_ROOT}/python/tutorials/tle/raw/cuda/03-matrix-multiplication.py
    python3 ${FLAGTREE_ROOT}/python/tutorials/tle/raw/cuda/03-matrix-multiplication-smem.py
    python3 ${FLAGTREE_ROOT}/python/tutorials/tle/raw/cuda/03-matrix-multiplication-smem-defered.py
    python3 ./python/tutorials/tle/01-fft.py --only_unit_test
    python3 ./python/tutorials/tle/02-moe_align_block_size.py
    python3 ./python/tutorials/tle/03-topk.py --only_unit_test
fi

timeout ${TIMEOUT} python3 util_auto_analysis.py ${LOG_DIR}; check_status

# Just for local test. CI will download from http://sw.iluvatar.ai/download/corex/daily_packages/ivcore11/x86_64/latest/.cache/sdk/
for cand in build python/build "${FLAGTREE_ROOT}/build" "${FLAGTREE_ROOT}/python/build"; do
    if [[ -d "$cand" ]]; then
        opt_path=$(find "$cand" -type f -name triton-opt | head -n 1)
        if [[ -n "$opt_path" ]]; then
            dir_path=$(dirname "$(realpath "$opt_path")")
            export PATH="$dir_path:$PATH"
            break
        fi
    fi
done
timeout ${TIMEOUT} lit test/Conversion/iluvatar/ -v; check_status
timeout ${TIMEOUT} lit test/TritonGPU/iluvatar/ -v; check_status
timeout ${TIMEOUT} lit test/Analysis/iluvatar/ -v; check_status
timeout ${TIMEOUT} lit test/Triton/ -v; check_status

DATE_END=`date +%Y%m%d%H%M%S`
echo "Total Times: $DATE ---> $DATE_END"
rm -rf ${TRITON_CACHE_DIR}
exit $EXIT_STATUS
