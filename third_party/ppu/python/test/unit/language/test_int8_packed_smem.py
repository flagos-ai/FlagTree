import os
import re
import shutil
import tempfile

import pytest
import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir, passes, ppu
from triton._filecheck import run_filecheck

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None


def _is_ppu_target():
    try:
        return triton.runtime.driver.active.get_current_target().backend == "ppu" or (
            torch.cuda.is_available() and "PPU" in torch.cuda.get_device_name(0).upper())
    except Exception:
        return False


def _ppu_sdk_available():
    return bool(os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME") or shutil.which("ppu-llc"))


def _lower_ttgir_to_llvm(
    ttgir_src: str,
    capability: int = 80,
    *,
    check_odd_base: bool = False,
    check_alloc_offset_mod: tuple[int, int] | None = None,
) -> str:
    ctx = ir.context()
    ir.load_dialects(ctx)
    ppu.load_dialects(ctx)
    with tempfile.NamedTemporaryFile("w", suffix=".mlir", delete=False) as f:
        f.write(ttgir_src)
        path = f.name
    try:
        mod = ir.parse_mlir_module(path, ctx)
        mod.context = ctx
        pm = ir.pass_manager(ctx)
        pm.enable_debug()
        passes.convert.add_scf_to_cf(pm)
        ppu.passes.ttgpuir.add_allocate_shared_memory_ppu(pm, capability)
        if check_odd_base or check_alloc_offset_mod is not None:
            pm.run(mod, "check_shared_base_offset")
            if check_odd_base:
                allocs = [
                    line for line in str(mod).splitlines() if "ttg.local_alloc" in line and "alignment = 1 :" in line
                ]
                assert len(allocs) == 1, str(mod)
                offset = re.search(r"allocation.offset = (\d+)", allocs[0])
                assert offset and int(offset.group(1)) % 2 == 1, allocs[0]
            if check_alloc_offset_mod is not None:
                mod_base, expected_rem = check_alloc_offset_mod
                allocs = [
                    line for line in str(mod).splitlines()
                    if "ttg.local_alloc" in line and "alignment =" in line and "#pad_shared" not in line
                ]
                assert len(allocs) == 1, str(mod)
                offset = re.search(r"allocation.offset = (\d+)", allocs[0])
                assert offset and int(offset.group(1)) % mod_base == expected_rem, allocs[0]
            pm = ir.pass_manager(ctx)
            pm.enable_debug()
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        ppu.passes.ttgpuir.add_to_llvmir(pm, capability)
        ppu.passes.ttppugpuir.add_ppugpu_to_llvm(pm)
        pm.run(mod, "test_int8_packed_smem")
        return str(mod)
    finally:
        os.unlink(path)


def _ptr_block_ir(prefix: str, ptr_arg: str, rows: int, cols: int, dtype: str, layout: str, r_sl: str,
                  c_sl: str) -> str:
    return f"""
    %{prefix}_r = tt.make_range {{start = 0 : i32, end = {rows} : i32}} : tensor<{rows}xi32, {r_sl}>
    %{prefix}_r2 = tt.expand_dims %{prefix}_r {{axis = 1 : i32}} : tensor<{rows}xi32, {r_sl}> -> tensor<{rows}x1xi32, {layout}>
    %{prefix}_s = arith.constant dense<{cols}> : tensor<{rows}x1xi32, {layout}>
    %{prefix}_rm = arith.muli %{prefix}_r2, %{prefix}_s : tensor<{rows}x1xi32, {layout}>
    %{prefix}_rb = tt.broadcast %{prefix}_rm : tensor<{rows}x1xi32, {layout}> -> tensor<{rows}x{cols}xi32, {layout}>
    %{prefix}_c = tt.make_range {{start = 0 : i32, end = {cols} : i32}} : tensor<{cols}xi32, {c_sl}>
    %{prefix}_c2 = tt.expand_dims %{prefix}_c {{axis = 0 : i32}} : tensor<{cols}xi32, {c_sl}> -> tensor<1x{cols}xi32, {layout}>
    %{prefix}_cb = tt.broadcast %{prefix}_c2 : tensor<1x{cols}xi32, {layout}> -> tensor<{rows}x{cols}xi32, {layout}>
    %{prefix}_off = arith.addi %{prefix}_rb, %{prefix}_cb : tensor<{rows}x{cols}xi32, {layout}>
    %{prefix}_spl = tt.splat {ptr_arg} : !tt.ptr<{dtype}> -> tensor<{rows}x{cols}x!tt.ptr<{dtype}>, {layout}>
    %{prefix}_ptr = tt.addptr %{prefix}_spl, %{prefix}_off : tensor<{rows}x{cols}x!tt.ptr<{dtype}>, {layout}>, tensor<{rows}x{cols}xi32, {layout}>
    """


def _odd_base_reservation(enabled):
    if not enabled:
        return "", "", ""
    # Allocation places larger buffers first. The single internal padding
    # byte makes this reservation 2049 bytes, just larger than the i8 tile.
    # A dealloc keeps it live without reading uninitialized data.
    layout = "#pad_shared = #ttg.padded_shared<[1024:+1] {order = [0], shape = [2048]}>"
    memdesc = "!ttg.memdesc<2048xi8, #pad_shared, #ttg.shared_memory, mutable>"
    return layout, f"%pad_buf = ttg.local_alloc : () -> {memdesc}", f"ttg.local_dealloc %pad_buf : {memdesc}"


def _make_store_ttgir(
    lane_start: int,
    op_kind: str,
    vec: int,
    per_phase: int,
    max_phase: int,
    order,
    alignment: int = 16,
    odd_prefix_alloc: bool = False,
    use_reinterpret: bool = False,
    target_cc: int = 80,
) -> str:
    # Build a 32x64 tile with 4 warps where register bits 0..1 span the outer
    # shared-memory dimension (byte stride >= 4) and lane bits
    # [lane_start, lane_start+1] span contiguous bytes along shared order[0].
    if order == [1, 0]:
        # Row-major shared memory (order=[1, 0]): contiguous bytes along dim 1.
        if lane_start == 2:
            # Blocked order=[0, 1] places dim 0 in reg[0..1]=([1,0],[2,0]) and
            # lane[0..1]=([4,0],[8,0]), leaving lane[2..4]=([0,1],[0,2],[0,4])
            # so lane[2..3] map to contiguous column bytes 1 and 2.
            store_enc = "#ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [0, 1]}>"
        else:
            # Blocked order=[1, 0] places dim 1 in lane[0..2]=([0,1],[0,2],[0,4])
            # with reg[0..1]=([1,0],[2,0]) along dim 0, so lane[0..1] map to
            # contiguous column bytes 1 and 2.
            store_enc = "#ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}>"
        load_enc = "#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}>"
    else:
        # Col-major shared memory (order=[0, 1]): contiguous bytes along dim 0.
        if lane_start == 2:
            # Blocked order=[1, 0] places dim 1 in reg[0..1]=([0,1],[0,2]) and
            # lane[0..1]=([0,4],[0,8]), leaving lane[2..4]=([1,0],[2,0],[4,0])
            # so lane[2..3] map to contiguous row bytes 1 and 2.
            store_enc = "#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [1, 0]}>"
        else:
            # Blocked order=[0, 1] places dim 0 in lane[0..2]=([1,0],[2,0],[4,0])
            # with reg[0..1]=([0,1],[0,2]) along dim 1, so lane[0..1] map to
            # contiguous row bytes 1 and 2.
            store_enc = "#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [0, 1]}>"
        load_enc = "#ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [0, 1]}>"

    pad_defs, prefix_ir, keep_pad_ir = _odd_base_reservation(odd_prefix_alloc)

    if use_reinterpret:
        mem_ir = f"""
        %raw = ttg.local_alloc {{alignment = {alignment} : i32}} : () -> !ttg.memdesc<32x128xi8, #shared, #ttg.shared_memory, mutable>
        %sub = ttg.memdesc_subslice %raw[0, 1] : !ttg.memdesc<32x128xi8, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<32x128xi8, #shared, #ttg.shared_memory, mutable>
        %buf = ttg.memdesc_reinterpret %sub : !ttg.memdesc<32x128xi8, #shared, #ttg.shared_memory, mutable> -> !ttg.memdesc<32x64xi8, #shared, #ttg.shared_memory, mutable>
        ttg.local_store %val, %buf : tensor<32x64xi8, #store> -> !ttg.memdesc<32x64xi8, #shared, #ttg.shared_memory, mutable>
        %out = ttg.local_load %buf : !ttg.memdesc<32x64xi8, #shared, #ttg.shared_memory, mutable> -> tensor<32x64xi8, #load>
        """
    elif op_kind == "local_alloc":
        mem_ir = f"""
        %buf = ttg.local_alloc %val {{alignment = {alignment} : i32}} : (tensor<32x64xi8, #store>) -> !ttg.memdesc<32x64xi8, #shared, #ttg.shared_memory>
        %out = ttg.local_load %buf : !ttg.memdesc<32x64xi8, #shared, #ttg.shared_memory> -> tensor<32x64xi8, #load>
        """
    else:
        mem_ir = f"""
        %buf = ttg.local_alloc {{alignment = {alignment} : i32}} : () -> !ttg.memdesc<32x64xi8, #shared, #ttg.shared_memory, mutable>
        ttg.local_store %val, %buf : tensor<32x64xi8, #store> -> !ttg.memdesc<32x64xi8, #shared, #ttg.shared_memory, mutable>
        %out = ttg.local_load %buf : !ttg.memdesc<32x64xi8, #shared, #ttg.shared_memory, mutable> -> tensor<32x64xi8, #load>
        """

    return f"""
    #store = {store_enc}
    #load = {load_enc}
    #sr = #ttg.slice<{{dim = 1, parent = #store}}>
    #sc = #ttg.slice<{{dim = 0, parent = #store}}>
    #lr = #ttg.slice<{{dim = 1, parent = #load}}>
    #lc = #ttg.slice<{{dim = 0, parent = #load}}>
    #shared = #ttg.swizzled_shared<{{vec = {vec}, perPhase = {per_phase}, maxPhase = {max_phase}, order = [{order[0]}, {order[1]}]}}>
    {pad_defs}
    module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:{target_cc}", "ttg.threads-per-warp" = 32 : i32}} {{
      tt.func public @packed_store_only(%x: !tt.ptr<i8>, %y: !tt.ptr<i8>) {{
        {_ptr_block_ir("x", "%x", 32, 64, "i8", "#store", "#sr", "#sc")}
        %val = tt.load %x_ptr : tensor<32x64x!tt.ptr<i8>, #store>
        {prefix_ir}
        {mem_ir}
        {_ptr_block_ir("y", "%y", 32, 64, "i8", "#load", "#lr", "#lc")}
        tt.store %y_ptr, %out : tensor<32x64x!tt.ptr<i8>, #load>
        {keep_pad_ir}
        tt.return
      }}
    }}
    """


def _make_dot_transpose_load_ttgir(
    op_idx: int,
    vec: int,
    per_phase: int,
    max_phase: int,
    subslice_offsets=None,
    alignment: int = 16,
    odd_prefix_alloc: bool = False,
    identity_odd_subslice: bool = False,
    target_cc: int = 80,
) -> str:
    # Populate shared memory using a plain contiguous layout (sizePerThread=[1, 4]
    # along shared order[0]) so the store path NEVER invokes lowerPackedI8SharedStore.
    # Only the target dot operand (op_idx=0 or op_idx=1) performs a transposed load.
    BM, BN, BK = 32, 32, 64
    if op_idx == 0:
        # Operand A [32, 64] stored col-major order=[0, 1] -> transposed load!
        # Plain store along dim 0: sizePerThread=[4, 1], order=[0, 1] (contiguous bytes -> no mat.trans.b8).
        a_store = "#ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [1, 4], order = [0, 1]}>"
        b_store = "#ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [0, 1]}>"
        a_shared = f"#ttg.swizzled_shared<{{vec = {vec}, perPhase = {per_phase}, maxPhase = {max_phase}, order = [0, 1]}}>"
        b_shared = "#ttg.swizzled_shared<{vec = 16, perPhase = 1, maxPhase = 4, order = [0, 1]}>"
    else:
        # Operand B [64, 32] stored row-major order=[1, 0] -> transposed load!
        # Plain store along dim 1: sizePerThread=[1, 4], order=[1, 0] (contiguous bytes -> no mat.trans.b8).
        a_store = "#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}>"
        b_store = "#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>"
        a_shared = "#ttg.swizzled_shared<{vec = 16, perPhase = 1, maxPhase = 4, order = [1, 0]}>"
        b_shared = f"#ttg.swizzled_shared<{{vec = {vec}, perPhase = {per_phase}, maxPhase = {max_phase}, order = [1, 0]}}>"

    if op_idx == 0:
        target_rows, target_cols = BM, BK
        alloc_rows, alloc_cols = (BM * 2 if subslice_offsets and subslice_offsets[0] else BM,
                                  BK * 2 if subslice_offsets and subslice_offsets[1] else BK)
    else:
        target_rows, target_cols = BK, BN
        alloc_rows, alloc_cols = (BK * 2 if subslice_offsets and subslice_offsets[0] else BK,
                                  BN * 2 if subslice_offsets and subslice_offsets[1] else BN)

    pad_defs, prefix_ir, keep_pad_ir = _odd_base_reservation(odd_prefix_alloc)

    if op_idx == 0:
        a_alloc_shape = f"{alloc_rows}x{alloc_cols}"
        a_mem_ty = f"!ttg.memdesc<{a_alloc_shape}xi8, #shared_a, #ttg.shared_memory>"
        if subslice_offsets is not None:
            r_off, c_off = subslice_offsets
            a_view_ty = f"!ttg.memdesc<{BM}x{BK}xi8, #shared_a, #ttg.shared_memory, {a_alloc_shape}>"
            a_sub = f"%a_view0 = ttg.memdesc_subslice %a_buf[{r_off}, {c_off}] : {a_mem_ty} -> {a_view_ty}"
            if identity_odd_subslice:
                a_sub += f"\n%a_view = ttg.memdesc_subslice %a_view0[1, 0] : {a_view_ty} -> {a_view_ty}"
            else:
                a_sub += f"\n%a_view = ttg.memdesc_subslice %a_view0[0, 0] : {a_view_ty} -> {a_view_ty}"
            a_load_src = "%a_view"
            a_load_ty = a_view_ty
        else:
            a_sub = ""
            a_load_src = "%a_buf"
            a_load_ty = a_mem_ty
        a_ir = f"""
        {_ptr_block_ir("ap", "%a_ptr", alloc_rows, alloc_cols, "i8", "#a_store", "#ar", "#ac")}
        %a_val = tt.load %ap_ptr : tensor<{alloc_rows}x{alloc_cols}x!tt.ptr<i8>, #a_store>
        %a_buf = ttg.local_alloc %a_val {{alignment = {alignment} : i32}} : (tensor<{alloc_rows}x{alloc_cols}xi8, #a_store>) -> {a_mem_ty}
        {a_sub}
        %a_op = ttg.local_load {a_load_src} : {a_load_ty} -> tensor<{BM}x{BK}xi8, #a_dot>
        """
        b_ir = f"""
        {_ptr_block_ir("bp", "%b_ptr", BK, BN, "i8", "#b_store", "#br", "#bc")}
        %b_val = tt.load %bp_ptr : tensor<{BK}x{BN}x!tt.ptr<i8>, #b_store>
        %b_buf = ttg.local_alloc %b_val : (tensor<{BK}x{BN}xi8, #b_store>) -> !ttg.memdesc<{BK}x{BN}xi8, #shared_b, #ttg.shared_memory>
        %b_op = ttg.local_load %b_buf : !ttg.memdesc<{BK}x{BN}xi8, #shared_b, #ttg.shared_memory> -> tensor<{BK}x{BN}xi8, #b_dot>
        """
    else:
        b_alloc_shape = f"{alloc_rows}x{alloc_cols}"
        b_mem_ty = f"!ttg.memdesc<{b_alloc_shape}xi8, #shared_b, #ttg.shared_memory>"
        if subslice_offsets is not None:
            r_off, c_off = subslice_offsets
            b_view_ty = f"!ttg.memdesc<{BK}x{BN}xi8, #shared_b, #ttg.shared_memory, {b_alloc_shape}>"
            b_sub = f"%b_view0 = ttg.memdesc_subslice %b_buf[{r_off}, {c_off}] : {b_mem_ty} -> {b_view_ty}"
            if identity_odd_subslice:
                b_sub += f"\n%b_view = ttg.memdesc_subslice %b_view0[0, 1] : {b_view_ty} -> {b_view_ty}"
            else:
                b_sub += f"\n%b_view = ttg.memdesc_subslice %b_view0[0, 0] : {b_view_ty} -> {b_view_ty}"
            b_load_src = "%b_view"
            b_load_ty = b_view_ty
        else:
            b_sub = ""
            b_load_src = "%b_buf"
            b_load_ty = b_mem_ty
        a_ir = f"""
        {_ptr_block_ir("ap", "%a_ptr", BM, BK, "i8", "#a_store", "#ar", "#ac")}
        %a_val = tt.load %ap_ptr : tensor<{BM}x{BK}x!tt.ptr<i8>, #a_store>
        %a_buf = ttg.local_alloc %a_val : (tensor<{BM}x{BK}xi8, #a_store>) -> !ttg.memdesc<{BM}x{BK}xi8, #shared_a, #ttg.shared_memory>
        %a_op = ttg.local_load %a_buf : !ttg.memdesc<{BM}x{BK}xi8, #shared_a, #ttg.shared_memory> -> tensor<{BM}x{BK}xi8, #a_dot>
        """
        b_ir = f"""
        {_ptr_block_ir("bp", "%b_ptr", alloc_rows, alloc_cols, "i8", "#b_store", "#br", "#bc")}
        %b_val = tt.load %bp_ptr : tensor<{alloc_rows}x{alloc_cols}x!tt.ptr<i8>, #b_store>
        %b_buf = ttg.local_alloc %b_val {{alignment = {alignment} : i32}} : (tensor<{alloc_rows}x{alloc_cols}xi8, #b_store>) -> {b_mem_ty}
        {b_sub}
        %b_op = ttg.local_load {b_load_src} : {b_load_ty} -> tensor<{BK}x{BN}xi8, #b_dot>
        """

    return f"""
    #a_store = {a_store}
    #b_store = {b_store}
    #c_store = #ttg.blocked<{{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}}>
    #ar = #ttg.slice<{{dim = 1, parent = #a_store}}>
    #ac = #ttg.slice<{{dim = 0, parent = #a_store}}>
    #br = #ttg.slice<{{dim = 1, parent = #b_store}}>
    #bc = #ttg.slice<{{dim = 0, parent = #b_store}}>
    #cr = #ttg.slice<{{dim = 1, parent = #c_store}}>
    #cc = #ttg.slice<{{dim = 0, parent = #c_store}}>
    #shared_a = {a_shared}
    #shared_b = {b_shared}
    #mma = #ttg.ppu_mma<{{versionMajor = 1, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 16], vecSize = 1}}>
    #a_dot = #ttg.dot_op<{{opIdx = 0, parent = #mma, kWidth = 4}}>
    #b_dot = #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 4}}>
    {pad_defs}
    module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:{target_cc}", "ttg.threads-per-warp" = 32 : i32}} {{
      tt.func public @dot_transpose_load(%a_ptr: !tt.ptr<i8>, %b_ptr: !tt.ptr<i8>, %c_ptr: !tt.ptr<i32>) {{
        {prefix_ir}
        {a_ir}
        {b_ir}
        %zero = arith.constant dense<0> : tensor<{BM}x{BN}xi32, #mma>
        %acc = tt.dot %a_op, %b_op, %zero : tensor<{BM}x{BK}xi8, #a_dot> * tensor<{BK}x{BN}xi8, #b_dot> -> tensor<{BM}x{BN}xi32, #mma>
        %res = ttg.convert_layout %acc : tensor<{BM}x{BN}xi32, #mma> -> tensor<{BM}x{BN}xi32, #c_store>
        {_ptr_block_ir("cp", "%c_ptr", BM, BN, "i32", "#c_store", "#cr", "#cc")}
        tt.store %cp_ptr, %res : tensor<{BM}x{BN}x!tt.ptr<i32>, #c_store>
        {keep_pad_ir}
        tt.return
      }}
    }}
    """


# ============================================================================
# Part 1: TTGIR -> LLVM IR FileCheck tests (no GPU / ppu-llc required)
# ============================================================================


@pytest.mark.parametrize("op_kind", ["local_alloc", "local_store"])
@pytest.mark.parametrize("lane_start", [2, 0])
@pytest.mark.parametrize("vec,per_phase,max_phase,order", [
    (16, 1, 4, [1, 0]),
    (4, 2, 4, [1, 0]),
    (16, 1, 4, [0, 1]),
])
def test_ir_packed_i8_shared_store(op_kind, lane_start, vec, per_phase, max_phase, order):
    ttgir = _make_store_ttgir(lane_start, op_kind, vec, per_phase, max_phase, order)
    llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=80)
    shfl_check = "CHECK: nvvm.shfl.sync idx" if lane_start == 0 else "CHECK-NOT: nvvm.shfl.sync idx"
    checks = f"""
    CHECK: llvm.func @__flagtree_ppu_intrinsic__mat.trans.b8(i32) -> i32
    CHECK-LABEL: llvm.func @packed_store_only
    {shfl_check}
    CHECK: llvm.call @__flagtree_ppu_intrinsic__mat.trans.b8
    CHECK: llvm.store {{{{.*}}}} {{alignment = 4 : i64}} : i32, !llvm.ptr<3>
    CHECK-NOT: llvm.store {{{{.*}}}} : i8, !llvm.ptr<3>
    """
    run_filecheck("test_ir_packed_i8_shared_store", llvm_ir, checks)


@pytest.mark.parametrize("op_idx", [0, 1])
@pytest.mark.parametrize("vec,per_phase,max_phase", [(16, 1, 4), (8, 1, 4), (4, 1, 4), (1, 1, 1)])
@pytest.mark.parametrize("subslice_offsets", [None, (0, 32), (32, 0)])
def test_ir_packed_i8_transpose_load(op_idx, vec, per_phase, max_phase, subslice_offsets):
    # Skip offsets that aren't valid power-of-two multiples of the tile dim.
    if op_idx == 0 and subslice_offsets == (0, 32):
        subslice_offsets = (0, 64)
    if op_idx == 1 and subslice_offsets == (32, 0):
        subslice_offsets = (64, 0)
    ttgir = _make_dot_transpose_load_ttgir(op_idx, vec, per_phase, max_phase, subslice_offsets)
    llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=80)
    checks = """
    CHECK: llvm.func @__flagtree_ppu_intrinsic__mat.trans.b8(i32) -> i32
    CHECK-LABEL: llvm.func @dot_transpose_load
    CHECK: llvm.load {{.*}} {alignment = 4 : i64} : !llvm.ptr<3> -> i32
    CHECK: llvm.call @__flagtree_ppu_intrinsic__mat.trans.b8
    CHECK-NOT: ppu.ldmatrix.sync.aligned.m16n16.x1.trans.b8
    CHECK-NOT: llvm.load {{.*}} : !llvm.ptr<3> -> i8
    """
    run_filecheck("test_ir_packed_i8_transpose_load", llvm_ir, checks)


@pytest.mark.parametrize("reason", [
    "cc89_store",
    "cc89_load",
    "unaligned_store",
    "unaligned_load",
    "identity_odd_subslice_load",
    "reinterpret_store",
    "non4b_swizzle_store",
    "non4b_swizzle_load",
])
def test_ir_packed_i8_fallbacks(reason):
    if reason == "cc89_store":
        ttgir = _make_store_ttgir(2, "local_store", 16, 1, 4, [1, 0], target_cc=89)
        llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=89)
    elif reason == "cc89_load":
        ttgir = _make_dot_transpose_load_ttgir(1, 16, 1, 4, subslice_offsets=(0, 32), target_cc=89)
        llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=89)
    elif reason == "unaligned_store":
        ttgir = _make_store_ttgir(2, "local_store", 16, 1, 4, [1, 0], alignment=1, odd_prefix_alloc=True)
        llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=80, check_odd_base=True)
    elif reason == "unaligned_load":
        ttgir = _make_dot_transpose_load_ttgir(1, 16, 1, 4, alignment=1, odd_prefix_alloc=True)
        llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=80, check_odd_base=True)
    elif reason == "identity_odd_subslice_load":
        ttgir = _make_dot_transpose_load_ttgir(1, 16, 1, 4, subslice_offsets=(0, 32), identity_odd_subslice=True)
        llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=80)
    elif reason == "reinterpret_store":
        ttgir = _make_store_ttgir(2, "local_store", 16, 1, 4, [1, 0], use_reinterpret=True)
        llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=80)
    elif reason == "non4b_swizzle_store":
        ttgir = _make_store_ttgir(2, "local_store", 1, 1, 4, [1, 0])
        llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=80)
    else:
        ttgir = _make_dot_transpose_load_ttgir(1, 1, 1, 4, subslice_offsets=(0, 32))
        llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=80)
    assert "__flagtree_ppu_intrinsic__mat.trans.b8" not in llvm_ir
    if reason == "unaligned_load":
        assert "ppu.ldmatrix.sync.aligned.m16n16.x1.trans.b8" not in llvm_ir


# ============================================================================
# Part 2: PPU hardware bit-exact tests (Store and Load verified separately!)
# ============================================================================


def _all_byte_pattern_i8(shape, device):
    n = 1
    for d in shape:
        n *= d
    # Embed every 8-bit value [-128..127] plus pseudorandom coverage.
    g = torch.Generator().manual_seed(1782)
    vals = torch.randint(-128, 128, (n, ), dtype=torch.int8, generator=g)
    if n >= 256:
        vals[:256] = torch.arange(-128, 128, dtype=torch.int8)
    return vals.reshape(shape).to(device)


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
@pytest.mark.parametrize("op_kind", ["local_alloc", "local_store"])
@pytest.mark.parametrize("lane_start", [2, 0])
@pytest.mark.parametrize("vec,per_phase,max_phase,order", [
    (16, 1, 4, [1, 0]),
    (4, 2, 4, [1, 0]),
    (16, 1, 4, [0, 1]),
])
def test_hw_packed_store_only_bit_exact(tmp_path, op_kind, lane_start, vec, per_phase, max_phase, order):
    # Store uses lowerPackedI8SharedStore; load uses plain contiguous blocked
    # local_load (never invokes lowerPackedI8Transpose), preventing cancelling bugs.
    ttgir = _make_store_ttgir(lane_start, op_kind, vec, per_phase, max_phase, order)
    path = tmp_path / "store_only.ttgir"
    path.write_text(ttgir)
    src = _all_byte_pattern_i8((32, 64), "cuda")
    dst = torch.empty_like(src)
    kernel = triton.compile(str(path))
    kernel[(1, 1, 1)](src, dst)
    torch.cuda.synchronize()
    llir = kernel.asm["llir"]
    assert "mat.trans.b8" in llir
    assert not re.search(r"store i8 .*, ptr addrspace\(3\)", llir)
    assert torch.equal(src.cpu(), dst.cpu())


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
@pytest.mark.parametrize("op_idx", [0, 1])
@pytest.mark.parametrize("vec,per_phase,max_phase", [(16, 1, 4), (4, 1, 4), (1, 1, 1)])
@pytest.mark.parametrize("subslice_offsets", [None, (0, 32), (32, 0)])
def test_hw_packed_transpose_load_only_bit_exact(tmp_path, op_idx, vec, per_phase, max_phase, subslice_offsets):
    # Store uses plain contiguous local_alloc (no mat.trans.b8); only the target
    # dot operand exercises lowerPackedI8Transpose. Non-overflowing INT32 dot
    # output must match CPU int32 reference bit-exactly.
    if op_idx == 0 and subslice_offsets == (0, 32):
        subslice_offsets = (0, 64)
    if op_idx == 1 and subslice_offsets == (32, 0):
        subslice_offsets = (64, 0)
    ttgir = _make_dot_transpose_load_ttgir(op_idx, vec, per_phase, max_phase, subslice_offsets)
    path = tmp_path / "load_only.ttgir"
    path.write_text(ttgir)
    BM, BN, BK = 32, 32, 64
    if op_idx == 0:
        a_rows = BM * 2 if (subslice_offsets and subslice_offsets[0]) else BM
        a_cols = BK * 2 if (subslice_offsets and subslice_offsets[1]) else BK
        a = _all_byte_pattern_i8((a_rows, a_cols), "cuda")
        b = _all_byte_pattern_i8((BK, BN), "cuda")
        r0, c0 = subslice_offsets if subslice_offsets else (0, 0)
        a_ref = a[r0:r0 + BM, c0:c0 + BK]
        b_ref = b
    else:
        b_rows = BK * 2 if (subslice_offsets and subslice_offsets[0]) else BK
        b_cols = BN * 2 if (subslice_offsets and subslice_offsets[1]) else BN
        a = _all_byte_pattern_i8((BM, BK), "cuda")
        b = _all_byte_pattern_i8((b_rows, b_cols), "cuda")
        r0, c0 = subslice_offsets if subslice_offsets else (0, 0)
        a_ref = a
        b_ref = b[r0:r0 + BK, c0:c0 + BN]
    c = torch.empty((BM, BN), dtype=torch.int32, device="cuda")
    kernel = triton.compile(str(path))
    kernel[(1, 1, 1)](a, b, c)
    torch.cuda.synchronize()
    llir = kernel.asm["llir"]
    assert "mat.trans.b8" in llir
    assert "ppu.ldmatrix.sync.aligned.m16n16.x1.trans.b8" not in llir
    ref = a_ref.cpu().int() @ b_ref.cpu().int()
    assert torch.equal(c.cpu(), ref)


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
@pytest.mark.parametrize("op_kind", ["local_alloc", "local_store"])
def test_hw_unaligned_fallback_bit_exact(tmp_path, op_kind):
    ttgir = _make_store_ttgir(2, op_kind, 16, 1, 4, [1, 0], alignment=1, odd_prefix_alloc=True)
    llvm_ir = _lower_ttgir_to_llvm(ttgir, check_odd_base=True)
    assert "__flagtree_ppu_intrinsic__mat.trans.b8" not in llvm_ir
    path = tmp_path / "unaligned_store.ttgir"
    path.write_text(ttgir)
    src = _all_byte_pattern_i8((32, 64), "cuda")
    dst = torch.empty_like(src)
    kernel = triton.compile(str(path))
    llir = kernel.asm["llir"]
    assert "mat.trans.b8" not in llir and "ldmatrix" not in llir
    assert re.search(r"load i8, ptr addrspace\(3\).*align 1\b", llir)
    kernel[(1, 1, 1)](src, dst)
    torch.cuda.synchronize()
    assert torch.equal(src.cpu(), dst.cpu())


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
@pytest.mark.parametrize("op_idx", [0, 1])
def test_hw_odd_base_dot_fallback_bit_exact(tmp_path, op_idx):
    ttgir = _make_dot_transpose_load_ttgir(op_idx, 16, 1, 4, alignment=1, odd_prefix_alloc=True)
    llvm_ir = _lower_ttgir_to_llvm(ttgir, check_odd_base=True)
    assert "__flagtree_ppu_intrinsic__mat.trans.b8" not in llvm_ir
    path = tmp_path / "unaligned_dot.ttgir"
    path.write_text(ttgir)
    a = _all_byte_pattern_i8((32, 64), "cuda")
    b = _all_byte_pattern_i8((64, 32), "cuda")
    c = torch.empty((32, 32), dtype=torch.int32, device="cuda")
    kernel = triton.compile(str(path))
    assert "mat.trans.b8" not in kernel.asm["llir"]
    assert "ppu.ldmatrix.sync.aligned.m16n16.x1.trans.b8" not in kernel.asm["llir"]
    assert re.search(r"store (?:<1 x i8>|i8) .*, ptr addrspace\(3\).*align 1\b", kernel.asm["llir"])
    kernel[(1, 1, 1)](a, b, c)
    assert torch.equal(c.cpu(), a.cpu().int() @ b.cpu().int())


@triton.jit
def _chained_int8_dot_kernel(Q, K, V, Out, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    d = tl.arange(0, D)
    q = tl.load(Q + m[:, None] * D + d[None, :])
    k = tl.load(K + n[:, None] * D + d[None, :])
    v = tl.load(V + n[:, None] * D + d[None, :])
    scores = (tl.dot(q, tl.trans(k), out_dtype=tl.int32) >> 7).to(tl.int8)
    out = tl.dot(scores, v, out_dtype=tl.int32)
    tl.store(Out + m[:, None] * D + d[None, :], out)


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
def test_hw_chained_int8_dot_bit_exact():
    M, N, D = 32, 64, 64
    q = _all_byte_pattern_i8((M, D), "cuda")
    k = _all_byte_pattern_i8((N, D), "cuda")
    v = _all_byte_pattern_i8((N, D), "cuda")
    out = torch.empty((M, D), dtype=torch.int32, device="cuda")
    kernel = _chained_int8_dot_kernel[(1, )](q, k, v, out, M, N, D, num_warps=4)
    torch.cuda.synchronize()
    assert "mat.trans.b8" in kernel.asm["llir"]
    scores = ((q.cpu().int() @ k.cpu().int().T) >> 7).to(torch.int8)
    ref = scores.int() @ v.cpu().int()
    assert torch.equal(out.cpu(), ref)


# ============================================================================
# Part 3: Non-INT8 (BF16 / FP16 / TF32) subslice codegen and accuracy tests
# ============================================================================


def _make_fp16_subslice_dot_ttgir(
    mlir_dtype: str,
    op_idx: int,
    transposed: bool,
    subslice_kind: str,
    target_cc: int = 80,
):
    BM, BN, BK = 32, 32, 32
    ver_major = 1 if target_cc == 80 else 2
    mma_attr = (
        f"#ttg.ppu_mma<{{versionMajor = {ver_major}, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 16], vecSize = 1}}>"
    )
    a_ord = [0, 1] if (op_idx == 0 and transposed) else [1, 0]
    b_ord = [1, 0] if (op_idx == 1 and transposed) else [0, 1]
    target_ord = a_ord if op_idx == 0 else b_ord
    inner_axis = "col" if target_ord == [1, 0] else "row"

    if subslice_kind == "full":
        sub = None
    elif subslice_kind == "inner_zero":
        sub = (0, 0, inner_axis)
    elif subslice_kind == "row_offset":
        sub = (32, 0, "row")
    else:
        sub = (0, 32, "col")

    a_store = ("#ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [0, 1]}>"
               if a_ord == [0, 1] else
               "#ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}>")
    b_store = ("#ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}>"
               if b_ord == [1, 0] else
               "#ttg.blocked<{sizePerThread = [2, 1], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [0, 1]}>")
    a_shared = f"#ttg.swizzled_shared<{{vec = 8, perPhase = 1, maxPhase = 4, order = [{a_ord[0]}, {a_ord[1]}]}}>"
    b_shared = f"#ttg.swizzled_shared<{{vec = 8, perPhase = 1, maxPhase = 4, order = [{b_ord[0]}, {b_ord[1]}]}}>"

    a_rows = BM * 2 if (op_idx == 0 and sub and sub[2] == "row") else BM
    a_cols = BK * 2 if (op_idx == 0 and sub and sub[2] == "col") else BK
    b_rows = BK * 2 if (op_idx == 1 and sub and sub[2] == "row") else BK
    b_cols = BN * 2 if (op_idx == 1 and sub and sub[2] == "col") else BN
    r0, c0 = (sub[0], sub[1]) if sub else (0, 0)

    a_mem_ty = f"!ttg.memdesc<{a_rows}x{a_cols}x{mlir_dtype}, #shared_a, #ttg.shared_memory>"
    b_mem_ty = f"!ttg.memdesc<{b_rows}x{b_cols}x{mlir_dtype}, #shared_b, #ttg.shared_memory>"
    if op_idx == 0 and sub is not None:
        a_view_ty = f"!ttg.memdesc<{BM}x{BK}x{mlir_dtype}, #shared_a, #ttg.shared_memory, {a_rows}x{a_cols}>"
        a_sub = f"%a_view = ttg.memdesc_subslice %a_buf[{r0}, {c0}] : {a_mem_ty} -> {a_view_ty}"
        a_src, a_ty = "%a_view", a_view_ty
    else:
        a_sub, a_src, a_ty = "", "%a_buf", a_mem_ty
    if op_idx == 1 and sub is not None:
        b_view_ty = f"!ttg.memdesc<{BK}x{BN}x{mlir_dtype}, #shared_b, #ttg.shared_memory, {b_rows}x{b_cols}>"
        b_sub = f"%b_view = ttg.memdesc_subslice %b_buf[{r0}, {c0}] : {b_mem_ty} -> {b_view_ty}"
        b_src, b_ty = "%b_view", b_view_ty
    else:
        b_sub, b_src, b_ty = "", "%b_buf", b_mem_ty

    ttgir = f"""
    #a_store = {a_store}
    #b_store = {b_store}
    #c_store = #ttg.blocked<{{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}}>
    #ar = #ttg.slice<{{dim = 1, parent = #a_store}}>
    #ac = #ttg.slice<{{dim = 0, parent = #a_store}}>
    #br = #ttg.slice<{{dim = 1, parent = #b_store}}>
    #bc = #ttg.slice<{{dim = 0, parent = #b_store}}>
    #cr = #ttg.slice<{{dim = 1, parent = #c_store}}>
    #cc = #ttg.slice<{{dim = 0, parent = #c_store}}>
    #shared_a = {a_shared}
    #shared_b = {b_shared}
    #mma = {mma_attr}
    #a_dot = #ttg.dot_op<{{opIdx = 0, parent = #mma, kWidth = 2}}>
    #b_dot = #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 2}}>
    module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:{target_cc}", "ttg.threads-per-warp" = 32 : i32}} {{
      tt.func public @non_i8_subslice_dot(%a_ptr: !tt.ptr<{mlir_dtype}>, %b_ptr: !tt.ptr<{mlir_dtype}>, %c_ptr: !tt.ptr<f32>) {{
        {_ptr_block_ir("ap", "%a_ptr", a_rows, a_cols, mlir_dtype, "#a_store", "#ar", "#ac")}
        %a_val = tt.load %ap_ptr : tensor<{a_rows}x{a_cols}x!tt.ptr<{mlir_dtype}>, #a_store>
        %a_buf = ttg.local_alloc %a_val : (tensor<{a_rows}x{a_cols}x{mlir_dtype}, #a_store>) -> {a_mem_ty}
        {a_sub}
        %a_op = ttg.local_load {a_src} : {a_ty} -> tensor<{BM}x{BK}x{mlir_dtype}, #a_dot>
        {_ptr_block_ir("bp", "%b_ptr", b_rows, b_cols, mlir_dtype, "#b_store", "#br", "#bc")}
        %b_val = tt.load %bp_ptr : tensor<{b_rows}x{b_cols}x!tt.ptr<{mlir_dtype}>, #b_store>
        %b_buf = ttg.local_alloc %b_val : (tensor<{b_rows}x{b_cols}x{mlir_dtype}, #b_store>) -> {b_mem_ty}
        {b_sub}
        %b_op = ttg.local_load {b_src} : {b_ty} -> tensor<{BK}x{BN}x{mlir_dtype}, #b_dot>
        %zero = arith.constant dense<0.0> : tensor<{BM}x{BN}xf32, #mma>
        %acc = tt.dot %a_op, %b_op, %zero : tensor<{BM}x{BK}x{mlir_dtype}, #a_dot> * tensor<{BK}x{BN}x{mlir_dtype}, #b_dot> -> tensor<{BM}x{BN}xf32, #mma>
        %res = ttg.convert_layout %acc : tensor<{BM}x{BN}xf32, #mma> -> tensor<{BM}x{BN}xf32, #c_store>
        {_ptr_block_ir("cp", "%c_ptr", BM, BN, "f32", "#c_store", "#cr", "#cc")}
        tt.store %cp_ptr, %res : tensor<{BM}x{BN}x!tt.ptr<f32>, #c_store>
        tt.return
      }}
    }}
    """
    alloc_shape = (a_rows, a_cols) if op_idx == 0 else (b_rows, b_cols)
    return ttgir, alloc_shape, (r0, c0)


def _make_bf16_staged_index_ttgir(target_cc: int = 80) -> str:
    ver_major = 1 if target_cc == 80 else 2
    return f"""
    #a_store = #ttg.blocked<{{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}}>
    #b_store = #ttg.blocked<{{sizePerThread = [2, 1], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [0, 1]}}>
    #c_store = #ttg.blocked<{{sizePerThread = [1, 2], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}}>
    #ar = #ttg.slice<{{dim = 1, parent = #a_store}}>
    #ac = #ttg.slice<{{dim = 0, parent = #a_store}}>
    #br = #ttg.slice<{{dim = 1, parent = #b_store}}>
    #bc = #ttg.slice<{{dim = 0, parent = #b_store}}>
    #cr = #ttg.slice<{{dim = 1, parent = #c_store}}>
    #cc = #ttg.slice<{{dim = 0, parent = #c_store}}>
    #shared_a = #ttg.swizzled_shared<{{vec = 8, perPhase = 1, maxPhase = 4, order = [1, 0]}}>
    #shared_b = #ttg.swizzled_shared<{{vec = 8, perPhase = 1, maxPhase = 4, order = [0, 1]}}>
    #mma = #ttg.ppu_mma<{{versionMajor = {ver_major}, versionMinor = 0, warpsPerCTA = [2, 2], instrShape = [16, 16], vecSize = 1}}>
    #a_dot = #ttg.dot_op<{{opIdx = 0, parent = #mma, kWidth = 2}}>
    #b_dot = #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 2}}>
    module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:{target_cc}", "ttg.threads-per-warp" = 32 : i32}} {{
      tt.func public @staged_bf16_dot(%a_ptr: !tt.ptr<bf16>, %b_ptr: !tt.ptr<bf16>, %c_ptr: !tt.ptr<f32>) {{
        %c1 = arith.constant 1 : i32
        {_ptr_block_ir("ap", "%a_ptr", 32, 32, "bf16", "#a_store", "#ar", "#ac")}
        %a_val = tt.load %ap_ptr : tensor<32x32x!tt.ptr<bf16>, #a_store>
        %a_ring = ttg.local_alloc : () -> !ttg.memdesc<2x32x32xbf16, #shared_a, #ttg.shared_memory, mutable>
        %a_slot = ttg.memdesc_index %a_ring[%c1] : !ttg.memdesc<2x32x32xbf16, #shared_a, #ttg.shared_memory, mutable> -> !ttg.memdesc<32x32xbf16, #shared_a, #ttg.shared_memory, mutable>
        ttg.local_store %a_val, %a_slot : tensor<32x32xbf16, #a_store> -> !ttg.memdesc<32x32xbf16, #shared_a, #ttg.shared_memory, mutable>
        %a_op = ttg.local_load %a_slot : !ttg.memdesc<32x32xbf16, #shared_a, #ttg.shared_memory, mutable> -> tensor<32x32xbf16, #a_dot>
        {_ptr_block_ir("bp", "%b_ptr", 32, 32, "bf16", "#b_store", "#br", "#bc")}
        %b_val = tt.load %bp_ptr : tensor<32x32x!tt.ptr<bf16>, #b_store>
        %b_buf = ttg.local_alloc %b_val : (tensor<32x32xbf16, #b_store>) -> !ttg.memdesc<32x32xbf16, #shared_b, #ttg.shared_memory>
        %b_op = ttg.local_load %b_buf : !ttg.memdesc<32x32xbf16, #shared_b, #ttg.shared_memory> -> tensor<32x32xbf16, #b_dot>
        %zero = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
        %acc = tt.dot %a_op, %b_op, %zero : tensor<32x32xbf16, #a_dot> * tensor<32x32xbf16, #b_dot> -> tensor<32x32xf32, #mma>
        %res = ttg.convert_layout %acc : tensor<32x32xf32, #mma> -> tensor<32x32xf32, #c_store>
        {_ptr_block_ir("cp", "%c_ptr", 32, 32, "f32", "#c_store", "#cr", "#cc")}
        tt.store %cp_ptr, %res : tensor<32x32x!tt.ptr<f32>, #c_store>
        tt.return
      }}
    }}
    """


@pytest.mark.parametrize("target_cc", [80, 89])
@pytest.mark.parametrize("mlir_dtype", ["bf16", "f16"])
@pytest.mark.parametrize("op_idx", [0, 1])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("subslice_kind", ["full", "inner_zero", "row_offset", "col_offset"])
def test_ir_non_i8_subslice_ldmatrix_codegen(target_cc, mlir_dtype, op_idx, transposed, subslice_kind):
    ttgir, _, _ = _make_fp16_subslice_dot_ttgir(mlir_dtype, op_idx, transposed, subslice_kind, target_cc=target_cc)
    llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=target_cc)
    if subslice_kind == "full":
        expected_ppu = ("ppu.ldmatrix.sync.aligned.m16n16.x1.trans.shared.b16"
                        if transposed else "ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16")
        checks = f"""
        CHECK-LABEL: llvm.func @non_i8_subslice_dot
        CHECK: {expected_ppu}
        CHECK-NOT: nvvm.ldmatrix
        """
    else:
        nvvm_layout = "col" if transposed else "row"
        checks = f"""
        CHECK-LABEL: llvm.func @non_i8_subslice_dot
        CHECK-DAG: ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16
        CHECK-DAG: nvvm.ldmatrix {{{{.*}}}}eltType = #nvvm.ld_st_matrix_elt_type<b16>, layout = #nvvm.mma_layout<{nvvm_layout}>, num = 4 : i32
        """
    run_filecheck("test_ir_non_i8_subslice_ldmatrix_codegen", llvm_ir, checks)


@pytest.mark.parametrize("target_cc", [80, 89])
def test_ir_non_i8_staged_index_keeps_ppu_ldmatrix(target_cc):
    llvm_ir = _lower_ttgir_to_llvm(_make_bf16_staged_index_ttgir(target_cc), capability=target_cc)
    checks = """
    CHECK-LABEL: llvm.func @staged_bf16_dot
    CHECK: ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16
    CHECK-NOT: nvvm.ldmatrix
    """
    run_filecheck("test_ir_non_i8_staged_index_keeps_ppu_ldmatrix", llvm_ir, checks)


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
@pytest.mark.parametrize("mlir_dtype,torch_dtype", [("bf16", torch.bfloat16), ("f16", torch.float16)])
@pytest.mark.parametrize("op_idx", [0, 1])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("subslice_kind", ["full", "inner_zero", "row_offset", "col_offset"])
def test_hw_non_i8_subslice_dot_accuracy(tmp_path, mlir_dtype, torch_dtype, op_idx, transposed, subslice_kind):
    ttgir, (alloc_rows, alloc_cols), (r0, c0) = _make_fp16_subslice_dot_ttgir(mlir_dtype, op_idx, transposed,
                                                                              subslice_kind, target_cc=80)
    path = tmp_path / "non_i8_subslice.ttgir"
    path.write_text(ttgir)
    gen = torch.Generator().manual_seed(1782)
    if op_idx == 0:
        a = torch.randn((alloc_rows, alloc_cols), generator=gen, dtype=torch.float32).to(torch_dtype).cuda()
        b = torch.randn((32, 32), generator=gen, dtype=torch.float32).to(torch_dtype).cuda()
        ref = a[r0:r0 + 32, c0:c0 + 32].cpu().float() @ b.cpu().float()
    else:
        a = torch.randn((32, 32), generator=gen, dtype=torch.float32).to(torch_dtype).cuda()
        b = torch.randn((alloc_rows, alloc_cols), generator=gen, dtype=torch.float32).to(torch_dtype).cuda()
        ref = a.cpu().float() @ b[r0:r0 + 32, c0:c0 + 32].cpu().float()
    c = torch.empty((32, 32), dtype=torch.float32, device="cuda")
    kernel = triton.compile(str(path))
    kernel[(1, 1, 1)](a, b, c)
    torch.cuda.synchronize()
    llir = kernel.asm["llir"]
    if subslice_kind == "full":
        assert "ppu.ldmatrix.sync.aligned." in llir
        assert "@llvm.nvvm.ldmatrix." not in llir
    else:
        expected_nvvm = ("@llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.trans.b16"
                         if transposed else "@llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.b16")
        assert expected_nvvm in llir
        assert "ppu.ldmatrix.sync.aligned.m8n8.x4.shared.b16" in llir
    torch.testing.assert_close(c.cpu(), ref, rtol=1e-3, atol=1e-3)


@triton.jit
def _tle_fp16_subslice_dot_kernel(A, B, C, DTYPE: tl.constexpr):
    m = tl.arange(0, 32)
    k = tl.arange(0, 32)
    n = tl.arange(0, 32)
    cols = tl.arange(0, 64)
    layout: tl.constexpr = tle.gpu.swizzled_shared_layout(8, 1, 4, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0])
    buf = tle.gpu.alloc([32, 64], dtype=DTYPE, scope=tle.gpu.smem, layout=layout)
    tile = tl.load(B + k[:, None] * 64 + cols[None, :])
    tl.store(tle.gpu.local_ptr(buf), tile)
    tl.debug_barrier()
    rhs = tl.load(tle.gpu.local_ptr(buf, indices=(k[:, None], (32 + n)[None, :]), shape=(32, 32)))
    lhs = tl.load(A + m[:, None] * 32 + k[None, :])
    out = tl.dot(lhs, rhs)
    tl.store(C + m[:, None] * 32 + n[None, :], out)


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
@pytest.mark.parametrize("dtype_name,torch_dtype,tl_dtype", [
    ("bf16", torch.bfloat16, tl.bfloat16),
    ("f16", torch.float16, tl.float16),
])
def test_hw_tle_fp16_subslice_dot_accuracy(dtype_name, torch_dtype, tl_dtype):
    if tle is None:
        pytest.skip("tle language unavailable")
    gen = torch.Generator().manual_seed(1782)
    a = torch.randn((32, 32), generator=gen, dtype=torch.float32).to(torch_dtype).cuda()
    b = torch.randn((32, 64), generator=gen, dtype=torch.float32).to(torch_dtype).cuda()
    c = torch.empty((32, 32), dtype=torch.float32, device="cuda")
    kernel = _tle_fp16_subslice_dot_kernel[(1, )](a, b, c, DTYPE=tl_dtype, num_warps=4, num_stages=1)
    torch.cuda.synchronize()
    assert "ttg.memdesc_subslice" in kernel.asm["ttgir"]
    assert "@llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.trans.b16" in kernel.asm["llir"]
    ref = a.cpu().float() @ b[:, 32:].cpu().float()
    torch.testing.assert_close(c.cpu(), ref, rtol=1e-3, atol=1e-3)


@triton.jit
def _tle_tf32_subslice_dot_kernel(A, B, C, ROW_OFF: tl.constexpr, COL_OFF: tl.constexpr, A_ROWS: tl.constexpr,
                                  A_COLS: tl.constexpr):
    m = tl.arange(0, 32)
    k = tl.arange(0, 16)
    n = tl.arange(0, 32)
    ar = tl.arange(0, A_ROWS)
    ac = tl.arange(0, A_COLS)
    layout: tl.constexpr = tle.gpu.swizzled_shared_layout(4, 1, 4, [1, 0], [1, 1], [1, 1], [1, 1], [1, 0])
    buf = tle.gpu.alloc([A_ROWS, A_COLS], dtype=tl.float32, scope=tle.gpu.smem, layout=layout)
    tile = tl.load(A + ar[:, None] * A_COLS + ac[None, :])
    tl.store(tle.gpu.local_ptr(buf), tile)
    tl.debug_barrier()
    lhs = tl.load(tle.gpu.local_ptr(buf, indices=((ROW_OFF + m)[:, None], (COL_OFF + k)[None, :]), shape=(32, 16)))
    rhs = tl.load(B + k[:, None] * 32 + n[None, :])
    out = tl.dot(lhs, rhs, input_precision="tf32")
    tl.store(C + m[:, None] * 32 + n[None, :], out)


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
@pytest.mark.parametrize("row_off,col_off,a_rows,a_cols", [(32, 0, 64, 16), (0, 16, 32, 32), (0, 0, 32, 32)])
def test_hw_tle_tf32_subslice_dot_accuracy(row_off, col_off, a_rows, a_cols):
    if tle is None:
        pytest.skip("tle language unavailable")
    gen = torch.Generator().manual_seed(1782)
    a = torch.randint(-4, 5, (a_rows, a_cols), generator=gen).float().cuda()
    b = torch.randint(-4, 5, (16, 32), generator=gen).float().cuda()
    c = torch.empty((32, 32), dtype=torch.float32, device="cuda")
    kernel = _tle_tf32_subslice_dot_kernel[(1, )](a, b, c, ROW_OFF=row_off, COL_OFF=col_off, A_ROWS=a_rows,
                                                  A_COLS=a_cols, num_warps=4, num_stages=1)
    torch.cuda.synchronize()
    assert "ttg.memdesc_subslice" in kernel.asm["ttgir"]
    assert "@llvm.nvvm.ldmatrix.sync.aligned.m8n8.x4.b16" in kernel.asm["llir"]
    ref = a[row_off:row_off + 32, col_off:col_off + 16].cpu() @ b.cpu()
    torch.testing.assert_close(c.cpu(), ref, rtol=1e-3, atol=1e-3)


@triton.jit
def _staged_bf16_gemm_kernel(a_ptr, b_ptr, c_ptr, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.arange(0, BM)
    n = tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK, num_stages=3):
        a = tl.load(a_ptr + m[:, None] * K + (k + ks)[None, :], mask=(k + ks)[None, :] < K, other=0.0)
        b = tl.load(b_ptr + (k + ks)[:, None] * BN + n[None, :], mask=(k + ks)[:, None] < K, other=0.0)
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + m[:, None] * BN + n[None, :], acc)


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
def test_hw_staged_bf16_gemm_keeps_ppu_ldmatrix():
    gen = torch.Generator().manual_seed(1782)
    a = torch.randn((64, 256), generator=gen, dtype=torch.float32).to(torch.bfloat16).cuda()
    b = torch.randn((256, 64), generator=gen, dtype=torch.float32).to(torch.bfloat16).cuda()
    c = torch.empty((64, 64), dtype=torch.float32, device="cuda")
    kernel = _staged_bf16_gemm_kernel[(1, )](a, b, c, 256, BM=64, BN=64, BK=32, num_stages=3, num_warps=4)
    torch.cuda.synchronize()
    assert "ttg.memdesc_index" in kernel.asm["ttgir"]
    assert "ppu.ldmatrix.sync.aligned." in kernel.asm["llir"]
    ref = a.cpu().float() @ b.cpu().float()
    torch.testing.assert_close(c.cpu(), ref, rtol=1e-2, atol=1e-2)


# ============================================================================
# Part 4: Rank-3 and PaddedShared INT8 shared-memory alignment fallback tests
# ============================================================================


def _ptr_block_3d_ir(prefix: str, ptr_arg: str, d0: int, d1: int, d2: int) -> str:
    return f"""
    %{prefix}_i0 = tt.make_range {{start = 0 : i32, end = {d0} : i32}} : tensor<{d0}xi32, #sl0>
    %{prefix}_e0 = tt.expand_dims %{prefix}_i0 {{axis = 1 : i32}} : tensor<{d0}xi32, #sl0> -> tensor<{d0}x1xi32, #sl01>
    %{prefix}_e00 = tt.expand_dims %{prefix}_e0 {{axis = 2 : i32}} : tensor<{d0}x1xi32, #sl01> -> tensor<{d0}x1x1xi32, #blk3d>
    %{prefix}_s0 = arith.constant dense<{d1 * d2}> : tensor<{d0}x1x1xi32, #blk3d>
    %{prefix}_m0 = arith.muli %{prefix}_e00, %{prefix}_s0 : tensor<{d0}x1x1xi32, #blk3d>
    %{prefix}_b0 = tt.broadcast %{prefix}_m0 : tensor<{d0}x1x1xi32, #blk3d> -> tensor<{d0}x{d1}x{d2}xi32, #blk3d>
    %{prefix}_i1 = tt.make_range {{start = 0 : i32, end = {d1} : i32}} : tensor<{d1}xi32, #sl1>
    %{prefix}_e1 = tt.expand_dims %{prefix}_i1 {{axis = 0 : i32}} : tensor<{d1}xi32, #sl1> -> tensor<1x{d1}xi32, #sl10>
    %{prefix}_e11 = tt.expand_dims %{prefix}_e1 {{axis = 2 : i32}} : tensor<1x{d1}xi32, #sl10> -> tensor<1x{d1}x1xi32, #blk3d>
    %{prefix}_s1 = arith.constant dense<{d2}> : tensor<1x{d1}x1xi32, #blk3d>
    %{prefix}_m1 = arith.muli %{prefix}_e11, %{prefix}_s1 : tensor<1x{d1}x1xi32, #blk3d>
    %{prefix}_b1 = tt.broadcast %{prefix}_m1 : tensor<1x{d1}x1xi32, #blk3d> -> tensor<{d0}x{d1}x{d2}xi32, #blk3d>
    %{prefix}_i2 = tt.make_range {{start = 0 : i32, end = {d2} : i32}} : tensor<{d2}xi32, #sl2>
    %{prefix}_e2 = tt.expand_dims %{prefix}_i2 {{axis = 0 : i32}} : tensor<{d2}xi32, #sl2> -> tensor<1x{d2}xi32, #sl20>
    %{prefix}_e22 = tt.expand_dims %{prefix}_e2 {{axis = 0 : i32}} : tensor<1x{d2}xi32, #sl20> -> tensor<1x1x{d2}xi32, #blk3d>
    %{prefix}_b2 = tt.broadcast %{prefix}_e22 : tensor<1x1x{d2}xi32, #blk3d> -> tensor<{d0}x{d1}x{d2}xi32, #blk3d>
    %{prefix}_a01 = arith.addi %{prefix}_b0, %{prefix}_b1 : tensor<{d0}x{d1}x{d2}xi32, #blk3d>
    %{prefix}_off = arith.addi %{prefix}_a01, %{prefix}_b2 : tensor<{d0}x{d1}x{d2}xi32, #blk3d>
    %{prefix}_spl = tt.splat {ptr_arg} : !tt.ptr<i8> -> tensor<{d0}x{d1}x{d2}x!tt.ptr<i8>, #blk3d>
    %{prefix}_ptr = tt.addptr %{prefix}_spl, %{prefix}_off : tensor<{d0}x{d1}x{d2}x!tt.ptr<i8>, #blk3d>, tensor<{d0}x{d1}x{d2}xi32, #blk3d>
    """


def _make_rank3_i8_smem_ttgir(
    alignment: int,
    odd_prefix_alloc: bool,
    target_cc: int = 80,
) -> str:
    pad_defs, prefix_ir, keep_pad_ir = _odd_base_reservation(odd_prefix_alloc)
    return f"""
    #blk3d = #ttg.blocked<{{sizePerThread = [1, 2, 8], threadsPerWarp = [1, 4, 8], warpsPerCTA = [2, 2, 1], order = [2, 1, 0]}}>
    #sl01 = #ttg.slice<{{dim = 2, parent = #blk3d}}>
    #sl0 = #ttg.slice<{{dim = 1, parent = #sl01}}>
    #sl10 = #ttg.slice<{{dim = 2, parent = #blk3d}}>
    #sl1 = #ttg.slice<{{dim = 0, parent = #sl10}}>
    #sl20 = #ttg.slice<{{dim = 0, parent = #blk3d}}>
    #sl2 = #ttg.slice<{{dim = 0, parent = #sl20}}>
    #shared3d = #ttg.swizzled_shared<{{vec = 16, perPhase = 1, maxPhase = 4, order = [2, 1, 0]}}>
    {pad_defs}
    module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:{target_cc}", "ttg.threads-per-warp" = 32 : i32}} {{
      tt.func public @rank3_i8_roundtrip(%x: !tt.ptr<i8>, %y: !tt.ptr<i8>) {{
        {_ptr_block_3d_ir("x", "%x", 2, 16, 64)}
        %val = tt.load %x_ptr : tensor<2x16x64x!tt.ptr<i8>, #blk3d>
        {prefix_ir}
        %buf = ttg.local_alloc %val {{alignment = {alignment} : i32}} : (tensor<2x16x64xi8, #blk3d>) -> !ttg.memdesc<2x16x64xi8, #shared3d, #ttg.shared_memory>
        %out = ttg.local_load %buf : !ttg.memdesc<2x16x64xi8, #shared3d, #ttg.shared_memory> -> tensor<2x16x64xi8, #blk3d>
        {_ptr_block_3d_ir("y", "%y", 2, 16, 64)}
        tt.store %y_ptr, %out : tensor<2x16x64x!tt.ptr<i8>, #blk3d>
        {keep_pad_ir}
        tt.return
      }}
    }}
    """


def _make_padded_i8_smem_ttgir(pad: int, target_cc: int = 80) -> str:
    return f"""
    #blk = #ttg.blocked<{{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}}>
    #sr = #ttg.slice<{{dim = 1, parent = #blk}}>
    #sc = #ttg.slice<{{dim = 0, parent = #blk}}>
    #padded = #ttg.padded_shared<[1024:+{pad}] {{order = [1, 0], shape = [32, 64]}}>
    module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "cuda:{target_cc}", "ttg.threads-per-warp" = 32 : i32}} {{
      tt.func public @padded_i8_roundtrip(%x: !tt.ptr<i8>, %y: !tt.ptr<i8>) {{
        {_ptr_block_ir("x", "%x", 32, 64, "i8", "#blk", "#sr", "#sc")}
        %val = tt.load %x_ptr : tensor<32x64x!tt.ptr<i8>, #blk>
        %buf = ttg.local_alloc %val {{alignment = 16 : i32}} : (tensor<32x64xi8, #blk>) -> !ttg.memdesc<32x64xi8, #padded, #ttg.shared_memory>
        %out = ttg.local_load %buf : !ttg.memdesc<32x64xi8, #padded, #ttg.shared_memory> -> tensor<32x64xi8, #blk>
        {_ptr_block_ir("y", "%y", 32, 64, "i8", "#blk", "#sr", "#sc")}
        tt.store %y_ptr, %out : tensor<32x64x!tt.ptr<i8>, #blk>
        tt.return
      }}
    }}
    """


@pytest.mark.parametrize("target_cc", [80, 89])
@pytest.mark.parametrize("alignment,odd_prefix,expected_align", [
    (1, True, 1),
    (4, True, 4),
    (16, False, 8),
])
def test_ir_rank3_i8_shared_alignment_cap(target_cc, alignment, odd_prefix, expected_align):
    ttgir = _make_rank3_i8_smem_ttgir(alignment, odd_prefix, target_cc=target_cc)
    mod_check = (2, 1) if alignment == 1 else ((8, 4) if alignment == 4 else None)
    llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=target_cc, check_alloc_offset_mod=mod_check)
    if expected_align == 1:
        checks = """
        CHECK-LABEL: llvm.func @rank3_i8_roundtrip
        CHECK: llvm.store {{.*}} {alignment = 1 : i64} : vector<1xi8>, !llvm.ptr<3>
        CHECK: llvm.load {{.*}} {alignment = 1 : i64} : !llvm.ptr<3> -> i8
        CHECK-NOT: alignment = 8 : i64
        CHECK-NOT: alignment = 4 : i64
        """
    elif expected_align == 4:
        checks = """
        CHECK-LABEL: llvm.func @rank3_i8_roundtrip
        CHECK: llvm.store {{.*}} {alignment = 4 : i64} : vector<4xi8>, !llvm.ptr<3>
        CHECK: llvm.load {{.*}} {alignment = 4 : i64} : !llvm.ptr<3> -> vector<4xi8>
        CHECK-NOT: alignment = 8 : i64
        """
    else:
        checks = """
        CHECK-LABEL: llvm.func @rank3_i8_roundtrip
        CHECK: llvm.store {{.*}} {alignment = 8 : i64} : vector<2xi32>, !llvm.ptr<3>
        CHECK: llvm.load {{.*}} {alignment = 8 : i64} : !llvm.ptr<3> -> vector<2xi32>
        """
    run_filecheck("test_ir_rank3_i8_shared_alignment_cap", llvm_ir, checks)


@pytest.mark.parametrize("target_cc", [80, 89])
@pytest.mark.parametrize("pad,expected_align", [(1, 1), (16, 8)])
def test_ir_padded_i8_shared_alignment_cap(target_cc, pad, expected_align):
    ttgir = _make_padded_i8_smem_ttgir(pad, target_cc=target_cc)
    llvm_ir = _lower_ttgir_to_llvm(ttgir, capability=target_cc)
    if expected_align == 1:
        checks = """
        CHECK-LABEL: llvm.func @padded_i8_roundtrip
        CHECK: llvm.store {{.*}} {alignment = 1 : i64} : vector<1xi8>, !llvm.ptr<3>
        CHECK: llvm.load {{.*}} {alignment = 1 : i64} : !llvm.ptr<3> -> i8
        CHECK-NOT: alignment = 8 : i64
        CHECK-NOT: alignment = 4 : i64
        """
    else:
        checks = """
        CHECK-LABEL: llvm.func @padded_i8_roundtrip
        CHECK: llvm.store {{.*}} {alignment = 8 : i64} : vector<2xi32>, !llvm.ptr<3>
        CHECK: llvm.load {{.*}} {alignment = 8 : i64} : !llvm.ptr<3> -> vector<2xi32>
        """
    run_filecheck("test_ir_padded_i8_shared_alignment_cap", llvm_ir, checks)


def _assert_llir_smem_access_width(llir: str, expected_align: int) -> None:
    store_types = []
    load_types = []
    for line in llir.splitlines():
        if "ptr addrspace(3)" not in line:
            continue
        m = re.search(r"\bstore\s+(?:volatile\s+)?(<[^>]+>|[a-z]\w*)\s+.*,\s*ptr addrspace\(3\)", line)
        if m:
            store_types.append(m.group(1))
        m = re.search(r"\bload\s+(?:volatile\s+)?(<[^>]+>|[a-z]\w*),\s*ptr addrspace\(3\)", line)
        if m:
            load_types.append(m.group(1))
    assert store_types and load_types, llir

    def _type_bytes(ty: str) -> int:
        m = re.fullmatch(r"<(\d+)\s+x\s+i(\d+)>", ty)
        if m:
            return int(m.group(1)) * int(m.group(2)) // 8
        m = re.fullmatch(r"i(\d+)", ty)
        if m:
            return int(m.group(1)) // 8
        raise AssertionError(f"Unexpected shared-memory LLVM type: {ty}")

    store_widths = {_type_bytes(ty) for ty in store_types}
    load_widths = {_type_bytes(ty) for ty in load_types}
    assert max(store_widths) <= expected_align, f"store widths {store_widths} exceed {expected_align}"
    assert max(load_widths) <= expected_align, f"load widths {load_widths} exceed {expected_align}"
    assert expected_align in store_widths, f"expected {expected_align}-byte store in {store_widths}"
    assert re.search(rf"store .*, ptr addrspace\(3\).*align {expected_align}\b", llir)
    assert re.search(rf"load .*, ptr addrspace\(3\).*align {expected_align}\b", llir)


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
@pytest.mark.parametrize("alignment,odd_prefix,expected_align", [(1, True, 1), (4, True, 4), (16, False, 8)])
def test_hw_rank3_i8_shared_alignment_bit_exact(tmp_path, alignment, odd_prefix, expected_align):
    ttgir = _make_rank3_i8_smem_ttgir(alignment, odd_prefix, target_cc=80)
    mod_check = (2, 1) if alignment == 1 else ((8, 4) if alignment == 4 else None)
    _lower_ttgir_to_llvm(ttgir, capability=80, check_alloc_offset_mod=mod_check)
    path = tmp_path / "rank3_i8.ttgir"
    path.write_text(ttgir)
    src = _all_byte_pattern_i8((2, 16, 64), "cuda")
    dst = torch.empty_like(src)
    kernel = triton.compile(str(path))
    _assert_llir_smem_access_width(kernel.asm["llir"], expected_align)
    kernel[(1, 1, 1)](src, dst)
    torch.cuda.synchronize()
    assert torch.equal(src.cpu(), dst.cpu())


@pytest.mark.skipif(not (_ppu_sdk_available() and _is_ppu_target()), reason="requires PPU hardware and SDK")
@pytest.mark.parametrize("pad,expected_align", [(1, 1), (16, 8)])
def test_hw_padded_i8_shared_alignment_bit_exact(tmp_path, pad, expected_align):
    ttgir = _make_padded_i8_smem_ttgir(pad, target_cc=80)
    path = tmp_path / "padded_i8.ttgir"
    path.write_text(ttgir)
    src = _all_byte_pattern_i8((32, 64), "cuda")
    dst = torch.empty_like(src)
    kernel = triton.compile(str(path))
    _assert_llir_smem_access_width(kernel.asm["llir"], expected_align)
    kernel[(1, 1, 1)](src, dst)
    torch.cuda.synchronize()
    assert torch.equal(src.cpu(), dst.cpu())
