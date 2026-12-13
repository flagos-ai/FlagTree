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


def _is_ppu_target():
    try:
        return triton.runtime.driver.active.get_current_target().backend == "ppu" or (
            torch.cuda.is_available() and "PPU" in torch.cuda.get_device_name(0).upper())
    except Exception:
        return False


def _ppu_sdk_available():
    return bool(os.environ.get("PPU_SDK") or os.environ.get("PPU_HOME") or shutil.which("ppu-llc"))


def _lower_ttgir_to_llvm(ttgir_src: str, capability: int = 80, *, check_odd_base: bool = False) -> str:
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
        if check_odd_base:
            pm.run(mod, "check_odd_shared_base")
            allocs = [line for line in str(mod).splitlines() if "ttg.local_alloc" in line and "alignment = 1 :" in line]
            assert len(allocs) == 1, str(mod)
            offset = re.search(r"allocation.offset = (\d+)", allocs[0])
            assert offset and int(offset.group(1)) % 2 == 1, allocs[0]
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
    # Build a 32x64 tile with 4 warps (threadsPerWarp=[4, 8] or [8, 4]) where
    # register bits 0..1 span rows (stride 64 -> >= 4) and lane bits
    # [lane_start, lane_start+1] span contiguous bytes along order[0].
    if order == [1, 0]:
        if lane_start == 2:
            # lane[0..1] -> rows 0..3, lane[2..3] -> cols 0..3, lane[4] -> row 4
            # reg[0..1] -> rows 8, 16 (stride >= 4)
            store_enc = "#ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [0, 1]}>"
            # Wait: let's express exact lane bits with #ttg.blocked where:
            # order=[0, 1], sizePerThread=[4, 1], threadsPerWarp=[4, 8] ->
            #   reg[0..1] = [1,0],[2,0]
            #   lane[0..1] = [4,0],[8,0], lane[2..4] = [0,1],[0,2],[0,4]  <-- lane[2..3] map to bytes 1,2!
        else:
            # order=[1, 0], sizePerThread=[4, 1], threadsPerWarp=[4, 8] ->
            #   reg[0..1] = [1,0],[2,0]
            #   lane[0..2] = [0,1],[0,2],[0,4] <-- lane[0..1] map to bytes 1,2!
            store_enc = "#ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}>"
        load_enc = "#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [2, 2], order = [1, 0]}>"
    else:
        # Col-major shared memory (order=[0, 1]): contiguous bytes along dim 0.
        if lane_start == 2:
            # order=[1, 0], sizePerThread=[1, 4], threadsPerWarp=[8, 4] ->
            #   reg[0..1] = [0,1],[0,2]
            #   lane[0..1] = [0,4],[0,8], lane[2..4] = [1,0],[2,0],[4,0] <-- lane[2..3] map to bytes 1,2!
            store_enc = "#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [2, 2], order = [1, 0]}>"
        else:
            # order=[0, 1], sizePerThread=[1, 4], threadsPerWarp=[8, 4] ->
            #   reg[0..1] = [0,1],[0,2]
            #   lane[0..2] = [1,0],[2,0],[4,0] <-- lane[0..1] map to bytes 1,2!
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
