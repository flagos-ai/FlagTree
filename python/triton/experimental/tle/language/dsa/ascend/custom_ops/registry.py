# Copyright 2026- Xcoresigma Technology Co., Ltd
from pathlib import Path

import triton.language as tl
import triton.language.extra.cann.extension as al

CUSTOM_OPS_BITCODE = str(Path(__file__).with_name("custom_ops.bc").resolve())

_GATHER_SUFFIX_BY_DTYPE = {tl.float16: "half", tl.bfloat16: "bf16"}
# gather_gm_to_ub also moves raw bytes, which a packed low-precision
# cache needs; gather_gm_to_l1 has no uint8 variant because its ND2NZ
# conversion is defined for 16-bit elements.
_GATHER_UB_SUFFIX_BY_DTYPE = {**_GATHER_SUFFIX_BY_DTYPE, tl.uint8: "u8"}


def _element_dtype(value):
    # Block-pointer tensors (tl.make_block_ptr) carry a nested dtype:
    # pointer<block<[shape], dtype>>. Unwrap element_ty down to the scalar.
    dtype = value.dtype
    while hasattr(dtype, "element_ty"):
        dtype = dtype.element_ty
    return dtype


def _literal(value):
    # Shape, alignment and on-chip capacity constraints can only be checked
    # for an argument whose value is known while tracing. A constexpr carries
    # it; a runtime value passes through unchecked.
    value = getattr(value, "value", value)
    return value if isinstance(value, int) else None


def _gather_dtype_suffix(value, op_name, table=None):
    table = table if table is not None else _GATHER_SUFFIX_BY_DTYPE
    dtype = _element_dtype(value)
    suffix = table.get(dtype)
    assert suffix is not None, (f"{op_name} only supports "
                                f"{'/'.join(str(d) for d in table)}, got {dtype}")
    return suffix


@al.register_custom_op
class duplicate_bitwise_mask:
    """
    /*
     * Function:
     *   Copy scalar (variable or immediate) to fill vector in bitwise mask mode, corresponding to the Duplicate in Ascend C API.
     *
     * Inputs:
     *   scalar_value: source
     *   mask: controls the elements involved in computation per iteration
     *   repeat_times: repeat times
     *   dst_block_stride: data block address stride in one iteration
     *   dst_repeat_stride: address stride of dst between adjacent iterations
     *
     * Outputs:
     *   out: required UB destination tensor storing output
     *
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, scalar_value, mask, repeat_times, dst_block_stride, dst_repeat_stride, out=None):
        assert out
        assert _element_dtype(out) == _element_dtype(scalar_value), (
            f"duplicate_bitwise_mask requires dst dtype ({_element_dtype(out)}) "
            f"to match scalar_value dtype ({_element_dtype(scalar_value)})")
        if _element_dtype(out) == tl.float16:
            self.symbol = "custom_duplicate_bitwise_mask_half"
        elif _element_dtype(out) == tl.bfloat16:
            self.symbol = "custom_duplicate_bitwise_mask_bf16"
        elif _element_dtype(out) == tl.float32:
            self.symbol = "custom_duplicate_bitwise_mask_float"
        else:
            assert False, (f"duplicate_bitwise_mask does not support dtype {_element_dtype(out)} yet")
        self.bitcode = CUSTOM_OPS_BITCODE
        self.extra_buffers = [(tl.float16, 0)]


@al.register_custom_op
class gather_gm_to_l1:
    """
    /*
     * Function:
     *   Gather fp16/bf16 rows from a row-contiguous 2D GM tensor by discrete
     *   indices, write them into an L1/CBUF tensor and perform the ND2NZ
     *   layout conversion for CUBE use. Output row i comes from source row
     *   index[i]; adjacent indices (index[i + 1] == index[i] + 1) are merged
     *   into a single two-row copy.
     *
     * Inputs:
     *   src: row-contiguous 2D fp16/bf16 source tensor in GM.
     *   index: 2D int32 index tensor in GM (shape (N, 1), stride (1, 1));
     *     output row i takes its data from source row index[i] (0-based row
     *     number); the starting offset of the indices is expressed through
     *     the block ptr offsets, so no extra parameter is needed.
     *   tile_size: number of data rows to gather.
     *   D: number of fp16/bf16 elements in each source row.
     *
     * Outputs:
     *   out: required 4D L1/CBUF fp16/bf16 destination tensor (same dtype as
     *     src), corresponding to dst in the C++ ABI; the gathered result is
     *     written into this tensor directly and it is returned on the Python
     *     side.
     */
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_MTE2
    mode = al.MODE.SIMD

    def __init__(self, src, index, tile_size, D, out=None):
        assert out is not None, "out buffer is required"
        assert _element_dtype(out) == _element_dtype(src), (
            f"gather_gm_to_l1 requires out dtype ({_element_dtype(out)}) "
            f"to match src dtype ({_element_dtype(src)})")
        assert _element_dtype(index) == tl.int32, (f"gather_gm_to_l1 requires int32 index, "
                                                   f"got {_element_dtype(index)}")
        self.symbol = ("custom_gather_gm_to_l1_" + _gather_dtype_suffix(src, "gather_gm_to_l1"))
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class gather_gm_to_ub:
    """
    /*
     * Function:
     *   On the VECTOR core, gather fp16/bf16/uint8 rows from a row-contiguous
     *   2D GM tensor by index and write them into a UB tensor. Output row i
     *   comes from source row index[i]; adjacent indices
     *   (index[i + 1] == index[i] + 1) are merged into a single two-row DMA
     *   copy.
     *
     *   A row is moved in whole 32-byte DMA blocks, so D elements must be a
     *   multiple of 32 bytes. A narrower or unaligned row faults the vector
     *   core (507035) rather than returning an error, which is why it is
     *   rejected here: measured, 32/64/576 uint8 and 16/32/64/576 fp16 rows
     *   are exact, while 16/24/48/80 uint8 and 4/8/12/24 fp16 rows fault.
     *
     * Inputs:
     *   src: row-contiguous 2D fp16/bf16/uint8 source tensor in GM.
     *   index: 2D int32 index tensor in GM (shape (N, 1), stride (1, 1));
     *     output row i takes its data from source row index[i] (0-based row
     *     number); the starting offset of the indices is expressed through
     *     the block ptr offsets, so no extra parameter is needed.
     *   tile_size: number of data rows to gather.
     *   D: number of elements copied from each source row; D elements must
     *     be a multiple of 32 bytes.
     *
     * Outputs:
     *   out: required 2D UB fp16/bf16/uint8 destination tensor (same dtype as
     *     src), corresponding to dst in the C++ ABI; the stride of the first
     *     dimension must be no smaller than D. The gathered result is
     *     written into this tensor directly and it is returned on the
     *     Python side.
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_MTE2
    mode = al.MODE.SIMD

    def __init__(self, src, index, tile_size, D, out=None):
        assert out is not None, "out buffer is required"
        assert _element_dtype(out) == _element_dtype(src), (
            f"gather_gm_to_ub requires out dtype ({_element_dtype(out)}) "
            f"to match src dtype ({_element_dtype(src)})")
        assert _element_dtype(index) == tl.int32, (f"gather_gm_to_ub requires int32 index, "
                                                   f"got {_element_dtype(index)}")
        # A row that is not a whole number of 32-byte DMA blocks faults the
        # vector core instead of failing, so it is caught here.
        width = _literal(out.shape[1])
        if width is not None:
            row_bytes = width * _element_dtype(out).primitive_bitwidth // 8
            assert row_bytes % 32 == 0, (f"gather_gm_to_ub copies whole 32-byte blocks, so a row of "
                                         f"{width} elements ({row_bytes} bytes) is not supported")
        self.symbol = ("custom_gather_gm_to_ub_" +
                       _gather_dtype_suffix(src, "gather_gm_to_ub", _GATHER_UB_SUFFIX_BY_DTYPE))
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class gather_mask_builtin_pattern:
    """
    /*
     * Function:
     *   Select elements from src operand with built-in fixed patterns, corresponding to the GatherMask in Ascend C API.
     *
     * Inputs:
     *   src0: 1D input tensor in UB storing source.
     *   src1_pattern: built-in fixed patterns.
     *   reduce_mode: selects mask parameter mode.
     *   mask: controls elements involved in computation per iteration.
     *   src0_block_stride: the address stride between different DataBlocks of src0 within the same iteration. (struct GatherMaskParams)
     *   repeat_times: number of iterations. (struct GatherMaskParams)
     *   src0_repeat_stride: address stride of src0 between adjacent iterations. (struct GatherMaskParams)
     *   src1_repeat_stride: address stride of src1 between adjacent iterations. (struct GatherMaskParams)
     *
     * Outputs:
     *   out: required two-element output sequence [dst, rsvd_cnt]
     *     - out[0] / dst: UB float tensor for gather result
     *     - out[1] / rsvd_cnt: number of valid elements in dst
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src0, src1_pattern, reduce_mode, mask, src0_block_stride, repeat_times, src0_repeat_stride,
                 src1_repeat_stride, out=None):
        assert out
        assert len(out) == 2, ("gather_mask_builtin_pattern requires out to be [dst, rsvd_cnt]")
        assert _element_dtype(out[0]) == _element_dtype(src0), (
            f"gather_mask_builtin_pattern requires dst dtype ({_element_dtype(out[0])}) "
            f"to match src0 dtype ({_element_dtype(src0)})")
        assert _element_dtype(out[1]) == tl.int64, (
            f"gather_mask_builtin_pattern only supports int64 rsvd_cnt, got {_element_dtype(out[1])}")
        if _element_dtype(src0) == tl.float16:
            self.symbol = "custom_gather_mask_builtin_pattern_half"
        elif _element_dtype(src0) == tl.bfloat16:
            self.symbol = "custom_gather_mask_builtin_pattern_bf16"
        elif _element_dtype(src0) == tl.uint16:
            self.symbol = "custom_gather_mask_builtin_pattern_ushort"
        elif _element_dtype(src0) == tl.int16:
            self.symbol = "custom_gather_mask_builtin_pattern_short"
        elif _element_dtype(src0) == tl.float32:
            self.symbol = "custom_gather_mask_builtin_pattern_float"
        elif _element_dtype(src0) == tl.uint32:
            self.symbol = "custom_gather_mask_builtin_pattern_uint"
        elif _element_dtype(src0) == tl.int32:
            self.symbol = "custom_gather_mask_builtin_pattern_int"
        else:
            assert False, (f"gather_mask_builtin_pattern src0 does not support dtype {_element_dtype(src0)}")
        self.bitcode = CUSTOM_OPS_BITCODE
        self.extra_buffers = [(tl.float16, 0)]


@al.register_custom_op
class gather_mask_custom_pattern:
    """
    /*
     * Function:
     *   Select elements from src operand with user-defined pattern, corresponding to the GatherMask in Ascend C API.
     *
     * Inputs:
     *   src0: 1D input tensor in UB storing source.
     *   src1_pattern: user-defined pattern.
     *   reduce_mode: selects mask parameter mode.
     *   mask: controls elements involved in computation per iteration.
     *   src0_block_stride: the address stride between different DataBlocks of src0 within the same iteration. (struct GatherMaskParams)
     *   repeat_times: number of iterations. (struct GatherMaskParams)
     *   src0_repeat_stride: address stride of src0 between adjacent iterations. (struct GatherMaskParams)
     *   src1_repeat_stride: address stride of src1 between adjacent iterations. (struct GatherMaskParams)
     *
     * Outputs:
     *   out: required two-element output sequence [dst, rsvd_cnt]
     *     - out[0] / dst: UB float tensor for gather result
     *     - out[1] / rsvd_cnt: number of valid elements in dst
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src0, src1_pattern, reduce_mode, mask, src0_block_stride, repeat_times, src0_repeat_stride,
                 src1_repeat_stride, out=None):
        assert out
        assert len(out) == 2, ("gather_mask_custom_pattern requires out to be [dst, rsvd_cnt]")
        assert _element_dtype(out[0]) == _element_dtype(src0), (
            f"gather_mask_custom_pattern requires dst dtype ({_element_dtype(out[0])}) "
            f"to match src0 dtype ({_element_dtype(src0)})")
        assert _element_dtype(out[1]) == tl.int64, (
            f"gather_mask_custom_pattern only supports int64 rsvd_cnt, got {_element_dtype(out[1])}")
        assert isinstance(src1_pattern, tl.tensor), "gather_mask_custom_pattern requires src1_pattern to be a tensor"
        if _element_dtype(src1_pattern) == tl.uint16:
            if _element_dtype(src0) == tl.float16:
                self.symbol = "custom_gather_mask_custom_pattern_half"
            elif _element_dtype(src0) == tl.bfloat16:
                self.symbol = "custom_gather_mask_custom_pattern_bf16"
            elif _element_dtype(src0) == tl.uint16:
                self.symbol = "custom_gather_mask_custom_pattern_ushort"
            elif _element_dtype(src0) == tl.int16:
                self.symbol = "custom_gather_mask_custom_pattern_short"
            else:
                assert False, "when src1_pattern is uint16_t tensor, src0 only supports dtype half / bfloat16 / uint16 / int16"
        elif _element_dtype(src1_pattern) == tl.uint32:
            if _element_dtype(src0) == tl.float32:
                self.symbol = "custom_gather_mask_custom_pattern_float"
            elif _element_dtype(src0) == tl.uint32:
                self.symbol = "custom_gather_mask_custom_pattern_uint"
            elif _element_dtype(src0) == tl.int32:
                self.symbol = "custom_gather_mask_custom_pattern_int"
            else:
                assert False, "when src1_pattern is uint32_t tensor, src0 only supports dtype float32 / uint32/ int32"
        else:
            assert False, (
                f"gather_mask_custom_pattern src1_pattern does not support dtype {_element_dtype(src1_pattern)}")
        self.bitcode = CUSTOM_OPS_BITCODE
        self.extra_buffers = [(tl.float16, 0)]


@al.register_custom_op
class pair_reduce_sum_continuous_mask:
    """
    /*
     * Function:
     *   Sum pairwise for odd and even elements in continuous mask mode, corresponding to the PairReduceSum in Ascend C API.
     *
     * Inputs:
     *   src: 1D input tensor in UB storing source
     *   repeat_times: repeat times
     *   mask: number of leading consecutive elements for computation
     *   dst_rep_stride: address stride of dst between adjacent iterations
     *   src_blk_stride: data block address stride in one iteration
     *   src_rep_stride: Address stride of src between adjacent iterations
     *
     * Outputs:
     *   out: required UB destination tensor storing output
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src, repeat_times, mask, dst_rep_stride, src_blk_stride, src_rep_stride, out=None):
        assert out
        assert _element_dtype(out) == _element_dtype(src), (
            f"pair_reduce_sum_continuous_mask requires dst dtype ({_element_dtype(out)}) "
            f"to match src dtype ({_element_dtype(src)})")
        if _element_dtype(src) == tl.float16:
            self.symbol = "custom_pair_reduce_sum_continuous_mask_half"
        elif _element_dtype(src) == tl.float32:
            self.symbol = "custom_pair_reduce_sum_continuous_mask_float"
        else:
            assert False, (f"pair_reduce_sum_continuous_mask does not support dtype {_element_dtype(src)} yet")
        self.bitcode = CUSTOM_OPS_BITCODE
        self.extra_buffers = [(tl.float16, 0)]


@al.register_custom_op
class sort32:
    """
    /*
     * Function:
     *   Sort 32 elements in descending order in each repeat, corresponding to the Sort32 in Ascend C API.
     *
     * Inputs:
     *   src0: 1D float input tensor in UB storing value
     *   src1: 1D uint32 input tensor in UB storing index
     *   repeat_times: repeat times
     *
     * Outputs:
     *   out: required UB float destination tensor storing sorted pair [value, index]
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src0, src1, repeat_times, out=None):
        assert _element_dtype(src0) == tl.float32, (f"sort32 only supports fp32 value, got {_element_dtype(src0)}")
        assert _element_dtype(src1) == tl.uint32, (f"sort32 only supports uint32 index, got {_element_dtype(src1)}")
        assert out
        assert _element_dtype(out) == tl.float32, (f"sort32 only supports fp32 out, got {_element_dtype(out)}")
        self.symbol = "custom_sort32"
        self.bitcode = CUSTOM_OPS_BITCODE
        self.extra_buffers = [(tl.float16, 0)]


@al.register_custom_op
class sort_1d_pack:
    """
    /*
     * Function:
     *   Sort a 1D float tensor in UB and, according to sort_impl, select the
     *   matching TopK sort implementation, emitting the best TOPK compact
     *   proposals. Each proposal occupies two float slots holding the value
     *   and, in the second slot, the encoded index.
     *
     * Inputs:
     *   src: 1D float input tensor in UB.
     *   tmp_buf: UB scratch tensor holding intermediate sort/merge results.
     *   descending: sort descending when True, ascending when False.
     *   TOPK: number of proposals to keep.
     *   index_offset: offset added to each raw index.
     *   sort_impl: sort implementation number; the device side picks the
     *     matching sort path from it based on the input size.
     *
     * Outputs:
     *   out: required UB float destination tensor, corresponding to
     *     dst_proposals in the C++ ABI; must hold at least 2 * TOPK float
     *     slots storing the TOPK proposals compactly as
     *     [value, encoded_index]. It is returned on the Python side.
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src, tmp_buf, descending, TOPK, index_offset, sort_impl, out=None):
        assert out
        assert _element_dtype(src) == tl.float32, (f"sort_1d_pack only supports fp32 src, got {_element_dtype(src)}")
        assert _element_dtype(tmp_buf) == tl.float32, (f"sort_1d_pack only supports fp32 tmp_buf, "
                                                       f"got {_element_dtype(tmp_buf)}")
        assert _element_dtype(out) == tl.float32, (f"sort_1d_pack only supports fp32 out, got {_element_dtype(out)}")
        self.symbol = "custom_sort_1d_pack_float"
        self.bitcode = CUSTOM_OPS_BITCODE
        self.extra_buffers = [(tl.float16, 0)]


@al.register_custom_op
class merge_exhaust_sort4:
    """
    /*
     * Function:
     *   Perform one exhaustion-mode merge over up to four sorted proposal
     *   ways in UB, emitting the safely determined sorted prefix and the
     *   number of proposals actually consumed from each way. All offsets
     *   and lengths are counted in proposals, not float slots.
     *
     * Inputs:
     *   src_proposals: UB tensor holding multiple sorted compact proposal
     *     ways.
     *   ways: number of active input ways; must match the number of
     *     non-zero values among len0..len3.
     *   off0, off1, off2, off3: starting offset of each of the four input
     *     ways, in proposals.
     *   len0, len1, len2, len3: number of proposals available in each of
     *     the four input ways; 0 marks the way as inactive.
     *
     * Outputs:
     *   out: required two-element output sequence [dst_proposals,
     *     consumed_out]:
     *     - out[0] / dst_proposals: UB float tensor receiving the safely
     *       determined sorted proposal prefix of the merge, corresponding
     *       to dst_proposals in the C++ ABI.
     *     - out[1] / consumed_out: UB tensor holding at least four int32
     *       elements, recording in order the number of proposals actually
     *       consumed this round from original ways 0 through 3,
     *       corresponding to consumed_out in the C++ ABI.
     *   The Python side returns (dst_proposals, consumed_out) in the same
     *   order.
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src_proposals, ways, off0, off1, off2, off3, len0, len1, len2, len3, out=None):
        assert out
        assert len(out) == 2, ("merge_exhaust_sort4 requires out to be "
                               "[dst_proposals, consumed_out]")
        assert _element_dtype(src_proposals) == tl.float32, (f"merge_exhaust_sort4 only supports fp32 src_proposals, "
                                                             f"got {_element_dtype(src_proposals)}")
        assert _element_dtype(out[0]) == tl.float32, (f"merge_exhaust_sort4 only supports fp32 out[0], "
                                                      f"got {_element_dtype(out[0])}")
        assert _element_dtype(out[1]) == tl.int32, (f"merge_exhaust_sort4 only supports int32 out[1], "
                                                    f"got {_element_dtype(out[1])}")
        self.symbol = "custom_merge_exhaust_sort4_float"
        self.bitcode = CUSTOM_OPS_BITCODE
        self.extra_buffers = [(tl.float16, 0)]


@al.register_custom_op
class mrgsort:
    """
    /*
     * Function:
     *   Arrange and merge up to four arranged potential queues into one queue, corresponding to the MrgSort in Ascend C API.
     *
     * Inputs:
     *   src_proposals: UB tensor holding multiple sorted compact proposal
     *     queues.
     *   off0, off1, off2, off3: starting offset of each of the four input
     *     queues, in proposals.
     *   len0, len1, len2, len3: number of proposals available in each of
     *     the four input queues. (struct MrgSort4Info)
     *   if_exhausted_suspension: judge whether to stop after a queue is exhausted. (struct MrgSort4Info)
     *   valid_bit: judge whether a queue is valid or not. (struct MrgSort4Info)
     *   repeat_times: repeat times. (struct MrgSort4Info)
     *
     * Outputs:
     *   out: UB float destination tensor for the merged proposals
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src_proposals, off0, off1, off2, off3, len0, len1, len2, len3, if_exhausted_suspension,
                 valid_bit, repeat_times, out=None):
        assert _element_dtype(src_proposals) == tl.float32, (
            f"mrgsort only supports fp32 src, got {_element_dtype(src_proposals)}")
        assert out
        assert _element_dtype(out) == tl.float32, (f"mrgsort only supports fp32 out, got {_element_dtype(out)}")
        self.symbol = "custom_mrgsort"
        self.bitcode = CUSTOM_OPS_BITCODE
        self.extra_buffers = [(tl.float16, 0)]


@al.register_custom_op
class unpack_sort:
    """
    /*
     * Function:
     *   Split compactly stored TopK proposals in UB into separate float
     *   values and int32 indices. Each input proposal consists of two
     *   float-sized slots.
     *
     * Inputs:
     *   src_proposals: UB tensor holding at least topk compact proposals;
     *     its valid view must contain exactly 2 * topk float slots.
     *   topk: number of proposals to split.
     *
     * Outputs:
     *   out: required two-element output sequence [dst_value, dst_index]:
     *     - out[0] / dst_value: UB float tensor holding at least topk
     *       elements, receiving the value of each proposal, corresponding
     *       to dst_value in the C++ ABI.
     *     - out[1] / dst_index: UB int32 tensor holding at least topk
     *       elements, receiving the decoded index of each proposal,
     *       corresponding to dst_index in the C++ ABI.
     *   The Python side returns (dst_value, dst_index) in the same order.
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src_proposals, topk, out=None):
        assert out
        assert len(out) == 2, ("unpack_sort requires out to be [dst_value, dst_index]")
        assert _element_dtype(src_proposals) == tl.float32, (f"unpack_sort only supports fp32 src_proposals, "
                                                             f"got {_element_dtype(src_proposals)}")
        assert _element_dtype(out[0]) == tl.float32, (f"unpack_sort only supports fp32 out[0], "
                                                      f"got {_element_dtype(out[0])}")
        assert _element_dtype(out[1]) == tl.int32, (f"unpack_sort only supports int32 out[1], "
                                                    f"got {_element_dtype(out[1])}")
        self.symbol = "custom_unpack_sort_float"
        self.bitcode = CUSTOM_OPS_BITCODE
        self.extra_buffers = [(tl.float16, 0)]


# Mask buffers occupy at least one 32-byte UB block.
def _mask_source_size(src, op_name):
    assert src.dtype in (tl.float16, tl.float32), f"{op_name} requires an fp16/fp32 UB tensor"
    assert len(src.shape) == 1, f"{op_name} requires a 1D source"
    size = src.numel.value
    limit = 32768 if src.dtype == tl.float16 else 4096
    assert 256 <= size <= limit and size & (size - 1) == 0, (
        f"{op_name} requires a power-of-two source size in [256, {limit}]")
    return size


def _check_mask_buffer(mask, size, op_name):
    assert mask.dtype in (tl.uint16, tl.uint32), f"{op_name} requires a uint16/uint32 bitmask"
    width = 16 if mask.dtype == tl.uint16 else 32
    assert len(mask.shape) == 1 and mask.numel.value == size // width, (
        f"{op_name} requires a 1D bitmask with {size // width} elements")


@al.register_custom_op
class flip:
    """Reverse a 2D UB tile along its last dimension.

    Vectorized replacement for the meta-op library flip_1d scalar loop.
    Two NCHW-convert transpose passes (scatter_vnchwconv_b16/b32) run
    src -> tmp -> dst, each feeding src 32-byte rows in reverse order and
    dst rows in forward order; the composition is the full reversal of
    every 512B (2-byte dtypes) / 256B (4-byte dtypes) chunk, and repeat
    strides walk the chunks of a row (or a contiguous multi-row tile) in
    two instruction sequences. Shapes the transpose cannot cover
    (2-byte dtypes below 256 elements per row, 4-byte dtypes below 64,
    non-unit or unaligned strides, 1/8-byte dtypes) fall back to the same
    scalar loop as the library op. The op inserts no pipeline barrier;
    ordering is the caller's responsibility.

    Inputs:
      src: 2D UB tensor; the last dim must be fully covered by the tile.
      tmp: 2D UB scratch tensor of the same dtype as src providing at
        least 512 bytes (e.g. shape (1, 256) for 2-byte dtypes); used as
        the fixed intermediate of the per-chunk transpose pair and
        untouched by the scalar fallback.

    Outputs:
      out: required 2D UB destination tensor, same dtype and shape as src.
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src, tmp, out=None):
        assert out is not None, "flip requires an out buffer"
        assert _element_dtype(out) == _element_dtype(src) == _element_dtype(tmp), (
            f"flip requires out/tmp dtype ({_element_dtype(out)}/{_element_dtype(tmp)}) "
            f"to match src dtype ({_element_dtype(src)})")
        assert len(src.shape) == 2, f"flip requires a 2D tile, got shape {src.shape}"
        assert len(out.shape) == 2, f"flip requires a 2D out tile, got shape {out.shape}"
        assert out.shape == src.shape, (f"flip requires out shape ({out.shape}) to match src shape ({src.shape})")
        assert len(tmp.shape) == 2, f"flip requires a 2D tmp tile, got shape {tmp.shape}"
        tmp_bytes = tmp.numel.value * _element_dtype(tmp).primitive_bitwidth // 8
        assert tmp_bytes >= 512, (f"flip requires a tmp buffer of at least 512 bytes, "
                                  f"got {tmp_bytes}")
        dtype = _element_dtype(src)
        suffix_by_dtype = {
            tl.float16: "half",
            tl.bfloat16: "bf16",
            tl.float32: "float",
            tl.int16: "short",
            tl.uint16: "ushort",
            tl.int32: "int",
            tl.uint32: "uint",
            tl.int8: "char",
            tl.uint8: "uchar",
            tl.int64: "long",
            tl.uint64: "ulong",
        }
        suffix = suffix_by_dtype.get(dtype)
        assert suffix is not None, f"flip does not support dtype {dtype}"
        self.symbol = "custom_flip_" + suffix
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class compare_scalar:
    """Packed scalar comparison of contiguous FP16/FP32 UB values.

    Based on CANN 9.1 `dav_c220/kernel_operator_vec_cmp_impl.h`
    CompareScalarCompute / VcmpvsIntrinsicsImpl (CompareScalar Level 2). All
    parameters of that API are exposed: cmpMode is the CANN CMPMODE value
    0=LT, 1=GT, 2=EQ, 3=LE, 4=GE, 5=NE (utils/kernel_utils_mode.h); count is
    the number of compared elements and must equal the source size. scalar is
    passed as FP32 and rounded to the source dtype before comparison.
    Required out: uint16[N/16], or uint32[N/32] for FP32 sources. The uint32
    form feeds gather_mask_custom_pattern without repacking. FP32 sizes:
    powers of two 256..4096; FP16: 256..32768. Bit i records the predicate
    for element i, least-significant bit first. All bits are defined.
    Inputs/outputs must be 32-byte aligned and disjoint. The op inserts no
    pipeline barrier; ordering is the caller's responsibility.
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src, scalar, cmpMode, count, out=None):
        assert out is not None, "compare_scalar requires an output bitmask"
        size = _mask_source_size(src, "compare_scalar")
        assert isinstance(
            cmpMode, int) and 0 <= cmpMode <= 5, ("compare_scalar cmpMode must be a compile-time CANN CMPMODE value "
                                                  "0=LT, 1=GT, 2=EQ, 3=LE, 4=GE, 5=NE")
        assert isinstance(count, int) and count == size, (
            f"compare_scalar count must be a compile-time element count equal to the source size ({size})")
        assert src.dtype == tl.float32 or out.dtype == tl.uint16, "FP16 comparison requires a uint16 mask"
        _check_mask_buffer(out, count, "compare_scalar")
        self.arg_type["scalar"] = tl.float32
        self.arg_type["cmpMode"] = tl.int32
        self.arg_type["count"] = tl.int32
        suffix = "half" if src.dtype == tl.float16 else "float"
        if out.dtype == tl.uint32:
            suffix += "_mask32"
        self.symbol = "custom_compare_scalar_" + suffix
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class cast_int4_to_fp16:
    """Unpack signed INT4 values from a 1D uint8 UB tensor into FP16.

    Based on CANN 9.1 `dav_c220/kernel_operator_vec_vconv_impl.h` CastImpl
    (Cast Level 2) and its int4b_t -> half specialization. All parameters of
    that API are exposed: roundMode must be CAST_NONE (0), the only mode
    supported from int4b_t to half on this device; count is the number of
    output FP16 elements and must equal 2 * N. src: uint8[N] in UB, N a
    power of two from 32 through 8192 bytes. Required out: float16[2*N] in
    UB. Each source byte encodes two signed two's-complement values in
    [-8, 7]; the low nibble is emitted first. All output elements are
    defined. No zero-point, scale or layout conversion is applied. Inputs
    and outputs must be contiguous, 32-byte aligned and disjoint. GM
    accesses stay in the caller. The op inserts no pipeline barrier beyond
    the mask set/restore of the reference implementation; ordering is the
    caller's responsibility.
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_V
    mode = al.MODE.SIMD

    def __init__(self, src, roundMode, count, out=None):
        assert out is not None, "cast_int4_to_fp16 requires an output buffer"
        assert src.dtype == tl.uint8 and len(src.shape) == 1, ("cast_int4_to_fp16 requires a 1D uint8 UB source")
        size = src.numel.value
        assert size in (32, 64, 128, 256, 512, 1024, 2048, 4096,
                        8192), ("cast_int4_to_fp16 requires a power-of-two byte count in [32, 8192]")
        assert isinstance(roundMode, int) and roundMode == 0, (
            "cast_int4_to_fp16 only supports RoundMode::CAST_NONE (0) from int4b_t to half on this device")
        assert isinstance(count, int) and count == 2 * size, (
            f"cast_int4_to_fp16 count must be a compile-time output element count equal to 2 * N ({2 * size})")
        assert out.dtype == tl.float16 and len(out.shape) == 1 and out.numel.value == count, (
            "cast_int4_to_fp16 requires a 1D float16 output with twice the source element count")
        self.arg_type["roundMode"] = tl.int32
        self.arg_type["count"] = tl.int32
        self.symbol = "custom_cast_int4_to_fp16"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class dequant_e4m3_ue8m0_rows:
    """
    /*
     * Function:
     *   Dequantise rows of a paged FP8 KV cache into a BF16 tile in GM. The
     *   record format is fixed: 448 e4m3 values, then 64 BF16 values copied
     *   through untouched, for 512 output columns per row. A page holds
     *   page_slots records of record_bytes each, followed at scale_offset by
     *   eight bytes per token: seven ue8m0 group scales and one pad byte, one
     *   scale per 64 e4m3 values. Only the page geometry is parameterised, so
     *   one operator serves any paged cache packing that record.
     *
     *   The row map is passed rather than resolved addresses because the run
     *   length of each physical run is folded into its slot's high bits
     *   (run = location / page_slots): one run becomes one DMA burst, so a
     *   sixteen-row tile of consecutive slots issues one copy instead of
     *   sixteen. Resolving the map outside the operator would lose that.
     *
     * Inputs:
     *   win_pool: GM pool the leading win_count rows index.
     *   cmp_pool: GM pool the trailing rows index; may alias win_pool.
     *   pages: GM 2D int32 page numbers, shape (N, 1).
     *   slots: GM 2D int32 slot numbers with the run length in the high bits,
     *     shape (N, 1). A run is clamped to at least one slot and to the end
     *     of its own page, so a map that folds no run length (run = 0) still
     *     advances and a long run never bursts into the page's scale block;
     *     a run is only ever meant to span slots that are contiguous inside
     *     one physical page.
     *   first_row: first logical row of this tile.
     *   win_count: rows before the pool switch.
     *   count: valid rows; rows at or past it are zeroed.
     *   page_stride: bytes per page.
     *   record_bytes: bytes per token record; 576 is the only supported
     *     value, since the vector stage and the scratch capacity are sized
     *     for that record.
     *   scale_offset: byte offset of the scale block inside a page.
     *   page_slots: records per page.
     *   window_extent: logical rows the window region spans in the map.
     *
     * Outputs:
     *   dst: GM 2D bf16 tile, (rows, 512), written in place. It is a
     *     trailing positional operand rather than an `out=` entry, because it
     *     is a block pointer into GM and hivm.custom accepts only a tensor or
     *     a memref as an output operand.
     *   scratch: UB 2D bf16 workspace, (rows, 832). It is the operator's
     *     working storage rather than a result, and its contents are not
     *     defined on return; the caller passes it because the caller owns the
     *     UB allocation.
     */
    """

    core = al.CORE.VECTOR
    pipe = al.PIPE.PIPE_MTE3
    mode = al.MODE.SIMD

    def __init__(self, win_pool, cmp_pool, pages, slots, first_row: tl.int64, win_count: tl.int64, count: tl.int64,
                 page_stride: tl.int64, record_bytes: tl.int64, scale_offset: tl.int64, page_slots: tl.int64,
                 window_extent: tl.int64, dst=None, scratch=None):
        assert dst is not None, "dequant_e4m3_ue8m0_rows requires a destination tile"
        assert scratch is not None, "dequant_e4m3_ue8m0_rows requires a UB scratch tensor"
        assert _element_dtype(dst) == tl.bfloat16, (
            f"dequant_e4m3_ue8m0_rows only supports bf16 out[0], got {_element_dtype(dst)}")
        assert _element_dtype(scratch) == tl.bfloat16, (
            f"dequant_e4m3_ue8m0_rows only supports bf16 out[1], got {_element_dtype(scratch)}")
        assert _element_dtype(pages) == tl.int32 and _element_dtype(slots) == tl.int32, (
            "dequant_e4m3_ue8m0_rows requires int32 page and slot maps")
        # The scale reduction compacts eight rows per issue, and the scratch
        # holds 512 output columns, 16 scale slots and the packed record.
        rows = scratch.shape[0]
        assert rows % 8 == 0, (f"dequant_e4m3_ue8m0_rows needs a row count that is a multiple "
                               f"of eight, got {rows}")
        assert scratch.shape[1] == 832, (f"dequant_e4m3_ue8m0_rows requires a 832-column scratch, "
                                         f"got {scratch.shape[1]}")
        # The record itself is fixed, not only its field layout: the vector
        # stage reads it with an 18-block source repeat stride and the scratch
        # holds 608 raw bytes per row, so only the page geometry around the
        # record is a parameter.
        record = _literal(record_bytes)
        assert record is None or record == 576, (f"dequant_e4m3_ue8m0_rows only supports the fixed 576-byte record "
                                                 f"(448 e4m3 values and 64 bf16 values), got {record}")
        slots = _literal(page_slots)
        assert slots is None or slots > 0, (f"dequant_e4m3_ue8m0_rows needs at least one record per page, "
                                            f"got {slots}")
        offset, stride = _literal(scale_offset), _literal(page_stride)
        if None not in (slots, record, offset):
            assert offset >= slots * record, (f"dequant_e4m3_ue8m0_rows reads the scale block at "
                                              f"{offset}, which is inside the {slots} x {record} byte "
                                              f"record area")
        if None not in (slots, offset, stride):
            assert stride >= offset + slots * 8, (f"dequant_e4m3_ue8m0_rows reads eight scale bytes per "
                                                  f"token at {offset}, which does not fit in a "
                                                  f"{stride}-byte page")
        self.symbol = "custom_dequant_e4m3_ue8m0_rows_bf16"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class mma_m64_tile:
    """
    /*
     * Function:
     *   One M64 MMA per call, with both operands double-buffered in L1.
     *   kind 0 multiplies a [64, 512] A tile by a [n, 512] B tile transposed;
     *   kind 1 multiplies a [64, n] A tile by the B tile already resident in
     *   L1, so a tile crosses GM once for both products. M is 64 and K is
     *   512: both are woven into the L0 capacity arithmetic and the L1
     *   offsets. n must be a multiple of 16.
     *
     * Inputs:
     *   a: GM 2D bf16 left operand.
     *   b: GM 2D bf16 right operand; read on kind 0 and reused on kind 1.
     *   n: tile length.
     *   kind: 0 for the transposed product, 1 for the resident one.
     *   step: selects the L1 bank pair, so the caller can overlap tiles.
     *   final_step: non-zero drains the mailbox on the last call.
     *
     * Outputs:
     *   dst: GM 2D fp32 result, written in place. It is a trailing
     *     positional operand rather than an `out=` entry, because it is a
     *     block pointer into GM and hivm.custom accepts only a tensor or a
     *     memref as an output operand.
     *
     * On-chip resources:
     *   The operator addresses L1 and L0C directly: two 64 KiB query banks
     *   from 0, two n-column B banks above them, the kind 1 A tile at
     *   480 KiB, and one L0C accumulator from 0. They are not reserved with
     *   the compiler, so for the whole lifetime of the kernel it owns L1 and
     *   L0C and cannot share them with any other cube computation (a tl.dot
     *   included). n <= 176 follows from that map.
     */
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_M
    mode = al.MODE.SIMD

    def __init__(self, a, b, n: tl.int64, kind: tl.int64, step: tl.int64, final_step: tl.int64, dst=None):
        assert dst is not None, "mma_m64_tile requires a destination buffer"
        assert kind in (0, 1), f"mma_m64_tile kind must be 0 or 1, got {kind}"
        assert _element_dtype(a) == tl.bfloat16 and _element_dtype(b) == tl.bfloat16, (
            "mma_m64_tile requires bf16 operands")
        assert _element_dtype(dst) == tl.float32, (f"mma_m64_tile accumulates in fp32, got {_element_dtype(dst)}")
        # The operator takes its L1 and L0C banks at fixed addresses, so the
        # shape is what keeps them apart: two 64 KiB query banks, then two
        # n-column B banks, below the kind-1 A tile at 480 KiB.
        length = _literal(n)
        if length is not None:
            assert length > 0 and length % 16 == 0, (f"mma_m64_tile needs a tile length that is a positive "
                                                     f"multiple of 16, got {length}")
            assert 128 + 2 * length <= 480, (f"mma_m64_tile keeps two {length}-column B banks in L1 above "
                                             f"two 64 KiB query banks, which leaves nothing for the A tile "
                                             f"at 480 KiB; the limit is 176 columns")
        self.symbol = "custom_mma_m64_tile_bf16"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class mma_m64_resident:
    """
    /*
     * Function:
     *   M64 MMA keeping persistent_cols output columns resident in L0C across
     *   a queue of tiles, so a running sum is never written to GM and read
     *   back. kind 0 multiplies a [64, 512] A tile by a [bn, 512] B tile
     *   transposed; kind 1 multiplies a [64, bn] A tile by the resident B
     *   tile, accumulating the first persistent_cols columns into the bank
     *   that survives the call and sending the remaining 512 -
     *   persistent_cols columns out through the per-tile mailbox. M is 64 and
     *   K is 512, as for mma_m64_tile; bn and persistent_cols must be
     *   multiples of 16.
     *
     * Inputs:
     *   a: GM 2D bf16 left operand.
     *   b: GM 2D bf16 right operand for this tile.
     *   next_b: GM 2D bf16 right operand for the following tile; read only
     *     when the prefetch bit is set.
     *   bn: tile length.
     *   kind: 0 for the transposed product, 1 for the resident one.
     *   tile: queue position; selects the L1 bank.
     *   flags: bit 0 final tile of the queue (drain the mailbox), bit 1 first
     *     tile of a request (reload A and initialize), bit 2 last tile of a
     *     request (flush the resident columns), bit 3 prefetch next_b into
     *     the following L1 bank. Bit 3 has to stay constant for the whole
     *     program queue: a prefetching tile consumes the MTE2 ready event its
     *     predecessor set, so switching it on mid-queue waits on an event
     *     nothing set, and switching it off leaves one unconsumed. The other
     *     three bits are per-tile. A B bank becomes ready when its own load
     *     (or the previous tile's prefetch) completes and is free again once
     *     the kind 1 MMA of the tile that rings onto it has issued, which is
     *     what the three-bank ring spaces out; the first tile of the queue
     *     loads its own bank and the last one does not prefetch.
     *   persistent_cols: resident width.
     *
     * Outputs:
     *   dst: GM 2D fp32 result, written in place. It is a trailing
     *     positional operand rather than an `out=` entry, because it is a
     *     block pointer into GM and hivm.custom accepts only a tensor or a
     *     memref as an output operand.
     *
     * On-chip resources:
     *   The operator addresses L1 and L0C directly: a 64 KiB query bank from
     *   0, a ring of three bn-column B banks above it, the A tile at 480 KiB,
     *   the resident accumulator in L0C from 0 and the per-tile one from
     *   96 KiB. They are not reserved with the compiler, so for the whole
     *   lifetime of the kernel it owns L1, L0C and the cube's event ids, and
     *   cannot share them with any other cube computation (a tl.dot
     *   included). bn <= 128 and persistent_cols == 384 follow from that map.
     */
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_M
    mode = al.MODE.SIMD

    def __init__(self, a, b, next_b, bn: tl.int64, kind: tl.int64, tile: tl.int64, flags: tl.int64,
                 persistent_cols: tl.int64, dst=None):
        assert dst is not None, "mma_m64_resident requires a destination buffer"
        assert kind in (0, 1), f"mma_m64_resident kind must be 0 or 1, got {kind}"
        assert _element_dtype(a) == tl.bfloat16 and _element_dtype(b) == tl.bfloat16, (
            "mma_m64_resident requires bf16 operands")
        assert _element_dtype(dst) == tl.float32, (f"mma_m64_resident accumulates in fp32, "
                                                   f"got {_element_dtype(dst)}")
        # Fixed on-chip addresses again: in L1 a 64 KiB query bank, then a ring
        # of three bn-column B banks, below the A tile at 480 KiB; in L0C the
        # resident accumulator from 0 and the per-tile one from 96 KiB, which
        # has 32 KiB for the 512 - persistent_cols columns it carries.
        length = _literal(bn)
        if length is not None:
            assert length > 0 and length % 16 == 0, (f"mma_m64_resident needs a tile length that is a "
                                                     f"positive multiple of 16, got {length}")
            assert 64 + 3 * length <= 480, (f"mma_m64_resident rings three {length}-column B banks in L1 "
                                            f"above a 64 KiB query bank, which leaves nothing for the A "
                                            f"tile at 480 KiB")
            assert 256 * length <= 32 * 1024, (f"mma_m64_resident writes a kind 0 tile of {length} columns "
                                               f"into the 32 KiB of L0C above the resident accumulator; "
                                               f"the limit is 128 columns")
        resident = _literal(persistent_cols)
        if resident is not None:
            assert resident % 16 == 0, (f"mma_m64_resident needs a resident width that is a multiple of "
                                        f"16, got {resident}")
            assert 256 * resident <= 96 * 1024 and 256 * (512 - resident) <= 32 * 1024, (
                f"mma_m64_resident splits L0C into 96 KiB of resident columns and 32 KiB for the "
                f"remaining 512 - persistent_cols, which admits persistent_cols = 384 only, "
                f"got {resident}")
        self.symbol = "custom_mma_m64_resident_bf16"
        self.bitcode = CUSTOM_OPS_BITCODE
