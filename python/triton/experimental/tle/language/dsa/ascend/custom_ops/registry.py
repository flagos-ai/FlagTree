# Copyright 2026- Xcoresigma Technology Co., Ltd
from pathlib import Path

import triton.language as tl
import triton.language.extra.cann.extension as al

CUSTOM_OPS_BITCODE = str(Path(__file__).with_name("custom_ops.bc").resolve())

_GATHER_SUFFIX_BY_DTYPE = {tl.float16: "half", tl.bfloat16: "bf16"}


def _element_dtype(value):
    # Block-pointer tensors (tl.make_block_ptr) carry a nested dtype:
    # pointer<block<[shape], dtype>>. Unwrap element_ty down to the scalar.
    dtype = value.dtype
    while hasattr(dtype, "element_ty"):
        dtype = dtype.element_ty
    return dtype


def _gather_dtype_suffix(value, op_name):
    dtype = _element_dtype(value)
    suffix = _GATHER_SUFFIX_BY_DTYPE.get(dtype)
    assert suffix is not None, (f"{op_name} only supports fp16/bf16, got {dtype}")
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
     *   On the VECTOR core, gather fp16/bf16 rows from a row-contiguous 2D
     *   GM tensor by index and write them into a UB tensor. Output row i
     *   comes from source row index[i]; adjacent indices
     *   (index[i + 1] == index[i] + 1) are merged into a single two-row DMA
     *   copy.
     *
     * Inputs:
     *   src: row-contiguous 2D fp16/bf16 source tensor in GM.
     *   index: 2D int32 index tensor in GM (shape (N, 1), stride (1, 1));
     *     output row i takes its data from source row index[i] (0-based row
     *     number); the starting offset of the indices is expressed through
     *     the block ptr offsets, so no extra parameter is needed.
     *   tile_size: number of data rows to gather.
     *   D: number of fp16/bf16 elements copied from each source row.
     *
     * Outputs:
     *   out: required 2D UB fp16/bf16 destination tensor (same dtype as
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
        self.symbol = ("custom_gather_gm_to_ub_" + _gather_dtype_suffix(src, "gather_gm_to_ub"))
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


_ND2NZ_SUFFIX_BY_DTYPE = {
    tl.int8: "b8",
    tl.uint8: "b8",
    tl.float16: "b16",
    tl.bfloat16: "b16",
    tl.int16: "b16",
    tl.uint16: "b16",
    tl.int32: "b32",
    tl.uint32: "b32",
    tl.float32: "b32",
}

_LOAD_DATA_SUFFIX_BY_DTYPE = {
    tl.int8: "s8",
    tl.uint8: "u8",
    tl.float16: "f16",
    tl.bfloat16: "bf16",
    tl.int16: "f16",
    tl.uint16: "f16",
    tl.float32: "f32",
}

_LOAD_DATA_TRANSPOSE_SUFFIX_BY_DTYPE = {
    tl.int8: "s8",
    tl.uint8: "u8",
    tl.float16: "f16",
    tl.bfloat16: "bf16",
    tl.float32: "f32",
}

_FIXPIPE_SUFFIX_BY_SRC_AND_QUANT = {
    (tl.int32, 0): "s32_noquant",
    (tl.int32, 11): "s32_deqf16",
    (tl.float32, 0): "f32_noquant",
    (tl.float32, 1): "f32_f322f16",
    (tl.float32, 16): "f32_f322bf16",
}

_CUBE_HARD_EVENT_SUFFIX = {
    0: "mte2_mte1",
    1: "mte1_mte2",
    2: "mte1_m",
    3: "m_mte1",
    14: "mte2_m",
    15: "m_mte2",
    17: "m_fix",
    18: "fix_m",
    23: "s_mte2",
    24: "mte2_s",
    27: "mte2_fix",
    28: "fix_mte2",
    29: "fix_s",
    30: "m_s",
    32: "mte1_fix",
    33: "fix_mte1",
    34: "fix_fix",
}

_CUBE_PIPE_BARRIER_SUFFIX = {
    0: "s",
    2: "m",
    3: "mte1",
    4: "mte2",
    6: "all",
    10: "fix",
}


def _check_bool_arg(value, arg_name, op_name):
    assert not isinstance(value, int) or isinstance(
        value, bool), (f"{op_name} requires {arg_name} to be a Python bool or tensor, got int {value!r}")


@al.register_custom_op
class data_copy_gm2l1_nd2nz:
    """AscendC DataCopy<T>(dstL1, srcGM, Nd2NzParams) (GM ND -> L1 NZ).

    Matches CANN 9.1 `dav_c220/kernel_operator_data_copy_impl.h`
    DataCopyGM2L1ND2NZImplBase. `src` is a 64-bit GM byte address; `out` is a
    required 1D..4D L1 (#cbuf) tensor (or subview) of int8/uint8/fp16/bf16/
    int16/uint16/int32/uint32/fp32 elements. The 8 remaining parameters match
    `AscendC::Nd2NzParams` in declaration order, types, and units.

    Declared with pipe=PIPE_MTE1 so BiShengIR preserves the L1 (#cbuf) output
    memref without inserting an unsupported hivm.hir.load; hardware execution
    runs on PIPE_MTE2. No pipeline sync is inserted; the caller owns MTE2/MTE1
    synchronization.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_MTE1
    mode = al.MODE.SIMD

    def __init__(self, src: tl.uint64, ndNum: tl.uint16, nValue: tl.uint16, dValue: tl.uint16,
                 srcNdMatrixStride: tl.uint16, srcDValue: tl.uint16, dstNzC0Stride: tl.uint16, dstNzNStride: tl.uint16,
                 dstNzMatrixStride: tl.uint16, out=None):
        assert out is not None, "data_copy_gm2l1_nd2nz requires an L1 out buffer"
        rank = len(out.shape)
        assert 1 <= rank <= 4, f"data_copy_gm2l1_nd2nz supports 1D..4D L1 tensors, got {rank}D"
        dtype = _element_dtype(out)
        suffix = _ND2NZ_SUFFIX_BY_DTYPE.get(dtype)
        assert suffix is not None, f"data_copy_gm2l1_nd2nz does not support dtype {dtype}"
        self.symbol = f"custom_data_copy_gm2l1_nd2nz_{suffix}_r{rank}"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class load_data_l12l0a:
    """AscendC LoadData<T>(dstL0A, srcL1, LoadData2DParams) (L1 -> L0A).

    Matches CANN 9.1 `dav_c220/kernel_operator_mm_impl.h` LoadData2DL12L0ACal.
    `dst` is a 32-bit L0A byte offset; `src` is a 1D..4D L1 (#cbuf) tensor.
    The remaining arguments expose every `AscendC::LoadData2DParams` field in
    struct declaration order, types, and units. `addrMode` must be 0 (inc) on
    dav-c220. No value is returned and no pipeline sync is inserted.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_MTE1
    mode = al.MODE.SIMD

    def __init__(self, dst: tl.uint32, src, startIndex: tl.uint16, dstGap: tl.uint16, srcStride: tl.uint16,
                 ifTranspose: tl.int1, repeatTimes: tl.uint8, sid: tl.uint8, addrMode: tl.uint8):
        rank = len(src.shape)
        assert 1 <= rank <= 4, f"load_data_l12l0a supports 1D..4D L1 sources, got {rank}D"
        dtype = _element_dtype(src)
        suffix = _LOAD_DATA_SUFFIX_BY_DTYPE.get(dtype)
        assert suffix is not None, f"load_data_l12l0a does not support dtype {dtype}"
        _check_bool_arg(ifTranspose, "ifTranspose", "load_data_l12l0a")
        assert not isinstance(addrMode, int) or addrMode == 0, (
            f"load_data_l12l0a only supports addrMode=0 (inc) on dav-c220, got {addrMode}")
        self.symbol = f"custom_load_data_l12l0a_{suffix}_r{rank}"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class load_data_l12l0b:
    """AscendC LoadData<T>(dstL0B, srcL1, LoadData2DParams) (L1 -> L0B).

    Matches CANN 9.1 `dav_c220/kernel_operator_mm_impl.h` LoadData2DL12L0BCal.
    `dst` is a 32-bit L0B byte offset; `src` is a 1D..4D L1 (#cbuf) tensor.
    The remaining arguments expose every `AscendC::LoadData2DParams` field in
    struct declaration order, types, and units. `addrMode` must be 0 (inc) on
    dav-c220. No value is returned and no pipeline sync is inserted.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_MTE1
    mode = al.MODE.SIMD

    def __init__(self, dst: tl.uint32, src, startIndex: tl.uint16, dstGap: tl.uint16, srcStride: tl.uint16,
                 ifTranspose: tl.int1, repeatTimes: tl.uint8, sid: tl.uint8, addrMode: tl.uint8):
        rank = len(src.shape)
        assert 1 <= rank <= 4, f"load_data_l12l0b supports 1D..4D L1 sources, got {rank}D"
        dtype = _element_dtype(src)
        suffix = _LOAD_DATA_SUFFIX_BY_DTYPE.get(dtype)
        assert suffix is not None, f"load_data_l12l0b does not support dtype {dtype}"
        _check_bool_arg(ifTranspose, "ifTranspose", "load_data_l12l0b")
        assert not isinstance(addrMode, int) or addrMode == 0, (
            f"load_data_l12l0b only supports addrMode=0 (inc) on dav-c220, got {addrMode}")
        self.symbol = f"custom_load_data_l12l0b_{suffix}_r{rank}"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class load_data_l12l0b_transpose:
    """AscendC LoadDataWithTranspose<T>(dstL0B, srcL1, LoadData2dTransposeParams).

    Matches CANN 9.1 `dav_c220/kernel_operator_mm_impl.h`
    LoadData2DL12L0BTransposeCal. `dst` is a 32-bit L0B byte offset; `src` is a
    1D..4D L1 (#cbuf) tensor. The remaining arguments expose every
    `AscendC::LoadData2dTransposeParams` field in struct declaration order,
    types, and units. `addrMode` must be 0 (inc) on dav-c220. No value is
    returned and no pipeline sync is inserted.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_MTE1
    mode = al.MODE.SIMD

    def __init__(self, dst: tl.uint32, src, startIndex: tl.uint16, repeatTimes: tl.uint8, srcStride: tl.uint16,
                 dstGap: tl.uint16, dstFracGap: tl.uint16, addrMode: tl.uint8):
        rank = len(src.shape)
        assert 1 <= rank <= 4, f"load_data_l12l0b_transpose supports 1D..4D L1 sources, got {rank}D"
        dtype = _element_dtype(src)
        suffix = _LOAD_DATA_TRANSPOSE_SUFFIX_BY_DTYPE.get(dtype)
        assert suffix is not None, f"load_data_l12l0b_transpose does not support dtype {dtype}"
        assert not isinstance(addrMode, int) or addrMode == 0, (
            f"load_data_l12l0b_transpose only supports addrMode=0 (inc) on dav-c220, got {addrMode}")
        self.symbol = f"custom_load_data_l12l0b_transpose_{suffix}_r{rank}"
        self.bitcode = CUSTOM_OPS_BITCODE


def _validate_mmad_common(op_name, expected_out_dtype, isBias, fmOffset, enSsparse, enWinogradA, enWinogradB,
                          kDirectionAlign, cmatrixSource, cmatrixInitVal, out):
    assert out is not None, f"{op_name} requires an L0C out buffer"
    rank = len(out.shape)
    assert 1 <= rank <= 3, f"{op_name} supports 1D..3D L0C tensors, got {rank}D"
    out_dtype = _element_dtype(out)
    assert out_dtype == expected_out_dtype, f"{op_name} requires {expected_out_dtype} L0C out, got {out_dtype}"
    for val, name in ((isBias, "isBias"), (enSsparse, "enSsparse"), (enWinogradA, "enWinogradA"),
                      (enWinogradB, "enWinogradB"), (kDirectionAlign, "kDirectionAlign"),
                      (cmatrixSource, "cmatrixSource"), (cmatrixInitVal, "cmatrixInitVal")):
        _check_bool_arg(val, name, op_name)
    assert not isinstance(fmOffset, int) or fmOffset == 0, f"{op_name} requires fmOffset=0 on dav-c220, got {fmOffset}"
    assert not isinstance(enSsparse, bool) or not enSsparse, f"{op_name} does not support structured sparsity"
    assert not isinstance(enWinogradA, bool) or not enWinogradA, f"{op_name} requires enWinogradA=False"
    assert not isinstance(enWinogradB, bool) or not enWinogradB, f"{op_name} requires enWinogradB=False"
    return rank


@al.register_custom_op
class mmad_s8:
    """AscendC Mmad<int32_t, int8_t, int8_t>(dstL0C, fmL0A, filterL0B, MmadParams).

    Matches CANN 9.1 `dav_c220/kernel_operator_mm_impl.h` MmadCal. `fm` and
    `filter` are 32-bit L0A/L0B byte offsets; `out` is a required 1D..3D int32
    L0C (#cc) tensor. The 12 middle arguments expose every `AscendC::MmadParams`
    field in struct declaration order, types, and units. No pipeline sync is
    inserted.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_M
    mode = al.MODE.SIMD

    def __init__(self, fm: tl.uint32, filter: tl.uint32, m: tl.uint16, n: tl.uint16, k: tl.uint16, isBias: tl.int1,
                 fmOffset: tl.int32, enSsparse: tl.int1, enWinogradA: tl.int1, enWinogradB: tl.int1, unitFlag: tl.uint8,
                 kDirectionAlign: tl.int1, cmatrixSource: tl.int1, cmatrixInitVal: tl.int1, out=None):
        rank = _validate_mmad_common("mmad_s8", tl.int32, isBias, fmOffset, enSsparse, enWinogradA, enWinogradB,
                                     kDirectionAlign, cmatrixSource, cmatrixInitVal, out)
        self.symbol = f"custom_mmad_s8_r{rank}"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class mmad_f16:
    """AscendC Mmad<float, half, half>(dstL0C, fmL0A, filterL0B, MmadParams).

    Matches CANN 9.1 `dav_c220/kernel_operator_mm_impl.h` MmadCal. `fm` and
    `filter` are 32-bit L0A/L0B byte offsets; `out` is a required 1D..3D fp32
    L0C (#cc) tensor. Parameter order matches `AscendC::MmadParams`.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_M
    mode = al.MODE.SIMD

    def __init__(self, fm: tl.uint32, filter: tl.uint32, m: tl.uint16, n: tl.uint16, k: tl.uint16, isBias: tl.int1,
                 fmOffset: tl.int32, enSsparse: tl.int1, enWinogradA: tl.int1, enWinogradB: tl.int1, unitFlag: tl.uint8,
                 kDirectionAlign: tl.int1, cmatrixSource: tl.int1, cmatrixInitVal: tl.int1, out=None):
        rank = _validate_mmad_common("mmad_f16", tl.float32, isBias, fmOffset, enSsparse, enWinogradA, enWinogradB,
                                     kDirectionAlign, cmatrixSource, cmatrixInitVal, out)
        self.symbol = f"custom_mmad_f16_r{rank}"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class mmad_bf16:
    """AscendC Mmad<float, bfloat16_t, bfloat16_t>(dstL0C, fmL0A, filterL0B, MmadParams).

    Matches CANN 9.1 `dav_c220/kernel_operator_mm_impl.h` MmadCal. `fm` and
    `filter` are 32-bit L0A/L0B byte offsets; `out` is a required 1D..3D fp32
    L0C (#cc) tensor. Parameter order matches `AscendC::MmadParams`.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_M
    mode = al.MODE.SIMD

    def __init__(self, fm: tl.uint32, filter: tl.uint32, m: tl.uint16, n: tl.uint16, k: tl.uint16, isBias: tl.int1,
                 fmOffset: tl.int32, enSsparse: tl.int1, enWinogradA: tl.int1, enWinogradB: tl.int1, unitFlag: tl.uint8,
                 kDirectionAlign: tl.int1, cmatrixSource: tl.int1, cmatrixInitVal: tl.int1, out=None):
        rank = _validate_mmad_common("mmad_bf16", tl.float32, isBias, fmOffset, enSsparse, enWinogradA, enWinogradB,
                                     kDirectionAlign, cmatrixSource, cmatrixInitVal, out)
        self.symbol = f"custom_mmad_bf16_r{rank}"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class mmad_f32:
    """AscendC Mmad<float, float, float>(dstL0C, fmL0A, filterL0B, MmadParams).

    Matches CANN 9.1 `dav_c220/kernel_operator_mm_impl.h` MmadCal. `fm` and
    `filter` are 32-bit L0A/L0B byte offsets; `out` is a required 1D..3D fp32
    L0C (#cc) tensor. Parameter order matches `AscendC::MmadParams`.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_M
    mode = al.MODE.SIMD

    def __init__(self, fm: tl.uint32, filter: tl.uint32, m: tl.uint16, n: tl.uint16, k: tl.uint16, isBias: tl.int1,
                 fmOffset: tl.int32, enSsparse: tl.int1, enWinogradA: tl.int1, enWinogradB: tl.int1, unitFlag: tl.uint8,
                 kDirectionAlign: tl.int1, cmatrixSource: tl.int1, cmatrixInitVal: tl.int1, out=None):
        rank = _validate_mmad_common("mmad_f32", tl.float32, isBias, fmOffset, enSsparse, enWinogradA, enWinogradB,
                                     kDirectionAlign, cmatrixSource, cmatrixInitVal, out)
        self.symbol = f"custom_mmad_f32_r{rank}"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class fixpipe_l0c2gm:
    """AscendC Fixpipe<DstT, SrcT, CFG_ROW_MAJOR>(dstGM, srcL0C, FixpipeParamsV220).

    Matches CANN 9.1 `dav_c220/kernel_operator_fixpipe_v2_impl.h`
    FixpipeL0C2GMImpl and FixpipeL0cToOut for scalar-quant and no-quant modes:
      - (int32 L0C, QuantMode.NO_QUANT=0)   -> int32 GM
      - (int32 L0C, QuantMode.DEQF16=11)    -> float16 GM (scalar deqScalar)
      - (float32 L0C, QuantMode.NO_QUANT=0) -> float32 GM
      - (float32 L0C, QuantMode.F322F16=1)  -> float16 GM
      - (float32 L0C, QuantMode.F322BF16=16)-> bfloat16 GM

    `dst` is a 64-bit GM byte address; `src` is a 1D..3D L0C (#cc) tensor.
    The remaining 12 arguments expose every `AscendC::FixpipeParamsV220` field
    in struct declaration order, types, and units. `quantPre` must be a
    compile-time QuantMode integer; `isChannelSplit` must be False for
    CFG_ROW_MAJOR. ND_PARA and DEQSCALE (for DEQF16) are configured per call
    without inserting a PIPE_FIX barrier so consecutive transfers (for example
    across double-buffered L0C banks) can pipeline; callers needing an explicit
    PIPE_FIX drain can call `pipe_barrier(PIPE_TYPE_FIX)`. No value is returned.
    Note: BiShengIR automatically tracks PIPE_M <-> PIPE_FIX synchronization
    on compiler-allocated L0C (#cc) buffers; avoid emitting redundant manual
    HARD_EVENT_M_FIX / HARD_EVENT_FIX_M on eventID 0 for those buffers.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_FIX
    mode = al.MODE.SIMD

    def __init__(self, dst: tl.uint64, src, nSize: tl.uint16, mSize: tl.uint16, srcStride: tl.uint16,
                 dstStride: tl.uint32, quantPre: tl.int32, deqScalar: tl.uint64, ndNum: tl.uint16,
                 srcNdStride: tl.uint16, dstNdStride: tl.uint16, reluEn: tl.int1, unitFlag: tl.uint8,
                 isChannelSplit: tl.int1):
        rank = len(src.shape)
        assert 1 <= rank <= 3, f"fixpipe_l0c2gm supports 1D..3D L0C sources, got {rank}D"
        src_dtype = _element_dtype(src)
        assert isinstance(quantPre, int) and not isinstance(quantPre, bool), (
            f"fixpipe_l0c2gm requires compile-time QuantMode integer quantPre, got {quantPre!r}")
        suffix = _FIXPIPE_SUFFIX_BY_SRC_AND_QUANT.get((src_dtype, quantPre))
        assert suffix is not None, (f"fixpipe_l0c2gm unsupported (src_dtype={src_dtype}, quantPre={quantPre}); "
                                    f"supported pairs: {list(_FIXPIPE_SUFFIX_BY_SRC_AND_QUANT.keys())}")
        _check_bool_arg(reluEn, "reluEn", "fixpipe_l0c2gm")
        _check_bool_arg(isChannelSplit, "isChannelSplit", "fixpipe_l0c2gm")
        assert not isinstance(isChannelSplit, bool) or not isChannelSplit, (
            "fixpipe_l0c2gm (CFG_ROW_MAJOR) requires isChannelSplit=False")
        self.symbol = f"custom_fixpipe_l0c2gm_{suffix}_r{rank}"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class set_flag:
    """AscendC SetFlag<HardEvent>(int32_t eventID) for dav-c220 Cube pipelines.

    Matches CANN 9.1 `impl/basic_api/kernel_event.h` SetFlagImpl. `event` must
    be a compile-time `HardEvent` integer; `eventID` may be compile-time or
    runtime int32 in [0, 7]. No value is returned.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_S
    mode = al.MODE.SIMD

    def __init__(self, event: tl.int32, eventID: tl.int32):
        assert isinstance(event, int) and not isinstance(event, bool), (
            f"set_flag requires compile-time HardEvent integer, got {event!r}")
        suffix = _CUBE_HARD_EVENT_SUFFIX.get(event)
        assert suffix is not None, f"set_flag unsupported Cube HardEvent {event}"
        assert not isinstance(eventID, int) or (0 <= eventID < 8), (
            f"set_flag eventID must be in [0, 7], got {eventID}")
        self.symbol = f"custom_set_flag_{suffix}"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class wait_flag:
    """AscendC WaitFlag<HardEvent>(int32_t eventID) for dav-c220 Cube pipelines.

    Matches CANN 9.1 `impl/basic_api/kernel_event.h` WaitFlagImpl. `event` must
    be a compile-time `HardEvent` integer; `eventID` may be compile-time or
    runtime int32 in [0, 7]. No value is returned.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_S
    mode = al.MODE.SIMD

    def __init__(self, event: tl.int32, eventID: tl.int32):
        assert isinstance(event, int) and not isinstance(event, bool), (
            f"wait_flag requires compile-time HardEvent integer, got {event!r}")
        suffix = _CUBE_HARD_EVENT_SUFFIX.get(event)
        assert suffix is not None, f"wait_flag unsupported Cube HardEvent {event}"
        assert not isinstance(eventID, int) or (0 <= eventID < 8), (
            f"wait_flag eventID must be in [0, 7], got {eventID}")
        self.symbol = f"custom_wait_flag_{suffix}"
        self.bitcode = CUSTOM_OPS_BITCODE


@al.register_custom_op
class pipe_barrier:
    """AscendC PipeBarrier<pipe_t>() for dav-c220 Cube pipelines.

    Matches CANN 9.1 `impl/basic_api/kernel_event.h` PipeBarrierInternal.
    `pipe` must be a compile-time `PipeType` integer (PIPE_S/M/MTE1/MTE2/FIX/ALL).
    No value is returned.
    """

    core = al.CORE.CUBE
    pipe = al.PIPE.PIPE_S
    mode = al.MODE.SIMD

    def __init__(self, pipe: tl.int32):
        assert isinstance(pipe, int) and not isinstance(pipe, bool), (
            f"pipe_barrier requires compile-time PipeType integer, got {pipe!r}")
        suffix = _CUBE_PIPE_BARRIER_SUFFIX.get(pipe)
        assert suffix is not None, f"pipe_barrier unsupported Cube PipeType {pipe}"
        self.symbol = f"custom_pipe_barrier_{suffix}"
        self.bitcode = CUSTOM_OPS_BITCODE
