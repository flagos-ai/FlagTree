// Copyright 2026- Xcoresigma Technology Co., Ltd

// Compiled standalone (AIV/Vector) into its own bitcode.
#include "Utils.h"

#define INTRINSIC(NAME, ...) NAME(__VA_ARGS__)

// Dequantise rows of a paged FP8 KV cache into a BF16 tile in GM.
//
// The record format is fixed: 448 e4m3 values, then 64 BF16 values that are
// already in their final form (a RoPE tail, copied through untouched), for
// 512 output columns per row. A page holds `page_slots` such records of
// `record_bytes` each, followed at `scale_offset` by eight bytes per token:
// seven ue8m0 group scales and one pad byte, one scale per 64 e4m3 values.
// Only the page geometry is parameterised, so one operator serves any paged
// cache that packs this record.
//
// The DMA and vector instructions below repeat across rows in one issue.
// The first 448 bytes are E4M3FN. Convert to FP32 before applying UE8M0
// so zero and subnormal values are not treated as normalized significands.
//
// The caller passes live per-request block tables (`ori_table`, `cmp_table`)
// and optional sparse indices (`cmp_indices`, enabled when `has_indices != 0`)
// rather than pre-resolved addresses. The scalar loop resolves `(page, slot)`
// on the fly and coalesces consecutive same-page tokens into one DMA burst,
// keeping graph-replay / per-layer safety with zero map-build launch overhead.
//
// Out-of-range rows (`row < 0 || row >= count`), invalid/OOB sparse indices
// (`picked < 0 || picked >= max_cmp`), and invalid table entries (`page < 0`
// or `page_idx >= cols`) are safely skipped without reading GM and emit exact
// +0.0 BF16 because `scales` and `raw` are pre-zeroed in UB. `win_count`
// splits the tile into a leading window region (`win_start + row` indexing
// `ori_table` / `win_pool`) and a trailing compressed region (indexing
// `cmp_table` / `cmp_pool`, either sequentially or via `cmp_indices`).
extern "C" {
__aiv__ __attribute__((always_inline)) void
_mlir_ciface_custom_dequant_e4m3_ue8m0_rows_bf16(
    memref_t<__gm__ int64_t, 2> *win_pool,
    memref_t<__gm__ int64_t, 2> *cmp_pool,
    memref_t<__gm__ int32_t, 2> *ori_table,
    memref_t<__gm__ int32_t, 2> *cmp_table,
    memref_t<__gm__ int32_t, 2> *cmp_indices, int64_t first_row,
    int64_t win_start, int64_t win_count, int64_t count, int64_t ori_cols,
    int64_t cmp_cols, int64_t max_cmp, int64_t has_indices, int64_t page_stride,
    int64_t record_bytes, int64_t scale_offset, int64_t page_slots,
    memref_t<__gm__ bfloat16_t, 2> *dst,
    memref_t<__ubuf__ bfloat16_t, 2> *scratch) {
  auto wp = (__gm__ uint8_t *)(win_pool->aligned + win_pool->offset);
  auto cp = (__gm__ uint8_t *)(cmp_pool->aligned + cmp_pool->offset);
  auto ot = ori_table->aligned + ori_table->offset;
  auto ct = cmp_table->aligned + cmp_table->offset;
  auto ci = cmp_indices->aligned + cmp_indices->offset;
  const int64_t ot_stride = ori_table->strides[0];
  const int64_t ct_stride = cmp_table->strides[0];
  const int64_t ci_stride = cmp_indices->strides[0];
  const int64_t rows = scratch->sizes[0];
  // Scratch layout, in 16-bit columns per row: the 512 output values, then 16
  // columns of scale slots, then the token's packed record. The total is the
  // width the Python side declares as the op's scratch.
  auto final = (__ubuf__ uint16_t *)(scratch->aligned + scratch->offset);
  auto scales = final + rows * 512;
  auto raw = (__ubuf__ uint8_t *)(final + rows * 528);
  const int64_t wc = max((int64_t)0, win_count);
  const int64_t valid_rows = min(rows, max((int64_t)0, count - first_row));
  // Pre-zero contiguous `scales` + `raw` in UB in one vector issue so every
  // skipped, OOB, or tail row produces exact +0.0 BF16 without stale UB NaNs.
  INTRINSIC(set_mask_count);
  INTRINSIC(set_vector_mask, 0, rows * (16 + record_bytes / 2));
  INTRINSIC(vector_dup, (__ubuf__ half *)scales, (half)0, (uint8_t)1,
            (uint16_t)1, 1, (uint8_t)8, 0);
  INTRINSIC(set_flag, PIPE_V, PIPE_MTE2, EVENT_ID7);
  INTRINSIC(wait_flag, PIPE_V, PIPE_MTE2, EVENT_ID7);
  for (int64_t i = 0; i < rows; ++i) {
    const int64_t row = first_row + i;
    if (row < 0 || row >= count)
      continue;
    if (row < wc) {
      const int64_t pos = win_start + row;
      if (pos < 0)
        continue;
      const int64_t page_idx = pos / page_slots;
      const int64_t slot = pos % page_slots;
      if (page_idx >= ori_cols)
        continue;
      const int64_t page = ot[page_idx * ot_stride];
      if (page < 0)
        continue;
      const int64_t rest = min(rows - i, min(wc, count) - row);
      const int64_t run = min(rest, page_slots - slot);
      copy_gm_to_ubuf_align_b8(raw + i * record_bytes,
                               wp + page * page_stride + slot * record_bytes, 0,
                               1, (uint32_t)(run * record_bytes), 0, 0, 0, 0);
      copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t *)(scales + i * 16),
                               wp + page * page_stride + scale_offset +
                                   slot * 8,
                               0, (uint16_t)run, 8, 0, 0, 0, 0);
      i += run - 1;
    } else if (has_indices == 0) {
      const int64_t pos = row - wc;
      if (pos >= max_cmp)
        continue;
      const int64_t page_idx = pos / page_slots;
      const int64_t slot = pos % page_slots;
      if (page_idx >= cmp_cols)
        continue;
      const int64_t page = ct[page_idx * ct_stride];
      if (page < 0)
        continue;
      const int64_t rest = min(rows - i, min(count - row, max_cmp - pos));
      const int64_t run = min(rest, page_slots - slot);
      copy_gm_to_ubuf_align_b8(raw + i * record_bytes,
                               cp + page * page_stride + slot * record_bytes, 0,
                               1, (uint32_t)(run * record_bytes), 0, 0, 0, 0);
      copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t *)(scales + i * 16),
                               cp + page * page_stride + scale_offset +
                                   slot * 8,
                               0, (uint16_t)run, 8, 0, 0, 0, 0);
      i += run - 1;
    } else {
      const int64_t idx_pos = row - wc;
      const int64_t picked = ci[idx_pos * ci_stride];
      if (picked < 0 || picked >= max_cmp)
        continue;
      const int64_t page_idx = picked / page_slots;
      const int64_t slot = picked % page_slots;
      if (page_idx >= cmp_cols)
        continue;
      const int64_t page = ct[page_idx * ct_stride];
      if (page < 0)
        continue;
      const int64_t rest = min(rows - i, count - row);
      const int64_t max_run =
          min(rest, min(max_cmp - picked, page_slots - slot));
      int64_t run = 1;
      while (run < max_run && ci[(idx_pos + run) * ci_stride] == picked + run) {
        ++run;
      }
      copy_gm_to_ubuf_align_b8(raw + i * record_bytes,
                               cp + page * page_stride + slot * record_bytes, 0,
                               1, (uint32_t)(run * record_bytes), 0, 0, 0, 0);
      copy_gm_to_ubuf_align_b8((__ubuf__ uint8_t *)(scales + i * 16),
                               cp + page * page_stride + scale_offset +
                                   slot * 8,
                               0, (uint16_t)run, 8, 0, 0, 0, 0);
      i += run - 1;
    }
  }
  INTRINSIC(set_flag, PIPE_MTE2, PIPE_V, EVENT_ID7);
  INTRINSIC(wait_flag, PIPE_MTE2, PIPE_V, EVENT_ID7);
  // The previous call's store has to drain before its scratch is overwritten.
  INTRINSIC(set_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_V, EVENT_ID5);
  INTRINSIC(set_mask_norm);
  INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
  for (int64_t group = 0; group < 4; ++group) {
    INTRINSIC(vconv_s82f16, (__ubuf__ half *)(final + group * 128),
              (__ubuf__ int8_t *)(raw + group * 128), (uint8_t)rows,
              (uint16_t)1, (uint16_t)1, (uint16_t)32, (uint16_t)18);
  }
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_mask_count);
  INTRINSIC(set_vector_mask, 0, rows * 512);
  INTRINSIC(vconv_f162s16r, (__ubuf__ int16_t *) final, (__ubuf__ half *) final,
            (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);
  INTRINSIC(pipe_barrier, PIPE_V);
  // Add one before shifting. Only 0x7f and 0xff carry into bit 14 or
  // wrap to zero. Clearing bit 14 then subtracting one shifted unit
  // maps both to binary16 0xff80 (NaN) and preserves every finite code.
  INTRINSIC(vadds, (__ubuf__ int16_t *) final, (__ubuf__ int16_t *) final,
            (int16_t)1, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vshl, final, final, (uint16_t)7, (uint8_t)1, (uint16_t)1,
            (uint16_t)1, (uint16_t)8, (uint16_t)8);
  INTRINSIC(pipe_barrier, PIPE_V);
  // An E4M3FN exponent and fraction fit directly in the low four exponent
  // bits and high three mantissa bits of binary16. The signed expansion
  // filled both top bits, so clear bit 14 while retaining the sign bit.
  INTRINSIC(set_vector_mask, 0, 128);
  INTRINSIC(vector_dup, (__ubuf__ int16_t *)raw, (int16_t)0xbfff, (uint8_t)1,
            (uint16_t)1, 1, (uint8_t)8, 0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_vector_mask, 0, rows * 512);
  INTRINSIC(vand, final, final, (__ubuf__ uint16_t *)raw, (uint8_t)1,
            (uint16_t)1, (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8,
            (uint16_t)0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vadds, (__ubuf__ int16_t *) final, (__ubuf__ int16_t *) final,
            (int16_t)-128, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  // E4M3FN has exponent bias 7 instead of 15. All finite values,
  // including subnormals, are exactly representable after this scaling.
  INTRINSIC(vmuls, (__ubuf__ half *) final, (__ubuf__ half *) final, (half)256,
            1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  // Preserve the BF16 tail before reusing the whole raw span for the biases.
  INTRINSIC(copy_ubuf_to_ubuf, (__ubuf__ uint8_t *)(final + 448), raw + 448, 0,
            rows, 4, 14, 28);
  INTRINSIC(pipe_barrier, PIPE_V);
  auto bias = (__ubuf__ uint16_t *)raw;
  // The raw span has room for two 256-byte arrays per row.
  auto temp = bias + rows * 128;
  // Each 32-byte DMA block holds eight scale bytes followed by padding.
  INTRINSIC(set_mask_norm);
  INTRINSIC(set_vector_mask, 0, 255);
  INTRINSIC(vector_dup, (__ubuf__ int16_t *)bias, (int16_t)0x000f, (uint8_t)1,
            (uint16_t)1, 1, (uint8_t)8, 0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
  INTRINSIC(vreducev2, temp, scales, bias, (uint8_t)(rows / 8), (uint16_t)1,
            (uint8_t)0, (uint16_t)8, (uint16_t)0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_mask_count);
  INTRINSIC(set_vector_mask, 0, rows * 8);
  INTRINSIC(vconv_u82f16, (__ubuf__ half *)scales, (__ubuf__ uint8_t *)temp,
            (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)4);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vconv_f162s16r, (__ubuf__ int16_t *)scales, (__ubuf__ half *)scales,
            (uint8_t)1, (uint16_t)1, (uint16_t)1, (uint16_t)8, (uint16_t)8);
  INTRINSIC(pipe_barrier, PIPE_V);
  // Expand UE8M0 to FP32. Keep its biased exponent so a finite power
  // of two is exact. Set fraction bit 6 for the two exceptional scales:
  // byte 0 denotes 2^-127 (BF16 0x0040) and 255 denotes NaN (0x7fc0).
  auto work = (__ubuf__ float *)temp;
  auto tmp16 = (__ubuf__ uint16_t *)work;
  auto low = tmp16 + rows * 8;
  INTRINSIC(vadds, (__ubuf__ int16_t *)low, (__ubuf__ int16_t *)scales,
            (int16_t)-1, 1, 1, 1, 8, 8);
  INTRINSIC(vadds, (__ubuf__ int16_t *)tmp16, (__ubuf__ int16_t *)scales,
            (int16_t)1, 1, 1, 1, 8, 8);
  INTRINSIC(vshl, scales, scales, (uint16_t)7, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vshr, tmp16, tmp16, (uint16_t)8, 1, 1, 1, 8, 8, 0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vshr, low, low, (uint16_t)15, 1, 1, 1, 8, 8, 0);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vor, tmp16, tmp16, low, 1, 1, 1, 1, 8, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vshl, tmp16, tmp16, (uint16_t)6, 1, 1, 1, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vor, scales, scales, tmp16, 1, 1, 1, 1, 8, 8, 8);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(vconv_bf162f32, work, (__ubuf__ bfloat16_t *)scales, 1, 1, 1, 8, 4);
  INTRINSIC(pipe_barrier, PIPE_V);
  INTRINSIC(set_mask_norm);
  if (valid_rows > 0) {
    INTRINSIC(set_vector_mask, 0, (uint64_t)-1);
    INTRINSIC(vbrcb, (__ubuf__ uint32_t *)bias, (__ubuf__ uint32_t *)work, 1, 8,
              (uint8_t)valid_rows);
    INTRINSIC(pipe_barrier, PIPE_V);
    const auto repeat = (uint8_t)valid_rows;
    for (int64_t group = 0; group < 7; ++group) {
      auto target = final + group * 64;
      INTRINSIC(vconv_f162f32, work, (__ubuf__ half *)target, repeat, 1, 1, 8,
                32);
      INTRINSIC(pipe_barrier, PIPE_V);
      INTRINSIC(vmul, work, work, (__ubuf__ float *)bias + group * 8, repeat, 1,
                1, 0, 8, 8, 8);
      INTRINSIC(pipe_barrier, PIPE_V);
      INTRINSIC(vconv_f322bf16r, (__ubuf__ bfloat16_t *)target, work, repeat, 1,
                1, 32, 8);
      INTRINSIC(pipe_barrier, PIPE_V);
    }
  }
  INTRINSIC(set_mask_norm);
  INTRINSIC(set_vector_mask, (uint64_t)-1, (uint64_t)-1);
  INTRINSIC(set_flag, PIPE_V, PIPE_MTE3, EVENT_ID5);
  INTRINSIC(wait_flag, PIPE_V, PIPE_MTE3, EVENT_ID5);
  INTRINSIC(copy_ubuf_to_gm_align_b8,
            (__gm__ uint8_t *)(dst->aligned + dst->offset),
            (__ubuf__ uint8_t *) final, 0, 1, rows * 512 * 2, 0, 0, 0, 0);
}
}
