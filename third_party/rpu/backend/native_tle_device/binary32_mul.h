#pragma once
// IEEE binary32 multiply for RNE, with gradual underflow and canonical quiet
// NaN.
inline unsigned binary32_mul(unsigned x, unsigned y) {
  const unsigned sign = (x ^ y) & 0x80000000u;
  const unsigned frac_mask = 0x007fffffu;
  unsigned a = x & frac_mask;
  unsigned b = y & frac_mask;
  const unsigned ax = (x >> 23) & 255u;
  const unsigned bx = (y >> 23) & 255u;
  if (ax == 255u || bx == 255u) {
    if ((ax == 255u && a) || (bx == 255u && b) || ((x & 0x7fffffffu) == 0) ||
        ((y & 0x7fffffffu) == 0))
      return 0x7fc00000u;
    return sign | 0x7f800000u;
  }
  if (!(ax | a) || !(bx | b))
    return sign;

  int e = static_cast<int>(ax ? ax : 1u) + static_cast<int>(bx ? bx : 1u) - 254;
  if (ax)
    a |= 0x00800000u;
  else
    while ((a & 0x00800000u) == 0) {
      a <<= 1;
      --e;
    }
  if (bx)
    b |= 0x00800000u;
  else
    while ((b & 0x00800000u) == 0) {
      b <<= 1;
      --e;
    }

  const unsigned a0 = a & 4095u;
  const unsigned b0 = b & 4095u;
  const unsigned a1 = a >> 12;
  const unsigned b1 = b >> 12;
  const unsigned low_product = a0 * b0;
  const unsigned middle = a0 * b1 + a1 * b0 + (low_product >> 12);
  const unsigned top = a1 * b1 + (middle >> 12);
  const unsigned lo =
      (low_product & 4095u) | ((middle & 4095u) << 12) | (top << 24);
  const unsigned hi = top >> 8;
  unsigned shift = 23;
  if (hi & 0x8000u) {
    ++e;
    ++shift;
  }
  if (e < -126) {
    shift += static_cast<unsigned>(-126 - e);
    e = -126;
  }
  if (shift > 48)
    return sign;
  unsigned rounded;
  unsigned guard;
  unsigned sticky;
  if (shift < 32) {
    rounded = (hi << (32 - shift)) | (lo >> shift);
    const unsigned midpoint = 1u << (shift - 1);
    guard = lo & midpoint;
    sticky = lo & (midpoint - 1);
  } else if (shift == 32) {
    rounded = hi;
    guard = lo & 0x80000000u;
    sticky = lo & 0x7fffffffu;
  } else {
    rounded = hi >> (shift - 32);
    const unsigned midpoint = 1u << (shift - 33);
    guard = hi & midpoint;
    sticky = (hi & (midpoint - 1)) | lo;
  }
  rounded += guard && (sticky || (rounded & 1));
  if (rounded == 0x01000000u) {
    rounded >>= 1;
    ++e;
  }
  if (e > 127)
    return sign | 0x7f800000u;
  const unsigned biased_e =
      rounded < 0x00800000u ? 0u : static_cast<unsigned>(e + 127);
  return sign | (biased_e << 23) | (rounded & frac_mask);
}
