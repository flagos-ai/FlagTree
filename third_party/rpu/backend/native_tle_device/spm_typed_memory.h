#pragma once
#include "rpu_tile.h"

struct LogicalPointer {
  unsigned lo;
  unsigned hi;
};
struct Mapping {
  unsigned lo;
  unsigned hi;
  unsigned size;
  unsigned offset;
};
struct DeviceMemory {
  const Mapping *table;
  unsigned count;
  volatile unsigned *packet;
};

template <unsigned Width>
inline bool resolve(const DeviceMemory &memory, LogicalPointer pointer,
                    unsigned &offset) {
  for (unsigned i = 0; i < memory.count; ++i) {
    const auto &range = memory.table[i];
    const unsigned low = pointer.lo - range.lo;
    const unsigned high = pointer.hi - range.hi - (pointer.lo < range.lo);
    if (high == 0 && Width <= range.size && low <= range.size - Width) {
      offset = range.offset + low;
      return true;
    }
  }
  return false;
}

template <unsigned Width>
inline bool ddr_read(const DeviceMemory &memory, LogicalPointer pointer,
                     unsigned &first, unsigned &second) {
  static_assert(Width == 1 || Width == 4 || Width == 8);
  unsigned offset = 0;
  if (!resolve<Width>(memory, pointer, offset))
    return false;
  if constexpr (Width == 1) {
    first = (memory.packet[offset >> 2] >> ((offset & 3u) * 8)) & 255u;
  } else {
    if (offset & 3u)
      return false;
    first = memory.packet[offset >> 2];
    if constexpr (Width == 8)
      second = memory.packet[(offset >> 2) + 1];
  }
  return true;
}

template <unsigned Width>
inline bool ddr_write(const DeviceMemory &memory, LogicalPointer pointer,
                      unsigned first, unsigned second = 0) {
  static_assert(Width == 1 || Width == 4 || Width == 8);
  unsigned offset = 0;
  if (!resolve<Width>(memory, pointer, offset))
    return false;
  if constexpr (Width == 1) {
    const unsigned shift = (offset & 3u) * 8;
    const unsigned mask = 255u << shift;
    volatile unsigned &word = memory.packet[offset >> 2];
    word = (word & ~mask) | ((first & 255u) << shift);
  } else {
    if (offset & 3u)
      return false;
    memory.packet[offset >> 2] = first;
    if constexpr (Width == 8)
      memory.packet[(offset >> 2) + 1] = second;
  }
  return true;
}
