#pragma once

#include <cstdint>

#include "typetags.hpp"

namespace tle_raw {
template <typename T> class Fragment : typetags::FromExpandedAtRawCall {

  T *const data;

public:
  std::int64_t const size;

  __attribute__((device, always_inline)) Fragment(T *data, std::int64_t size)
      : data(data), size(size) {}

  static __attribute__((device, always_inline)) Fragment
  from_expanded(T *data, std::int64_t size) {
    return {data, size};
  }

  __attribute__((device, always_inline)) T &at(std::size_t i) const noexcept {
    return data[i];
  }

  __attribute__((device, always_inline)) T &
  operator[](std::size_t i) const noexcept {
    return data[i];
  }
};
} // namespace tle_raw
