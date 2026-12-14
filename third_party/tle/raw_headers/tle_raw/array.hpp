#pragma once

#include <cstddef>

namespace tle_raw {
// Array that can be safely used by device functions.
template <typename T, std::size_t Size> struct Array {

  T values[Size];

  __attribute__((device, always_inline)) constexpr T &
  operator[](std::size_t i) noexcept {
    return values[i];
  }

  __attribute__((device, always_inline)) constexpr const T &
  operator[](std::size_t i) const noexcept {
    return values[i];
  }
};

template <typename T> struct Array<T, 0> {
  struct {
  } values;
};

} // namespace tle_raw
