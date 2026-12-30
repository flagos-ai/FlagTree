#include <stdint.h>
#include <tle_raw.hpp>

__attribute__((device, always_inline)) void
add_fragment(tle_raw::Fragment<float> x, tle_raw::Fragment<const float> y) {
  for (int64_t i = 0; i < x.size; i++) {
    x[i] += y[i];
  }
}
