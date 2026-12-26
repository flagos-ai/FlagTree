#pragma once

#include <cstdint>
#include <utility>

#include "array.hpp"
#include "typetags.hpp"

namespace tle_raw {
template <unsigned Dimension, typename T, unsigned Addrspace = 3>
class StridedBuffer;
}

namespace tle_raw::internal::strided_buffer_impl {
template <unsigned Dimension, typename T, unsigned Addrspace, typename Indices>
struct StridedBufferBase;

template <unsigned Dimension, typename T, unsigned Addrspace, std::size_t... I>
struct StridedBufferBase<Dimension, T, Addrspace, std::index_sequence<I...>> {
  using Element = __attribute__((address_space(Addrspace))) T;

  Element *allocated;
  Element *aligned;
  std::int64_t offset;
  Array<std::int64_t, Dimension> sizes;
  Array<std::int64_t, Dimension> strides;

  static __attribute__((device,
                        always_inline)) StridedBuffer<Dimension, T, Addrspace>
  from_expanded(Element *allocated, Element *aligned, std::int64_t offset,
                metatools::TypeIdentity<std::int64_t, I>... sizes,
                metatools::TypeIdentity<std::int64_t, I>... strides) {
    return {allocated, aligned, offset, {{sizes...}}, {{strides...}}};
  }

  __attribute__((device, always_inline)) Element &
  at(metatools::TypeIdentity<std::int64_t, I>... i) const noexcept {
    return aligned[(offset + ... + (i * strides[I]))];
  }
};
} // namespace tle_raw::internal::strided_buffer_impl

namespace tle_raw {
template <unsigned Dimension, typename T, unsigned Addrspace>
class StridedBuffer
    : private typetags::FromExpandedAtRawCall,
      public internal::strided_buffer_impl::StridedBufferBase<
          Dimension, T, Addrspace, std::make_index_sequence<Dimension>> {
  using Base = internal::strided_buffer_impl::StridedBufferBase<
      Dimension, T, Addrspace, std::make_index_sequence<Dimension>>;
  using Element = typename Base::Element;

public:
  __attribute__((device, always_inline))
  StridedBuffer(Element *allocated, Element *aligned, std::int64_t offset,
                Array<std::int64_t, Dimension> sizes,
                Array<std::int64_t, Dimension> strides)
      : Base{allocated, aligned, offset, sizes, strides} {}
};
} // namespace tle_raw
