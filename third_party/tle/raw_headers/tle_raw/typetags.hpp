#pragma once

#include "metatools.hpp"

namespace tle_raw::typetags {

class FromExpandedAtRawCall {
public:
  template <typename T, typename = void, typename = void>
  struct CheckRequires {
    static constexpr bool satisfied = false;
  };

  template <typename T>
  struct CheckRequires<
      T,
      std::enable_if_t<
          std::is_base_of_v<FromExpandedAtRawCall, std::remove_cv_t<T>>>,
      std::enable_if_t<!tle_raw::metatools::Signature<
          decltype(&std::remove_cv_t<T>::from_expanded)>::is_member_fp>> {
    static constexpr bool satisfied = true;
  };
};
} // namespace tle_raw::typetags
