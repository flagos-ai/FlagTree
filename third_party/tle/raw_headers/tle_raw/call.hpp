#pragma once

#include "metatools.hpp"
#include "typetags.hpp"

#include <tuple>
#include <utility>

namespace tle_raw::internal::call_impl {
using namespace tle_raw::typetags;
using namespace tle_raw::metatools;

template <typename T, typename = void> struct ExpandedFields {
  static constexpr bool expansion = false;
  using type = TypeList<T>;
  static_assert(!std::is_base_of_v<FromExpandedAtRawCall, T>,
                "Requirement of 'FromExpandedAtRawCall' not satisfied.");
};

template <typename T>
struct ExpandedFields<
    T, std::enable_if_t<FromExpandedAtRawCall::CheckRequires<T>::satisfied>> {
  static constexpr bool expansion = true;
  using signature = Signature<decltype(&T::from_expanded)>;
  using type = typename signature::arg_types;
};

template <typename TList, std::size_t Offset = 0> class ArgExpandUtil {};

template <template <typename...> typename T, std::size_t Offset>
class ArgExpandUtil<T<>, Offset> {
public:
  using fields = TypeList<>;
  using l_list = std::index_sequence<>;
  using r_list = std::index_sequence<>;
  static constexpr std::size_t totcnt = 0;
  static constexpr bool have_expansion = false;
};

template <template <typename...> typename T, std::size_t Offset, typename First,
          typename... Rest>
class ArgExpandUtil<T<First, Rest...>, Offset> {
  using first = ExpandedFields<std::remove_cv_t<First>>;
  static constexpr std::size_t count = Length<typename first::type>;
  using rest = ArgExpandUtil<TypeList<Rest...>, Offset + count>;

public:
  static constexpr bool have_expansion =
      first::expansion || rest::have_expansion;
  using fields = Concat<typename first::type, typename rest::fields>;
  using l_list = Prepend<std::size_t, typename rest::l_list, Offset>;
  static constexpr std::size_t totcnt = rest::totcnt + count;
  using r_list = Prepend<std::size_t, typename rest::r_list, Offset + count>;
};

template <typename Fn>
using ExpandedArguments =
    Forward<typename ArgExpandUtil<typename Signature<Fn>::arg_types>::fields,
            std::tuple>;

// Aggregate reference storage avoids calling host-only std::tuple
// constructors for address-space-qualified pointers in device code.
template <std::size_t I, typename T> struct FieldRef {
  T &&value;
};

template <typename Indices, typename... Args> struct FieldRefs;

template <std::size_t... I, typename... Args>
struct FieldRefs<std::index_sequence<I...>, Args...> : FieldRef<I, Args>... {};

template <std::size_t I, typename T>
__attribute__((device, always_inline)) decltype(auto)
field(const FieldRef<I, T> &ref) {
  return std::forward<T>(ref.value);
}

template <typename TList, typename LList, typename RList> struct CallImpl {};

template <typename... T, std::size_t... L, std::size_t... R>
struct CallImpl<TypeList<T...>, std::index_sequence<L...>,
                std::index_sequence<R...>> {
  template <typename ParamT, std::size_t Begin, std::size_t... I, typename Refs>
  static __attribute__((device, always_inline)) decltype(auto)
  make_arg(std::index_sequence<I...>, const Refs &args) {
    using tt = std::remove_cv_t<ParamT>;
    if constexpr (!std::is_base_of_v<FromExpandedAtRawCall, tt>)
      return field<Begin>(args);
    else
      return tt::from_expanded(field<Begin + I>(args)...);
  }

  template <typename Fn, typename... Args>
  static __attribute__((device, always_inline)) decltype(auto)
  call(Fn &&fn, Args &&...args) {
    using Refs = FieldRefs<std::index_sequence_for<Args...>, Args...>;
    Refs refs{{std::forward<Args>(args)}...};
    [[clang::always_inline]] return std::forward<Fn>(fn)(
        make_arg<T, L>(std::make_index_sequence<R - L>{}, refs)...);
  }
};
} // namespace tle_raw::internal::call_impl

namespace tle_raw {
template <typename Fn, typename... Args>
__attribute__((device, always_inline)) decltype(auto) call(Fn &&fn,
                                                           Args &&...args) {
  using namespace tle_raw::metatools;
  using namespace tle_raw::internal::call_impl;

  using TList = typename Signature<Fn>::arg_types;
  using ExpandInfo = ArgExpandUtil<TList>;
  using LList = typename ExpandInfo::l_list;
  using RList = typename ExpandInfo::r_list;

  static_assert(sizeof...(args) == ExpandInfo::totcnt,
                "The argument count mismatches the expected value.");
  return CallImpl<TList, LList, RList>::call(std::forward<Fn>(fn),
                                             std::forward<Args>(args)...);
}
} // namespace tle_raw

namespace tle_raw::internal::call_impl {
template <auto Fn>
using Arguments =
    Forward<typename Signature<decltype(Fn)>::arg_types, std::tuple>;

// Select the raw entry from the C++ function signature.
// Use Fn directly when no parameter needs expansion.
template <auto Fn, typename ExpandInfo = ArgExpandUtil<Arguments<Fn>>,
          typename Fields = typename ExpandInfo::fields,
          bool Direct = !ExpandInfo::have_expansion>
struct Entry {
  static constexpr auto fn = Fn;
};

template <auto Fn, typename ExpandInfo, typename... Fields>
struct Entry<Fn, ExpandInfo, TypeList<Fields...>, false> {
  static __attribute__((device)) decltype(auto) invoke(Fields... fields) {
    return tle_raw::call(Fn, std::forward<Fields>(fields)...);
  }
  static constexpr auto fn = &invoke;
};
} // namespace tle_raw::internal::call_impl
