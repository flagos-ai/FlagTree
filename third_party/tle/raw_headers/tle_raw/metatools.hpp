#pragma once

#include <type_traits>

namespace tle_raw::metatools {
template <typename...> struct TypeList {};
} // namespace tle_raw::metatools

namespace tle_raw::metatools::internal {
template <typename Src, template <typename...> typename Dst>
struct ForwardImpl {};

template <template <typename...> typename Src, typename... Content,
          template <typename...> typename Dst>
struct ForwardImpl<Src<Content...>, Dst> {
  using type = Dst<Content...>;
};

template <typename L> struct LengthImpl {};

template <template <typename...> typename T, typename... Ts>
struct LengthImpl<T<Ts...>> {
  static constexpr std::size_t value = sizeof...(Ts);
};

template <typename L1, typename L2> struct ConcatImpl {};

template <template <typename...> typename T, typename... L1, typename... L2>
struct ConcatImpl<T<L1...>, T<L2...>> {
  using type = T<L1..., L2...>;
};

template <typename T, typename L, T... V> struct PrependImpl {};

template <typename T, template <typename...> typename L, typename... Ts>
struct PrependImpl<T, L<Ts...>> {
  using type = L<T, Ts...>;
};

template <typename T, template <T...> typename L, T... U, T... V>
struct PrependImpl<T, L<U...>, V...> {
  using type = L<V..., U...>;
};

template <typename T, template <typename X, X...> typename L, T... U, T... V>
struct PrependImpl<T, L<T, U...>, V...> {
  using type = L<T, V..., U...>;
};

template <typename T> struct TypeIdentityImpl {
  using type = T;
};

template <typename Fn, typename = void> struct SignatureImpl {};

template <typename Fn>
struct SignatureImpl<Fn, std::void_t<decltype(&Fn::operator())>>
    : SignatureImpl<decltype(&Fn::operator())> {};

template <typename Fn>
struct SignatureImpl<Fn *, std::enable_if_t<std::is_function_v<Fn>>>
    : SignatureImpl<Fn> {};

template <typename Ret, typename... Args, bool NoExcept>
struct SignatureImpl<Ret(Args...) noexcept(NoExcept)> {
  using ret_type = Ret;
  using arg_types = TypeList<Args...>;

  static constexpr bool no_except = NoExcept;
  static constexpr bool is_member_fp = false;
};

template <typename Ret, typename... Args, bool NoExcept>
struct SignatureImpl<Ret(Args..., ...) noexcept(NoExcept)>
    : SignatureImpl<Ret(Args...) noexcept(NoExcept)> {};

#define TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPL(QUALIFIERS, PARAMETERS)             \
  template <typename Ret, typename C, typename... Args, bool NoExcept>         \
  struct SignatureImpl<Ret(C::*) PARAMETERS QUALIFIERS noexcept(NoExcept)>     \
      : SignatureImpl<Ret PARAMETERS noexcept(NoExcept)> {                     \
    using class_type = C QUALIFIERS;                                           \
    static constexpr bool is_member_fp = true;                                 \
  };

#define TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(QUALIFIERS)                        \
  TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPL(QUALIFIERS, (Args...))                    \
  TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPL(QUALIFIERS, (Args..., ...))

#define TLE_RAW_EMPTY_MACRO

TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(TLE_RAW_EMPTY_MACRO)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(const)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(volatile)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(const volatile)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(&)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(const &)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(volatile &)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(const volatile &)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(&&)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(const &&)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(volatile &&)
TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS(const volatile &&)

#undef TLE_RAW_EMPTY_MACRO
#undef TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPLS
#undef TLE_RAW_MEMBER_FUNC_SIGNATURE_IMPL

} // namespace tle_raw::metatools::internal

namespace tle_raw::metatools {
template <typename Src, template <typename...> typename Dst>
using Forward = typename internal::ForwardImpl<Src, Dst>::type;

template <typename L, decltype(internal::LengthImpl<L>::value) = 0>
constexpr std::size_t Length = internal::LengthImpl<L>::value;

template <typename L1, typename L2>
using Concat = typename internal::ConcatImpl<L1, L2>::type;

template <typename T, typename L, T... V>
using Prepend = typename internal::PrependImpl<T, L, V...>::type;

template <typename T, std::size_t...>
using TypeIdentity = typename internal::TypeIdentityImpl<T>::type;

template <typename Fn>
struct Signature
    : internal::SignatureImpl<std::remove_cv_t<std::remove_reference_t<Fn>>> {};

} // namespace tle_raw::metatools
