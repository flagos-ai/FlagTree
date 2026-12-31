/*
 * Copyright 2025-     FlagOS Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#ifndef TLE_UTILS_PROTOCOL_H_
#define TLE_UTILS_PROTOCOL_H_

#include "ir.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"
#include "triton/Dialect/Triton/IR/Types.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include <type_traits>

namespace ttg = mlir::triton::gpu;

namespace mlir::triton::tle::protocol {

struct Protocol {
  using Result = FailureOr<SmallVector<Value>>;

  template <typename T, typename = void> struct CheckRequires {
    static constexpr bool satisfied = false;
  };

  template <typename T>
  struct CheckRequires<T,
                       std::void_t<typename T::Source, decltype(&T::apply)>> {
    using Expected = Result (*)(TritonOpBuilder &, TypeRange &,
                                TypedValue<typename T::Source>);
    static constexpr bool satisfied =
        std::is_base_of_v<Protocol, T> &&
        std::is_same_v<decltype(&T::apply), Expected>;
  };
};

// The source type selects a single protocol. A target mismatch is terminal.
// Only successful conversions consume a prefix of the remaining target types.
template <typename First, typename... Rest> struct Protocols {
  static_assert(Protocol::CheckRequires<First>::satisfied &&
                    (Protocol::CheckRequires<Rest>::satisfied && ...),
                "Protocol requires a Source type and a static apply function");

  static Protocol::Result apply(TritonOpBuilder &builder, TypeRange &tgts,
                                Value src) {
    using Source = typename First::Source;
    if (auto value = dyn_cast<TypedValue<Source>>(src))
      return First::apply(builder, tgts, value);

    if constexpr (sizeof...(Rest) > 0)
      return Protocols<Rest...>::apply(builder, tgts, src);
    else
      return failure();
  }
};

template <typename T> struct Scalar : Protocol {
  using Source = T;

  static Result apply(TritonOpBuilder &, TypeRange &tgts, TypedValue<T> src) {
    if (tgts.empty() || tgts.front() != src.getType())
      return failure();
    tgts = tgts.drop_front();
    return SmallVector<Value>{src};
  }
};

namespace signature {
struct RankedTensor : Protocol {
  using Source = RankedTensorType;
  static Result apply(TritonOpBuilder &builder, TypeRange &tgts,
                      TypedValue<Source> src);
};

struct MemDesc : Protocol {
  using Source = ttg::MemDescType;
  static Result apply(TritonOpBuilder &builder, TypeRange &tgts,
                      TypedValue<Source> src);
};

struct Pointer : Protocol {
  using Source = PointerType;
  static Result apply(TritonOpBuilder &builder, TypeRange &tgts,
                      TypedValue<Source> src);
};
} // namespace signature

namespace ret {
struct LLVMStructure : Protocol {
  using Source = LLVM::LLVMStructType;
  static Result apply(TritonOpBuilder &builder, TypeRange &tgts,
                      TypedValue<Source> src);
};
} // namespace ret

using SignatureProtocols =
    Protocols<signature::RankedTensor, signature::MemDesc, signature::Pointer,
              Scalar<IntegerType>, Scalar<FloatType>>;
using ReturnProtocols =
    Protocols<ret::LLVMStructure, Scalar<IntegerType>, Scalar<FloatType>>;

} // namespace mlir::triton::tle::protocol

#endif
