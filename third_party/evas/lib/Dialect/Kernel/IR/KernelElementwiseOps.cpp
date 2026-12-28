// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT
// Executable scalar regions and structural contracts for the frontend subset.
#include "evas/Dialect/Kernel/IR/Kernel.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/StringSwitch.h"

namespace mlir::kernel {
namespace {

Type getScalarElementType(Type type) { return getElementTypeOrSelf(type); }

LogicalResult verifyElementwiseTypes(Operation *op, TypeRange inputs,
                                     Type output) {
  StringRef name = op->getName().getStringRef();
  Type lhs = getScalarElementType(inputs.front()),
       result = getScalarElementType(output);
  if (!lhs.isIntOrFloat() || !result.isIntOrFloat())
    return op->emitOpError("requires integer or floating-point elements");
  if (name == "kernel.bitcast") {
    if (lhs.getIntOrFloatBitWidth() != result.getIntOrFloatBitWidth())
      return op->emitOpError("bitcast element widths must match");
    return success();
  }
  if (name == "kernel.where") {
    if (!isa<IntegerType>(lhs) || getScalarElementType(inputs[1]) != result ||
        getScalarElementType(inputs[2]) != result)
      return op->emitOpError("where requires an integer condition and matching "
                             "value/output types");
    return success();
  }
  bool buildComparisonPayload =
      name == "kernel.equal" || name == "kernel.not_equal" ||
      name == "kernel.less" || name == "kernel.less_equal";
  for (Type input : inputs)
    if (getScalarElementType(input) != lhs)
      return op->emitOpError("input element types must match");
  if (buildComparisonPayload) {
    if (!isa<IntegerType>(result) || (result.getIntOrFloatBitWidth() != 1 &&
                                      result.getIntOrFloatBitWidth() != 8))
      return op->emitOpError(
          "comparison outputs must have i1 or 8-bit integer elements");
    return success();
  }
  if (lhs != result)
    return op->emitOpError("input and output element types must match");
  bool integer = llvm::StringSwitch<bool>(name)
                     .Cases("kernel.bitwise_and", "kernel.bitwise_xor",
                            "kernel.bitwise_or", true)
                     .Cases("kernel.shift_left", "kernel.shift_right_logical",
                            "kernel.shift_right_arithmetic", true)
                     .Cases("kernel.logical_or", "kernel.mod",
                            "kernel.truncdiv", "kernel.range", true)
                     .Default(false);
  if (integer != isa<IntegerType>(lhs))
    return op->emitOpError(integer ? "requires integer elements"
                                   : "requires floating-point elements");
  return success();
}

LogicalResult verifyBroadcastCompatibility(Operation *op, Type input,
                                           ShapedType output) {
  auto shaped = dyn_cast<ShapedType>(input);
  if (!shaped)
    return input.isIntOrFloat()
               ? success()
               : op->emitOpError(
                     "expected a numeric scalar or ranked shaped input");
  if (!shaped.hasRank() || shaped.getRank() > output.getRank())
    return op->emitOpError(
        "input must be ranked and no higher rank than the output");
  int64_t shift = output.getRank() - shaped.getRank();
  for (int64_t dim = 0; dim < shaped.getRank(); ++dim) {
    int64_t source = shaped.getDimSize(dim),
            target = output.getDimSize(dim + shift);
    if (source != 1 && source != target && !ShapedType::isDynamic(source) &&
        !ShapedType::isDynamic(target))
      return op->emitOpError(
          "broadcast dimensions must match or have input size one");
  }
  return success();
}

// Arith's integer operations require signless types. These representation-only
// bridges preserve signed/unsigned interpretation at the Kernel/SDK boundary.
Value toSignlessInteger(OpBuilder &builder, Location loc, Value value) {
  auto integer = dyn_cast<IntegerType>(value.getType());
  if (!integer || integer.isSignless())
    return value;
  return builder
      .create<UnrealizedConversionCastOp>(
          loc, builder.getIntegerType(integer.getWidth()), value)
      .getResult(0);
}

Value restoreScalarType(OpBuilder &builder, Location loc, Value value,
                        Type type) {
  if (value.getType() == type)
    return value;
  return builder.create<UnrealizedConversionCastOp>(loc, type, value)
      .getResult(0);
}

Value buildNonzeroPredicate(OpBuilder &builder, Location loc, Value value) {
  value = toSignlessInteger(builder, loc, value);
  if (value.getType().isInteger(1))
    return value;
  Value zero = builder.create<arith::ConstantOp>(
      loc, builder.getZeroAttr(value.getType()));
  return builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, value,
                                       zero);
}

Value convertPredicateToResultType(OpBuilder &builder, Location loc,
                                   Value value, Type type) {
  auto integer = cast<IntegerType>(type);
  if (integer.getWidth() != 1)
    value = builder.create<arith::ExtUIOp>(
        loc, builder.getIntegerType(integer.getWidth()), value);
  return restoreScalarType(builder, loc, value, type);
}

Value buildComparisonPayload(OpBuilder &builder, Location loc, StringRef name,
                             Value lhs, Value rhs, Type output) {
  bool eq = name == "kernel.equal", ne = name == "kernel.not_equal",
       le = name == "kernel.less_equal";
  Value result;
  if (isa<FloatType>(lhs.getType())) {
    auto predicate = eq   ? arith::CmpFPredicate::OEQ
                     : ne ? arith::CmpFPredicate::UNE
                     : le ? arith::CmpFPredicate::OLE
                          : arith::CmpFPredicate::OLT;
    result = builder.create<arith::CmpFOp>(loc, predicate, lhs, rhs);
  } else {
    auto type = cast<IntegerType>(lhs.getType());
    bool isUnsigned = type.isUnsigned() || type.getWidth() == 1;
    auto predicate = eq   ? arith::CmpIPredicate::eq
                     : ne ? arith::CmpIPredicate::ne
                     : le ? (isUnsigned ? arith::CmpIPredicate::ule
                                        : arith::CmpIPredicate::sle)
                          : (isUnsigned ? arith::CmpIPredicate::ult
                                        : arith::CmpIPredicate::slt);
    result = builder.create<arith::CmpIOp>(
        loc, predicate, toSignlessInteger(builder, loc, lhs),
        toSignlessInteger(builder, loc, rhs));
  }
  return convertPredicateToResultType(builder, loc, result, output);
}

Value buildSigmoidPayload(OpBuilder &builder, Location loc, Value input) {
  Type original = input.getType();
  if (original.getIntOrFloatBitWidth() < 32)
    input = builder.create<arith::ExtFOp>(loc, builder.getF32Type(), input);
  Value one = builder.create<arith::ConstantOp>(
      loc, builder.getFloatAttr(input.getType(), 1.0));
  Value neg = builder.create<arith::NegFOp>(loc, input);
  Value exp = builder.create<math::ExpOp>(loc, neg);
  Value sum = builder.create<arith::AddFOp>(loc, one, exp);
  Value result = builder.create<arith::DivFOp>(loc, one, sum);
  if (result.getType() != original)
    result = builder.create<arith::TruncFOp>(loc, original, result);
  return result;
}

Value buildGeluPayload(OpBuilder &builder, Location loc, Value input,
                       ArrayRef<NamedAttribute> attributes) {
  Type original = input.getType();
  // Match the frontend's f16/bf16 libdevice computation in f32.
  if (original.getIntOrFloatBitWidth() < 32)
    input = builder.create<arith::ExtFOp>(loc, builder.getF32Type(), input);
  auto constant = [&](double value) -> Value {
    return builder.create<arith::ConstantOp>(
        loc, builder.getFloatAttr(input.getType(), value));
  };
  auto multiply = [&](Value lhs, Value rhs) -> Value {
    return builder.create<arith::MulFOp>(loc, lhs, rhs);
  };
  auto add = [&](Value lhs, Value rhs) -> Value {
    return builder.create<arith::AddFOp>(loc, lhs, rhs);
  };
  int64_t algorithm = 1;
  for (NamedAttribute attribute : attributes)
    if (attribute.getName() == "approx_algo")
      algorithm = cast<IntegerAttr>(attribute.getValue()).getInt();
  Value result;
  if (algorithm == 2) {
    Value exp =
        builder.create<math::ExpOp>(loc, multiply(input, constant(-1.702)));
    result = builder.create<arith::DivFOp>(loc, input, add(constant(1.0), exp));
  } else {
    Value activation;
    if (algorithm == 0) {
      activation = builder.create<math::ErfOp>(
          loc, multiply(input, constant(0.7071067811865475244)));
    } else {
      Value cube = multiply(multiply(input, input), input);
      Value argument = multiply(constant(0.7978845608028653559),
                                add(input, multiply(constant(0.044715), cube)));
      activation = builder.create<math::TanhOp>(loc, argument);
    }
    result = multiply(multiply(constant(0.5), input),
                      add(constant(1.0), activation));
  }
  if (result.getType() != original)
    result = builder.create<arith::TruncFOp>(loc, original, result);
  return result;
}

template <typename Op>
Value buildUnaryPayload(OpBuilder &builder, Location loc, ValueRange args) {
  return builder.create<Op>(loc, args[0]);
}

template <typename Op>
Value buildBinaryPayload(OpBuilder &builder, Location loc, ValueRange args) {
  return builder.create<Op>(loc, args[0], args[1]);
}

Value buildElementwisePayload(OpBuilder &builder, Location loc, StringRef name,
                              ValueRange inputs, Type output,
                              ArrayRef<NamedAttribute> attrs) {
  if (name == "kernel.macc")
    return builder.create<math::FmaOp>(loc, inputs[1], inputs[2], inputs[0]);
  if (name == "kernel.where")
    return builder.create<arith::SelectOp>(
        loc, buildNonzeroPredicate(builder, loc, inputs[0]), inputs[1],
        inputs[2]);
  if (name == "kernel.logical_or") {
    Value result = builder.create<arith::OrIOp>(
        loc, buildNonzeroPredicate(builder, loc, inputs[0]),
        buildNonzeroPredicate(builder, loc, inputs[1]));
    return convertPredicateToResultType(builder, loc, result, output);
  }
  if (name == "kernel.sigmoid")
    return buildSigmoidPayload(builder, loc, inputs[0]);
  if (name == "kernel.gelu")
    return buildGeluPayload(builder, loc, inputs[0], attrs);
  if (name == "kernel.equal" || name == "kernel.not_equal" ||
      name == "kernel.less" || name == "kernel.less_equal")
    return buildComparisonPayload(builder, loc, name, inputs[0], inputs[1],
                                  output);
  SmallVector<Value> args;
  for (Value input : inputs)
    args.push_back(toSignlessInteger(builder, loc, input));
  Value result;
  if (name == "kernel.range") {
    Value index = builder.create<linalg::IndexOp>(loc, 0);
    index = builder.create<arith::IndexCastOp>(loc, args[0].getType(), index);
    Value step = builder.create<arith::MulIOp>(loc, index, args[1]);
    result = builder.create<arith::AddIOp>(loc, args[0], step);
  } else if (name == "kernel.bitcast") {
    Type target = output;
    if (auto integer = dyn_cast<IntegerType>(target))
      target = builder.getIntegerType(integer.getWidth());
    result = args[0].getType() == target
                 ? args[0]
                 : builder.create<arith::BitcastOp>(loc, target, args[0]);
  } else {
    using Build = Value (*)(OpBuilder &, Location, ValueRange);
    Build build =
        llvm::StringSwitch<Build>(name)
            .Case("kernel.bitwise_and", buildBinaryPayload<arith::AndIOp>)
            .Case("kernel.bitwise_or", buildBinaryPayload<arith::OrIOp>)
            .Case("kernel.bitwise_xor", buildBinaryPayload<arith::XOrIOp>)
            .Case("kernel.shift_left", buildBinaryPayload<arith::ShLIOp>)
            .Case("kernel.shift_right_logical",
                  buildBinaryPayload<arith::ShRUIOp>)
            .Case("kernel.shift_right_arithmetic",
                  buildBinaryPayload<arith::ShRSIOp>)
            .Case("kernel.truncdiv",
                  isa<IntegerType>(inputs[0].getType()) &&
                          cast<IntegerType>(inputs[0].getType()).isUnsigned()
                      ? buildBinaryPayload<arith::DivUIOp>
                      : buildBinaryPayload<arith::DivSIOp>)
            .Case("kernel.mod",
                  isa<IntegerType>(inputs[0].getType()) &&
                          cast<IntegerType>(inputs[0].getType()).isUnsigned()
                      ? buildBinaryPayload<arith::RemUIOp>
                      : buildBinaryPayload<arith::RemSIOp>)
            .Case("kernel.exp2", buildUnaryPayload<math::Exp2Op>)
            .Case("kernel.sin", buildUnaryPayload<math::SinOp>)
            .Case("kernel.cos", buildUnaryPayload<math::CosOp>)
            .Case("kernel.tan", buildUnaryPayload<math::TanOp>)
            .Case("kernel.arc_sin", buildUnaryPayload<math::AsinOp>)
            .Case("kernel.log2", buildUnaryPayload<math::Log2Op>)
            .Case("kernel.log10", buildUnaryPayload<math::Log10Op>)
            .Default(nullptr);
    assert(build && "missing Kernel scalar payload");
    result = build(builder, loc, args);
  }
  return restoreScalarType(builder, loc, result, output);
}

ArrayAttr buildElementwiseIndexingMaps(Operation *op) {
  auto dps = cast<DestinationStyleOpInterface>(op);
  auto output = cast<ShapedType>(dps.getDpsInits()[0].getType());
  int64_t rank = output.getRank();
  SmallVector<AffineMap> maps;
  for (Value value : op->getOperands()) {
    SmallVector<AffineExpr> expressions;
    if (auto type = dyn_cast<ShapedType>(value.getType()))
      for (int64_t dim = 0; dim < type.getRank(); ++dim)
        expressions.push_back(
            type.getDimSize(dim) == 1
                ? getAffineConstantExpr(0, op->getContext())
                : getAffineDimExpr(rank - type.getRank() + dim,
                                   op->getContext()));
    maps.push_back(AffineMap::get(rank, 0, expressions, op->getContext()));
  }
  // Output dimensions, including singleton dimensions, define the loop space.
  maps.back() = AffineMap::getMultiDimIdentityMap(rank, op->getContext());
  return Builder(op->getContext()).getAffineMapArrayAttr(maps);
}

} // namespace

LogicalResult verifyElementwiseStructure(Operation *op, unsigned inputs) {
  auto segments = op->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
  if (!segments || segments.size() != 2 ||
      segments[0] != static_cast<int32_t>(inputs) || segments[1] != 1 ||
      op->getNumOperands() != inputs + 1)
    return op->emitOpError(
        "requires the declared input arity and exactly one DPS output");
  auto output = dyn_cast<ShapedType>(op->getOperand(inputs).getType());
  if (!output || !output.hasRank() ||
      !isa<RankedTensorType, MemRefType>(output))
    return op->emitOpError("DPS output must be a ranked tensor or memref");
  for (Type input : op->getOperands().take_front(inputs).getTypes())
    if (failed(verifyBroadcastCompatibility(op, input, output)))
      return failure();
  if (op->getName().getStringRef() == "kernel.range" &&
      (output.getRank() != 1 ||
       llvm::any_of(op->getOperands().take_front(inputs).getTypes(),
                    [](Type t) { return isa<ShapedType>(t); })))
    return op->emitOpError(
        "range requires scalar start/step and a rank-one output");
  return verifyElementwiseTypes(
      op, op->getOperands().take_front(inputs).getTypes(), output);
}

#define DEFINE_ELEMENTWISE_INTERFACES(OpName)                                  \
  SmallVector<utils::IteratorType> OpName::getIteratorTypesArray() {           \
    auto dps = cast<DestinationStyleOpInterface>(getOperation());              \
    return SmallVector<utils::IteratorType>(                                   \
        cast<ShapedType>(dps.getDpsInits()[0].getType()).getRank(),            \
        utils::IteratorType::parallel);                                        \
  }                                                                            \
  ArrayAttr OpName::getIndexingMaps() {                                        \
    return buildElementwiseIndexingMaps(getOperation());                       \
  }                                                                            \
  void OpName::regionBuilder(ImplicitLocOpBuilder &builder, Block &block,      \
                             ArrayRef<NamedAttribute> attrs,                   \
                             function_ref<InFlightDiagnostic()>) {             \
    Value result =                                                             \
        buildElementwisePayload(builder, builder.getLoc(), getOperationName(), \
                                block.getArguments().drop_back(),              \
                                block.getArguments().back().getType(), attrs); \
    builder.create<linalg::YieldOp>(builder.getLoc(), result);                 \
  }                                                                            \
  void OpName::getEffects(                                                     \
      SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {               \
    auto dps = cast<DestinationStyleOpInterface>(getOperation());              \
    for (OpOperand * operand : dps.getDpsInputOperands())                      \
      if (isa<MemRefType>(operand->get().getType()))                           \
        effects.emplace_back(MemoryEffects::Read::get(), operand);             \
    for (OpOperand & operand : dps.getDpsInitsMutable()) {                     \
      if (!isa<MemRefType>(operand.get().getType()))                           \
        continue;                                                              \
      if (cast<linalg::LinalgOp>(getOperation())                               \
              .payloadUsesValueFromOperand(&operand))                          \
        effects.emplace_back(MemoryEffects::Read::get(), &operand);            \
      effects.emplace_back(MemoryEffects::Write::get(), &operand);             \
    }                                                                          \
  }

DEFINE_ELEMENTWISE_INTERFACES(MaccOp)
DEFINE_ELEMENTWISE_INTERFACES(WhereOp)
DEFINE_ELEMENTWISE_INTERFACES(Exp2Op)
DEFINE_ELEMENTWISE_INTERFACES(BitwiseAndOp)
DEFINE_ELEMENTWISE_INTERFACES(BitwiseXorOp)
DEFINE_ELEMENTWISE_INTERFACES(BitwiseOrOp)
DEFINE_ELEMENTWISE_INTERFACES(LogicalOrOp)
DEFINE_ELEMENTWISE_INTERFACES(ModOp)
DEFINE_ELEMENTWISE_INTERFACES(RangeOp)
DEFINE_ELEMENTWISE_INTERFACES(EqualOp)
DEFINE_ELEMENTWISE_INTERFACES(LessOp)
DEFINE_ELEMENTWISE_INTERFACES(LessEqualOp)
DEFINE_ELEMENTWISE_INTERFACES(NotEqualOp)
DEFINE_ELEMENTWISE_INTERFACES(SigmoidOp)
DEFINE_ELEMENTWISE_INTERFACES(GeluOp)
DEFINE_ELEMENTWISE_INTERFACES(TruncdivOp)
DEFINE_ELEMENTWISE_INTERFACES(BitcastOp)
DEFINE_ELEMENTWISE_INTERFACES(ShiftLeftOp)
DEFINE_ELEMENTWISE_INTERFACES(ShiftRightLogicalOp)
DEFINE_ELEMENTWISE_INTERFACES(ShiftRightArithmeticOp)
DEFINE_ELEMENTWISE_INTERFACES(TanOp)
DEFINE_ELEMENTWISE_INTERFACES(Log2Op)
DEFINE_ELEMENTWISE_INTERFACES(Log10Op)
DEFINE_ELEMENTWISE_INTERFACES(SinOp)
DEFINE_ELEMENTWISE_INTERFACES(CosOp)
DEFINE_ELEMENTWISE_INTERFACES(ArcSinOp)
#undef DEFINE_ELEMENTWISE_INTERFACES

LogicalResult BitcastOp::verify() {
  // Generic broadcasting is not a bitcast: shapes and element widths are exact.
  auto source = dyn_cast<ShapedType>(getInputs()[0].getType());
  auto target = cast<ShapedType>(getOutputs()[0].getType());
  if (!source || source.getShape() != target.getShape())
    return emitOpError("bitcast requires identical input and output shapes");
  return success();
}

} // namespace mlir::kernel
