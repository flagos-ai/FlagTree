#include "../../RPUTransforms/RPUProfileMatcher.h"
#include "RPUPlan/IR/Dialect.h"

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;
using namespace mlir::rpu::plan;

namespace {

bool isSupportedPattern(StringRef pattern) {
  return llvm::StringSwitch<bool>(pattern)
      .Case("add", true)
      .Case("gemm", true)
      .Case("flashattention", true)
      .Case("softmax", true)
      .Case("convkxk", true)
      .Case("resnet_block", true)
      .Case("resnet50_bottleneck", true)
      .Default(false);
}

IntegerAttr getIntegerField(DictionaryAttr dict, StringRef name) {
  if (!dict)
    return nullptr;
  return dyn_cast_or_null<IntegerAttr>(dict.get(name));
}

StringAttr getStringField(DictionaryAttr dict, StringRef name) {
  if (!dict)
    return nullptr;
  return dyn_cast_or_null<StringAttr>(dict.get(name));
}

LogicalResult requirePositiveShape(KernelOp op, DictionaryAttr shape,
                                   StringRef name) {
  IntegerAttr value = getIntegerField(shape, name);
  if (!value || value.getInt() <= 0)
    return op.emitOpError("shape field ")
           << name << " must be a positive integer";
  return success();
}

LogicalResult requireArg(KernelOp op, DictionaryAttr args, StringRef name,
                         int64_t paramCount) {
  IntegerAttr value = getIntegerField(args, name);
  if (!value)
    return op.emitOpError("requires args field ") << name;
  if (value.getInt() < 0 || value.getInt() >= paramCount)
    return op.emitOpError("argument index ")
           << value.getInt() << " is outside signature parameter range";
  return success();
}

LogicalResult verifyRequiredShapes(KernelOp op, StringRef pattern,
                                   DictionaryAttr shape) {
  if (pattern == "add") {
    if (failed(requirePositiveShape(op, shape, "n")) ||
        failed(requirePositiveShape(op, shape, "logical_n")))
      return failure();
    return success();
  }
  if (pattern == "gemm") {
    if (failed(requirePositiveShape(op, shape, "m")) ||
        failed(requirePositiveShape(op, shape, "n")) ||
        failed(requirePositiveShape(op, shape, "k")))
      return failure();
    return success();
  }
  if (pattern == "flashattention") {
    for (StringRef name : {"batch", "q_heads", "kv_heads", "seq_q", "seq_k",
                           "head_dim", "q_block", "k_block", "qk_loop",
                           "pv_loop", "grid_q", "grid_kv", "cores", "warps"})
      if (failed(requirePositiveShape(op, shape, name)))
        return failure();
    return success();
  }
  if (pattern == "softmax")
    return requirePositiveShape(op, shape, "n");
  if (pattern == "convkxk") {
    for (StringRef name :
         {"m", "kernel_size", "in_channels", "out_channels", "input_width"})
      if (failed(requirePositiveShape(op, shape, name)))
        return failure();
    return success();
  }
  if (pattern == "resnet_block") {
    for (StringRef name : {"m", "channels", "hidden"})
      if (failed(requirePositiveShape(op, shape, name)))
        return failure();
    return success();
  }
  if (pattern == "resnet50_bottleneck") {
    for (StringRef name :
         {"m", "kernel_size", "channels", "bottleneck", "input_width"})
      if (failed(requirePositiveShape(op, shape, name)))
        return failure();
    return success();
  }
  return success();
}

LogicalResult verifyRequiredArgs(KernelOp op, StringRef pattern,
                                 DictionaryAttr args, int64_t paramCount) {
  if (pattern == "add" || pattern == "gemm") {
    for (StringRef name : {"out", "lhs", "rhs"})
      if (failed(requireArg(op, args, name, paramCount)))
        return failure();
    return success();
  }
  if (pattern == "flashattention") {
    for (StringRef name : {"q", "k", "v", "out"})
      if (failed(requireArg(op, args, name, paramCount)))
        return failure();
    return success();
  }
  if (pattern == "softmax") {
    for (StringRef name : {"out", "input"})
      if (failed(requireArg(op, args, name, paramCount)))
        return failure();
    return success();
  }
  if (pattern == "convkxk") {
    for (StringRef name : {"out", "input", "weight"})
      if (failed(requireArg(op, args, name, paramCount)))
        return failure();
    return success();
  }
  if (pattern == "resnet_block") {
    for (StringRef name : {"out", "x", "w1", "w2"})
      if (failed(requireArg(op, args, name, paramCount)))
        return failure();
    return success();
  }
  if (pattern == "resnet50_bottleneck") {
    for (StringRef name : {"out", "input", "w1", "w2", "w3"})
      if (failed(requireArg(op, args, name, paramCount)))
        return failure();
    return success();
  }
  return success();
}

} // namespace

LogicalResult KernelOp::verify() {
  auto module = getOperation()->getParentOfType<ModuleOp>();
  if (!module || getOperation()->getParentOp() != module.getOperation())
    return emitOpError("must be a top-level operation in builtin.module");

  if (getVersion() != 1)
    return emitOpError("requires version 1");

  if (getSymName().empty())
    return emitOpError("requires non-empty sym_name");

  if (getKernelName().empty())
    return emitOpError("requires non-empty kernel_name");

  StringRef sourceName = getSourceFuncAttr().getValue();
  if (getSymName() == sourceName)
    return emitOpError("sym_name must not equal source_func");

  auto source = module.lookupSymbol<triton::FuncOp>(sourceName);
  if (!source)
    return emitOpError("source_func must reference an existing tt.func");

  std::optional<StringRef> visibility = source.getSymVisibility();
  if (visibility && *visibility != "public")
    return emitOpError("source_func must reference a public tt.func");

  StringRef pattern = getPattern();
  if (!isSupportedPattern(pattern))
    return emitOpError("unsupported pattern ") << pattern;

  DictionaryAttr signature = getSignature();
  if (!signature)
    return emitOpError("requires signature dictionary");

  StringAttr returnType = getStringField(signature, "return_type");
  if (!returnType || returnType.getValue() != "void")
    return emitOpError("signature.return_type must be void");

  auto params = dyn_cast_or_null<ArrayAttr>(signature.get("params"));
  if (!params)
    return emitOpError("requires signature.params array");

  if (module->hasAttr("rpu.pl_m") || getShape().get("pl") ||
      (source.getNumArguments() && source.getArgAttr(0, "tt.rpu.pl_profile"))) {
    auto c = mlir::rpu::pl_detail::recognize(source);
    if (pattern != "gemm" || !c ||
        params.size() != size_t(c->fullKAccumulation ? (c->bias ? 4 : 3) : 5))
      return emitOpError(
          "packed ParallelLinear requires its FP16 source graph");
    auto check = [](DictionaryAttr attrs, StringRef key, int64_t value) {
      auto field = getIntegerField(attrs, key);
      return field && field.getInt() == value;
    };
    for (auto [key, value] :
         std::initializer_list<std::pair<StringRef, int64_t>>{
             {"pl", 1},
             {"m", c->m},
             {"n", c->localN()},
             {"k", c->localK()},
             {"global_n", c->n},
             {"global_k", c->k},
             {"cores", c->cores},
             {"tile_m", c->tileM},
             {"tile_n", c->tileN},
             {"row", c->row},
             {"bias", c->bias},
             {"full_k_accumulation", c->fullKAccumulation},
             {"grid_x", c->gridX},
             {"grid_y", c->gridY}})
      if (!check(getShape(), key, value))
        return emitOpError("ParallelLinear shape disagrees with its source: ")
               << key;
    for (auto [key, value] :
         std::initializer_list<std::pair<StringRef, int64_t>>{
             {"lhs", c->fullKAccumulation ? 1 : 0},
             {"rhs", c->fullKAccumulation ? 2 : 1},
             {"out", c->fullKAccumulation ? 0 : 4}})
      if (!check(getArgs(), key, value))
        return emitOpError("invalid ParallelLinear argument index: ") << key;
    for (auto [key, value] :
         std::initializer_list<std::pair<StringRef, int64_t>>{
             {"lhs", c->fullKAccumulation ? 1 : 0},
             {"rhs", c->fullKAccumulation ? 2 : 1},
             {"out", c->fullKAccumulation ? 0 : 4},
             {"m", c->m},
             {"n", c->localN()},
             {"k", c->localK()}})
      if (!check(getEmission(), key, value))
        return emitOpError("invalid ParallelLinear emission field: ") << key;
    if ((!c->fullKAccumulation &&
         (!check(getArgs(), "scale", 2) || !check(getArgs(), "bias", 3))) ||
        (c->fullKAccumulation && c->bias && !check(getArgs(), "bias", 3)))
      return emitOpError("invalid ParallelLinear optional ABI argument");
    auto flag = [](DictionaryAttr attrs, StringRef key) {
      auto field =
          attrs ? dyn_cast_or_null<BoolAttr>(attrs.get(key)) : BoolAttr{};
      return field && field.getValue();
    };
    if (!flag(getEmission(), "pl") ||
        getStringField(getEmission(), "kind") !=
            StringAttr::get(getContext(), "gemm") ||
        !flag(getMask(), "masked") || !flag(getMask(), "tile_padding") ||
        !check(getLayout(), "pack", 16))
      return emitOpError("invalid ParallelLinear packing, emission or mask");
    for (auto [key, value] :
         std::initializer_list<std::pair<StringRef, StringRef>>{
             {"rounding", c->fullKAccumulation
                              ? "fp32_full_k_then_bias_then_fp16"
                              : "dot_fp32_half_carry"},
             {"access", "tensor_parallel_packed"},
             {"order", "nb_kb_core_n16_pack"},
             {"memory", "local_x_y_ddr_weight"},
             {"collective", "none"},
             {"output", c->row ? "partial_y" : "column_shard"}})
      if (getStringField(getLayout(), key) !=
          StringAttr::get(getContext(), value))
        return emitOpError("invalid ParallelLinear layout: ") << key;
    for (StringRef feature :
         {"ctx.load", "tile.load_explicit_2d", "ctx.mma", "ctx.store"})
      if (!llvm::is_contained(getRequiredDslFeatures(),
                              StringAttr::get(getContext(), feature)))
        return emitOpError("missing ParallelLinear feature: ") << feature;
  }

  for (auto [index, paramAttr] : llvm::enumerate(params)) {
    auto param = dyn_cast<DictionaryAttr>(paramAttr);
    if (!param)
      return emitOpError("signature.params entries must be dictionaries");

    IntegerAttr paramIndex = getIntegerField(param, "index");
    if (!paramIndex || paramIndex.getInt() != static_cast<int64_t>(index))
      return emitOpError("signature.params indices must be contiguous");

    StringAttr kind = getStringField(param, "kind");
    StringAttr elementType = getStringField(param, "element_type");
    bool flashBoardScalar =
        pattern == "flashattention" && kind && kind.getValue() == "scalar" &&
        elementType &&
        (elementType.getValue() == "i32" || elementType.getValue() == "u32");
    if (flashBoardScalar) {
      if (static_cast<int64_t>(index) >=
              source.getFunctionType().getNumInputs() ||
          !isa<IntegerType>(source.getFunctionType().getInput(index)) ||
          cast<IntegerType>(source.getFunctionType().getInput(index))
                  .getWidth() != 32)
        return emitOpError("flashattention scalar signature entry must match "
                           "i32 source argument");
      continue;
    }
    bool flashBoardDDR = pattern == "flashattention" && kind &&
                         kind.getValue() == "ddr_large" && elementType &&
                         elementType.getValue() == "f16";
    if (flashBoardDDR)
      continue;
    if (!kind || kind.getValue() != "ptr")
      return emitOpError("signature.params kind must be ptr");
    if (!elementType || elementType.getValue() != "f16")
      return emitOpError("signature.params element_type must be f16");
  }

  DictionaryAttr args = getArgs();
  if (!args)
    return emitOpError("requires args dictionary");
  if (failed(verifyRequiredArgs(*this, pattern, args, params.size())))
    return failure();

  DictionaryAttr shape = getShape();
  if (!shape)
    return emitOpError("requires shape dictionary");
  if (failed(verifyRequiredShapes(*this, pattern, shape)))
    return failure();

  DictionaryAttr mask = getMask();
  if (!mask)
    return emitOpError("requires mask dictionary");
  if (!isa_and_nonnull<BoolAttr>(mask.get("masked")))
    return emitOpError("requires mask.masked boolean");

  DictionaryAttr layout = getLayout();
  if (!layout)
    return emitOpError("requires layout dictionary");
  if (!layout.get("memory") && !layout.get("access") && !layout.get("order") &&
      !layout.get("tile") && !layout.get("window"))
    return emitOpError(
        "layout requires stable memory/access/order/tile/window fields");

  for (Attribute feature : getRequiredDslFeatures()) {
    if (!isa<StringAttr>(feature))
      return emitOpError("required_dsl_features entries must be strings");
  }

  if (!getEmission())
    return emitOpError("requires emission dictionary");

  return success();
}

#define GET_OP_CLASSES
#include "RPUPlan/IR/RPUPlanOps.cpp.inc"
