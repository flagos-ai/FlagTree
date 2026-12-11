#include "RPUDSLEmitter.h"
#include "RPUDSLSourceBuilder.h"
#include "RPUPlan/IR/Dialect.h"
#include "RPUPlanModel.h"
#include "RPUProfileContract.h"
#include "RPUProfileMatcher.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include <cmath>
#include <limits>
#include <optional>

namespace mlir {
namespace rpu {

std::vector<std::string> directRPUDSLSupportedPatterns() {
  return {"add",     "gemm",         "flashattention",
          "softmax", "sqrt",         "reduce_sum_all",
          "convkxk", "resnet_block", "resnet50_bottleneck"};
}

bool isDirectRPUDSLSupportedPattern(llvm::StringRef pattern) {
  for (const std::string &supported : directRPUDSLSupportedPatterns()) {
    if (pattern == supported)
      return true;
  }
  return false;
}

static FailureOr<int64_t> getIntegerField(plan::KernelOp op,
                                          const llvm::json::Object &object,
                                          llvm::StringRef name) {
  std::optional<int64_t> value = object.getInteger(name);
  if (!value) {
    op.emitError("direct .rc emission requires integer emission field ")
        << name;
    return failure();
  }
  return *value;
}

static FailureOr<bool> getBooleanField(plan::KernelOp op,
                                       const llvm::json::Object &object,
                                       llvm::StringRef name) {
  std::optional<bool> value = object.getBoolean(name);
  if (!value) {
    op.emitError("direct .rc emission requires boolean emission field ")
        << name;
    return failure();
  }
  return *value;
}

static FailureOr<std::string> formatSignature(plan::KernelOp op,
                                              const RPUPlan &plan) {
  llvm::SmallVector<std::string> params;
  for (const llvm::json::Object &param : plan.signatureParams) {
    std::optional<int64_t> index = param.getInteger("index");
    std::optional<llvm::StringRef> name = param.getString("name");
    std::optional<llvm::StringRef> kind = param.getString("kind");
    std::optional<llvm::StringRef> elementType =
        param.getString("element_type");
    if (!index || !name || !kind || !elementType ||
        (*kind != "ptr" && *kind != "ddr_large" && *kind != "scalar") ||
        (*kind == "scalar" ? *elementType != "u32" : *elementType != "f16")) {
      op.emitError("direct .rc emission only supports f16 pointers, DDR_large "
                   "pointers, or u32 scalars");
      return failure();
    }
    if (*kind == "ddr_large")
      params.push_back(llvm::formatv("DDR_large {0}", *name).str());
    else if (*kind == "scalar")
      params.push_back(llvm::formatv("unsigned int {0}", *name).str());
    else
      params.push_back(llvm::formatv("half* {0}", *name).str());
  }

  std::string result;
  llvm::raw_string_ostream os(result);
  llvm::interleaveComma(params, os);
  return os.str();
}

static void emitFARowReductionHelper(llvm::raw_string_ostream &os) {
  os << R"rc(template<class Combine, int N>
RPU_INLINE auto fa_reduce_columns(Context &ctx, const Tile<half,16,N> &x) {
  Tile<half,32,N/2> halves{x.offset, x.top};
  auto partial = rpu::tile::reduce<Combine,1,half,32,N/2>(halves, &ctx);
  Tile<half,16,1> a{partial.offset, partial.top};
  Tile<half,16,1> b{(short)(partial.offset + detail::SlotUnits<half>::value), partial.top};
  if constexpr (__is_same(Combine, rpu::tile::AddCombine)) return a+b;
  else return rpu::max_binop(a,b);
}
)rc";
}

static void emitFAExpInPlaceHelper(llvm::raw_string_ostream &os) {
  os << R"rc(template<int M, int N>
RPU_INLINE void fa_exp_inplace(Tile<half,M,N> &x) {
  short i;
  LoopStepInfo step[1]={{&i,(short)1}};
  FragVData frag(x.ptr(),step);
  #pragma rpu_hwloop_ul
  for(i=0;i<(M/16)*(N/16);++i)
    rpu::valuExecute_async(frag,frag,frag,rpu::__ValuOpc::exp);
  rpu::fenceValu(0);
}
)rc";
}

static bool hasSupportedFAPrecision(const llvm::json::Object *contract) {
  auto types = contract ? contract->getObject("types") : nullptr;
  auto precision = contract ? contract->getObject("precision") : nullptr;
  if (!types || !precision)
    return false;
  for (auto field : {"q", "k", "v", "output"})
    if (types->getString(field) != "f16")
      return false;
  for (auto field : {"qk_accum", "softmax_accum", "pv_accum"})
    if (types->getString(field) != "f32")
      return false;
  auto scale = contract->getBoolean("scale");
  auto profile = contract->getString("profile");
  if (!scale || !profile ||
      precision->getString("qk_materialization") !=
          (faUsesQKResidual(*profile, *scale) ? "f16_residual" : "f16"))
    return false;
  return precision->getString("mma_internal") == "f32" &&
         precision->getString("tile_carry") == "f16";
}

static FailureOr<std::string>
emitFAUnivMinibatchDslProgram(plan::KernelOp op, const RPUPlan &plan,
                              llvm::StringRef args) {
  auto shape = [&](llvm::StringRef name) -> std::optional<int64_t> {
    auto it = plan.shape.find(name.str());
    return it == plan.shape.end() ? std::nullopt
                                  : std::optional<int64_t>(it->second);
  };
  auto contract = plan.emission.getObject("contract");
  if (!hasSupportedFAPrecision(contract)) {
    op.emitError(
        "FA emitter requires f32 MMA and f16 tile carry with f16 storage");
    return failure();
  }
  auto profile = contract ? contract->getString("profile") : std::nullopt;
  if (!contract || !profile || *profile != "fa_univ_vctxlen_minibatch" ||
      !shape("seq_q") || !shape("seq_k") || !shape("head_dim") ||
      !shape("q_heads") || !shape("cores") || !shape("q_block") ||
      !shape("k_block") || !shape("grid_q") || !shape("grid_kv") ||
      !shape("image_batch_count") || !shape("per_image_ctx_len")) {
    op.emitError(
        "FA-univ minibatch DSL emitter requires a complete typed contract");
    return failure();
  }
  const int64_t seqQ = *shape("seq_q");
  const int64_t seqK = *shape("seq_k");
  const int64_t headDim = *shape("head_dim");
  const int64_t physicalHeadDim =
      shape("physical_head_dim") ? *shape("physical_head_dim") : headDim;
  const int64_t qHeads = *shape("q_heads");
  const int64_t cores = *shape("cores");
  const int64_t qBlock = *shape("q_block");
  const int64_t kBlock = *shape("k_block");
  const int64_t gridQ = *shape("grid_q");
  const int64_t gridKV = *shape("grid_kv");
  const int64_t images = *shape("image_batch_count");
  const int64_t perImage = *shape("per_image_ctx_len");
  const int64_t logicalHeadDim =
      shape("logical_head_dim") ? *shape("logical_head_dim") : headDim;
  auto contractScale = contract->getBoolean("scale");
  if (!contractScale)
    return failure();
  auto storageShape = contract->getObject("shape");
  auto storageInt = [&](llvm::StringRef name) -> std::optional<int64_t> {
    return storageShape ? storageShape->getInteger(name) : std::nullopt;
  };
  if (seqQ <= 0 || headDim <= 0 || !storageInt("storage_head_dim") ||
      *storageInt("storage_head_dim") != headDim ||
      !storageInt("q_head_stride") || *storageInt("q_head_stride") != headDim ||
      !storageInt("kv_head_stride") ||
      *storageInt("kv_head_stride") / seqQ != headDim ||
      *storageInt("kv_head_stride") % seqQ != 0) {
    op.emitError("minibatch storage strides must match the graph-proven "
                 "per-head/image mapping");
    return failure();
  }
  if (cores != 8 ||
      !faFitsAddressRange(seqQ, seqK, headDim, qHeads, qHeads, cores, kBlock,
                          true, "none", 0) ||
      !faImageTilesSupported(qBlock, kBlock) || images <= 0 || perImage <= 0 ||
      seqQ / images != perImage || seqQ % images || seqK != perImage ||
      perImage % qBlock || perImage / qBlock < 2 || gridQ != seqQ / qBlock ||
      gridKV != qHeads / cores || perImage % kBlock != 0 ||
      physicalHeadDim % 16 != 0 || physicalHeadDim < headDim) {
    op.emitError("FA-univ minibatch DSL emitter received an unsupported shape");
    return failure();
  }
  auto getArg = [&](llvm::StringRef name) -> std::optional<int64_t> {
    auto it = plan.args.find(name.str());
    return it == plan.args.end() ? std::nullopt
                                 : std::optional<int64_t>(it->second);
  };
  auto out = getArg("out");
  auto q = getArg("q");
  auto k = getArg("k");
  auto v = getArg("v");
  if (!out || !q || !k || !v)
    return failure();

  const int64_t headsPerCore = qHeads / cores;
  const int64_t kvBlocks = (perImage + kBlock - 1) / kBlock;
  const double qkScale =
      *contractScale ? 1.0 / std::sqrt(static_cast<double>(logicalHeadDim))
                     : 1.0;
  const bool splitReduction = qBlock == 16 && kBlock > 16;
  const std::string reduceMax =
      splitReduction ? "fa_reduce_columns<rpu::tile::MaxCombine>(ctx, S_ij)"
                     : "ctx.reduce_max<1>(S_ij)";
  const std::string reduceSum =
      splitReduction ? "fa_reduce_columns<rpu::tile::AddCombine>(ctx, S_ij)"
                     : "ctx.reduce_sum<1>(S_ij)";
  std::string source;
  llvm::raw_string_ostream os(source);
  os << "// Auto-emitted FA-univ minibatch DSL; source is the typed Triton "
        "Plan.\n"
     << "// explicit KV layout: PACKED-compatible prepacked head "
        "chunks/vectors; "
        "image offsets are token offsets.\n"
     << "// rpu-required-grid: x=" << gridQ << " y=" << gridKV
     << " cores=" << cores << " warps_per_core=8\n"
     << "#include \"rpu_tile.h\"\nusing namespace rpu;\n"
     << "constexpr short SEQ_Q=" << seqQ << ";\n"
     << "constexpr short PER_IMAGE_CTX=" << perImage << ";\n"
     << "constexpr short IMAGES=" << images << ";\n"
     << "constexpr short LOGICAL_D=" << logicalHeadDim << ";\n"
     << "constexpr short BD=" << headDim << ";\n"
     << "constexpr short BM=" << qBlock << ";\n"
     << "constexpr short BLOCK_KV=" << kBlock << ";\n"
     << "constexpr short KV_BLOCKS=" << kvBlocks << ";\n"
     << "constexpr short HEADS_PER_CORE=" << headsPerCore << ";\n"
     << "constexpr rpu::tile::swizzle::KVCacheParams "
        "MINI_KV_PARAMS{2,16,BD,HEADS_PER_CORE*BD};\n"
     << "constexpr float QK_SCALE=" << std::to_string(qkScale) << "f;\n";
  if (splitReduction)
    emitFARowReductionHelper(os);
  os << "__rprog__ void " << plan.kernelName << "(" << args << ") {\n"
     << "  VcfgContext ctx;\n"
     << "  Array<half,2> Q_arr{arg" << *q << ", SEQ_Q, HEADS_PER_CORE*BD};\n"
     << "  Array<half,2> O_arr{arg" << *out << ", SEQ_Q, HEADS_PER_CORE*BD};\n"
     << "  const short block_x=(short)bid<0>();\n"
     << "  const short image_idx=(short)(block_x/(" << (gridQ / images)
     << "));\n"
     << "  const short local_q=(short)(block_x%(" << (gridQ / images) << "));\n"
     << "  const short hi=(short)bid<1>();\n"
     << "  const short global_head=(short)((coreId_u & 7)*HEADS_PER_CORE+hi);\n"
     << "  const short head_chunk=(short)(global_head/HEADS_PER_CORE);\n"
     << "  const short head_vector=(short)(global_head%HEADS_PER_CORE);\n"
     << "  const short q_start=(short)(block_x*BM);\n"
     << "  auto "
        "Q_tile=ctx.load<half,BM,BD>(Q_arr,IndexList<2>{q_start,(short)(hi*BD)}"
        ");\n"
     << "  auto m_i=ctx.full<half,BM,1>((half)(-65504.0f));\n"
     << "  auto l_i=ctx.full<half,BM,1>((half)0.0f);\n"
     << "  auto O_acc=ctx.zeros<half,BM,BD>();\n"
     << "  #pragma rpu_hwloop_ul\n"
     << "  for(short j=0;j<KV_BLOCKS;++j){\n"
     << "    auto sg=ctx.scope_guard();\n"
     << "    const int "
        "kv_start=(int)image_idx*(int)PER_IMAGE_CTX+(int)j*BLOCK_KV;\n"
     << "    const int "
        "kv_base=rpu::tile::swizzle::kv_base_offset(MINI_KV_PARAMS,(short)0,"
        "head_vector,kv_start/16,head_chunk);\n"
     << "    const auto "
        "kd=rpu::tile::swizzle::make_kv_cache_desc<rpu::tile::swizzle::"
        "KVCacheOrder::K>(MINI_KV_PARAMS,(short)(BLOCK_KV/16),(short)(BD/"
        "16));\n"
     << "    auto K_chunk=rpu::tile::load_explicit_2d<half,BLOCK_KV,BD>(arg"
     << *k << ",kv_base,kd,&ctx);\n"
     << "    auto S_ij=ctx.zeros<half,BM,BLOCK_KV>();\n"
     << "    { auto scale_scope=ctx.set_scale(QK_SCALE); "
        "ctx.mma<BM,BD,BLOCK_KV>(Q_tile,K_chunk,S_ij); }\n"
     << "    auto m_block=" << reduceMax << ";\n"
     << "    auto m_new=rpu::max_binop(m_i,m_block);\n"
     << "    auto alpha=exp(m_i-m_new);\n"
     << "    S_ij-=m_new; S_ij=exp(S_ij);\n"
     << "    auto rsum_P=" << reduceSum << ";\n"
     << "    l_i*=alpha; l_i+=rsum_P; O_acc*=alpha;\n"
     << "    const auto "
        "vd=rpu::tile::swizzle::make_kv_cache_desc<rpu::tile::swizzle::"
        "KVCacheOrder::V>(MINI_KV_PARAMS,(short)(BLOCK_KV/16),(short)(BD/"
        "16));\n"
     << "    auto V_chunk=rpu::tile::load_explicit_2d<half,BD,BLOCK_KV>(arg"
     << *v << ",kv_base,vd,&ctx);\n"
     << "    ctx.mma<BM,BLOCK_KV,BD>(S_ij,V_chunk,O_acc);\n"
     << "    rpu::copy_to(m_i,m_new);\n"
     << "  }\n"
     << "  auto O_final=O_acc/l_i;\n"
     << "  "
        "ctx.store<half,BM,BD>(O_arr,IndexList<2>{q_start,(short)(hi*BD)},O_"
        "final);\n"
     << "}\n";
  return os.str();
}

static FailureOr<std::string> emitFlashAttentionProgram(plan::KernelOp op,
                                                        const RPUPlan &plan,
                                                        llvm::StringRef args) {
  FailureOr<int64_t> seqQ = getIntegerField(op, plan.emission, "seq_q");
  FailureOr<int64_t> seqK = getIntegerField(op, plan.emission, "seq_k");
  FailureOr<int64_t> headDim = getIntegerField(op, plan.emission, "head_dim");
  FailureOr<int64_t> qHeads = getIntegerField(op, plan.emission, "q_heads");
  FailureOr<int64_t> kvHeads = getIntegerField(op, plan.emission, "kv_heads");
  FailureOr<int64_t> cores = getIntegerField(op, plan.emission, "cores");
  FailureOr<int64_t> blockQ = getIntegerField(op, plan.emission, "block_q");
  FailureOr<int64_t> blockKV = getIntegerField(op, plan.emission, "block_kv");
  FailureOr<bool> causal = getBooleanField(op, plan.emission, "causal");
  FailureOr<int64_t> out = getIntegerField(op, plan.emission, "out");
  FailureOr<int64_t> q = getIntegerField(op, plan.emission, "q");
  FailureOr<int64_t> k = getIntegerField(op, plan.emission, "k");
  FailureOr<int64_t> v = getIntegerField(op, plan.emission, "v");
  FailureOr<int64_t> mask = getIntegerField(op, plan.emission, "mask");
  FailureOr<int64_t> kScratch = getIntegerField(op, plan.emission, "k_scratch");
  FailureOr<int64_t> vScratch = getIntegerField(op, plan.emission, "v_scratch");
  FailureOr<bool> looplessSingleTile =
      getBooleanField(op, plan.emission, "loopless_single_tile");
  if (failed(seqQ) || failed(seqK) || failed(headDim) || failed(qHeads) ||
      failed(kvHeads) || failed(cores) || failed(blockQ) || failed(blockKV) ||
      failed(causal) || failed(out) || failed(q) || failed(k) || failed(v) ||
      failed(mask) || failed(kScratch) || failed(vScratch) ||
      failed(looplessSingleTile))
    return failure();

  const llvm::json::Object *contract = plan.emission.getObject("contract");
  auto contractString =
      [&](llvm::StringRef name) -> std::optional<llvm::StringRef> {
    return contract ? contract->getString(name) : std::nullopt;
  };
  auto contractInt = [&](llvm::StringRef name) -> std::optional<int64_t> {
    return contract ? contract->getInteger(name) : std::nullopt;
  };
  auto contractLayout = contract ? contract->getObject("layout") : nullptr;
  auto contractWindow =
      contractLayout ? contractLayout->getObject("window") : nullptr;
  auto contractShape = contract ? contract->getObject("shape") : nullptr;
  auto contractLoops = contract ? contract->getObject("loops") : nullptr;
  auto contractAbi = contract ? contract->getObject("abi") : nullptr;
  auto abiString = [&](llvm::StringRef name) -> std::optional<llvm::StringRef> {
    return contractAbi ? contractAbi->getString(name) : std::nullopt;
  };
  auto abiInt = [&](llvm::StringRef name) -> std::optional<int64_t> {
    return contractAbi ? contractAbi->getInteger(name) : std::nullopt;
  };
  const bool univDsl = contractString("profile") &&
                       contractString("profile")->starts_with("fa_univ_") &&
                       abiString("variant") && *abiString("variant") == "dsl";
  auto shapeInt = [&](llvm::StringRef name) -> std::optional<int64_t> {
    return contractShape ? contractShape->getInteger(name) : std::nullopt;
  };
  auto loopsInt = [&](llvm::StringRef name) -> std::optional<int64_t> {
    return contractLoops ? contractLoops->getInteger(name) : std::nullopt;
  };
  bool boardContract =
      contractString("profile") &&
      *contractString("profile") == "fixed_board" && abiString("variant") &&
      *abiString("variant") == "board" && abiInt("parameter_count") &&
      *abiInt("parameter_count") == 8 && abiInt("board_parameter_count") &&
      *abiInt("board_parameter_count") == 8 && contractWindow &&
      contractWindow->getBoolean("kv_prepacked") &&
      *contractWindow->getBoolean("kv_prepacked");
  if (univDsl && contractString("profile") &&
      *contractString("profile") != "fa_univ_vctxlen_minibatch" &&
      abiInt("parameter_count") && *abiInt("parameter_count") == 8 &&
      contractWindow && contractWindow->getBoolean("kv_prepacked") &&
      *contractWindow->getBoolean("kv_prepacked") && contractString("family") &&
      *contractString("family") == "flash_attention")
    boardContract = true;
  if (!boardContract) {
    op.emitError(
        "direct FlashAttention emitter requires a checked FA contract");
    return failure();
  }
  if (!contractString("family") ||
      *contractString("family") != "flash_attention" || !contractLayout ||
      !contractLayout->getString("memory") ||
      *contractLayout->getString("memory") != "mixed" ||
      !contractString("mask") ||
      (!univDsl && *contractString("mask") != "none") ||
      (univDsl && *contractString("mask") != "none" &&
       *contractString("mask") != "causal" &&
       !contractString("mask")->starts_with("additive_")) ||
      !contractString("emission_feature") ||
      *contractString("emission_feature") != "flash_attention" ||
      !shapeInt("q_heads") || *shapeInt("q_heads") != *qHeads ||
      !shapeInt("kv_heads") || *shapeInt("kv_heads") != *kvHeads ||
      !loopsInt("cores") || *loopsInt("cores") != *cores ||
      !shapeInt("head_dim") || *shapeInt("head_dim") != *headDim) {
    op.emitError(
        "direct FlashAttention emitter found a mismatched typed contract");
    return failure();
  }
  // Semantic Triton values remain f32.  The exact DSL/ASM family path uses
  if (contractString("profile") == "fa_univ_dp" ||
      contractString("profile") == "fa_univ_vctxlen") {
    auto storage = shapeInt("storage_head_dim");
    auto qStride = shapeInt("q_head_stride");
    auto kvStride = shapeInt("kv_head_stride");
    if (!faFitsAddressRange(*seqQ, *seqK, *headDim, *qHeads, *kvHeads, *cores,
                            *blockKV, false, *contractString("mask"),
                            shapeInt("mask_physical_k").value_or(*seqK))) {
      op.emitError("FA shape exceeds the index or packed address range");
      return failure();
    }
    if (!storage || !qStride || !kvStride || *storage != *headDim ||
        *qStride != *storage || *seqK <= 0 || *kvStride / *seqK != *storage ||
        *kvStride % *seqK != 0) {
      op.emitError("FA packed-cache storage strides do not match the proven "
                   "address contract");
      return failure();
    }
  }
  // Semantic Triton values remain f32.  The exact DSL/ASM family path uses
  // hardware fp32 MMA accumulation and explicitly materializes the online
  // carry in half tiles; require that encoding rather than silently narrowing
  // an arbitrary f32 contract.
  if (!hasSupportedFAPrecision(contract)) {
    op.emitError("direct FlashAttention emitter requires the checked mixed "
                 "precision contract (f32 MMA accumulator, f16 tile carry)");
    return failure();
  }
  auto expectedParam = [&](size_t index, llvm::StringRef kind,
                           llvm::StringRef elementType, llvm::StringRef name) {
    if (index >= plan.signatureParams.size())
      return false;
    const llvm::json::Object &param = plan.signatureParams[index];
    auto paramIndex = param.getInteger("index");
    auto paramKind = param.getString("kind");
    auto paramType = param.getString("element_type");
    auto paramName = param.getString("name");
    return paramIndex && *paramIndex == static_cast<int64_t>(index) &&
           paramKind && *paramKind == kind && paramType &&
           *paramType == elementType && paramName && *paramName == name;
  };
  const bool exactBoardSignature = !univDsl;
  llvm::StringRef qAccName = "s_qry_acc";
  if (contractString("profile") &&
      *contractString("profile") == "fa_univ_vctxlen")
    qAccName = "context_len";
  else if (contractString("profile") &&
           *contractString("profile") == "fa_univ_vctxlen_minibatch")
    qAccName = "per_image_ctx";
  if (plan.signatureParams.size() != 8 ||
      !expectedParam(0, "ptr", "f16", "arg0") ||
      !expectedParam(1, "ptr", "f16", "arg1") ||
      !expectedParam(2, "ddr_large", "f16", "arg2") ||
      !expectedParam(3, "ddr_large", "f16", "arg3") ||
      !expectedParam(4, "ptr", "f16", "arg4") ||
      !expectedParam(5, "scalar", "u32", qAccName) ||
      !expectedParam(6, "ptr", "f16", "arg6") ||
      !expectedParam(7, "ptr", "f16", "arg7") ||
      (exactBoardSignature &&
       (!plan.signatureParams[5].getInteger("exact_value") ||
        *plan.signatureParams[5].getInteger("exact_value") != 0))) {
    op.emitError(
        "direct FlashAttention emitter requires the typed FA signature");
    return failure();
  }

  if (*cores <= 0 || *kvHeads <= 0 || *blockQ <= 0 || *blockKV <= 0) {
    op.emitError("FA core, head and tile dimensions must be positive");
    return failure();
  }
  const bool compensateQK = faUsesQKResidual(*contractString("profile"),
                                             *contract->getBoolean("scale"));
  const int64_t logicalBlockKV = *blockKV;
  auto scheduledKV = loopsInt("scheduled_k_block");
  const int64_t expectedKV =
      univDsl ? faScheduledKVBlock(*blockQ, logicalBlockKV, *headDim,
                                   compensateQK, *seqK)
              : logicalBlockKV;
  if (!scheduledKV || *scheduledKV != expectedKV) {
    op.emitError("FA scheduled KV tile does not match the vector storage plan");
    return failure();
  }
  if (*looplessSingleTile && *seqK > logicalBlockKV) {
    op.emitError("loopless_single_tile requires one logical KV tile");
    return failure();
  }
  *blockKV = *scheduledKV;
  const bool splitKV = *blockKV != logicalBlockKV;
  if (*seqK > *blockKV)
    *looplessSingleTile = false;
  const int64_t headsPerCore = *qHeads / *cores;
  const bool variableContext = qAccName == "context_len";
  const std::string queryOffset =
      variableContext ? "((int)context_len - (int)SEQ_Q)" : "(int)s_qry_acc";
  const std::string maskRow = *blockQ < *blockKV ? "(q_start % BLOCK_KV)" : "0";
  if (variableContext &&
      (!shapeInt("context_len") || *shapeInt("context_len") != *seqK ||
       (*causal && *seqK < *seqQ))) {
    op.emitError("vctxlen emitter requires matching context and valid causal "
                 "coordinates");
    return failure();
  }
  const bool additiveMask = contractString("mask")->starts_with("additive_");
  const int64_t maskStride = shapeInt("mask_physical_k").value_or(*seqK);
  if (additiveMask && (maskStride < *seqK || *mask != 4)) {
    op.emitError(
        "additive mask requires proven physical stride and argument 4");
    return failure();
  }
  const int64_t maskRowStride =
      contractString("mask") == "additive_1d" ? 0 : maskStride;
  const bool perHeadMask = contractString("mask") == "additive_3d" ||
                           contractString("mask") == "additive_4d";
  // When unscaled QK uses the split high/residual representation, keep the
  // additive bias in the residual tile. Adding it to the half high tile would
  // erase finite sub-ulp biases at large scores (for example 4096 + 1).
  // The residual is exponentiated and multiplied into the same probability
  // path below, so this preserves the existing online softmax structure.
  auto emitAdditiveMask = [&](llvm::raw_string_ostream &os,
                              llvm::StringRef scoreTile = "S_ij") {
    if (!additiveMask)
      return;
    // The checked grid and divisible extents prove every lane of this
    // physical slice in bounds. A zero row stride broadcasts a 1D mask.
    // Descriptor strides are bytes; half* execution offsets are elements.
    if (*seqQ % *blockQ == 0 && *seqK % *blockKV == 0 && maskStride % 16 == 0) {
      os << "        { auto mask_scope = ctx.scope_guard();\n"
         << "          constexpr rpu::tile::TileDesc mask_desc{{{BM/16, "
            "BLOCK_KV/16, "
         << 32 * maskRowStride << "},{BLOCK_KV/16,1,32}}};\n"
         << "          const int mask_element_offset=(("
         << (perHeadMask ? "(int)hi*SEQ_Q+q_start" : "(int)q_start") << ")*"
         << maskRowStride << "+kv_start+(int)thread_id()*" << maskRowStride
         << ");\n"
         << "          auto "
            "additive_tile=rpu::tile::load_explicit_2d_raw<half,BM,BLOCK_KV,"
            "half*>(arg4,mask_desc,mask_element_offset,&ctx);\n"
         << "          " << scoreTile << " += additive_tile;\n        }\n";
      return;
    }
    os << "        { auto mask_scope = ctx.scope_guard();\n"
       << "          TensorTileView<half,BM,BLOCK_KV,MemScope::Local> "
          "additive_view{arg4,"
       << (perHeadMask ? *seqQ * headsPerCore : *seqQ) << "," << maskStride
       << "," << maskRowStride << ",1,"
       << (perHeadMask ? "(int)hi*SEQ_Q+q_start" : "q_start") << ",kv_start};\n"
       << "          auto additive_tile = "
          "static_cast<Tile<half,(int)BM,(int)BLOCK_KV>>(ctx.load(additive_"
          "view));\n"
       << "          " << scoreTile << " += additive_tile;\n        }\n";
  };
  const bool dynamicCausal = *causal && !variableContext;
  const std::string dynamicMask =
      *blockKV % *blockQ != 0 ? "true" : "s_qry_acc % BLOCK_KV != 0";
  const bool nativeCausal =
      *causal &&
      (splitKV || (variableContext && ((*seqK - *seqQ) % *blockKV != 0 ||
                                       *blockKV % *blockQ != 0)));
  const int64_t qBlocks = (*seqQ + *blockQ - 1) / *blockQ;
  const int64_t kvBlocks = (*seqK + *blockKV - 1) / *blockKV;
  const char *kvIndexType = kvBlocks > INT16_MAX ? "int" : "short";
  const int64_t workers = qBlocks * headsPerCore;
  const int64_t loadWorkers = workers < 8 ? workers : 8;
  const bool cooperative = *cores == 8 && *headDim == 128 && *blockKV == 128 &&
                           workers > 1 &&
                           (workers <= 8 ? 8 % workers == 0 : workers % 8 == 0);
  const bool explicitCooperative =
      cooperative && (loadWorkers != 8 || kvBlocks == 1 || *kvHeads != 8);
  const bool explicitCache =
      *blockKV != 128 || *kvHeads != 8 || *headDim != 128;
  auto contractScale = contract ? contract->getBoolean("scale") : std::nullopt;
  if (!contractScale)
    return failure();
  const double qkScale =
      *contractScale
          ? 1.0 / std::sqrt(static_cast<double>(
                      shapeInt("logical_head_dim").value_or(*headDim)))
          : 1.0;
  // The online numerator and denominator admit the same constant factor.
  // Bound the half denominator for long contexts without changing the final
  // normalized value. Powers of two avoid another normal-range rounding step.
  double probabilityScale = 1.0;
  for (int64_t bound = *seqK; bound > 16384; bound = (bound + 1) / 2)
    probabilityScale *= 0.5;
  const std::string rescaleProbability =
      probabilityScale == 1.0 ? "" : "        S_ij *= probability_scale;\n";
  auto gridQ = plan.shape.find("grid_q");
  // In the FA contract grid_kv names the y-grid/head partition.  It is
  // semantically headsPerCore, not the number of K/V blocks in the sequence.
  auto gridY = plan.shape.find("grid_kv");
  if (*headDim < 16 || *headDim > 256 || *headDim % 16 || *blockQ < 16 ||
      *blockQ > 128 || (*blockQ & (*blockQ - 1)) || *blockKV < 16 ||
      *blockKV > 128 || (*blockKV & (*blockKV - 1)) || *cores > 8 ||
      *kvHeads > *cores || *cores % *kvHeads != 0 || *qHeads % *cores != 0 ||
      qBlocks <= 0 || kvBlocks <= 0 || gridQ == plan.shape.end() ||
      gridY == plan.shape.end() || gridQ->second != qBlocks ||
      gridY->second != headsPerCore) {
    op.emitError("direct FlashAttention emitter received an unsupported "
                 "profile; recognizer/emitter contract drift");
    return failure();
  }
  if (*looplessSingleTile && !(*seqK <= *blockKV && kvBlocks == 1)) {
    op.emitError("loopless_single_tile requires one KV tile");
    return failure();
  }

  std::string source;
  llvm::raw_string_ostream os(source);
  os << "// Auto-emitted from a semantically recognized Triton "
        "FlashAttention.\n"
     << "// ABI: O,Q local SPM; K,V UnifiedDDR prepacked KV caches; mask; "
        "shared K/V SPM scratch.\n"
     << "// rpu-required-grid: x=" << qBlocks << " y=" << headsPerCore
     << " cores=" << *cores << " warps_per_core=8\n"
     << "#include \"rpu_tile.h\"\n"
     << "using namespace rpu;\n"
     << "constexpr short BM = " << *blockQ << ";\n"
     << "constexpr short BD = " << *headDim << ";\n"
     << "constexpr short SEQ_Q = " << *seqQ << ";\n"
     << "constexpr int SEQ_K = " << *seqK << ";\n"
     << "constexpr short BLOCK_KV = " << *blockKV << ";\n"
     << "constexpr short HEADS_PER_CORE = " << headsPerCore << ";\n"
     << "constexpr float QK_SCALE = " << std::to_string(qkScale) << "f;\n"
     << "constexpr short Q_BLOCKS = " << qBlocks << ";\n"
     << "constexpr " << kvIndexType << " KV_BLOCKS = " << kvBlocks << ";\n"
     << "constexpr bool LOOPLESS_SINGLE_TILE = "
     << (*looplessSingleTile ? "true" : "false") << ";\n"
     << "constexpr short Q_ROW_STRIDE = " << headsPerCore * *headDim << ";\n";
  if (splitKV)
    os << "// Logical KV tile " << logicalBlockKV << "; physical KV slices "
       << *blockKV << " fit the QK live vector window.\n";
  if (explicitCache || explicitCooperative)
    os << "constexpr rpu::tile::swizzle::KVCacheParams FA_KV_PARAMS{2,"
       << (2 * *kvHeads) << "," << (*headDim / 16 * 2 * *kvHeads) << ","
       << (*headDim / 16 * 2 * *kvHeads) << "};\n";
  // The DSL's singleton-output reduction drops cross-column-tile
  // accumulation for M=16. Reinterpret the two contiguous column halves as
  // two row tiles, use the validated multi-row reduction, then combine them.
  const bool splitReduction = *blockQ == 16 && *blockKV > 16;
  if (splitReduction)
    emitFARowReductionHelper(os);
  emitFAExpInPlaceHelper(os);
  if (*seqK % *blockKV || nativeCausal || dynamicCausal)
    os << R"rc(template<bool Causal, int M, int N>
RPU_INLINE void fa_mask_scores(Tile<half,M,N> &scores, int remaining, int diagonal) {
  // Each rank-2 slot contains sixteen rows, with one row per thread and
  // sixteen columns per vector. Overwrite only invalid columns in-place;
  // no extra probability tile or shared scratch allocation is required.
  #pragma rpu_hwloop_ul
  for (short row=0; row<M/16; ++row) {
    #pragma rpu_hwloop_ul
    for (short col=0; col<N/16; ++col) {
      int valid=remaining-(int)col*16;
      if constexpr (Causal) {
        int limit=diagonal+(int)row*16+(int)thread_id()+1-(int)col*16;
        if (limit<valid) valid=limit;
      }
      if (valid<0) valid=0;
      if (valid>16) valid=16;
      const short mask=(short)(0xffffu << valid);
      const short off=scores.offset+(row*(N/16)+col)*detail::SlotUnits<half>::value;
      auto *dst=rpu::tile::detail::_shuffle_direct_vlm_view<short,1>(off);
      __builtin_rhvm_set_strbs(mask);
      rpu::vsfuExecute(dst,(short)0xfc00,(short)0,rpu::__ShuffleMode::Psel,rpu::__StrbMode::strbs);
      rpu::fenceVsfu((short)0);
    }
  }
  __builtin_rhvm_set_strbs((short)0xffff);
}
)rc";
  const std::string reduceMax =
      splitReduction ? "fa_reduce_columns<rpu::tile::MaxCombine>(ctx, S_ij)"
                     : "ctx.reduce_max<1>(S_ij)";
  const std::string reduceSum =
      splitReduction ? "fa_reduce_columns<rpu::tile::AddCombine>(ctx, S_ij)"
                     : "ctx.reduce_sum<1>(S_ij)";
  os << "__rprog__ void " << plan.kernelName << "(" << args << ") {\n"
     << "    VcfgContext ctx;\n"
     << "    Array<half, 2> Q_arr{arg" << *q << ", SEQ_Q, Q_ROW_STRIDE};\n"
     << "    Array<half, 2> O_arr{arg" << *out << ", SEQ_Q, Q_ROW_STRIDE};\n"
     << "    Array<half, 2> Mask_arr{arg" << *mask << ", BLOCK_KV, BLOCK_KV};\n"
     << "    Array<half, 4, MemScope::UnifiedDDR, "
        "layout::prepacked<KVCacheK>> K_arr{reinterpret_cast<half*>(arg"
     << *k << ".addr), 1, " << *kvHeads << ", SEQ_K, BD};\n"
     << "    Array<half, 4, MemScope::UnifiedDDR, "
        "layout::prepacked<KVCacheV>> V_arr{reinterpret_cast<half*>(arg"
     << *v << ".addr), 1, " << *kvHeads << ", SEQ_K, BD};\n"
     << "    const short core_k = "
     << (*cores == *kvHeads ? "(short)(coreId_u & 7)" : "0") << ";\n";
  if (*kvHeads > 1 && *cores != *kvHeads) {
    // Derive the packed byte offset directly. Dividing the bounded core id
    // into a one-bit head index triggers unsupported i1 widening in validated
    // compiler.
    const int64_t group = *cores / *kvHeads;
    os << "    constexpr int KV_HEAD_BYTES = "
          "rpu::tile::swizzle::eval_kv_cache_layout(FA_KV_PARAMS).row_bytes;\n";
    if ((group & (group - 1)) == 0)
      os << "    const int core_head_offset = (int)(coreId_u & "
         << (7 & ~(group - 1)) << ") * (KV_HEAD_BYTES/" << group << ");\n";
    else
      os << "    const int core_head_offset = ((int)(coreId_u & 7)/" << group
         << ") * KV_HEAD_BYTES;\n";
  } else {
    os << "    constexpr int core_head_offset = 0;\n";
  }
  os << "    const short qi = (short)blockIdx.x;\n"
     << "    const short hi = (short)blockIdx.y;\n"
     << "    const short q_start = (short)(qi * BM);\n";
  if (*seqQ % *blockQ) {
    os << "    TensorTileView<half,BM,BD,MemScope::Local> Q_view{arg" << *q
       << ", SEQ_Q,Q_ROW_STRIDE,Q_ROW_STRIDE,1,q_start,(int)hi*BD};\n"
       << "    TensorTileView<half,BM,BD,MemScope::Local> O_view{arg" << *out
       << ", SEQ_Q,Q_ROW_STRIDE,Q_ROW_STRIDE,1,q_start,(int)hi*BD};\n"
       << "    auto Q_tile = "
          "static_cast<Tile<half,(int)BM,(int)BD>>(ctx.load(Q_view));\n";
  } else {
    os << "    auto Q_tile = ctx.load<half, BM, BD>(Q_arr, "
          "IndexList<2>{q_start, (short)(hi * BD)});\n";
  }
  os << (*looplessSingleTile
             ? ""
             : "    auto m_i = ctx.full<half, BM, 1>((half)(-65504.0f));\n")
     << "    auto l_i = ctx.full<half, BM, 1>((half)0.0f);\n"
     << "    auto O_acc = ctx.zeros<half, BM, BD>();\n";
  if (probabilityScale != 1.0)
    os << "    auto probability_scale = ctx.full<half,BM,1>((half)"
       << std::to_string(probabilityScale) << "f);\n";
  // Cooperating workers stage disjoint KV slices in shared SPM. Explicit
  // descriptors handle partial worker groups and folded single-KV loops.
  if (cooperative)
    os << "#ifdef RPU_BOARD\n";
  else
    os << "#if 0\n";
  os << "    Array<half, 2> Kspm{arg" << *kScratch << ", BLOCK_KV, BD};\n"
     << "    Array<half, 2> Vspm{arg" << *vScratch << ", BD, BLOCK_KV};\n"
     << (workers > 8
             ? "    const short w = (short)(warpId & 7);\n"
             : "    const short w = (short)(qi * HEADS_PER_CORE + hi);\n")
     << "    auto process_kv = [&](int kv_start) {\n"
     << "        auto loop_scope = ctx.scope_guard();\n";
  if (*causal)
    os << "        const int diag = " << queryOffset
       << " + (int)q_start - kv_start;\n";
  if (!explicitCooperative) {
    os << "        {\n"
       << "            auto load_scope = ctx.scope_guard();\n"
       << "            auto K_slice = ctx.load<half, 16, BD>(K_arr, "
          "IndexList<4>{(short)0, core_k, kv_start + (int)w * 16, (short)0});\n"
       << "            ctx.store<half, 16, BD>(Kspm, "
          "IndexList<2>{(short)(w * 16), (short)0}, K_slice);\n"
       << "            auto V_slice = ctx.load<half, 16, BLOCK_KV>(V_arr, "
          "IndexList<4>{(short)0, core_k, kv_start, (short)(w * 16)});\n"
       << "            ctx.store<half, 16, BLOCK_KV>(Vspm, "
          "IndexList<2>{(short)(w * 16), (short)0}, V_slice);\n"
       << "        }\n"
       << "        rpu::sync_warps<0, 8, rpu::Scope::Core>();\n";
  } else {
    os << "        { auto load_scope = ctx.scope_guard();\n"
       << "          #pragma rpu_hwloop_ul\n"
       << "          for (short part=0; part<" << (8 / loadWorkers)
       << "; ++part) {\n"
       << "            auto slice_scope = ctx.scope_guard();\n"
       << "            const int segment=(int)w + (int)part*" << loadWorkers
       << ";\n"
       << "            const int "
          "kb=rpu::tile::swizzle::kv_base_offset(FA_KV_PARAMS,(short)0,(short)"
          "0,kv_start/16+segment,core_k)+core_head_offset;\n"
       << "            const auto "
          "kd=rpu::tile::swizzle::make_kv_cache_desc<rpu::tile::swizzle::"
          "KVCacheOrder::K>(FA_KV_PARAMS,(short)1,(short)8);\n"
       << "            auto ks=rpu::tile::load_explicit_2d<half,16,128>(arg"
       << *k << ",kb,kd,&ctx);\n"
       << "            "
          "ctx.store<half,16,128>(Kspm,IndexList<2>{segment*16,0},ks);\n"
       << "            const int "
          "vb=rpu::tile::swizzle::kv_base_offset(FA_KV_PARAMS,(short)0,(short)"
          "0,kv_start/"
          "16,core_k)+core_head_offset+segment*(int)FA_KV_PARAMS.pageSizeV128*"
          "256;\n"
       << "            const auto "
          "vd=rpu::tile::swizzle::make_kv_cache_desc<rpu::tile::swizzle::"
          "KVCacheOrder::V>(FA_KV_PARAMS,(short)8,(short)1);\n"
       << "            auto vs=rpu::tile::load_explicit_2d<half,16,128>(arg"
       << *v << ",vb,vd,&ctx);\n"
       << "            "
          "ctx.store<half,16,128>(Vspm,IndexList<2>{segment*16,0},vs);\n"
       << "          }\n        }\n"
       << "        rpu::sync_warps<0, " << loadWorkers
       << ", rpu::Scope::Core>();\n";
  }
  if (*causal)
    os << "        if (diag >= -(BM - 1)) {\n";
  else
    os << "        {\n";
  os << "            auto S_ij = ctx.zeros<half, BM, BLOCK_KV>();\n"
     << (compensateQK
             ? "            auto S_error = ctx.zeros<half, BM, BLOCK_KV>();\n"
             : "")
     << "            {\n"
     << "                auto k_scope = ctx.scope_guard();\n"
     << "                auto K_chunk = ctx.load<half, BLOCK_KV, BD>(Kspm, "
        "IndexList<2>{(short)0, (short)0});\n"
     << "                auto scale_scope = ctx.set_scale(QK_SCALE);\n"
     << "                ctx.mma<BM, BD, BLOCK_KV>(Q_tile, K_chunk, S_ij);\n"
     << (compensateQK ? "                S_error -= S_ij;\n                "
                        "ctx.mma<BM, BD, BLOCK_KV>(Q_tile, K_chunk, S_error);\n"
                      : "")
     << "            }\n";
  emitAdditiveMask(os, compensateQK ? "S_error" : "S_ij");
  if (nativeCausal)
    os << "            if (diag < BLOCK_KV - 1) fa_mask_scores<true>(S_ij, "
          "SEQ_K-kv_start, diag);\n";
  else if (*causal) {
    os << "            if (diag < BLOCK_KV - 1) {\n"
       << (dynamicCausal ? "                if (" + dynamicMask +
                               ") fa_mask_scores<true>(S_ij, SEQ_K-kv_start, "
                               "diag); else {\n"
                         : "")
       << "                auto mask_scope = ctx.scope_guard();\n"
       << "                auto xtri = ctx.load<half, BM, BLOCK_KV>(Mask_arr, "
          "IndexList<2>{(short)"
       << maskRow << ", (short)0});\n"
       << "                S_ij += xtri;\n"
       << (dynamicCausal ? "                }\n" : "") << "            }\n";
  }
  if (*seqK % *blockKV)
    os << "            if (kv_start + BLOCK_KV > SEQ_K) "
          "fa_mask_scores<false>(S_ij, SEQ_K-kv_start, 0);\n";
  os << "            { auto softmax_scope = ctx.scope_guard();\n"
     << "            auto m_block = " << reduceMax << ";\n"
     << "            auto m_new = "
     << (*looplessSingleTile ? "m_block" : "rpu::max_binop(m_i, m_block)")
     << ";\n"
     << (*looplessSingleTile ? ""
                             : "            auto alpha = exp(m_i - m_new);\n")
     << "            S_ij -= m_new;\n"
     << "            fa_exp_inplace(S_ij);\n"
     << (compensateQK && *looplessSingleTile
             ? "            // A single tile has no online carry; shift the\n"
               "            // residual by its row maximum before half exp.\n"
               "            auto residual_max = ctx.reduce_max<1>(S_error);\n"
               "            S_error -= residual_max;\n"
             : "")
     << (compensateQK
             ? "            fa_exp_inplace(S_error); S_ij *= S_error;\n"
             : "")
     << rescaleProbability << "            auto rsum_P = " << reduceSum << ";\n"
     << (*looplessSingleTile
             ? "            rpu::copy_to(l_i, rsum_P);\n"
             : "            l_i *= alpha;\n            l_i += rsum_P;\n")
     << "            if constexpr (!LOOPLESS_SINGLE_TILE && KV_BLOCKS == 1)\n"
     << "                rpu::copy_to(S_ij, S_ij / l_i);\n"
     << (*looplessSingleTile ? "" : "            O_acc *= alpha;\n")
     << (*looplessSingleTile ? "" : "            rpu::copy_to(m_i, m_new);\n")
     << "            }\n"

     << "            {\n"
     << "                auto v_scope = ctx.scope_guard();\n"
     << "                auto V_chunk = ctx.load<half, BD, BLOCK_KV>(Vspm, "
        "IndexList<2>{(short)0, (short)0});\n"
     << "                if constexpr (LOOPLESS_SINGLE_TILE)\n"
     << "                    ctx.mma<BM, BLOCK_KV, BD>(S_ij, V_chunk, "
        "O_acc);\n"
     << "                else if constexpr (KV_BLOCKS == 1)\n"
     << "                    ctx.mma<BM, BLOCK_KV, BD>(S_ij, V_chunk, "
        "O_acc);\n"
     << "                else\n"
     << "                    ctx.mma<BM, BLOCK_KV, BD>(S_ij, V_chunk, O_acc);\n"
     << "            }\n"

     << "        }\n"
     << "        rpu::sync_warps<0, " << loadWorkers
     << ", rpu::Scope::Core>();\n"
     << "    };\n"
     << "    if constexpr (LOOPLESS_SINGLE_TILE) {\n"
     << "        process_kv(0);\n"
     << "    } else {\n"
     << "        #pragma rpu_hwloop_ul\n"
     << "        for (" << kvIndexType << " j = 0; j < KV_BLOCKS; ++j)\n"
     << "            process_kv((int)j * (int)BLOCK_KV);\n"
     << "    }\n"
     << "#else\n"
     << "    auto process_kv = [&](int kv_start) {\n"
     << "        auto loop_scope = ctx.scope_guard();\n";
  if (*causal)
    os << "        const int diag = " << queryOffset
       << " + (int)q_start - kv_start;\n"
       << "        if (diag < -(BM - 1)) return;\n";
  os << "        auto S_ij = ctx.zeros<half, BM, BLOCK_KV>();\n"
     << (compensateQK
             ? "        auto S_error = ctx.zeros<half, BM, BLOCK_KV>();\n"
             : "")
     << "        {\n"
     << "            auto k_scope = ctx.scope_guard();\n"
     << (!explicitCache
             ? "            auto K_chunk = ctx.load<half, BLOCK_KV, BD>(K_arr, "
               "IndexList<4>{(short)0, core_k, kv_start, (short)0});\n"
             : "            const int kbase = "
               "rpu::tile::swizzle::kv_base_offset(FA_KV_PARAMS, (short)0, "
               "(short)0, kv_start/16, core_k)+core_head_offset;\n"
               "            const auto kdesc = "
               "rpu::tile::swizzle::make_kv_cache_desc<rpu::tile::swizzle::"
               "KVCacheOrder::K>(FA_KV_PARAMS, (short)(BLOCK_KV/16), "
               "(short)(BD/16));\n"
               "            auto K_chunk = rpu::tile::load_explicit_2d<half, "
               "BLOCK_KV, BD>(arg" +
                   std::to_string(*k) + ", kbase, kdesc, &ctx);\n")
     << "            auto scale_scope = ctx.set_scale(QK_SCALE);\n"
     << "            ctx.mma<BM, BD, BLOCK_KV>(Q_tile, K_chunk, S_ij);\n"
     << (compensateQK ? "            S_error -= S_ij;\n            ctx.mma<BM, "
                        "BD, BLOCK_KV>(Q_tile, K_chunk, S_error);\n"
                      : "")
     << "        }\n";
  emitAdditiveMask(os, compensateQK ? "S_error" : "S_ij");
  if (nativeCausal)
    os << "        if (diag < BLOCK_KV - 1) fa_mask_scores<true>(S_ij, "
          "SEQ_K-kv_start, diag);\n";
  else if (*causal) {
    os << "        if (diag < BLOCK_KV - 1) {\n"
       << (dynamicCausal ? "            if (" + dynamicMask +
                               ") fa_mask_scores<true>(S_ij, SEQ_K-kv_start, "
                               "diag); else {\n"
                         : "")
       << "            auto mask_scope = ctx.scope_guard();\n"
       << "            auto xtri = ctx.load<half, BM, BLOCK_KV>(Mask_arr, "
          "IndexList<2>{(short)"
       << maskRow << ", (short)0});\n"
       << "            S_ij += xtri;\n"
       << (dynamicCausal ? "            }\n" : "") << "        }\n";
  }
  if (*seqK % *blockKV)
    os << "        if (kv_start + BLOCK_KV > SEQ_K) "
          "fa_mask_scores<false>(S_ij, SEQ_K-kv_start, 0);\n";
  os << "        { auto softmax_scope = ctx.scope_guard();\n"
     << "        auto m_block = " << reduceMax << ";\n"
     << "        auto m_new = "
     << (*looplessSingleTile ? "m_block" : "rpu::max_binop(m_i, m_block)")
     << ";\n"
     << (*looplessSingleTile ? "" : "        auto alpha = exp(m_i - m_new);\n")
     << "        S_ij -= m_new;\n"
     << "        fa_exp_inplace(S_ij);\n"
     << (compensateQK && *looplessSingleTile
             ? "        // A single tile has no online carry; shift the\n"
               "        // residual by its row maximum before half exp.\n"
               "        auto residual_max = ctx.reduce_max<1>(S_error);\n"
               "        S_error -= residual_max;\n"
             : "")
     << (compensateQK ? "        fa_exp_inplace(S_error); S_ij *= S_error;\n"
                      : "")
     << rescaleProbability << "        auto rsum_P = " << reduceSum << ";\n"
     << (*looplessSingleTile
             ? "        rpu::copy_to(l_i, rsum_P);\n"
             : "        l_i *= alpha;\n        l_i += rsum_P;\n")
     << "        if constexpr (!LOOPLESS_SINGLE_TILE && KV_BLOCKS == 1)\n"
     << "            rpu::copy_to(S_ij, S_ij / l_i);\n"
     << (*looplessSingleTile ? "" : "        O_acc *= alpha;\n")
     << (*looplessSingleTile ? "" : "        rpu::copy_to(m_i, m_new);\n")
     << "        }\n"

     << "        {\n"
     << "            auto v_scope = ctx.scope_guard();\n"
     << (!explicitCache
             ? "            auto V_chunk = ctx.load<half, BD, BLOCK_KV>(V_arr, "
               "IndexList<4>{(short)0, core_k, kv_start, (short)0});\n"
             : "            const int vbase = "
               "rpu::tile::swizzle::kv_base_offset(FA_KV_PARAMS, (short)0, "
               "(short)0, kv_start/16, core_k)+core_head_offset;\n"
               "            const auto vdesc = "
               "rpu::tile::swizzle::make_kv_cache_desc<rpu::tile::swizzle::"
               "KVCacheOrder::V>(FA_KV_PARAMS, (short)(BLOCK_KV/16), "
               "(short)(BD/16));\n"
               "            auto V_chunk = rpu::tile::load_explicit_2d<half, "
               "BD, BLOCK_KV>(arg" +
                   std::to_string(*v) + ", vbase, vdesc, &ctx);\n")
     << "            if constexpr (LOOPLESS_SINGLE_TILE)\n"
     << "                ctx.mma<BM, BLOCK_KV, BD>(S_ij, V_chunk, O_acc);\n"
     << "            else if constexpr (KV_BLOCKS == 1)\n"
     << "                ctx.mma<BM, BLOCK_KV, BD>(S_ij, V_chunk, O_acc);\n"
     << "            else\n"
     << "                ctx.mma<BM, BLOCK_KV, BD>(S_ij, V_chunk, O_acc);\n"
     << "        }\n"

     << "    };\n"
     << "    if constexpr (LOOPLESS_SINGLE_TILE) {\n"
     << "        process_kv(0);\n"
     << "    } else {\n"
     << "        #pragma rpu_hwloop_ul\n"
     << "        for (" << kvIndexType << " j = 0; j < KV_BLOCKS; ++j)\n"
     << "            process_kv((int)j * (int)BLOCK_KV);\n"
     << "    }\n"
     << "#endif\n"
     << "    if constexpr (LOOPLESS_SINGLE_TILE) {\n"
     << "        O_acc /= l_i;\n"
     << (*seqQ % *blockQ
             ? "        ctx.store(O_view, O_acc);\n"
             : "        ctx.store<half, BM, BD>(O_arr, IndexList<2>{q_start, "
               "(short)(hi * BD)}, O_acc);\n")
     << "    } else if constexpr (KV_BLOCKS == 1) {\n"
     << (*seqQ % *blockQ ? "        ctx.store(O_view, O_acc);\n"
                         : "        ctx.store<half, BM, BD>(O_arr, "
                           "IndexList<2>{q_start, (short)(hi * BD)}, O_acc);\n")
     << "    } else {\n"
     << "        O_acc /= l_i;\n"
     << (*seqQ % *blockQ
             ? "        ctx.store(O_view, O_acc);\n"
             : "        ctx.store<half, BM, BD>(O_arr, IndexList<2>{q_start, "
               "(short)(hi * BD)}, O_acc);\n")
     << "    }\n"
     << "}\n";
  return os.str();
}

static FailureOr<std::string> emitAddBody(plan::KernelOp op,
                                          const RPUPlan &plan) {
  FailureOr<int64_t> n = getIntegerField(op, plan.emission, "n");
  FailureOr<int64_t> logicalN = getIntegerField(op, plan.emission, "logical_n");
  FailureOr<int64_t> out = getIntegerField(op, plan.emission, "out");
  FailureOr<int64_t> lhs = getIntegerField(op, plan.emission, "lhs");
  FailureOr<int64_t> rhs = getIntegerField(op, plan.emission, "rhs");
  FailureOr<bool> masked = getBooleanField(op, plan.emission, "masked");
  if (failed(n) || failed(logicalN) || failed(out) || failed(lhs) ||
      failed(rhs) || failed(masked))
    return failure();

  int64_t blocks = 1;
  if (auto attr = op->getParentOfType<ModuleOp>()->getAttrOfType<IntegerAttr>(
          "rpu.block_split"))
    blocks = attr.getInt();
  if (blocks != 1 || (!*masked && *n > 256)) {
    if (blocks < 1 || blocks > 32768 || *masked || *n % (blocks * 256) != 0) {
      op.emitError(
          "block_split requires unmasked add with N divisible by blocks * 256");
      return failure();
    }
    return buildSplitAddBody(*n, blocks, *out, *lhs, *rhs);
  }
  return buildAddBody(*n, *logicalN, *out, *lhs, *rhs, *masked);
}

// Stream K panels while materializing only FP32 accumulator bits between
// panels. This preserves the source's full-K accumulation and post-K bias.
inline std::string emitW16KPanelBody(int64_t m, int64_t n, int64_t k,
                                     int64_t tm, int64_t tn, int64_t cores,
                                     int64_t gx, int64_t gy, bool row,
                                     bool bias,
                                     int64_t *estimatedCost = nullptr) {
  if (k < 1024)
    return {};
  int64_t bk = 0;
  int64_t bm = 0, bn = 0, loadn = 0, best = std::numeric_limits<int64_t>::max();
  const int64_t height = m < tm ? m : tm;
  for (int64_t kk : {64, 128, 256, 512}) {
    while (k % kk)
      kk /= 2;
    for (int64_t mm = 16; mm <= ((height + 15) / 16) * 16; mm += 16)
      for (int64_t nn = 16; nn <= tn && nn <= n && nn <= 256; nn += 16) {
        if ((m > tm && tm % mm) || tn % nn || n % nn)
          continue;
        int64_t lb = 0;
        for (int64_t ll = 16; ll <= nn && ll <= 128; ll += 16)
          if (nn % ll == 0 && (mm * kk + ll * kk + 2 * mm * nn) / 256 + 3 +
                                      (bias ? 1 + nn / 16 : 0) <=
                                  396)
            lb = ll;
        if (!lb)
          continue;
        // Include padded MMA and actual B32 seed/restore work: treating carry
        // as a fractional free operation selected too many short K panels.
        const int64_t cost =
            ((height + mm - 1) / mm) * (tn / nn) *
            ((mm + 4 * nn) * k + mm * nn * k / 16 + mm * nn * (k / kk) * 2 +
             (nn / lb) * (k / kk) * 256);
        if (cost < best || (cost == best && mm > bm)) {
          best = cost;
          bm = mm;
          bn = nn;
          loadn = lb;
          bk = kk;
        }
      }
  }
  if (!bm)
    return {};
  const bool fullMTile = m % bm == 0 && (m <= tm || tm % bm == 0);
  if (estimatedCost)
    *estimatedCost = best;
  std::string body;
  llvm::raw_string_ostream os(body);
  os << "    // schedule: K_panel_FP32_VLM_carry_then_final_half\n"
        "    // rpu-required-grid: x="
     << gx << " y=" << gy
     << "\n"
        "    // rpu-required-cores: "
     << cores
     << "\n"
        "    // rpu-tp-partition: "
     << (row ? "row" : "col_shared_X_replicated_SPM")
     << "\n"
        "    rpu::Array<half,2> a{arg1,"
     << m << "," << k
     << "};\n"
        "    rpu::Array<half,2> y{arg0,"
     << m << "," << n
     << "};\n"
        "    DDR_large weights(reinterpret_cast<int>(arg2));\n"
        "    // The ACC32 PL/cast path restore the two raw B32 words "
        "directly.\n";
  if (bias)
    os << "    auto "
          "bias_tensor=rpu::make_tensor<half,2,rpu::MemScope::Local>(arg3,rpu::"
          "make_shape("
       << n
       << ",16),rpu::make_stride(1,0));\n"
          "    auto onehot=ctx.zeros<half,16,16>();\n"
          "    __builtin_rhvm_set_strbs((short)1);\n"
          "    "
          "rpu::vsfuExecute(onehot.ptr(),(half)1,(short)0,rpu::__ShuffleMode::"
          "Psel,rpu::__StrbMode::strbs);\n"
          "    rpu::fenceVsfu(0); __builtin_rhvm_set_strbs((short)-1);\n";
  os << "    const int mb=(int)(unsigned short)rpu::bid<1>()*" << tm
     << ";\n"
        "    const int nb=(int)(unsigned short)rpu::bid<0>()*"
     << tn
     << ";\n"
        "    // Software panel traversal keeps nested load/MMA repeat indices "
        "independent.\n"
        "    for(short mi=0;mi<"
     << (height + bm - 1) / bm
     << ";++mi){\n"
        "      const int row=mb+(int)mi*"
     << bm
     << ";\n"
        "      for(short ni=0;ni<"
     << tn / bn
     << ";++ni){\n"
        "        const int col=nb+(int)ni*"
     << bn
     << ";\n"
        "        if(row<"
     << m << " && col<" << n
     << "){\n"
        "          auto frame=ctx.scope_guard();\n"
        "          // B32 allocation enforces four pool units; half aliases "
        "never truncate an odd base.\n"
        "          auto &pool_top=rpu::tile::detail::raw_top(ctx);\n"
        "          auto storage=rpu::Tile<int32_t,"
     << bm << "," << bn << ">{rpu::detail::alloc_slots<int32_t,"
     << bm * bn / 256
     << ">(pool_top),&pool_top};\n"
        "          auto acc32=rpu::Tile<int32_t,"
     << bm << "," << bn
     << ">{storage.offset,storage.top}.raw_data();\n"
        "          auto words=rpu::Tile<int16_t,"
     << bm << "," << bn * 2
     << ">{storage.offset,storage.top}.raw_data();\n"
        "          auto output=rpu::Tile<half,"
     << bm << "," << bn << ">{storage.offset,storage.top};\n";
  auto emitPanel = [&](const std::string &kp, bool first) {
    os << "          { // " << (first ? "initial" : "carry")
       << " K panel\n"
          "            auto panel=ctx.scope_guard();\n"
          "            const int kb=(int)("
       << kp << ")*" << bk
       << ";\n"
          "            // One bounded A loader: no conditional high-level "
          "repeat scopes.\n";
    if (!fullMTile)
      os << "            auto at=ctx.zeros<half," << bm << "," << bk
         << ">();\n";
    else
      os << "            auto at=rpu::Tile<half," << bm << "," << bk
         << ">{rpu::detail::alloc_slots<half," << bm * bk / 256
         << ">(pool_top),&pool_top};\n";
    // The selected Hxcc compiler can omit the final fragment of nested loopstep
    // loads. Keep K16 loads explicit within an ordinary M16 loop.
    os << "            for(short am=0;am<" << bm / 16 << ";++am){\n";
    if (!fullMTile)
      os << "              if(row+(int)am*16+(int)threadId<" << m << "){\n";
    for (int64_t ak = 0; ak < bk / 16; ++ak)
      os << "              rpu::vldExecute_async(at.ptr()+(int)am*" << bk / 16
         << "+" << ak << ",arg1+(row+(int)am*16)*" << k << "+kb+" << ak * 16
         << ",(int)threadId*" << k << ");\n";
    if (!fullMTile)
      os << "              }\n";
    os << "            }\n"
          "            rpu::fenceVld(0);\n"
          "            #pragma rpu_hwloop_ul\n"
          "            for(short ns=0;ns<"
       << bn / loadn
       << ";++ns){\n"
          "            auto bframe=ctx.scope_guard();\n"
          "            const rpu::tile::TileDesc desc{{{"
       << loadn / 16 << "," << bk / 16 << "," << k * cores * 32 << "},{"
       << bk / 16 << ",1," << cores * 512
       << "}}};\n"
          "            const int nblock=(int)(unsigned short)rpu::bid<0>()*"
       << tn / 16 << "+(int)ni*" << bn / 16 << "+(int)ns*" << loadn / 16
       << ";\n"
          "            const int offset=nblock*"
       << k * cores * 32 << "+(int)(" << kp << ")*" << (bk / 16) * cores * 512
       << "+(int)coreId_k*512;\n"
          "            auto bt=rpu::tile::load_explicit_2d<half,"
       << loadn << "," << bk
       << ">(weights,offset,desc,&ctx);\n"
          "            // Public explicit K-repeat: exact count, independent "
          "of rotated-loop inference.\n"
          "            constexpr short "
          "fmt=rpu::acc_fp32|rpu::dst_B32|rpu::rs0_fp16|rpu::rs1_fp16;\n"
          "            __builtin_rhvm_vmat_set_tsize("
       << bk / 16
       << ",1,fmt);\n"
          "            __builtin_rhvm_vmat_set_tstep0(0,1,1,fmt);\n"
          "            __builtin_rhvm_vmat_set_tstep1(0,0,0,fmt);\n"
          "            // Unroll output fragments; keep only K in VMAT "
          "repeat.\n"
          "            #pragma clang loop unroll(full)\n"
          "            for(short om=0;om<"
       << bm / 16
       << ";++om){\n"
          "              #pragma clang loop unroll(full)\n"
          "              for(short on=0;on<"
       << loadn / 16
       << ";++on){\n"
          "                const short oi=ns*"
       << loadn / 16 << "+om*" << bn / 16
       << "+on;\n"
          "                auto rf=acc32+oi;\n"
          "                auto af=at.ptr()+om*"
       << bk / 16
       << ";\n"
          "                auto bf=bt.ptr()+on*"
       << bk / 16
       << ";\n"
          "                auto low=words+oi*2;\n"
          "                auto high=words+oi*2+1;\n";
    if (first)
      os << "                "
            "rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp16,(half)0);"
            "\n";
    else
      os << "                  "
            "rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_l,low);\n"
            "                  "
            "rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_h,high);"
            "\n";
    os << "                  "
          "rpu::vmatRepeat_async(rf,af,bf,rpu::__OutMode::outlp1);\n";
    os << "              }\n            }\n"
          "            rpu::fenceVmat(0);\n            }\n          }\n";
  };
  emitPanel("0", true);
  if (k / bk > 2) {
    os << "          #pragma rpu_hwloop_ul\n"
          "          for(short kp=1;kp<"
       << k / bk - 1 << ";++kp){\n";
    emitPanel("kp", false);
    os << "          }\n";
  }
  emitPanel(std::to_string(k / bk - 1), false);
  os << "          // final K panel is B32; compact only after every N "
        "subpanel.\n";
  if (bias)
    os << "          auto bvalue=ctx.load(rpu::local_tile<" << bn
       << ",16>(bias_tensor,rpu::make_coord(col,0)));\n";
  else
    os << "          auto onehot=ctx.zeros<half,16,16>();\n";
  os << "          for(short om=0;om<" << bm / 16
     << ";++om){\n"
        "            #pragma rpu_hwloop_sl\n"
        "            for(short jn=0;jn<"
     << bn / 16
     << ";++jn){\n"
        "              const short oi=om*"
     << bn / 16
     << "+jn;\n"
        "              "
        "rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_l,words+oi*2);"
        "\n"
        "              "
        "rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_h,words+oi*2+"
        "1);\n"
        "              rpu::vmatExecute_async(output.ptr()+oi,onehot.ptr(),"
     << (bias ? "bvalue.ptr()+jn" : "onehot.ptr()")
     << ",rpu::__OutMode::outon);\n"
        "            }\n          }\n"
        "          rpu::fenceVmat(0);\n";
  os << "          // Whole N16 fragments; only logical M lanes may be "
        "inactive.\n"
        "          #pragma rpu_hwloop_ul\n"
        "          for(short om=0;om<"
     << bm / 16
     << ";++om){\n"
        "            if(row+(int)om*16+(int)threadId<"
     << m
     << "){\n"
        "              #pragma rpu_hwloop_ul\n"
        "              for(short on=0;on<"
     << bn / 16
     << ";++on){\n"
        "                rpu::vstExecute_async(output.ptr()+om*"
     << bn / 16 << "+on,arg0+row*" << n << "+col+(int)om*" << n * 16
     << "+(int)on*16,(int)threadId*" << n
     << ");\n"
        "              }\n            }\n          }\n"
        "          rpu::fenceVst(0);\n"
        "        }\n      }\n    }\n";
  return body;
}

// Preload complete local K and let one native MMA keep FP32 ACC for each
// output fragment until its final store. No intermediate K-panel half seed.
// Scheduling is derived solely from the verified shape/tile/capacity contract.
inline std::string emitW16FullKPanelBody(int64_t m, int64_t n, int64_t k,
                                         int64_t tm, int64_t tn, int64_t cores,
                                         int64_t gx, int64_t gy, bool row,
                                         bool bias = false,
                                         int64_t *estimatedCost = nullptr) {
  int64_t bm = 0, bn = 0, area = 0, best = std::numeric_limits<int64_t>::max();
  // The validated compiler native B32 bias epilogue uses the validated
  // M16/32/64/128 fragment set. Intermediate heights can corrupt early output
  // rows.
  const int64_t height = ((std::min(m, tm) + 15) / 16) * 16;
  const int64_t maxM = bias ? std::min<int64_t>(height, 128) : height;
  for (int64_t mm = 16; mm <= maxM; mm += 16)
    for (int64_t nn = 16; nn <= tn && nn <= n && nn <= 512; nn += 16) {
      if ((bias && (mm & (mm - 1))) || (tm % mm && m > tm) || tn % nn ||
          n % nn || mm > ((m + 15) / 16) * 16)
        continue;
      // Keep four slots below the existing 400-vector working-set bound.
      if ((mm * k + nn * k + mm * nn * (bias ? 2 : 1)) / 256 +
              (bias ? 1 + nn / 16 : 0) >
          396)
        continue;
      const int64_t mp = ((m < tm ? m : tm) + mm - 1) / mm, np = tn / nn;
      const bool keepA = mp == 1 && np > 1;
      // Same units as K-panel estimate: vector traffic, real padded MMA work,
      // and output/seed operations. Larger area alone misses repeated A sweeps.
      const int64_t cost = np * nn * k * 4 + mp * mm * k * (keepA ? 1 : np) +
                           mp * np * mm * nn * k / 16 +
                           mp * np * mm * nn * (bias ? 8 : 1) + mp * np * 512;
      if (cost < best || (cost == best && mm * nn > area)) {
        bm = mm;
        bn = nn;
        area = mm * nn;
        best = cost;
      }
    }
  if (!area)
    return {};
  if (estimatedCost)
    *estimatedCost = best;
  std::string body;
  llvm::raw_string_ostream os(body);
  const bool hoistA = ((m < tm ? m : tm) + bm - 1) / bm == 1 && tn / bn > 1;
  auto emitALoad = [&](const char *name, const char *rowExpr) {
    os << "              rpu::Tile<half," << bm << "," << k << "> " << name
       << ";\n"
       << "              if(" << rowExpr << "+" << bm << "<=" << m << ")\n"
       << "                " << name << "=ctx.load<half," << bm << "," << k
       << ">(a,{" << rowExpr << ",0});\n"
       << "              else {\n"
       << "                auto tail=ctx.zeros<half," << bm << "," << k
       << ">();\n"
       << "                short alp[2];\n"
       << "                LoopStepInfo av[2]={{&alp[1]," << k / 16
       << "},{&alp[0],1}};\n"
       << "                LoopStepInfo as[2]={{&alp[1]," << k * 16
       << "},{&alp[0],16}};\n"
       << "                FragVData load_v(tail.ptr(),av);\n"
       << "                FragSData load_s(arg1+" << rowExpr << "*" << k
       << ",as);\n"
       << "                #pragma rpu_hwloop_ul\n"
       << "                for(alp[1]=0;alp[1]<" << bm / 16 << ";++alp[1]){\n"
       << "                  if(" << rowExpr << "+(int)alp[1]*16+(int)threadId<"
       << m << "){\n"
       << "                    #pragma rpu_hwloop_ul\n"
       << "                    for(alp[0]=0;alp[0]<" << k / 16 << ";++alp[0])\n"
       << "                      "
          "rpu::vldExecute_async(load_v,load_s,(int)threadId*"
       << k << ");\n"
       << "                  }\n                }\n"
       << "                rpu::fenceVld(0); " << name
       << "={tail.offset,tail.top};\n"
       << "              }\n";
  };
  os << "    // schedule: full_local_K_preload_native_FP32_mma\n"
        "    // No FP16 carry across K panels: each native repeat consumes "
        "full local K.\n"
        "    // rpu-required-grid: x="
     << gx << " y=" << gy
     << "\n"
        "    // rpu-required-cores: "
     << cores
     << "\n"
        "    // rpu-tp-partition: "
     << (row ? "row" : "col_shared_X_replicated_SPM")
     << "\n"
        "    rpu::Array<half,2> a{arg1,"
     << m << "," << k
     << "};\n"
        "    rpu::Array<half,2> y{arg0,"
     << m << "," << n
     << "};\n"
        "    DDR_large weights(reinterpret_cast<int>(arg2));\n";
  if (bias)
    os << "    // Bias is added AFTER full-K FP32 by one native rank-one MMA, "
          "before half output.\n"
          "    auto "
          "bias_tensor=rpu::make_tensor<half,2,rpu::MemScope::Local>(arg3,rpu::"
          "make_shape("
       << n
       << ",16),rpu::make_stride(1,0));\n"
          "    auto onehot=ctx.zeros<half,16,16>();\n"
          "    __builtin_rhvm_set_strbs((short)1);\n"
          "    "
          "rpu::vsfuExecute(onehot.ptr(),(half)1.0f,(short)0,rpu::__"
          "ShuffleMode::Psel,rpu::__StrbMode::strbs);\n"
          "    rpu::fenceVsfu(0);\n"
          "    __builtin_rhvm_set_strbs((short)-1);\n";
  os << "    const int mb=(int)(unsigned short)rpu::bid<1>()*" << tm
     << ";\n"
        "    const int nb=(int)(unsigned short)rpu::bid<0>()*"
     << tn << ";\n";
  if (hoistA) {
    os << "    // One M panel: keep A live across N panels; B/O scopes cannot "
          "reclaim it.\n";
    emitALoad("shared_at", "mb");
  }
  os << "    #pragma rpu_hwloop_ul\n"
        "    for(short ni=0;ni<"
     << tn / bn
     << ";++ni){\n"
        "        const int col=nb+(int)ni*"
     << bn
     << ";\n"
        "        if(col<"
     << n
     << "){\n"
        "          auto frame=ctx.scope_guard();\n"
        "          const rpu::tile::TileDesc desc{{{"
     << bn / 16 << "," << k / 16 << "," << k * cores * 32 << "},{" << k / 16
     << ",1," << cores * 512
     << "}}};\n"
        "          const int nblock=(int)(unsigned short)rpu::bid<0>()*"
     << tn / 16 << "+(int)ni*" << bn / 16
     << ";\n"
        "          const int offset=nblock*"
     << k * cores * 32
     << "+(int)coreId_k*512;\n"
        "          auto bt=rpu::tile::load_explicit_2d<half,"
     << bn << "," << k
     << ">(weights,offset,desc,&ctx);\n"
        "          // Reuse one DDR weight panel across all M panels of this "
        "program.\n"
        "          #pragma rpu_hwloop_ul\n"
        "          for(short mi=0;mi<"
     << ((m < tm ? m : tm) + bm - 1) / bm
     << ";++mi){\n"
        "            const int row=mb+(int)mi*"
     << bm
     << ";\n"
        "            if(row<"
     << m
     << "){\n"
        "              auto mframe=ctx.scope_guard();\n";
  if (hoistA)
    os << "              auto at=shared_at;\n";
  else
    emitALoad("at", "row");
  if (!bias)
    os << "          // Full-K native repeat: do not depend on a surviving "
          "implicit K loop for outlp1.\n"
          "          auto acc=rpu::Tile<half,"
       << bm << "," << bn << ">{rpu::detail::alloc_slots<half," << bm * bn / 256
       << ">(*at.top),at.top};\n"
          "          constexpr short "
          "fmt=rpu::acc_fp32|rpu::dst_fp16|rpu::rs0_fp16|rpu::rs1_fp16;\n"
          "          __builtin_rhvm_vmat_set_tsize("
       << k / 16
       << ",1,fmt);\n"
          "          __builtin_rhvm_vmat_set_tstep0(0,1,1,fmt);\n"
          "          __builtin_rhvm_vmat_set_tstep1(0,0,0,fmt);\n"
          "          #pragma clang loop unroll(full)\n"
          "          for(short om=0;om<"
       << bm / 16
       << ";++om){\n"
          "            #pragma clang loop unroll(full)\n"
          "            for(short on=0;on<"
       << bn / 16
       << ";++on){\n"
          "              "
          "rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp16,(half)0.0f);"
          "\n"
          "              rpu::vmatRepeat_async(acc.ptr()+om*"
       << bn / 16 << "+on,at.ptr()+om*" << k / 16 << ",bt.ptr()+on*" << k / 16
       << ",rpu::__OutMode::outlp1);\n"
          "            }\n          }\n"
          "          rpu::fenceVmat(0);\n";
  else
    os << "          // Every output is written by VMAT; seed ACC from literal "
          "zero, never from uninitialized VLM.\n"
          "          // Allocate as B32: a half allocation may start at an odd "
          "raw word after bias/weights.\n"
          "          auto storage=rpu::Tile<int32_t,"
       << bm << "," << bn << ">{rpu::detail::alloc_slots<int32_t,"
       << bm * bn / 256
       << ">(*at.top),at.top};\n"
          "          auto acc=rpu::Tile<half,"
       << bm << "," << bn
       << ">{storage.offset,storage.top};\n"
          "          auto acc32=rpu::Tile<int32_t,"
       << bm << "," << bn
       << ">{storage.offset,storage.top}.raw_data();\n"
          "          auto words=rpu::Tile<int16_t,"
       << bm << "," << bn * 2
       << ">{storage.offset,storage.top}.raw_data();\n"
          "          auto bvalue=ctx.load(rpu::local_tile<"
       << bn
       << ",16>(bias_tensor,rpu::make_coord(col,0)));\n"
          "          constexpr short "
          "fmt=rpu::acc_fp32|rpu::dst_B32|rpu::rs0_fp16|rpu::rs1_fp16;\n"
          "          __builtin_rhvm_vmat_set_tsize("
       << k / 16
       << ",1,fmt);\n"
          "          __builtin_rhvm_vmat_set_tstep0(0,1,1,fmt);\n"
          "          __builtin_rhvm_vmat_set_tstep1(0,0,0,fmt);\n"
          "          #pragma clang loop unroll(full)\n"
          "          for(short om=0;om<"
       << bm / 16
       << ";++om){\n"
          "            #pragma clang loop unroll(full)\n"
          "            for(short on=0;on<"
       << bn / 16
       << ";++on){\n"
          "              "
          "rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp16,(half)0.0f);"
          "\n"
          "              rpu::vmatRepeat_async(acc32+om*"
       << bn / 16 << "+on,at.ptr()+om*" << k / 16 << ",bt.ptr()+on*" << k / 16
       << ",rpu::__OutMode::outlp1);\n"
          "            }\n          }\n"
          "          rpu::fenceVmat(0);\n"
          "          // Separate epilogue: do not mix two incompatible VMAT "
          "loopstep geometries in one loop.\n"
          "          for(short om=0;om<"
       << bm / 16
       << ";++om){\n"
          "            #pragma rpu_hwloop_sl\n"
          "            for(short jn=0;jn<"
       << bn / 16
       << ";++jn){\n"
          "              const short oi=om*"
       << bn / 16
       << "+jn;\n"
          "              "
          "rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_l,words+oi*"
          "2);\n"
          "              "
          "rpu::vcfg_set_vmat(rpu::vcfg_vmat_target::acc_init_fp32_h,words+oi*"
          "2+1);\n"
          "              "
          "rpu::vmatExecute_async(acc.ptr()+oi,onehot.ptr(),bvalue.ptr()+jn,"
          "rpu::__OutMode::outon);\n"
          "            }\n          }\n"
          "          rpu::fenceVmat(0);\n";
  os << "          short slp[2];\n"
        "          LoopStepInfo sv[2]={{&slp[1],"
     << bn / 16
     << "},{&slp[0],1}};\n"
        "          LoopStepInfo ss[2]={{&slp[1],"
     << n * 16
     << "},{&slp[0],16}};\n"
        "          FragVData store_v(acc.ptr(),sv);\n"
        "          FragSData store_s(arg0+row*"
     << n
     << "+col,ss);\n"
        "          #pragma rpu_hwloop_ul\n"
        "          for(slp[1]=0;slp[1]<"
     << bm / 16
     << ";++slp[1]){\n"
        "            if(row+(int)slp[1]*16+(int)threadId<"
     << m
     << "){\n"
        "              #pragma rpu_hwloop_ul\n"
        "              for(slp[0]=0;slp[0]<"
     << bn / 16
     << ";++slp[0])\n"
        "                rpu::vstExecute_async(store_v,store_s,(int)threadId*"
     << n
     << ");\n"
        "            }\n          }\n"
        "          rpu::fenceVst(0);\n"
        "            }\n          }\n        }\n    }\n";
  return body;
}

static std::string emitFullKW16(const RPUProfileContract &c) {
  int64_t bulkCost = std::numeric_limits<int64_t>::max();
  int64_t panelCost = std::numeric_limits<int64_t>::max();
  auto bulk = emitW16FullKPanelBody(c.m, c.localN(), c.localK(), c.tileM,
                                    c.tileN, c.cores, c.gridX, c.gridY, c.row,
                                    c.bias, &bulkCost);
  auto panel =
      emitW16KPanelBody(c.m, c.localN(), c.localK(), c.tileM, c.tileN, c.cores,
                        c.gridX, c.gridY, c.row, c.bias, &panelCost);
  // Preserve the accepted capacity-first policy: if the complete program
  // height and an N16 weight stripe fit, avoid an unnecessary B32
  // spill/restore. The cost model alone may select a short-K carry schedule on
  // this domain.
  const int64_t height = ((std::min(c.m, c.tileM) + 15) / 16) * 16;
  const int64_t fullHeightSlots =
      (height * c.localK() + 16 * c.localK() + height * 16 * (c.bias ? 2 : 1)) /
          256 +
      (c.bias ? 3 : 0);
  if (fullHeightSlots <= 396 && !bulk.empty())
    return bulk;
  if (c.bias && c.localK() == 1152 && !bulk.empty())
    return bulk;
  if (!bulk.empty() && (panel.empty() || bulkCost <= panelCost))
    return bulk;
  return panel;
}

// One CTA owns one M/N output tile. Each MMA consumes at most 128 K
// elements and writes its half accumulator before the next K panel.
static std::string emitPanelledW16(const RPUProfileContract &c) {
  std::string body;
  llvm::raw_string_ostream os(body);
  const auto m = c.m, n = c.localN(), k = c.localK();
  os << "    constexpr int M=" << m << ", N=" << n << ", K=" << k
     << ", C=" << c.cores << ";\n"
     << "    const int row=(unsigned short)rpu::bid<1>()*" << c.tileM
     << ", col=(unsigned short)rpu::bid<0>()*" << c.tileN << ";\n"
     << "    rpu::Array<half,2> x{arg0,M,K}, y{arg4,M,N};\n"
     << "    DDR_large weights(reinterpret_cast<int>(arg1));\n";
  // Specialize only the final fragment sizes, not individual workload shapes.
  // N and K are N16/K16 packed; never read a full DDR tile across their tails.
  auto emitTile = [&](int64_t rows, int64_t cols) {
    os << "    { constexpr int BM=" << (rows + 15) / 16 * 16 << ", BN=" << cols
       << ";\n"
       << "      auto acc=ctx.zeros<half,BM,BN>();\n";
    auto emitK = [&](int64_t width) {
      os << "        { constexpr int BK=" << width
         << "; auto panel=ctx.scope_guard();\n"
         << "          const rpu::tile::TileDesc "
            "desc{{{BN/16,BK/16,K*C*32},{BK/16,1,C*512}}};\n"
         << "          int "
            "offset=(col/16*(K/16)+kb/16)*C*512+(int)coreId_k*512;\n"
         << "          auto "
            "b=rpu::tile::load_explicit_2d<half,BN,BK>(weights,offset,desc,&"
            "ctx);\n";
      if (rows % 16 == 0)
        os << "          auto a=ctx.load<half,BM,BK>(x,{row,kb});\n";
      else
        os << R"rc(          auto a=ctx.zeros<half,BM,BK>();
          #pragma rpu_hwloop_ul
          for(short i=0;i<BM/16;++i){
            if(row+(int)i*16+(int)threadId<M){
              #pragma rpu_hwloop_ul
              for(short j=0;j<BK/16;++j)
                rpu::vldExecute_async(a.ptr()+i*(BK/16)+j,
                    arg0+(row+(int)i*16)*K+kb+(int)j*16,(int)threadId*K);
            }
          }
          rpu::fenceVld(0);
)rc";
      os << "          ctx.mma(a,b,acc);\n        }\n";
    };
    if (k >= 128) {
      os << "      for(int kb=0; kb<" << k / 128 * 128 << "; kb+=128)\n";
      emitK(128);
    }
    if (k % 128) {
      os << "      { constexpr int kb=" << k / 128 * 128 << ";\n";
      emitK(k % 128);
      os << "      }\n";
    }
    if (c.bias) {
      if (c.row)
        os << "      if(coreId_k==0)\n";
      os << R"rc(      {
        auto bias=ctx.zeros<half,16,BN>();
        #pragma rpu_hwloop_ul
        for(short j=0;j<BN/16;++j)
          rpu::vldExecute_async(bias.ptr()+j,arg3+col+(int)j*16,0);
        rpu::fenceVld(0);
        rpu::valuSetTsize(BN/16,BM/16);
        rpu::valuSetTstep0(1,1,1);
        rpu::valuSetTstep1(BN/16,BN/16,0);
        rpu::valuRepeat_async(acc.ptr(),acc.ptr(),bias.ptr(),rpu::__ValuOpc::add);
        rpu::fenceValu(0);
      }
)rc";
    }
    if (rows % 16 == 0)
      os << "      ctx.store(y,{row,col},acc);\n";
    else
      os << R"rc(      #pragma rpu_hwloop_ul
      for(short i=0;i<BM/16;++i){
        if(row+(int)i*16+(int)threadId<M){
          #pragma rpu_hwloop_ul
          for(short j=0;j<BN/16;++j)
            rpu::vstExecute_async(acc.ptr()+i*(BN/16)+j,
                arg4+(row+(int)i*16)*N+col+(int)j*16,(int)threadId*N);
        }
      }
      rpu::fenceVst(0);
)rc";
    os << "    }\n";
  };
  auto emitN = [&](int64_t rows) {
    if (n >= c.tileN && n % c.tileN) {
      os << "    if(col<" << n - n % c.tileN << ")\n";
      emitTile(rows, c.tileN);
      os << "    else\n";
      emitTile(rows, n % c.tileN);
    } else {
      emitTile(rows, std::min(n, c.tileN));
    }
  };
  if (m >= c.tileM && m % c.tileM) {
    os << "    if(row<" << m - m % c.tileM << "){\n";
    emitN(c.tileM);
    os << "    } else {\n";
    emitN(m % c.tileM);
    os << "    }\n";
  } else {
    emitN(std::min(m, c.tileM));
  }
  return os.str();
}

static FailureOr<std::string> emitGemmBody(plan::KernelOp op,
                                           const RPUPlan &plan) {
  if (plan.emission.find("rhs_memory_space") != plan.emission.end() ||
      plan.emission.find("rhs_prepacked_layout") != plan.emission.end()) {
    op.emitError("RPU fused GEMM rhs storage/prepacked contract requires the "
                 "executable dialect emitter; legacy plan-kernel fallback "
                 "would silently turn the DDR weight into Local SPM");
    return failure();
  }
  if (plan.shape.count("pl")) {
    if (failed(op.verify()))
      return failure();
    RPUProfileContract c;
    c.family = "parallel_linear";
    c.warps = 1;
    c.m = plan.shape.at("m");
    c.n = plan.shape.at("global_n");
    c.k = plan.shape.at("global_k");
    c.cores = plan.shape.at("cores");
    c.tileM = plan.shape.at("tile_m");
    c.tileN = plan.shape.at("tile_n");
    c.row = plan.shape.at("row");
    c.bias = plan.shape.at("bias");
    c.fullKAccumulation = plan.shape.at("full_k_accumulation");
    c.gridX = plan.shape.at("grid_x");
    c.gridY = plan.shape.at("grid_y");
    c.gridZ = c.cores;
    if (auto error = c.validate(plan.signatureParams.size())) {
      op.emitError(*error);
      return failure();
    }
    if (c.fullKAccumulation) {
      auto body = emitFullKW16(c);
      if (body.empty()) {
        op.emitError("no capacity-bounded full-K PL schedule");
        return failure();
      }
      return body;
    }
    std::string body;
    llvm::raw_string_ostream os(body);
    // The matched load/store masks make wholly inactive row groups invisible.
    const int64_t liveTileM = ((c.m + 15) / 16) * 16;
    if (!c.initialSlice() || c.m % 16)
      return emitPanelledW16(c);
    // The matcher proves both zero-filled load tails and the final store mask.
    // Rows wholly outside M have no observable result; retain only complete
    // hardware row groups containing a live row. ASM tile/grid stay unchanged.
    os << "    // Logical pid.z maps to actual coreId; X/Y ABI are per-core "
          "SPM images.\n"
       << "    rpu::Array<half,2> x{arg0," << c.m << ",128};\n"
       << "    rpu::Array<half,2> y{arg4," << c.m << "," << c.localN() << "};\n"
       << "    auto acc=ctx.zeros<half," << liveTileM << "," << c.tileN
       << ">();\n"
       << "    // Full M uses the existing unguarded path; tails carry real "
          "bounds.\n";
    if (c.m == c.tileM)
      os << "    auto a=ctx.load<half," << c.tileM << ",128>(x,{0,0});\n";
    else
      os << "    rpu::TensorTileView<half," << liveTileM
         << ",128,rpu::MemScope::Local> xv{arg0," << c.m << ",128,128,1,0,0};\n"
         << "    auto masked_a=ctx.load(xv);\n"
         << "    rpu::Tile<half," << liveTileM
         << ",128> a{masked_a.offset,masked_a.top};\n";
    os << "    DDR_large weights(reinterpret_cast<int>(arg1));\n"
       << "    const rpu::tile::TileDesc desc{{{" << c.tileN / 16 << ",8,"
       << 128 * c.cores * 32 << "},{8,1," << c.cores * 512 << "}}};\n"
       << "    auto b=rpu::tile::load_explicit_2d<half," << c.tileN
       << ",128>(weights,(int)coreId_k*512,desc,&ctx);\n"
       << "    ctx.mma(a,b,acc);\n";
    if (c.m == c.tileM)
      os << "    ctx.store(y,{0,0},acc);\n";
    else
      os << "    rpu::TensorTileView<half," << liveTileM << "," << c.tileN
         << ",rpu::MemScope::Local> yv{arg4," << c.m << "," << c.localN() << ","
         << c.localN() << ",1,0,0};\n"
         << "    ctx.store(yv,acc);\n";
    return os.str();
  }
  FailureOr<int64_t> m = getIntegerField(op, plan.emission, "m");
  FailureOr<int64_t> n = getIntegerField(op, plan.emission, "n");
  FailureOr<int64_t> k = getIntegerField(op, plan.emission, "k");
  FailureOr<int64_t> out = getIntegerField(op, plan.emission, "out");
  FailureOr<int64_t> lhs = getIntegerField(op, plan.emission, "lhs");
  FailureOr<int64_t> rhs = getIntegerField(op, plan.emission, "rhs");
  if (failed(m) || failed(n) || failed(k) || failed(out) || failed(lhs) ||
      failed(rhs))
    return failure();

  return buildGemmBody(*m, *n, *k, *out, *lhs, *rhs);
}

static FailureOr<std::string> emitSoftmaxBody(plan::KernelOp op,
                                              const RPUPlan &plan) {
  FailureOr<int64_t> n = getIntegerField(op, plan.emission, "n");
  FailureOr<int64_t> input = getIntegerField(op, plan.emission, "input");
  FailureOr<int64_t> out = getIntegerField(op, plan.emission, "out");
  if (failed(n) || failed(input) || failed(out))
    return failure();

  return buildSoftmaxBody(*n, *input, *out);
}

static FailureOr<std::string> emitSqrtBody(plan::KernelOp op,
                                           const RPUPlan &plan) {
  FailureOr<int64_t> n = getIntegerField(op, plan.emission, "n");
  FailureOr<int64_t> input = getIntegerField(op, plan.emission, "input");
  FailureOr<int64_t> out = getIntegerField(op, plan.emission, "out");
  if (failed(n) || failed(input) || failed(out))
    return failure();

  return buildSqrtBody(*n, *input, *out);
}

static FailureOr<std::string> emitReduceSumAllBody(plan::KernelOp op,
                                                   const RPUPlan &plan) {
  FailureOr<int64_t> n = getIntegerField(op, plan.emission, "n");
  FailureOr<int64_t> input = getIntegerField(op, plan.emission, "input");
  FailureOr<int64_t> out = getIntegerField(op, plan.emission, "out");
  if (failed(n) || failed(input) || failed(out))
    return failure();

  return buildReduceSumAllBody(*n, *input, *out);
}

static FailureOr<std::string> emitConvKxKBody(plan::KernelOp op,
                                              const RPUPlan &plan) {
  FailureOr<int64_t> kernelSize =
      getIntegerField(op, plan.emission, "kernel_size");
  FailureOr<int64_t> m = getIntegerField(op, plan.emission, "m");
  FailureOr<int64_t> inChannels =
      getIntegerField(op, plan.emission, "in_channels");
  FailureOr<int64_t> outChannels =
      getIntegerField(op, plan.emission, "out_channels");
  FailureOr<int64_t> inputWidth =
      getIntegerField(op, plan.emission, "input_width");
  FailureOr<int64_t> input = getIntegerField(op, plan.emission, "input");
  FailureOr<int64_t> weight = getIntegerField(op, plan.emission, "weight");
  FailureOr<int64_t> out = getIntegerField(op, plan.emission, "out");
  if (failed(kernelSize) || failed(m) || failed(inChannels) ||
      failed(outChannels) || failed(inputWidth) || failed(input) ||
      failed(weight) || failed(out))
    return failure();

  return buildConvKxKBody(*kernelSize, *m, *inChannels, *outChannels,
                          *inputWidth, *input, *weight, *out);
}

static FailureOr<std::string> emitResNetBlockBody(plan::KernelOp op,
                                                  const RPUPlan &plan) {
  FailureOr<int64_t> m = getIntegerField(op, plan.emission, "m");
  FailureOr<int64_t> channels = getIntegerField(op, plan.emission, "channels");
  FailureOr<int64_t> hidden = getIntegerField(op, plan.emission, "hidden");
  FailureOr<int64_t> out = getIntegerField(op, plan.emission, "out");
  FailureOr<int64_t> x = getIntegerField(op, plan.emission, "x");
  FailureOr<int64_t> w1 = getIntegerField(op, plan.emission, "w1");
  FailureOr<int64_t> w2 = getIntegerField(op, plan.emission, "w2");
  if (failed(m) || failed(channels) || failed(hidden) || failed(out) ||
      failed(x) || failed(w1) || failed(w2))
    return failure();

  return buildResNetBlockBody(*m, *channels, *hidden, *out, *x, *w1, *w2);
}

static FailureOr<std::string> emitResNet50BottleneckBody(plan::KernelOp op,
                                                         const RPUPlan &plan) {
  FailureOr<int64_t> kernelSize =
      getIntegerField(op, plan.emission, "kernel_size");
  FailureOr<int64_t> m = getIntegerField(op, plan.emission, "m");
  FailureOr<int64_t> channels = getIntegerField(op, plan.emission, "channels");
  FailureOr<int64_t> bottleneck =
      getIntegerField(op, plan.emission, "bottleneck");
  FailureOr<int64_t> inputWidth =
      getIntegerField(op, plan.emission, "input_width");
  FailureOr<int64_t> out = getIntegerField(op, plan.emission, "out");
  FailureOr<int64_t> input = getIntegerField(op, plan.emission, "input");
  FailureOr<int64_t> w1 = getIntegerField(op, plan.emission, "w1");
  FailureOr<int64_t> w2 = getIntegerField(op, plan.emission, "w2");
  FailureOr<int64_t> w3 = getIntegerField(op, plan.emission, "w3");
  if (failed(kernelSize) || failed(m) || failed(channels) ||
      failed(bottleneck) || failed(inputWidth) || failed(out) ||
      failed(input) || failed(w1) || failed(w2) || failed(w3))
    return failure();

  return buildResNet50BottleneckBody(*kernelSize, *m, *channels, *bottleneck,
                                     *inputWidth, *out, *input, *w1, *w2, *w3);
}

FailureOr<RPUPlanKernelSummary>
getRPUPlanKernelSummaryFromKernelOp(plan::KernelOp op) {
  return RPUPlanKernelSummary{op.getKernelName().str(), op.getPattern().str()};
}

FailureOr<RPUPlanKernelSummary>
getRPUPlanKernelSummaryFromModule(ModuleOp module) {
  llvm::SmallVector<plan::KernelOp> plans;
  module.walk([&](plan::KernelOp op) { plans.push_back(op); });
  if (plans.empty()) {
    module.emitError(
        "RPU rpu_plan.kernel summary requires one rpu_plan.kernel, found none");
    return failure();
  }
  if (plans.size() > 1) {
    module.emitError("RPU rpu_plan.kernel summary requires one "
                     "rpu_plan.kernel, found multiple");
    return failure();
  }
  return getRPUPlanKernelSummaryFromKernelOp(plans.front());
}

FailureOr<RPUDSLEmissionResult> emitRPUDSLFromKernelOp(plan::KernelOp op) {
  std::optional<RPUPlan> converted = rpuPlanFromKernelOp(op);
  if (!converted) {
    op.emitError(
        "failed to convert rpu_plan.kernel to RPUPlan DTO for .rc emission");
    return failure();
  }
  RPUPlan plan = std::move(*converted);

  if (!isDirectRPUDSLSupportedPattern(plan.pattern)) {
    op.emitError("RPU direct .rc emission does not support pattern '")
        << plan.pattern << "'";
    return failure();
  }

  FailureOr<std::string> args = formatSignature(op, plan);
  if (failed(args))
    return failure();

  if (plan.pattern == "flashattention") {
    if (!plan.emission.getObject("contract")) {
      auto profile = plan.emission.getInteger("profile");
      if (profile && *profile >= 2 && *profile <= 4) {
        auto q = plan.emission.getInteger("block_q");
        auto k = plan.emission.getInteger("block_kv");
        auto seq = plan.emission.getInteger("seq_k");
        auto gx = plan.emission.getInteger("grid_x");
        auto gy = plan.emission.getInteger("grid_y");
        auto warps = plan.emission.getInteger("warps_per_core");
        if (!q || !k || !seq || !gx || !gy || !warps || *q <= 0 || *k <= 0 ||
            *seq <= 0) {
          op.emitError("PACKED scheduling fields missing or invalid");
          return failure();
        }
        const int64_t loops = *seq / *k + (*seq % *k != 0);
        for (auto expected : {std::pair<StringRef, int64_t>{"q_block", *q},
                              {"k_block", *k},
                              {"qk_loop", loops},
                              {"pv_loop", loops},
                              {"grid_q", *gx},
                              {"grid_kv", *gy},
                              {"warps", *warps}}) {
          auto actual = plan.shape.find(expected.first.str());
          if (actual == plan.shape.end() || actual->second != expected.second) {
            op.emitError("PACKED canonical scheduling alias drift: ")
                << expected.first;
            return failure();
          }
        }
        auto source = packed_compat::emitFlashAttentionProgram(op, plan);
        if (failed(source))
          return failure();
        return RPUDSLEmissionResult{plan.kernelName, plan.pattern, *source};
      }
    }
    if (auto contract = plan.emission.getObject("contract")) {
      auto profile = contract->getString("profile");
      if (profile && *profile == "fa_univ_vctxlen_minibatch") {
        FailureOr<std::string> mini =
            emitFAUnivMinibatchDslProgram(op, plan, *args);
        if (failed(mini))
          return failure();
        return RPUDSLEmissionResult{plan.kernelName, plan.pattern, *mini};
      }
    }
    FailureOr<std::string> source = emitFlashAttentionProgram(op, plan, *args);
    if (failed(source))
      return failure();
    return RPUDSLEmissionResult{plan.kernelName, plan.pattern, *source};
  }

  if (plan.pattern == "add") {
    FailureOr<std::string> body = emitAddBody(op, plan);
    if (failed(body))
      return failure();
    return RPUDSLEmissionResult{
        plan.kernelName, plan.pattern,
        buildRPUDSLProgram(plan.kernelName, *args, *body)};
  }
  if (plan.pattern == "gemm") {
    FailureOr<std::string> body = emitGemmBody(op, plan);
    if (failed(body))
      return failure();
    return RPUDSLEmissionResult{
        plan.kernelName, plan.pattern,
        buildRPUDSLProgram(plan.kernelName, *args, *body)};
  }
  if (plan.pattern == "softmax") {
    FailureOr<std::string> body = emitSoftmaxBody(op, plan);
    if (failed(body))
      return failure();
    return RPUDSLEmissionResult{
        plan.kernelName, plan.pattern,
        buildRPUDSLProgram(plan.kernelName, *args, *body)};
  }
  if (plan.pattern == "sqrt") {
    FailureOr<std::string> body = emitSqrtBody(op, plan);
    if (failed(body))
      return failure();
    return RPUDSLEmissionResult{
        plan.kernelName, plan.pattern,
        buildRPUDSLProgram(plan.kernelName, *args, *body)};
  }
  if (plan.pattern == "reduce_sum_all") {
    FailureOr<std::string> body = emitReduceSumAllBody(op, plan);
    if (failed(body))
      return failure();
    return RPUDSLEmissionResult{
        plan.kernelName, plan.pattern,
        buildRPUDSLProgram(plan.kernelName, *args, *body)};
  }
  if (plan.pattern == "convkxk") {
    FailureOr<std::string> body = emitConvKxKBody(op, plan);
    if (failed(body))
      return failure();
    return RPUDSLEmissionResult{
        plan.kernelName, plan.pattern,
        buildRPUDSLProgram(plan.kernelName, *args, *body)};
  }
  if (plan.pattern == "resnet_block") {
    FailureOr<std::string> body = emitResNetBlockBody(op, plan);
    if (failed(body))
      return failure();
    return RPUDSLEmissionResult{
        plan.kernelName, plan.pattern,
        buildRPUDSLProgram(plan.kernelName, *args, *body)};
  }
  if (plan.pattern == "resnet50_bottleneck") {
    FailureOr<std::string> body = emitResNet50BottleneckBody(op, plan);
    if (failed(body))
      return failure();
    return RPUDSLEmissionResult{
        plan.kernelName, plan.pattern,
        buildRPUDSLProgram(plan.kernelName, *args, *body)};
  }

  op.emitError("RPU direct .rc emission does not support pattern '")
      << plan.pattern << "'";
  return failure();
}

FailureOr<RPUDSLEmissionResult> emitRPUDSLFromModule(ModuleOp module) {
  if (failed(mlir::verify(module)))
    return failure();
  llvm::SmallVector<plan::KernelOp> plans;
  module.walk([&](plan::KernelOp op) { plans.push_back(op); });
  if (plans.empty()) {
    module.emitError(
        "RPU direct .rc emission requires one rpu_plan.kernel, found none");
    return failure();
  }
  if (plans.size() > 1) {
    module.emitError(
        "RPU direct .rc emission requires one rpu_plan.kernel, found multiple");
    return failure();
  }
  if (auto blocks = module->getAttrOfType<IntegerAttr>("rpu.block_split")) {
    if (blocks.getInt() != 1 && plans.front().getPattern() != "add") {
      module.emitError("block_split currently supports only canonical add");
      return failure();
    }
  }
  return emitRPUDSLFromKernelOp(plans.front());
}

} // namespace rpu
} // namespace mlir
