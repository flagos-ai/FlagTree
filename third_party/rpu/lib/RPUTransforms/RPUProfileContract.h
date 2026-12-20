#pragma once

#include "llvm/Support/JSON.h"
#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace mlir::rpu {

// Shared compilation/launch contract with family-specific validation below.

// ---------------------------------------------------------------------------
// FlashAttention contract
// ---------------------------------------------------------------------------

// The backend enforces a per-thread vector storage budget.
// Q, O, two row states, scores and the loaded K tile
// coexist at QK. Split the physical KV work before this window exceeds it;
// the Triton tile, external cache capacity and launch grid remain unchanged.
inline bool faUsesQKResidual(llvm::StringRef profile, bool scale) {
  return !scale && (profile == "fa_univ_dp" || profile == "fa_univ_vctxlen" ||
                    profile == "fixed_board");
}

inline int64_t faScheduledKVBlock(int64_t q, int64_t k, int64_t d,
                                  bool residual = false, int64_t seqK = 0) {
  if (q <= 0 || q > 128 || k <= 0 || k > 128 || d <= 0 || d > 256)
    return k;
  auto qkLiveBytes = [&](int64_t n) {
    return 2 * ((2 * q * d + (residual ? 2 : 1) * q * n + n * d) / 16 + 2 * q +
                (seqK > 16384 ? q : 0));
  };
  while (k > 16 && qkLiveBytes(k) > 12800)
    k /= 2;
  return k;
}

inline bool faImageTilesSupported(int64_t q, int64_t k) {
  return q >= 16 && k >= 16 && !(q & (q - 1)) && !(k & (k - 1));
}

// The emitted Q coordinate and row stride are signed shorts. Packed KV and
// additive-mask addresses are computed using signed 32-bit byte offsets.
inline bool faFitsAddressRange(int64_t seqQ, int64_t seqK, int64_t headDim,
                               int64_t qHeads, int64_t kvHeads, int64_t cores,
                               int64_t kBlock, bool image, llvm::StringRef mask,
                               int64_t maskStride) {
  if (seqQ <= 0 || seqQ > INT16_MAX || seqK <= 0 || headDim <= 0 ||
      qHeads <= 0 || kvHeads <= 0 || cores <= 0 || qHeads % cores ||
      kBlock <= 0 || kBlock > INT32_MAX || qHeads / cores > INT16_MAX / headDim)
    return false;
  const int64_t maxKVRows = INT32_MAX / 2 / headDim / kvHeads;
  if (image ? seqQ > maxKVRows : (seqK - 1) / kBlock >= maxKVRows / kBlock)
    return false;
  if (mask.starts_with("additive_")) {
    int64_t rows = mask == "additive_1d" ? 1 : seqQ;
    if (mask == "additive_3d" || mask == "additive_4d")
      rows *= qHeads / cores;
    if (maskStride < seqK || maskStride > INT32_MAX / 2 / rows)
      return false;
  }
  return true;
}

// One contract type for every family. Common launch fields, the
// FlashAttention math fields and the ParallelLinear math fields live
// together; family dispatch happens in validate()/validateCommon().
struct RPUProfileContract {
  // The family matcher verifies the tensor graph before constructing its Plan.
  std::string family;
  int64_t cores = 0;
  int64_t warps = 0;
  int64_t gridX = 0;
  int64_t gridY = 0;
  int64_t gridZ = 1;
  std::string memoryDomain = "public_ddr";
  std::string abiVariant = "board";

  std::string profile = "fixed_board";
  int64_t batch = 0;
  int64_t qHeads = 0;
  int64_t kvHeads = 0;
  int64_t seqQ = 0;
  int64_t seqK = 0;
  int64_t headDim = 0;
  int64_t physicalHeadDim = 0;
  int64_t storageHeadDim = 0;
  int64_t qHeadStride = 0;
  int64_t kvHeadStride = 0;
  int64_t logicalHeadDim = 0;
  int64_t contextLen = 0;
  int64_t perImageCtxLen = 0;
  int64_t imageBatchCount = 1;
  int64_t physicalSeqQ = 0;
  int64_t maskPhysicalK = 0;
  std::string qType = "f16";
  std::string kType = "f16";
  std::string vType = "f16";
  std::string outputType = "f16";
  std::string qkAccum = "f32";
  std::string softmaxAccum = "f32";
  std::string pvAccum = "f32";
  // Semantic Triton accumulators stay f32, while the DSL materializes
  // MMA results and online state in half tiles at explicit boundaries.
  std::string mmaInternal = "f32";
  std::string tileCarry = "f16";
  std::string mask = "none";
  bool scale = false;
  bool onlineMax = true;
  bool onlineSum = true;
  bool onlineAlpha = true;
  bool looplessSingleTile = false;
  int64_t qBlock = 0;
  int64_t kBlock = 0;
  int64_t qkLoop = 0;
  int64_t pvLoop = 0;
  std::string qLayout = "row_major";
  std::string kLayout = "row_major";
  std::string vLayout = "row_major";
  std::string outputLayout = "row_major";
  bool kvPrepacked = false;
  std::string abi = "O,Q,K,V,Mask,s_qry_acc,K_spm,V_spm";
  int64_t abiParameterCount = 8;
  int64_t dslParameterCount = 6;
  int64_t boardParameterCount = 8;
  std::string sync = "tile_fence";
  std::string accumulateRounding = "fp32_rne";
  std::string emissionFeature = "flash_attention";
  int64_t qArg = -1;
  int64_t kArg = -1;
  int64_t vArg = -1;
  int64_t outArg = -1;
  int64_t maskArg = -1;
  int64_t qAccArg = -1;
  int64_t kScratchArg = -1;
  int64_t vScratchArg = -1;

  int64_t m = 0, n = 0, k = 0, tileM = 0, tileN = 0;
  bool row = true, bias = false;
  bool fullKAccumulation = false;
  std::optional<std::string> validateCommon() const {
    if (family.empty())
      return "kernel family is required";
    if (cores <= 0 || warps <= 0 || gridX <= 0 || gridY <= 0 || gridZ <= 0)
      return "grid, core, and warp dimensions must be positive";
    if (gridX > UINT16_MAX || gridY > UINT16_MAX || gridZ > UINT16_MAX)
      return "grid dimensions must fit the 16-bit launch ABI";
    if (memoryDomain != "public_ddr" && memoryDomain != "spm" &&
        memoryDomain != "mixed")
      return "memory domain must be public_ddr, spm, or mixed";
    if (abiVariant != "dsl" && abiVariant != "board")
      return "ABI variant must be dsl or board";
    return std::nullopt;
  }
  std::optional<std::string> validate(int64_t parameterCount) const {
    if (auto error = validateCommon())
      return error;
    if (family == "parallel_linear") {
      if (!validPLGeometry() || !admittedPLMemory())
        return "unsupported PL geometry, pointer span, or SPM capacity";
      if (gridX != (localN() + tileN - 1) / tileN ||
          gridY != (m + tileM - 1) / tileM || gridZ != cores)
        return "PL grid must match its tiles and core partition";
      if (parameterCount != (fullKAccumulation ? (bias ? 4 : 3) : 5))
        return "PL ABI disagrees with its accumulation/bias contract";
      return std::nullopt;
    }
    if (gridZ != 1)
      return "FA requires grid z=1";
    if (family != "flash_attention")
      return "family must be flash_attention";
    if (batch <= 0 || qHeads <= 0 || kvHeads <= 0 || seqQ <= 0 || seqK <= 0 ||
        headDim <= 0)
      return "shape dimensions must be positive";
    if (qBlock <= 0 || kBlock <= 0 || qkLoop <= 0 || pvLoop <= 0)
      return "block and loop dimensions must be positive";
    if (qLayout.empty() || kLayout.empty() || vLayout.empty() ||
        outputLayout.empty())
      return "tensor layouts must be non-empty";
    if (abi.empty() || (abiVariant != "dsl" && abiVariant != "board") ||
        abiParameterCount <= 0 || dslParameterCount <= 0 ||
        boardParameterCount <= 0 || sync.empty() ||
        accumulateRounding.empty() || emissionFeature.empty())
      return "ABI, synchronization, rounding, and emission fields are required";
    if (!onlineMax || !onlineSum || !onlineAlpha)
      return "online max/sum/alpha are required";
    if (looplessSingleTile && !(seqK <= kBlock && qkLoop == 1 && pvLoop == 1))
      return "loopless_single_tile requires exactly one KV tile";
    if (qkAccum != "f32" || softmaxAccum != "f32" || pvAccum != "f32" ||
        mmaInternal != "f32" || tileCarry != "f16")
      return "unsupported FA precision path; require f32 semantics with f32 "
             "MMA and f16 tile carry";
    if (mask != "none" && mask != "causal" && mask != "padding" &&
        mask != "additive_1d" && mask != "additive_2d" &&
        mask != "additive_3d" && mask != "additive_4d")
      return "mask must be none, causal, padding, or additive_1d through "
             "additive_4d";
    const bool isUniv = profile.rfind("fa_univ_", 0) == 0;
    if (isUniv) {
      if (profile != "fa_univ_dp" && profile != "fa_univ_vctxlen" &&
          profile != "fa_univ_vctxlen_minibatch")
        return "unknown FA-univ profile";
      const bool image = profile == "fa_univ_vctxlen_minibatch";
      if (!faFitsAddressRange(seqQ, seqK, headDim, qHeads, kvHeads, cores,
                              kBlock, image, mask, maskPhysicalK))
        return "FA shape exceeds the index or packed address range";
      if (image && !faImageTilesSupported(qBlock, kBlock))
        return "minibatch Q and KV tiles must be powers of two of at least 16";
      if (physicalHeadDim <= 0 || physicalHeadDim < headDim ||
          physicalHeadDim % 16 != 0 || logicalHeadDim <= 0 ||
          logicalHeadDim > headDim)
        return "FA-univ logical head dimension is invalid";
      if (imageBatchCount <= 0)
        return "FA-univ image batch count must be positive";
      if (profile == "fa_univ_dp") {
        if (batch != 1 || imageBatchCount != 1 || contextLen != seqK)
          return "fa_univ_dp requires one batch and context_len == seq_k";
        if (storageHeadDim != headDim || qHeadStride != storageHeadDim ||
            kvHeadStride / seqK != storageHeadDim || kvHeadStride % seqK != 0)
          return "fa_univ_dp storage strides must match the proven logical "
                 "addresses";
      } else if (profile == "fa_univ_vctxlen") {
        if (batch != 1 || imageBatchCount != 1 || contextLen != seqK ||
            (mask != "none" && mask != "causal" &&
             mask.rfind("additive_", 0) != 0) ||
            (mask == "causal" && contextLen < seqQ))
          return "fa_univ_vctxlen requires matching context and valid causal "
                 "coordinates";
      } else {
        if (batch != imageBatchCount || perImageCtxLen <= 0 ||
            seqQ % imageBatchCount ||
            seqQ / imageBatchCount != perImageCtxLen ||
            seqK != perImageCtxLen || qHeads != kvHeads ||
            gridX % imageBatchCount != 0 || qBlock <= 0 ||
            perImageCtxLen % qBlock != 0 || perImageCtxLen % kBlock != 0 ||
            mask != "none")
          return "fa_univ_vctxlen_minibatch image isolation contract is "
                 "invalid";
        if (!kvPrepacked || storageHeadDim != headDim ||
            qHeadStride != storageHeadDim ||
            kvHeadStride / seqQ != storageHeadDim || kvHeadStride % seqQ != 0 ||
            perImageCtxLen / qBlock < 2)
          return "minibatch requires proven per-head/per-image packed storage "
                 "strides";
      }
    }
    for (int64_t arg : {qArg, kArg, vArg, outArg})
      if (arg < 0 || arg >= parameterCount)
        return "FA pointer argument is outside the public signature";
    for (int64_t arg : {maskArg, qAccArg, kScratchArg, vScratchArg})
      if (arg != -1 && (arg < 0 || arg >= parameterCount))
        return "optional FA argument is outside the public signature";
    return std::nullopt;
  }

  llvm::json::Object toJson() const {
    std::string abiSignature = abi;
    if (profile == "fa_univ_vctxlen")
      abiSignature = "O,Q,K,V,Mask,context_len,K_spm,V_spm";
    else if (profile == "fa_univ_vctxlen_minibatch")
      abiSignature = "O,Q,K,V,Mask,per_image_ctx,K_spm,V_spm";
    return llvm::json::Object{
        {"family", family},
        {"profile", profile},
        {"shape", llvm::json::Object{{"batch", batch},
                                     {"q_heads", qHeads},
                                     {"kv_heads", kvHeads},
                                     {"seq_q", seqQ},
                                     {"seq_k", seqK},
                                     {"head_dim", headDim},
                                     {"physical_head_dim", physicalHeadDim},
                                     {"storage_head_dim", storageHeadDim},
                                     {"q_head_stride", qHeadStride},
                                     {"kv_head_stride", kvHeadStride},
                                     {"logical_head_dim", logicalHeadDim},
                                     {"context_len", contextLen},
                                     {"per_image_ctx_len", perImageCtxLen},
                                     {"image_batch_count", imageBatchCount},
                                     {"physical_seq_q", physicalSeqQ},
                                     {"mask_physical_k", maskPhysicalK}}},
        {"types", llvm::json::Object{{"q", qType},
                                     {"k", kType},
                                     {"v", vType},
                                     {"output", outputType},
                                     {"qk_accum", qkAccum},
                                     {"softmax_accum", softmaxAccum},
                                     {"pv_accum", pvAccum}}},
        {"precision",
         llvm::json::Object{
             {"mma_internal", mmaInternal},
             {"tile_carry", tileCarry},
             {"qk_materialization",
              faUsesQKResidual(profile, scale) ? "f16_residual" : "f16"}}},
        {"mask", mask},
        {"scale", scale},
        {"online", llvm::json::Object{{"max", onlineMax},
                                      {"sum", onlineSum},
                                      {"alpha", onlineAlpha}}},
        {"loopless_single_tile", looplessSingleTile},
        {"loops",
         llvm::json::Object{
             {"q_block", qBlock},
             {"k_block", kBlock},
             {"scheduled_k_block",
              (profile == "fa_univ_dp" || profile == "fa_univ_vctxlen")
                  ? faScheduledKVBlock(qBlock, kBlock, headDim,
                                       faUsesQKResidual(profile, scale), seqK)
                  : kBlock},
             {"qk", qkLoop},
             {"pv", pvLoop},
             {"grid_q", gridX},
             {"grid_kv", gridY},
             {"cores", cores},
             {"warps", warps}}},
        {"layout",
         llvm::json::Object{
             {"memory", memoryDomain},
             {"access", "qk_pv_tiles"},
             {"order", "row_major"},
             {"tile", llvm::json::Object{{"q_block", qBlock},
                                         {"k_block", kBlock},
                                         {"grid_q", gridX},
                                         {"grid_kv", gridY}}},
             {"window", llvm::json::Object{{"kv_prepacked", kvPrepacked},
                                           {"q", qLayout},
                                           {"k", kLayout},
                                           {"v", vLayout},
                                           {"output", outputLayout}}},
             {"semantic", llvm::json::Object{{"memory_domain", memoryDomain},
                                             {"q", qLayout},
                                             {"k", kLayout},
                                             {"v", vLayout},
                                             {"output", outputLayout}}}}},
        {"abi",
         llvm::json::Object{{"variant", abiVariant},
                            {"signature", abiSignature},
                            {"parameter_count", abiParameterCount},
                            {"dsl_parameter_count", dslParameterCount},
                            {"board_parameter_count", boardParameterCount}}},
        {"sync", sync},
        {"accumulate_rounding", accumulateRounding},
        {"emission_feature", emissionFeature},
        {"args", llvm::json::Object{{"q", qArg},
                                    {"k", kArg},
                                    {"v", vArg},
                                    {"out", outArg},
                                    {"mask", maskArg},
                                    {"q_acc", qAccArg},
                                    {"k_scratch", kScratchArg},
                                    {"v_scratch", vScratchArg}}},
    };
  }
  int64_t localK() const { return row ? k / cores : k; }
  int64_t localN() const { return row ? n : n / cores; }

private:
  bool validPLGeometry() const {
    if (m <= 0 || m > 65535 || n <= 0 || k <= 0 || cores < 1 || cores > 8)
      return false;
    constexpr std::array<int, 7> ns = {128, 112, 96, 80, 64, 48, 32};
    constexpr std::array<int, 7> ms16 = {320, 352, 384, 432, 480, 528, 608};
    bool tile = false;
    for (unsigned i = 0; i < ns.size(); ++i)
      tile |= tileN == ns[i] && tileM == ms16[i];
    if (fullKAccumulation)
      tile = tileM >= 16 && tileM <= 1024 && tileM % 16 == 0 && tileN >= 16 &&
             tileN <= 1024 && tileN % 16 == 0;
    constexpr int pack = 16;
    if (!tile ||
        (row ? (n % 16 || k % (pack * cores)) : (n % (16 * cores) || k % pack)))
      return false;
    // Source uses signed i32 indices. Reject overflow before symbolic proof.
    return localK() <= 65535 && localN() <= 0x7fffffff && n <= 0x7fffffff / k &&
           m <= 0x7fffffff / (localK() * cores) &&
           m <= 0x7fffffff / (localN() * cores) &&
           localK() * 2 <= 0xffffffffLL && localN() * 2 <= 0xffffffffLL;
  }
  bool admittedPLMemory() const {
    // Local N/K are 16-aligned, hence each SPM image is bank aligned.
    if (fullKAccumulation) {
      if (!validPLGeometry() || localN() > 65520 || localK() > 65520)
        return false;
      auto align = [](int64_t bytes) { return (bytes + 31) / 32 * 32; };
      return n <= INT32_MAX / 2 / k &&
             256 + align(m * localK() * 2) + align(m * localN() * 2) +
                     (bias ? align(localN() * 2) : 0) + 32 <=
                 8 * 1024 * 1024;
    }
    return validPLGeometry() && (localN() + tileN - 1) / tileN <= 65535 &&
           n <= INT32_MAX / 2 / k &&
           256 + 2 * (m * (localN() + localK()) + (bias ? localN() : 0)) <=
               8 * 1024 * 1024;
  }

public:
  bool initialSlice() const {
    return validPLGeometry() && !bias && m <= tileM && localN() == tileN &&
           localK() == 128;
  }
};

} // namespace mlir::rpu
