#include "RPUDSLSourceBuilder.h"

#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cstdlib>

namespace mlir {
namespace rpu {

std::string buildRPUDSLProgram(llvm::StringRef kernelName, llvm::StringRef args,
                               llvm::StringRef body) {
  std::string result;
  llvm::raw_string_ostream os(result);
  os << "#include \"rpu_tile.h\"\n"
     << "using namespace rpu;\n"
     << "__rprog__ void " << kernelName << "(" << args << ") {\n"
     << "    Context ctx;\n"
     << body << "\n"
     << "}\n";
  return os.str();
}

// N is the number of Triton elements, not a count of V256 vectors.
// Callers prove that every block owns whole V256s before reaching this helper.
std::string buildSplitAddBody(int64_t elements, int64_t blocks, int64_t out,
                              int64_t lhs, int64_t rhs) {
  std::string body;
  llvm::raw_string_ostream os(body);
  const int64_t perBlock = elements / blocks;
  if (blocks > 1) {
    os << "    if ((unsigned short)rpu::num_blocks<0>() != " << blocks
       << " || (unsigned short)rpu::num_blocks<1>() != 1"
       << " || (unsigned short)rpu::num_blocks<2>() != 1) return;\n";
    os << "    const int block_base = (unsigned short)rpu::bid<0>() * "
       << perBlock << ";\n";
  } else {
    os << "    constexpr int block_base = 0;\n";
  }
  constexpr int64_t maxElements = 16384;
  for (int64_t offset = 0; offset < perBlock; offset += maxElements) {
    const int64_t vectors = std::min(maxElements, perBlock - offset) / 256;
    os << "    {\n        auto frame = ctx.tile_frame();\n";
    os << llvm::formatv("        auto lhs = rpu::tile::load_contig<{0}>(arg{1} "
                        "+ block_base + {2}, &ctx);\n"
                        "        auto rhs = rpu::tile::load_contig<{0}>(arg{3} "
                        "+ block_base + {2}, &ctx);\n"
                        "        auto value = lhs + rhs;\n"
                        "        rpu::tile::store_contig<{0}>(arg{4} + "
                        "block_base + {2}, value, &ctx);\n"
                        "    }\n",
                        vectors, lhs, offset, rhs, out);
  }
  return os.str();
}

std::string buildAddBody(int64_t n, int64_t logicalN, int64_t out, int64_t lhs,
                         int64_t rhs, bool masked) {
  auto ptrExpr = [](int64_t argIndex, int64_t vecOffset) {
    if (vecOffset == 0)
      return llvm::formatv("arg{0}", argIndex).str();
    return llvm::formatv("arg{0} + {1}", argIndex, vecOffset * 16).str();
  };

  auto emitAddChunk = [&](llvm::raw_ostream &os, int64_t chunkN,
                          int64_t vecOffset, llvm::StringRef indent) {
    if (chunkN % 256 != 0) {
      os << llvm::formatv(
          "{0}rpu::TensorTileView<half,16,{1},rpu::MemScope::Local> "
          "lhs_view{{{2},1,{1},{1},1,0,0};\n"
          "{0}rpu::TensorTileView<half,16,{1},rpu::MemScope::Local> "
          "rhs_view{{{3},1,{1},{1},1,0,0};\n"
          "{0}rpu::TensorTileView<half,16,{1},rpu::MemScope::Local> "
          "out_view{{{4},1,{1},{1},1,0,0};\n"
          "{0}auto lhs = ctx.load(lhs_view);\n"
          "{0}auto rhs = ctx.load(rhs_view);\n"
          "{0}auto result = lhs + rhs;\n"
          "{0}ctx.store(out_view, result);\n",
          indent, chunkN, ptrExpr(lhs, vecOffset), ptrExpr(rhs, vecOffset),
          ptrExpr(out, vecOffset));
      return;
    }
    int64_t chunkNVec = chunkN;
    if (const char *env = std::getenv("RPU_BOARD_LOAD_CONTIG_NVEC");
        env && env[0] == '1' && env[1] == '\0') {
      chunkNVec = (chunkN + 255) / 256;
      if (chunkNVec < 1)
        chunkNVec = 1;
    }
    std::string suffix;
    if (vecOffset != 0)
      suffix = llvm::formatv("_{0}", vecOffset).str();
    os << indent << "auto lhs" << suffix << " = ctx.load_contig<" << chunkNVec
       << ">(" << ptrExpr(lhs, vecOffset) << ");\n";
    os << indent << "auto rhs" << suffix << " = ctx.load_contig<" << chunkNVec
       << ">(" << ptrExpr(rhs, vecOffset) << ");\n";
    os << indent << "auto result" << suffix << " = lhs" << suffix << " + rhs"
       << suffix << ";\n";
    os << indent << "ctx.store_contig<" << chunkNVec << ">("
       << ptrExpr(out, vecOffset) << ", result" << suffix << ");\n";
  };

  std::string body;
  llvm::raw_string_ostream os(body);
  if (masked) {
    os << llvm::formatv("    auto lhs_tensor = rpu::make_tensor<half, 2, "
                        "rpu::MemScope::Local>(arg{0}, rpu::make_shape(1, "
                        "{1}), rpu::make_stride({2}, 1));\n"
                        "    auto rhs_tensor = rpu::make_tensor<half, 2, "
                        "rpu::MemScope::Local>(arg{3}, rpu::make_shape(1, "
                        "{1}), rpu::make_stride({2}, 1));\n"
                        "    auto out_tensor = rpu::make_tensor<half, 2, "
                        "rpu::MemScope::Local>(arg{4}, rpu::make_shape(1, "
                        "{1}), rpu::make_stride({2}, 1));\n"
                        "    auto lhs = static_cast<rpu::Tile<half, 16, "
                        "{2}>>(ctx.load<half, 16, {2}>(rpu::local_tile<16, "
                        "{2}>(lhs_tensor, rpu::make_coord(0, 0))));\n"
                        "    auto rhs = static_cast<rpu::Tile<half, 16, "
                        "{2}>>(ctx.load<half, 16, {2}>(rpu::local_tile<16, "
                        "{2}>(rhs_tensor, rpu::make_coord(0, 0))));\n"
                        "    auto result = lhs + rhs;\n"
                        "    ctx.store(rpu::local_tile<16, {2}>(out_tensor, "
                        "rpu::make_coord(0, 0)), result);",
                        lhs, logicalN, n, rhs, out);
    return os.str();
  }

  // Opt-in board ABI threshold; mirror of RPUExecutableEmitter::emitAddBody.
  int64_t contigThreshold = 128;
  if (const char *env = std::getenv("RPU_BOARD_LOAD_CONTIG_NVEC");
      env && env[0] == '1' && env[1] == '\0') {
    contigThreshold = 256;
  }
  if (n <= contigThreshold) {
    emitAddChunk(os, n, 0, "    ");
    return os.str();
  }

  return buildSplitAddBody(n, 1, out, lhs, rhs);
}

std::string buildGemmBody(int64_t m, int64_t n, int64_t k, int64_t out,
                          int64_t lhs, int64_t rhs) {
  std::string body;
  llvm::raw_string_ostream os(body);
  os << "    rpu::Array<half, 2> lhs{arg" << lhs << ", " << m << ", " << k
     << "};\n"
     << "    rpu::Array<half, 2> rhs{arg" << rhs << ", " << n << ", " << k
     << "};\n"
     << "    rpu::Array<half, 2> out{arg" << out << ", " << m << ", " << n
     << "};\n"
     << "    auto acc = ctx.zeros<half, " << m << ", " << n << ">();\n"
     << "    auto a = ctx.load<half, " << m << ", " << k
     << ">(lhs, rpu::IndexList{0, 0});\n"
     << "    auto b_storage = ctx.load<half, " << n << ", " << k
     << ">(rhs, rpu::IndexList{0, 0});\n"
     << "    rpu::LayoutTile<half, " << k << ", " << n
     << ", rpu::layout::physical_b> b{b_storage.offset, b_storage.top};\n"
     << "    ctx.mma<" << m << ", " << k << ", " << n << ">(a, b, acc);\n"
     << "    ctx.store<half, " << m << ", " << n
     << ">(out, rpu::IndexList{0, 0}, acc);";
  return os.str();
}

// The reduction domain spans every V256. Keep the max and sum outside the
// per-vector frame so temporary tiles can be reclaimed between loads.
std::string buildMultiVectorSoftmaxBody(int64_t vectors, int64_t input,
                                        int64_t out) {
  return llvm::formatv(R"(    constexpr int vectors = {0};
    auto maxima = rpu::tile::load_contig<1>(arg{1}, &ctx);
    for (int v = 1; v < vectors; ++v) {{
        auto frame = ctx.tile_frame();
        auto x = rpu::tile::load_contig<1>(arg{1} + 256 * v, &ctx);
        rpu::valuExecute(maxima.ptr(), maxima.ptr(), x.ptr(), rpu::__ValuOpc::max);
    }
    auto m = ctx.reduce_max_all(maxima);
    auto sums = ctx.full<half, 1>(half(0));
    for (int v = 0; v < vectors; ++v) {{
        auto frame = ctx.tile_frame();
        auto x = rpu::tile::load_contig<1>(arg{1} + 256 * v, &ctx);
        auto e = rpu::exp(x - m);
        sums += e;
        rpu::tile::store_contig<1>(arg{2} + 256 * v, e, &ctx);
    }
    auto inv = rpu::reciprocal(ctx.reduce_sum_all(sums));
    for (int v = 0; v < vectors; ++v) {{
        auto frame = ctx.tile_frame();
        auto e = rpu::tile::load_contig<1>(arg{2} + 256 * v, &ctx);
        auto y = e * inv;
        rpu::tile::store_contig<1>(arg{2} + 256 * v, y, &ctx);
    })",
                       vectors, input, out)
      .str();
}

std::string buildSoftmaxBody(int64_t n, int64_t input, int64_t out) {
  int64_t nvec = llvm::divideCeil(n, 256);
  if (nvec > 1)
    return buildMultiVectorSoftmaxBody(nvec, input, out);
  return llvm::formatv(
             "    auto x = rpu::tile::load_contig<{0}>(arg{1}, &ctx);\n"
             "    auto m = ctx.reduce_max_all(x);\n"
             "    auto shifted = x - m;\n"
             "    auto e = rpu::exp(shifted);\n"
             "    auto s = ctx.reduce_sum_all(e);\n"
             "    auto inv_s = rpu::reciprocal(s);\n"
             "    auto y = e * inv_s;\n"
             "    rpu::tile::store_contig<{0}>(arg{2}, y, &ctx);",
             nvec, input, out)
      .str();
}

// V256 is the validated compiler load_contig unit. Small compact vectors use a
// bounded 1-row view; the inactive physical lanes are zero-filled, never read
// from SPM.
static std::string buildCompactVectorLoad(int64_t n, int64_t input) {
  if (n % 256 == 0)
    return llvm::formatv(
               "    auto x = rpu::tile::load_contig<{0}>(arg{1}, &ctx);\n",
               n / 256, input)
        .str();
  return llvm::formatv(
             "    rpu::TensorTileView<half,16,{0},rpu::MemScope::Local> "
             "input{{arg{1},1,{0},{0},1,0,0};\n"
             "    auto loaded = ctx.load(input);\n"
             "    rpu::Tile<half,{2}> x{{loaded.offset,loaded.top};\n",
             n, input, n / 16)
      .str();
}

std::string buildSqrtBody(int64_t n, int64_t input, int64_t out) {
  std::string body = buildCompactVectorLoad(n, input);
  body += "    auto y = rpu::sqrt(x);\n";
  if (n % 256 == 0)
    body += llvm::formatv("    rpu::tile::store_contig<{0}>(arg{1}, y, &ctx);",
                          n / 256, out)
                .str();
  else
    body +=
        llvm::formatv(
            "    rpu::TensorTileView<half,16,{0},rpu::MemScope::Local> "
            "output{{arg{1},1,{0},{0},1,0,0};\n"
            "    ctx.store(output, rpu::Tile<half,16,{0}>{{y.offset,y.top});",
            n, out)
            .str();
  return body;
}

std::string buildReduceSumAllBody(int64_t n, int64_t input, int64_t out) {
  return buildCompactVectorLoad(n, input) +
         llvm::formatv("    auto sum = ctx.reduce_sum_all(x);\n"
                       "    half scalar;\n"
                       "    rpu::vsfuScalar(scalar, sum.ptr(), (short)0, "
                       "rpu::__ShuffleMode::Pselr);\n"
                       "    if (threadId == 0) arg{0}[0] = scalar;",
                       out)
             .str();
}

std::string buildConvKxKBody(int64_t kernelSize, int64_t m, int64_t inChannels,
                             int64_t outChannels, int64_t inputWidth,
                             int64_t input, int64_t weight, int64_t out) {
  int64_t inputRows = (kernelSize - 1) * inputWidth + (kernelSize - 1) + m;
  int64_t weightRows = kernelSize * kernelSize * inChannels;

  std::string body;
  llvm::raw_string_ostream os(body);
  os << "    rpu::Array<half, 2> x_arr{arg" << input << ", " << inputRows
     << ", " << inChannels << "};\n"
     << "    rpu::Array<half, 2> w_arr{arg" << weight << ", " << weightRows
     << ", " << outChannels << "};\n"
     << "    rpu::Array<half, 2> out_arr{arg" << out << ", " << m << ", "
     << outChannels << "};\n"
     << "    auto acc = ctx.zeros<half, " << m << ", " << outChannels
     << ">();\n";

  for (int64_t ky = 0; ky < kernelSize; ++ky) {
    for (int64_t kx = 0; kx < kernelSize; ++kx) {
      int64_t kernelIndex = ky * kernelSize + kx;
      int64_t xRow = ky * inputWidth + kx;
      int64_t wRow = kernelIndex * inChannels;
      os << "    auto x_" << ky << "_" << kx << " = ctx.load<half, " << m
         << ", " << inChannels << ">(x_arr, rpu::IndexList{" << xRow
         << ", 0});\n"
         << "    auto w_" << ky << "_" << kx << " = ctx.load<half, "
         << inChannels << ", " << outChannels << ">(w_arr, rpu::IndexList{"
         << wRow << ", 0});\n"
         << "    ctx.mma<" << m << ", " << inChannels << ", " << outChannels
         << ">(x_" << ky << "_" << kx << ", w_" << ky << "_" << kx
         << ", acc);\n";
    }
  }
  os << "    ctx.store<half, " << m << ", " << outChannels
     << ">(out_arr, rpu::IndexList{0, 0}, acc);";
  return os.str();
}

std::string buildResNetBlockBody(int64_t m, int64_t channels, int64_t hidden,
                                 int64_t out, int64_t x, int64_t w1,
                                 int64_t w2) {
  std::string body;
  llvm::raw_string_ostream os(body);
  os << "    rpu::Array<half, 2> x_arr{arg" << x << ", " << m << ", "
     << channels << "};\n"
     << "    rpu::Array<half, 2> w1_arr{arg" << w1 << ", " << channels << ", "
     << hidden << "};\n"
     << "    rpu::Array<half, 2> w2_arr{arg" << w2 << ", " << hidden << ", "
     << channels << "};\n"
     << "    rpu::Array<half, 2> out_arr{arg" << out << ", " << m << ", "
     << channels << "};\n"
     << "    auto x = ctx.load<half, " << m << ", " << channels
     << ">(x_arr, rpu::IndexList{0, 0});\n";

  if (hidden == 32) {
    os << "    auto w1_0 = ctx.load<half, " << channels
       << ", 16>(w1_arr, rpu::IndexList{0, 0});\n"
       << "    auto conv1_0 = ctx.zeros<half, " << m << ", 16>();\n"
       << "    ctx.mma<" << m << ", " << channels
       << ", 16>(x, w1_0, conv1_0);\n"
       << "    auto zero1_0 = ctx.zeros<half, " << m << ", 16>();\n"
       << "    auto relu1_0 = rpu::max_binop(conv1_0, zero1_0);\n"
       << "    auto w1_1 = ctx.load<half, " << channels
       << ", 16>(w1_arr, rpu::IndexList{0, 16});\n"
       << "    auto conv1_1 = ctx.zeros<half, " << m << ", 16>();\n"
       << "    ctx.mma<" << m << ", " << channels
       << ", 16>(x, w1_1, conv1_1);\n"
       << "    auto zero1_1 = ctx.zeros<half, " << m << ", 16>();\n"
       << "    auto relu1_1 = rpu::max_binop(conv1_1, zero1_1);\n"
       << "    auto w2_0 = ctx.load<half, 16, " << channels
       << ">(w2_arr, rpu::IndexList{0, 0});\n"
       << "    auto conv2 = ctx.zeros<half, " << m << ", " << channels
       << ">();\n"
       << "    ctx.mma<" << m << ", 16, " << channels
       << ">(relu1_0, w2_0, conv2);\n"
       << "    auto w2_1 = ctx.load<half, 16, " << channels
       << ">(w2_arr, rpu::IndexList{16, 0});\n"
       << "    ctx.mma<" << m << ", 16, " << channels
       << ">(relu1_1, w2_1, conv2);\n"
       << "    auto residual = conv2 + x;\n"
       << "    auto zero2 = ctx.zeros<half, " << m << ", " << channels
       << ">();\n"
       << "    auto out_tile = rpu::max_binop(residual, zero2);\n"
       << "    ctx.store<half, " << m << ", " << channels
       << ">(out_arr, rpu::IndexList{0, 0}, out_tile);";
    return os.str();
  }

  os << "    auto w1 = ctx.load<half, " << channels << ", " << hidden
     << ">(w1_arr, rpu::IndexList{0, 0});\n"
     << "    auto conv1 = ctx.zeros<half, " << m << ", " << hidden << ">();\n"
     << "    ctx.mma<" << m << ", " << channels << ", " << hidden
     << ">(x, w1, conv1);\n"
     << "    auto zero1 = ctx.zeros<half, " << m << ", " << hidden << ">();\n"
     << "    auto relu1 = rpu::max_binop(conv1, zero1);\n"
     << "    auto w2 = ctx.load<half, " << hidden << ", " << channels
     << ">(w2_arr, rpu::IndexList{0, 0});\n"
     << "    auto conv2 = ctx.zeros<half, " << m << ", " << channels << ">();\n"
     << "    ctx.mma<" << m << ", " << hidden << ", " << channels
     << ">(relu1, w2, conv2);\n"
     << "    auto residual = conv2 + x;\n"
     << "    auto zero2 = ctx.zeros<half, " << m << ", " << channels << ">();\n"
     << "    auto out_tile = rpu::max_binop(residual, zero2);\n"
     << "    ctx.store<half, " << m << ", " << channels
     << ">(out_arr, rpu::IndexList{0, 0}, out_tile);";
  return os.str();
}

std::string buildResNet50BottleneckBody(int64_t kernelSize, int64_t m,
                                        int64_t channels, int64_t bottleneck,
                                        int64_t inputWidth, int64_t out,
                                        int64_t input, int64_t w1, int64_t w2,
                                        int64_t w3) {
  int64_t inputRows = (kernelSize - 1) * inputWidth + (kernelSize - 1) + m;
  int64_t w2Rows = kernelSize * kernelSize * bottleneck;

  std::string body;
  llvm::raw_string_ostream os(body);
  os << "    rpu::Array<half, 2> x_arr{arg" << input << ", " << inputRows
     << ", " << channels << "};\n"
     << "    rpu::Array<half, 2> w1_arr{arg" << w1 << ", " << channels << ", "
     << bottleneck << "};\n"
     << "    rpu::Array<half, 2> w2_arr{arg" << w2 << ", " << w2Rows << ", "
     << bottleneck << "};\n"
     << "    rpu::Array<half, 2> w3_arr{arg" << w3 << ", " << bottleneck << ", "
     << channels << "};\n"
     << "    rpu::Array<half, 2> out_arr{arg" << out << ", " << m << ", "
     << channels << "};\n"
     << "    auto x_skip = ctx.load<half, " << m << ", " << channels
     << ">(x_arr, rpu::IndexList{0, 0});\n";

  if (bottleneck == 32) {
    os << "    auto w1_0 = ctx.load<half, " << channels
       << ", 16>(w1_arr, rpu::IndexList{0, 0});\n"
       << "    auto w1_1 = ctx.load<half, " << channels
       << ", 16>(w1_arr, rpu::IndexList{0, 16});\n"
       << "    auto conv2_acc_0 = ctx.zeros<half, " << m << ", 16>();\n"
       << "    auto conv2_acc_1 = ctx.zeros<half, " << m << ", 16>();\n";

    for (int64_t ky = 0; ky < kernelSize; ++ky) {
      for (int64_t kx = 0; kx < kernelSize; ++kx) {
        int64_t kernelIndex = ky * kernelSize + kx;
        int64_t xRow = ky * inputWidth + kx;
        int64_t w2Row = kernelIndex * bottleneck;
        os << "    auto x_" << ky << "_" << kx << " = ctx.load<half, " << m
           << ", " << channels << ">(x_arr, rpu::IndexList{" << xRow
           << ", 0});\n"
           << "    auto conv1_" << ky << "_" << kx << "_0 = ctx.zeros<half, "
           << m << ", 16>();\n"
           << "    ctx.mma<" << m << ", " << channels << ", 16>(x_" << ky << "_"
           << kx << ", w1_0, conv1_" << ky << "_" << kx << "_0);\n"
           << "    auto zero1_" << ky << "_" << kx << "_0 = ctx.zeros<half, "
           << m << ", 16>();\n"
           << "    auto relu1_" << ky << "_" << kx
           << "_0 = rpu::max_binop(conv1_" << ky << "_" << kx << "_0, zero1_"
           << ky << "_" << kx << "_0);\n"
           << "    auto conv1_" << ky << "_" << kx << "_1 = ctx.zeros<half, "
           << m << ", 16>();\n"
           << "    ctx.mma<" << m << ", " << channels << ", 16>(x_" << ky << "_"
           << kx << ", w1_1, conv1_" << ky << "_" << kx << "_1);\n"
           << "    auto zero1_" << ky << "_" << kx << "_1 = ctx.zeros<half, "
           << m << ", 16>();\n"
           << "    auto relu1_" << ky << "_" << kx
           << "_1 = rpu::max_binop(conv1_" << ky << "_" << kx << "_1, zero1_"
           << ky << "_" << kx << "_1);\n"
           << "    auto w2_" << ky << "_" << kx
           << "_00 = ctx.load<half, 16, 16>(w2_arr, rpu::IndexList{" << w2Row
           << ", 0});\n"
           << "    ctx.mma<" << m << ", 16, 16>(relu1_" << ky << "_" << kx
           << "_0, w2_" << ky << "_" << kx << "_00, conv2_acc_0);\n"
           << "    auto w2_" << ky << "_" << kx
           << "_10 = ctx.load<half, 16, 16>(w2_arr, rpu::IndexList{"
           << (w2Row + 16) << ", 0});\n"
           << "    ctx.mma<" << m << ", 16, 16>(relu1_" << ky << "_" << kx
           << "_1, w2_" << ky << "_" << kx << "_10, conv2_acc_0);\n"
           << "    auto w2_" << ky << "_" << kx
           << "_01 = ctx.load<half, 16, 16>(w2_arr, rpu::IndexList{" << w2Row
           << ", 16});\n"
           << "    ctx.mma<" << m << ", 16, 16>(relu1_" << ky << "_" << kx
           << "_0, w2_" << ky << "_" << kx << "_01, conv2_acc_1);\n"
           << "    auto w2_" << ky << "_" << kx
           << "_11 = ctx.load<half, 16, 16>(w2_arr, rpu::IndexList{"
           << (w2Row + 16) << ", 16});\n"
           << "    ctx.mma<" << m << ", 16, 16>(relu1_" << ky << "_" << kx
           << "_1, w2_" << ky << "_" << kx << "_11, conv2_acc_1);\n";
      }
    }

    os << "    auto zero2_0 = ctx.zeros<half, " << m << ", 16>();\n"
       << "    auto relu2_0 = rpu::max_binop(conv2_acc_0, zero2_0);\n"
       << "    auto zero2_1 = ctx.zeros<half, " << m << ", 16>();\n"
       << "    auto relu2_1 = rpu::max_binop(conv2_acc_1, zero2_1);\n"
       << "    auto w3_0 = ctx.load<half, 16, " << channels
       << ">(w3_arr, rpu::IndexList{0, 0});\n"
       << "    auto conv3 = ctx.zeros<half, " << m << ", " << channels
       << ">();\n"
       << "    ctx.mma<" << m << ", 16, " << channels
       << ">(relu2_0, w3_0, conv3);\n"
       << "    auto w3_1 = ctx.load<half, 16, " << channels
       << ">(w3_arr, rpu::IndexList{16, 0});\n"
       << "    ctx.mma<" << m << ", 16, " << channels
       << ">(relu2_1, w3_1, conv3);\n"
       << "    auto residual = conv3 + x_skip;\n"
       << "    auto zero3 = ctx.zeros<half, " << m << ", " << channels
       << ">();\n"
       << "    auto out_tile = rpu::max_binop(residual, zero3);\n"
       << "    ctx.store<half, " << m << ", " << channels
       << ">(out_arr, rpu::IndexList{0, 0}, out_tile);";
    return os.str();
  }

  os << "    auto w1 = ctx.load<half, " << channels << ", " << bottleneck
     << ">(w1_arr, rpu::IndexList{0, 0});\n"
     << "    auto conv2_acc = ctx.zeros<half, " << m << ", " << bottleneck
     << ">();\n";

  for (int64_t ky = 0; ky < kernelSize; ++ky) {
    for (int64_t kx = 0; kx < kernelSize; ++kx) {
      int64_t kernelIndex = ky * kernelSize + kx;
      int64_t xRow = ky * inputWidth + kx;
      int64_t w2Row = kernelIndex * bottleneck;
      os << "    auto x_" << ky << "_" << kx << " = ctx.load<half, " << m
         << ", " << channels << ">(x_arr, rpu::IndexList{" << xRow << ", 0});\n"
         << "    auto conv1_" << ky << "_" << kx << " = ctx.zeros<half, " << m
         << ", " << bottleneck << ">();\n"
         << "    ctx.mma<" << m << ", " << channels << ", " << bottleneck
         << ">(x_" << ky << "_" << kx << ", w1, conv1_" << ky << "_" << kx
         << ");\n"
         << "    auto zero1_" << ky << "_" << kx << " = ctx.zeros<half, " << m
         << ", " << bottleneck << ">();\n"
         << "    auto relu1_" << ky << "_" << kx << " = rpu::max_binop(conv1_"
         << ky << "_" << kx << ", zero1_" << ky << "_" << kx << ");\n"
         << "    auto w2_" << ky << "_" << kx << " = ctx.load<half, "
         << bottleneck << ", " << bottleneck << ">(w2_arr, rpu::IndexList{"
         << w2Row << ", 0});\n"
         << "    ctx.mma<" << m << ", " << bottleneck << ", " << bottleneck
         << ">(relu1_" << ky << "_" << kx << ", w2_" << ky << "_" << kx
         << ", conv2_acc);\n";
    }
  }

  os << "    auto zero2 = ctx.zeros<half, " << m << ", " << bottleneck
     << ">();\n"
     << "    auto relu2 = rpu::max_binop(conv2_acc, zero2);\n"
     << "    auto w3 = ctx.load<half, " << bottleneck << ", " << channels
     << ">(w3_arr, rpu::IndexList{0, 0});\n"
     << "    auto conv3 = ctx.zeros<half, " << m << ", " << channels << ">();\n"
     << "    ctx.mma<" << m << ", " << bottleneck << ", " << channels
     << ">(relu2, w3, conv3);\n"
     << "    auto residual = conv3 + x_skip;\n"
     << "    auto zero3 = ctx.zeros<half, " << m << ", " << channels << ">();\n"
     << "    auto out_tile = rpu::max_binop(residual, zero3);\n"
     << "    ctx.store<half, " << m << ", " << channels
     << ">(out_arr, rpu::IndexList{0, 0}, out_tile);";
  return os.str();
}

} // namespace rpu
} // namespace mlir
