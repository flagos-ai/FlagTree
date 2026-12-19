#ifdef __ILUVATAR_TLE__

#include "IR/Dialect.h"
#include "Transforms/Passes.h"
#include "ir.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Import.h"
#include "passes.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#ifdef __FLAGTREE_COMMON_IR__
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#endif
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace py = pybind11;
namespace ttg = mlir::triton::gpu;
namespace iluvatar_tle = mlir::triton::iluvatar_tle;
#ifdef __FLAGTREE_COMMON_IR__
namespace tile = mlir::triton::tile;
#endif

// Defined in triton_iluvatar_tle_raw.cc.
extern std::vector<int64_t>
computeAliasOperandIndices(TritonOpBuilder &self, std::string_view text,
                           const std::vector<mlir::Value> &args,
                           std::string_view funcName);

extern iluvatar_tle::DSLRegionOp
createTLERawRegionByLLVMFunc(TritonOpBuilder &self, std::string_view text,
                             std::string_view regionDialect,
                             std::string_view argDialect,
                             const std::vector<mlir::Value> &args,
                             const std::vector<int64_t> &aliasOperandIndices,
                             std::string_view hint, std::string_view funcName);

extern iluvatar_tle::DSLRegionOp createTLERawRegionDeferred(
    TritonOpBuilder &self, std::string_view regionDialect,
    std::string_view argDialect, const std::vector<mlir::Value> &args,
    const std::vector<int64_t> &aliasOperandIndices, std::string_view hint,
    std::string_view dsl_file_name, std::string_view extern_func_name,
    std::optional<std::map<std::string, std::string>> compile_options,
    std::optional<std::vector<std::string>> arg_info_list);

namespace {

void checkCtaRank(llvm::ArrayRef<unsigned> order,
                  llvm::ArrayRef<unsigned> ctasPerCGA,
                  llvm::ArrayRef<unsigned> ctaSplitNum,
                  llvm::ArrayRef<unsigned> ctaOrder) {
  if (order.size() != ctasPerCGA.size() || order.size() != ctaSplitNum.size() ||
      order.size() != ctaOrder.size())
    throw py::value_error("shared layout rank mismatch in CTA parameters");
}

mlir::Attribute getSharedMemorySpace(mlir::MLIRContext *context,
                                     const std::string &storage) {
  if (storage == "smem" || storage == "share_memory" ||
      storage == "shared_memory")
    return ttg::SharedMemorySpaceAttr::get(context);
  if (storage == "tmem" || storage == "tensor_memory")
    throw py::value_error("iluvatar TLE alloc does not support tmem storage");
  throw py::value_error("iluvatar TLE alloc only supports smem storage");
}

#ifdef __FLAGTREE_COMMON_IR__
std::string attrToLowerString(mlir::Attribute attr) {
  if (!attr)
    return "";
  std::string text;
  llvm::raw_string_ostream os(text);
  attr.print(os);
  os.flush();
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return text;
}

tile::MemorySpace attrToCommonIRMemorySpace(mlir::Attribute attr) {
  auto text = attrToLowerString(attr);
  if (text.find("register") != std::string::npos)
    return tile::MemorySpace::Register;
  if (text.find("shared") != std::string::npos ||
      text.find("smem") != std::string::npos)
    return tile::MemorySpace::Shared;
  if (text.find("global") != std::string::npos)
    return tile::MemorySpace::Global;
  if (text.find("local") != std::string::npos)
    return tile::MemorySpace::Local;
  return tile::MemorySpace::Shared;
}
#endif

} // namespace

void init_triton_iluvatar_tle_ir(py::module m) {
  (void)m;

  auto *builderClsPtr = ir::getBuilderClass();
  if (!builderClsPtr)
    throw std::runtime_error("triton IR builder class is not initialized");

  auto &builderCls = *builderClsPtr;
  builderCls
      .def("get_blocked_encoding",
           [](TritonOpBuilder &self, std::vector<unsigned> &sizePerThread,
              std::vector<unsigned> &threadsPerWarp,
              std::vector<unsigned> &warpsPerCta, std::vector<unsigned> &order,
              std::vector<std::vector<int32_t>> &cgaBases) -> mlir::Attribute {
             auto *ctx = self.getContext();
             if (!cgaBases.empty())
               throw py::value_error(
                   "Iluvatar set_layout requires num_ctas = 1 "
                   "and an empty cga_layout");
             auto ctaLayout =
                 ttg::CTAEncodingAttr::getDefault(ctx, order.size());
             auto encoding = ttg::BlockedEncodingAttr::getChecked(
                 [&]() { return mlir::emitError(self.getLastLoc()); }, ctx,
                 llvm::ArrayRef<unsigned>(sizePerThread),
                 llvm::ArrayRef<unsigned>(threadsPerWarp),
                 llvm::ArrayRef<unsigned>(warpsPerCta),
                 llvm::ArrayRef<unsigned>(order), ctaLayout,
                 /*smeMask=*/false, llvm::ArrayRef<unsigned>{},
                 /*loadType=*/0u);
             if (!encoding)
               throw py::value_error("invalid Iluvatar BlockEncoding");
             return encoding;
           })
      .def("get_sliced_encoding",
           [](TritonOpBuilder &self, unsigned dim,
              mlir::Attribute parent) -> mlir::Attribute {
             auto distributed =
                 llvm::dyn_cast<ttg::DistributedEncodingTrait>(parent);
             if (!distributed)
               throw py::value_error(
                   "SlicedEncoding requires a distributed parent");
             auto encoding = ttg::SliceEncodingAttr::getChecked(
                 [&]() { return mlir::emitError(self.getLastLoc()); },
                 self.getContext(), dim, distributed);
             if (!encoding)
               throw py::value_error("invalid Iluvatar SlicedEncoding");
             return encoding;
           })
      .def("get_mma_layout",
           [](TritonOpBuilder &, std::vector<unsigned>, std::vector<unsigned>,
              std::vector<std::vector<int32_t>>,
              std::vector<unsigned>) -> mlir::Attribute {
             throw py::value_error(
                 "Iluvatar gpu.set_layout only supports "
                 "BlockEncoding and SlicedEncoding of BlockEncoding");
           })
      .def("get_dot_operand_layout",
           [](TritonOpBuilder &, unsigned, mlir::Attribute,
              unsigned) -> mlir::Attribute {
             throw py::value_error(
                 "Iluvatar gpu.set_layout only supports "
                 "BlockEncoding and SlicedEncoding of BlockEncoding");
           })
      .def("ensure_ttg_layout_attrs",
           [](TritonOpBuilder &self, int numWarps, int threadsPerWarp,
              int numCtas) {
             auto *block = self.getBuilder().getInsertionBlock();
             if (!block)
               throw py::value_error("cannot set ttg layout attributes without "
                                     "an insertion block");
             auto *op = block->getParentOp();
             while (op && !llvm::isa<mlir::ModuleOp>(op))
               op = op->getParentOp();
             auto module = llvm::dyn_cast_or_null<mlir::ModuleOp>(op);
             if (!module)
               throw py::value_error(
                   "cannot find parent module for ttg layout attributes");
             auto &builder = self.getBuilder();
             module->setAttr("ttg.num-warps",
                             builder.getI32IntegerAttr(numWarps));
             module->setAttr("ttg.threads-per-warp",
                             builder.getI32IntegerAttr(threadsPerWarp));
             module->setAttr("ttg.num-ctas",
                             builder.getI32IntegerAttr(numCtas));
           })
      .def("create_tle_gpu_set_layout",
           [](TritonOpBuilder &self, mlir::Value value,
              mlir::Attribute targetEncoding) -> mlir::Value {
             return self.create<iluvatar_tle::SetLayoutOp>(
                 value.getType(), value, targetEncoding);
           })
      .def(
          "make_swizzled_shared_encoding_attr",
          [](TritonOpBuilder &self, unsigned vectorSize, unsigned perPhase,
             unsigned maxPhase, std::vector<unsigned> order,
             std::vector<unsigned> CTAsPerCGA,
             std::vector<unsigned> CTASplitNum, std::vector<unsigned> CTAOrder,
             bool useTcu) -> mlir::Attribute {
            checkCtaRank(order, CTAsPerCGA, CTASplitNum, CTAOrder);
            auto *context = self.getBuilder().getContext();
            auto ctaLayout = ttg::CTAEncodingAttr::fromSplitParams(
                context, CTAsPerCGA, CTASplitNum, CTAOrder);
            return ttg::SwizzledSharedEncodingAttr::get(
                context, vectorSize, perPhase, maxPhase, order, ctaLayout,
                useTcu);
          },
          py::arg("vectorSize"), py::arg("perPhase"), py::arg("maxPhase"),
          py::arg("order"), py::arg("CTAsPerCGA"), py::arg("CTASplitNum"),
          py::arg("CTAOrder"), py::arg("use_tcu") = false)
      .def("make_nv_mma_shared_encoding_attr",
           [](TritonOpBuilder &, std::vector<int64_t>, std::vector<unsigned>,
              mlir::Type &, std::vector<unsigned>, std::vector<unsigned>,
              std::vector<unsigned>, bool, bool) -> mlir::Attribute {
             throw py::value_error("iluvatar TLE alloc does not support "
                                   "nv_mma_shared_layout=True");
           })
      .def("make_tensor_memory_encoding_attr",
           [](TritonOpBuilder &, unsigned, unsigned, unsigned, unsigned,
              unsigned, bool) -> mlir::Attribute {
             throw py::value_error(
                 "iluvatar TLE alloc does not support tmem storage");
           })
      .def("create_local_alloc",
           [](TritonOpBuilder &self, std::vector<int64_t> shape,
              mlir::Type &elementType,
              mlir::Attribute &encoding) -> mlir::Value {
             auto *context = self.getBuilder().getContext();
             auto memorySpace = ttg::SharedMemorySpaceAttr::get(context);
             auto memDesc = ttg::MemDescType::get(shape, elementType, encoding,
                                                  memorySpace,
                                                  /*mutableMemory=*/true);
             return self.create<ttg::LocalAllocOp>(memDesc);
           })
      .def("create_local_alloc",
           [](TritonOpBuilder &self, mlir::Type resultTy,
              mlir::Value value) -> mlir::Value {
             return self.create<ttg::LocalAllocOp>(resultTy, value);
           })
#ifdef __FLAGTREE_COMMON_IR__
      .def("tile_get_string_attr",
           [](TritonOpBuilder &self,
              const std::string &name) -> mlir::Attribute {
             return self.getBuilder().getStringAttr(name);
           })
      .def("tile_get_buffer_type",
           [](TritonOpBuilder &self, std::vector<int64_t> &shape,
              mlir::Type &elementType,
              const mlir::Attribute &memorySpace) -> mlir::Type {
             auto memSpace = attrToCommonIRMemorySpace(memorySpace);
             return tile::BufType::get(self.getBuilder().getContext(), shape,
                                       elementType, memSpace);
           })
      .def("create_tile_alloc",
           [](TritonOpBuilder &self, mlir::Type tileBufType,
              mlir::Attribute targetLayout) -> mlir::Value {
             auto bufType = mlir::cast<tile::BufType>(tileBufType);
             auto op = self.create<tile::AllocOp>(
                 tileBufType, bufType.getMemorySpace(),
                 /*shape=*/mlir::ArrayAttr(), /*dtype=*/mlir::TypeAttr(),
                 /*policy=*/tile::PolicyAttr(),
                 /*layout=*/
                 tile::LayoutAttr::get(self.getBuilder().getContext(),
                                       tile::Layout::ND),
                 /*lifetime=*/tile::LifetimeAttr(),
                 /*comment=*/mlir::StringAttr());
             op->setAttr("tle.gpu_layout", targetLayout);
             return op.getResult();
           })
      .def("create_tile_copy",
           [](TritonOpBuilder &self, mlir::Value &src, mlir::Value &dst,
              bool interNoAlias, bool isAsync) -> void {
             auto op = self.create<tile::CopyOp>(
                 src, dst, /*engine=*/tile::EngineAttr(),
                 /*src_layout=*/
                 tile::LayoutAttr::get(self.getBuilder().getContext(),
                                       tile::Layout::ND),
                 /*dst_nz_layout=*/tile::NZLayoutAttr(),
                 /*transpose=*/mlir::UnitAttr(),
                 /*comment=*/mlir::StringAttr());
             if (interNoAlias)
               op->setAttr("inter_no_alias",
                           self.getBuilder().getBoolAttr(true));
             if (isAsync)
               op->setAttr("tle.async", self.getBuilder().getUnitAttr());
           })
      .def("create_masked_tile_copy",
           [](TritonOpBuilder &self, mlir::Value src, mlir::Value dst,
              mlir::Value mask, mlir::Value other) {
             llvm::SmallVector<mlir::Value, 2> predication{mask};
             if (other)
               predication.push_back(other);
             self.create<tile::CopyOp>(
                 src, dst, predication, tile::EngineAttr(),
                 tile::LayoutAttr::get(self.getBuilder().getContext(),
                                       tile::Layout::ND),
                 tile::NZLayoutAttr(), mlir::UnitAttr(), mlir::StringAttr());
           })
      .def("create_tile_get_memdesc",
           [](TritonOpBuilder &self, mlir::Type resultTy,
              mlir::Value source) -> mlir::Value {
             return self
                 .create<mlir::UnrealizedConversionCastOp>(
                     mlir::TypeRange{resultTy}, mlir::ValueRange{source})
                 .getResult(0);
           })
      .def("create_tile_buffer_from_memdesc",
           [](TritonOpBuilder &self, mlir::Type resultTy,
              mlir::Value source) -> mlir::Value {
             return self
                 .create<mlir::UnrealizedConversionCastOp>(
                     mlir::TypeRange{resultTy}, mlir::ValueRange{source})
                 .getResult(0);
           })
      .def("create_tile_subview",
           [](TritonOpBuilder &self, mlir::Value source,
              std::vector<mlir::Value> &offsets,
              const std::vector<int64_t> &sizes,
              const std::vector<int64_t> &strides,
              mlir::Attribute targetLayout) -> mlir::Value {
             llvm::SmallVector<mlir::Value> indexOffsets;
             auto &builder = self.getBuilder();
             auto indexType = builder.getIndexType();
             for (mlir::Value offset : offsets) {
               if (offset.getType() != indexType)
                 offset =
                     self.create<mlir::arith::IndexCastOp>(indexType, offset);
               indexOffsets.push_back(offset);
             }
             auto srcBuf = mlir::cast<tile::BufType>(source.getType());
             auto resTy = tile::BufType::get(builder.getContext(), sizes,
                                             srcBuf.getElementType(),
                                             srcBuf.getMemorySpace());
             auto op = self.create<tile::SubViewOp>(
                 resTy, source, indexOffsets, builder.getI64ArrayAttr(sizes),
                 builder.getI64ArrayAttr(strides));
             op->setAttr("tle.gpu_layout", targetLayout);
             return op.getResult();
           })
      .def("create_tile_to_tensor",
           [](TritonOpBuilder &self, mlir::Value &src,
              bool /*writable*/) -> mlir::Value {
             auto srcBuf = mlir::cast<tile::BufType>(src.getType());
             auto resTy = mlir::RankedTensorType::get(srcBuf.getShape(),
                                                      srcBuf.getElementType());
             return self.create<tile::ToTensorOp>(resTy, src).getResult();
           })
      .def("create_tile_store_tensor",
           [](TritonOpBuilder &self, mlir::Value &src, mlir::Value &dst)
               -> void { self.create<tile::StoreTensorOp>(src, dst); })
      .def("create_tile_gm_offset",
           [](TritonOpBuilder &self, mlir::Value &base,
              std::vector<mlir::Value> &indices,
              std::vector<mlir::Value> &strides) -> mlir::Value {
             llvm::SmallVector<mlir::Value> indexValues;
             llvm::SmallVector<mlir::Value> strideValues;
             auto &builder = self.getBuilder();
             auto indexType = builder.getIndexType();
             for (mlir::Value index : indices) {
               if (index.getType() != indexType)
                 index =
                     self.create<mlir::arith::IndexCastOp>(indexType, index);
               indexValues.push_back(index);
             }
             for (mlir::Value stride : strides) {
               if (stride.getType() != indexType)
                 stride =
                     self.create<mlir::arith::IndexCastOp>(indexType, stride);
               strideValues.push_back(stride);
             }
             return self
                 .create<tile::GmOffsetOp>(base.getType(), base, indexValues,
                                           strideValues)
                 .getResult();
           })
#endif
      .def("create_tma_copy",
           [](TritonOpBuilder &, mlir::Value, mlir::Value,
              std::vector<mlir::Value>) -> void {
             throw std::runtime_error("tle.gpu.copy with tensor_descriptor is "
                                      "not supported on Iluvatar TLE");
           })
      .def("create_extract_tile",
           [](TritonOpBuilder &self, mlir::Value &input, mlir::Value &index,
              std::vector<int64_t> &tileShape) -> mlir::Value {
             auto op = self.create<iluvatar_tle::ExtractTileOp>(input, index,
                                                                tileShape);
             return op.getResult();
           })
      .def("create_insert_tile",
           [](TritonOpBuilder &self, mlir::Value &input, mlir::Value &tile,
              mlir::Value &index) -> mlir::Value {
             auto op =
                 self.create<iluvatar_tle::InsertTileOp>(input, tile, index);
             return op.getResult();
           })
      .def("create_warp_return",
           [](TritonOpBuilder &self) -> mlir::Operation * {
             return self.create<ttg::WarpReturnOp>();
           })
      .def("create_warp_yield",
           [](TritonOpBuilder &self,
              std::vector<mlir::Value> values) -> mlir::Operation * {
             return self.create<ttg::WarpYieldOp>(values);
           })
      .def("create_warp_specialize_partitions",
           [](TritonOpBuilder &self, int numPartitions) -> mlir::Operation * {
             return self.create<ttg::WarpSpecializePartitionsOp>(numPartitions);
           })
      .def("create_warp_specialize",
           [](TritonOpBuilder &self, std::vector<mlir::Type> resultTypes,
              std::vector<mlir::Value> explicitCaptures,
              std::vector<int> partitionNumWarps) {
             return self.create<ttg::WarpSpecializeOp>(
                 resultTypes, explicitCaptures, partitionNumWarps);
           })
      .def("create_local_pointers",
           [](TritonOpBuilder &self, mlir::Type resultTy, mlir::Value memDesc,
              py::args args) -> mlir::OpState {
             llvm::SmallVector<mlir::Value> indices;
             indices.reserve(args.size());
             for (const auto &arg : args)
               indices.push_back(py::cast<mlir::Value>(arg));
             return self.create<iluvatar_tle::LocalPointersOp>(
                 resultTy, memDesc, indices);
           })
      .def(
          "create_remote_pointers",
          [](TritonOpBuilder &self, mlir::Type resultTy,
             std::optional<mlir::Value> &src, mlir::Value shardId,
             const std::string &space,
             std::optional<mlir::Value> &offset) -> mlir::OpState {
            auto &builder = self.getBuilder();
            static const std::unordered_set<std::string> valid = {
                "cluster", "device", "node"};
            if (valid.find(space) == valid.end()) {
              throw std::invalid_argument(
                  "Invalid space: " + space +
                  ". Expected one of: cluster, device, node.");
            }
            auto space_attr = builder.getStringAttr(space);

            return self.create<iluvatar_tle::RemotePointersOp>(
                resultTy, src.value_or(mlir::Value()), shardId, space_attr,
                offset.value_or(mlir::Value()));
          },
          py::arg("resultTy"), py::arg("src") = py::none(), py::arg("shardId"),
          py::arg("space"), py::arg("offset") = py::none())
      .def("create_memdesc_index",
           [](TritonOpBuilder &self, mlir::Type resultType, mlir::Value src,
              mlir::Value index) -> mlir::Value {
             return self.create<ttg::MemDescIndexOp>(resultType, src, index);
           })
      .def("create_memdesc_alias",
           [](TritonOpBuilder &self, mlir::Type resultType, mlir::Value src,
              int64_t offsetBytes) -> mlir::Value {
             return self.create<iluvatar_tle::MemDescAliasOp>(
                 resultType, src,
                 self.getBuilder().getI64IntegerAttr(offsetBytes));
           })
      .def("create_exclusive_cumsum",
           [](TritonOpBuilder &self, mlir::Type exclusiveTy, mlir::Type totalTy,
              mlir::Value src, int axis, bool reverse) -> mlir::OpState {
             auto &builder = self.getBuilder();
             return self.create<iluvatar_tle::ExclusiveCumsumOp>(
                 mlir::TypeRange{exclusiveTy, totalTy}, src,
                 builder.getI32IntegerAttr(axis), builder.getBoolAttr(reverse));
           })
      .def("get_device_id",
           [](TritonOpBuilder &self, mlir::Type resultTy,
              std::optional<mlir::Value> src) -> mlir::Value {
             return self.create<iluvatar_tle::GetDeviceIdOp>(
                 resultTy, src.value_or(mlir::Value()));
           })
      .def("get_n_pes",
           [](TritonOpBuilder &self, mlir::Type resultTy,
              mlir::Value src) -> mlir::Value {
             return self.create<iluvatar_tle::GetNumPesOp>(resultTy, src);
           })
      .def("create_distributed_barrier",
           [](TritonOpBuilder &self) -> void {
             self.create<iluvatar_tle::DistributedBarrierOp>(
                 mlir::Value(), mlir::StringAttr(), mlir::StringAttr(),
                 iluvatar_tle::MemoryOrderAttr(), mlir::StringAttr(),
                 mlir::IntegerAttr(), mlir::IntegerAttr(),
                 iluvatar_tle::SyncScopeAttr(), mlir::IntegerAttr(),
                 mlir::DenseI32ArrayAttr(), mlir::DenseI32ArrayAttr(),
                 mlir::DenseI32ArrayAttr());
           })
      .def(
          "create_distributed_barrier",
          [](TritonOpBuilder &self, std::optional<mlir::Value> src,
             size_t barrier_index = 0, const std::string &space = "device",
             const std::string &group_kind = "block",
             iluvatar_tle::MemoryOrder order =
                 iluvatar_tle::MemoryOrder::ACQ_REL,
             const std::string &barrier_kind = "sync", size_t context_id = 0,
             iluvatar_tle::SyncScope memory_scope =
                 iluvatar_tle::SyncScope::SYSTEM) -> void {
            auto &builder = self.getBuilder();
            auto getOptStrAttr = [&](const std::string &s) -> mlir::StringAttr {
              return s.empty() ? mlir::StringAttr() : builder.getStringAttr(s);
            };
            auto spaceAttr = getOptStrAttr(space);
            auto kindAttr = getOptStrAttr(group_kind);
            auto orderAttr =
                builder.getAttr<iluvatar_tle::MemoryOrderAttr>(order);
            auto barrierTypeAttr = getOptStrAttr(barrier_kind);
            auto memoryScopeAttr =
                builder.getAttr<iluvatar_tle::SyncScopeAttr>(memory_scope);
            auto barrierIndexAttr =
                builder.getI32IntegerAttr(static_cast<int32_t>(barrier_index));
            auto contextIdAttr =
                builder.getI32IntegerAttr(static_cast<int32_t>(context_id));

            self.create<iluvatar_tle::DistributedBarrierOp>(
                src.value_or(mlir::Value()), spaceAttr, barrierTypeAttr,
                orderAttr, kindAttr, barrierIndexAttr, contextIdAttr,
                memoryScopeAttr, mlir::IntegerAttr(), mlir::DenseI32ArrayAttr(),
                mlir::DenseI32ArrayAttr(), mlir::DenseI32ArrayAttr());
          },
          py::arg("src") = py::none(), py::arg("barrier_index"),
          py::arg("space"), py::arg("group_kind"), py::arg("order"),
          py::arg("barrier_kind"), py::arg("context_id") = 0,
          py::arg("memory_scope") = "system")
      .def(
          "create_distributed_barrier",
          [](TritonOpBuilder &self, const std::string &groupKind,
             const std::vector<int32_t> &groupShape,
             const std::vector<int32_t> &groupAxes,
             const std::vector<int32_t> &groupMask) -> void {
            auto &builder = self.getBuilder();
            auto *ctx = builder.getContext();
            mlir::StringAttr kindAttr;
            mlir::IntegerAttr rankAttr;
            mlir::DenseI32ArrayAttr shapeAttr;
            mlir::DenseI32ArrayAttr axesAttr;
            mlir::DenseI32ArrayAttr maskAttr;

            if (!groupKind.empty()) {
              kindAttr = builder.getStringAttr(groupKind);
            }
            // Only materialize subgroup metadata when provided.
            // This allows kind-only barriers (e.g. group_kind="grid").
            if (!groupShape.empty() || !groupAxes.empty() ||
                !groupMask.empty()) {
              rankAttr = builder.getI32IntegerAttr(
                  static_cast<int32_t>(groupShape.size()));
              if (!groupShape.empty()) {
                shapeAttr = mlir::DenseI32ArrayAttr::get(ctx, groupShape);
              }
              if (!groupAxes.empty()) {
                axesAttr = mlir::DenseI32ArrayAttr::get(ctx, groupAxes);
              }
              if (!groupMask.empty()) {
                maskAttr = mlir::DenseI32ArrayAttr::get(ctx, groupMask);
              }
            }

            self.create<iluvatar_tle::DistributedBarrierOp>(
                mlir::Value(), mlir::StringAttr(), mlir::StringAttr(),
                iluvatar_tle::MemoryOrderAttr(), kindAttr, mlir::IntegerAttr(),
                mlir::IntegerAttr(), iluvatar_tle::SyncScopeAttr(), rankAttr,
                shapeAttr, axesAttr, maskAttr);
          },
          py::arg("group_kind"), py::arg("group_shape"), py::arg("group_axes"),
          py::arg("group_mask"))
      .def("create_pipe_create",
           [](TritonOpBuilder &self, std::vector<mlir::Value> fields,
              int32_t capacity, const std::string &scope,
              const std::string &pipeName, std::vector<std::string> fieldNames,
              std::vector<std::string> readerNames, bool oneShot) -> void {
             auto &builder = self.getBuilder();
             llvm::SmallVector<mlir::Attribute> fieldNameAttrs;
             fieldNameAttrs.reserve(fieldNames.size());
             for (llvm::StringRef name : fieldNames)
               fieldNameAttrs.push_back(builder.getStringAttr(name));
             llvm::SmallVector<mlir::Attribute> readerNameAttrs;
             readerNameAttrs.reserve(readerNames.size());
             for (llvm::StringRef name : readerNames)
               readerNameAttrs.push_back(builder.getStringAttr(name));
             mlir::StringAttr pipeNameAttr;
             if (!pipeName.empty())
               pipeNameAttr = builder.getStringAttr(pipeName);
             mlir::ArrayAttr readerNamesAttr;
             if (!readerNameAttrs.empty())
               readerNamesAttr = builder.getArrayAttr(readerNameAttrs);
             mlir::BoolAttr oneShotAttr;
             if (oneShot)
               oneShotAttr = builder.getBoolAttr(true);
             self.create<iluvatar_tle::PipeCreateOp>(
                 fields, builder.getI32IntegerAttr(capacity),
                 builder.getStringAttr(scope), pipeNameAttr,
                 builder.getArrayAttr(fieldNameAttrs), readerNamesAttr,
                 oneShotAttr);
           })
      .def("create_pipe_writer_acquire",
           [](TritonOpBuilder &self, std::vector<mlir::Value> fields,
              mlir::Value stage, mlir::Value phase, int32_t capacity,
              const std::string &scope, const std::string &pipeName,
              std::vector<std::string> fieldNames) -> void {
             auto &builder = self.getBuilder();
             llvm::SmallVector<mlir::Attribute> fieldNameAttrs;
             fieldNameAttrs.reserve(fieldNames.size());
             for (llvm::StringRef name : fieldNames)
               fieldNameAttrs.push_back(builder.getStringAttr(name));
             mlir::StringAttr pipeNameAttr;
             if (!pipeName.empty())
               pipeNameAttr = builder.getStringAttr(pipeName);
             self.create<iluvatar_tle::PipeWriterAcquireOp>(
                 fields, stage, phase, builder.getI32IntegerAttr(capacity),
                 builder.getStringAttr(scope), pipeNameAttr,
                 builder.getArrayAttr(fieldNameAttrs));
           })
      .def("create_pipe_writer_commit",
           [](TritonOpBuilder &self, std::vector<mlir::Value> fields,
              mlir::Value stage, int32_t capacity, const std::string &scope,
              const std::string &pipeName,
              std::vector<std::string> fieldNames) -> void {
             auto &builder = self.getBuilder();
             llvm::SmallVector<mlir::Attribute> fieldNameAttrs;
             fieldNameAttrs.reserve(fieldNames.size());
             for (llvm::StringRef name : fieldNames)
               fieldNameAttrs.push_back(builder.getStringAttr(name));
             mlir::StringAttr pipeNameAttr;
             if (!pipeName.empty())
               pipeNameAttr = builder.getStringAttr(pipeName);
             self.create<iluvatar_tle::PipeWriterCommitOp>(
                 fields, stage, builder.getI32IntegerAttr(capacity),
                 builder.getStringAttr(scope), pipeNameAttr,
                 builder.getArrayAttr(fieldNameAttrs));
           })
      .def("create_pipe_writer_close",
           [](TritonOpBuilder &self, std::vector<mlir::Value> fields,
              mlir::Value stage, mlir::Value phase, int32_t capacity,
              const std::string &scope, const std::string &pipeName,
              std::vector<std::string> fieldNames) -> void {
             auto &builder = self.getBuilder();
             llvm::SmallVector<mlir::Attribute> fieldNameAttrs;
             fieldNameAttrs.reserve(fieldNames.size());
             for (llvm::StringRef name : fieldNames)
               fieldNameAttrs.push_back(builder.getStringAttr(name));
             mlir::StringAttr pipeNameAttr;
             if (!pipeName.empty())
               pipeNameAttr = builder.getStringAttr(pipeName);
             self.create<iluvatar_tle::PipeWriterCloseOp>(
                 fields, stage, phase, builder.getI32IntegerAttr(capacity),
                 builder.getStringAttr(scope), pipeNameAttr,
                 builder.getArrayAttr(fieldNameAttrs));
           })
      .def("create_pipe_reader_wait",
           [](TritonOpBuilder &self, std::vector<mlir::Value> fields,
              mlir::Value stage, mlir::Value phase, int32_t capacity,
              const std::string &scope, const std::string &pipeName,
              std::vector<std::string> fieldNames,
              const std::string &readerName,
              std::vector<std::string>) -> mlir::Value {
             auto &builder = self.getBuilder();
             llvm::SmallVector<mlir::Attribute> fieldNameAttrs;
             fieldNameAttrs.reserve(fieldNames.size());
             for (llvm::StringRef name : fieldNames)
               fieldNameAttrs.push_back(builder.getStringAttr(name));
             mlir::StringAttr pipeNameAttr;
             if (!pipeName.empty())
               pipeNameAttr = builder.getStringAttr(pipeName);
             mlir::StringAttr readerNameAttr;
             if (!readerName.empty())
               readerNameAttr = builder.getStringAttr(readerName);
             return self.create<iluvatar_tle::PipeReaderWaitOp>(
                 builder.getI1Type(), fields, stage, phase,
                 builder.getI32IntegerAttr(capacity),
                 builder.getStringAttr(scope), pipeNameAttr,
                 builder.getArrayAttr(fieldNameAttrs), readerNameAttr);
           })
      .def("create_pipe_reader_release",
           [](TritonOpBuilder &self, std::vector<mlir::Value> fields,
              mlir::Value stage, int32_t capacity, const std::string &scope,
              const std::string &pipeName, std::vector<std::string> fieldNames,
              const std::string &readerName, std::vector<std::string>) -> void {
             auto &builder = self.getBuilder();
             llvm::SmallVector<mlir::Attribute> fieldNameAttrs;
             fieldNameAttrs.reserve(fieldNames.size());
             for (llvm::StringRef name : fieldNames)
               fieldNameAttrs.push_back(builder.getStringAttr(name));
             mlir::StringAttr pipeNameAttr;
             if (!pipeName.empty())
               pipeNameAttr = builder.getStringAttr(pipeName);
             mlir::StringAttr readerNameAttr;
             if (!readerName.empty())
               readerNameAttr = builder.getStringAttr(readerName);
             self.create<iluvatar_tle::PipeReaderReleaseOp>(
                 fields, stage, builder.getI32IntegerAttr(capacity),
                 builder.getStringAttr(scope), pipeNameAttr,
                 builder.getArrayAttr(fieldNameAttrs), readerNameAttr);
           })
      .def("get_memdesc_type",
           [](TritonOpBuilder &self, std::vector<int64_t> shape,
              mlir::Type &elementType, mlir::Attribute &encoding,
              std::string storage) -> mlir::Type {
             auto *context = self.getBuilder().getContext();
             auto memorySpace = getSharedMemorySpace(context, storage);
             return ttg::MemDescType::get(shape, elementType, encoding,
                                          memorySpace,
                                          /*mutableMemory=*/true);
           })
      .def("get_memdesc_type",
           [](TritonOpBuilder &self, std::vector<int64_t> shape,
              mlir::Type &elementType, mlir::Attribute &encoding,
              std::string storage,
              std::vector<int64_t> allocShape) -> mlir::Type {
             auto *context = self.getBuilder().getContext();
             auto memorySpace = getSharedMemorySpace(context, storage);
             return ttg::MemDescType::get(shape, elementType, encoding,
                                          memorySpace,
                                          /*mutableMemory=*/true, allocShape);
           });
}

void init_triton_iluvatar_tle_raw_ir(py::module m) {
  using ret = py::return_value_policy;

  py::class_<iluvatar_tle::DSLRegionOp>(m, "DSLRegionOp", py::module_local(),
                                        py::dynamic_attr())
      .def(
          "get_results",
          [](iluvatar_tle::DSLRegionOp &op) -> std::vector<mlir::OpResult> {
            auto results_range = op->getResults();
            return std::vector<mlir::OpResult>(results_range.begin(),
                                               results_range.end());
          },
          ret::reference)
      .def("dump", &iluvatar_tle::DSLRegionOp::dump);

  py::class_<iluvatar_tle::YieldOp>(m, "YieldOp", py::module_local(),
                                    py::dynamic_attr())
      .def("dump", &iluvatar_tle::YieldOp::dump);

  auto *builder_cls = ir::getBuilderClass();
  if (!builder_cls)
    throw std::runtime_error("triton IR builder class is not initialized");
  builder_cls->def("compute_alias_operand_indices", &computeAliasOperandIndices,
                   py::arg("text"), py::arg("args"), py::arg("func_name") = "");
  builder_cls->def("create_tle_raw_region_by_llvm_func",
                   &createTLERawRegionByLLVMFunc, py::arg("text"),
                   py::arg("region_dialect"), py::arg("arg_dialect"),
                   py::arg("args"), py::arg("output_operand_indices"),
                   py::arg("hint") = "", py::arg("func_name") = "");
  builder_cls->def(
      "create_tle_raw_region_deferred", &createTLERawRegionDeferred,
      py::arg("region_dialect"), py::arg("arg_dialect"), py::arg("args"),
      py::arg("output_operand_indices"), py::arg("hint") = "",
      py::arg("dsl_file_name") = "", py::arg("extern_func_name") = "",
      py::arg("compile_options") = py::none(),
      py::arg("arg_info_list") = py::none());
  builder_cls->def("get_context", &TritonOpBuilder::getContext);
}

// The shared TLE frontend (python/triton/experimental/tle/language/
// distributed.py) opens with `from triton._C.libtriton.tle import attr, utils`.
// That module comes from the trunk TLE plugin, which an iluvatar build does not
// compile (FLAGTREE_TLE is OFF, FLAGTREE_ILUVATAR_TLE is ON), so the import
// silently fails and every `attr` use raises NameError at kernel compile time.
// Registering the module here keeps the fix inside third_party/iluvatar instead
// of patching the shared frontend.
//
// Only the enums the barrier path needs are exposed. The signal enums
// (SignalOpKind, SignalWaitKind) are deliberately absent: iluvatar implements
// no signal op, so binding them would be dead code. `utils` holds the trunk
// signal verifiers and is empty here for the same reason; it exists because the
// import above names it.
void init_triton_iluvatar_tle_compat(py::module &&m) {
  auto attr = m.def_submodule("attr");

  py::enum_<iluvatar_tle::FlagCXTeamKind>(attr, "FlagCXTeamKind")
      .value("Intra", iluvatar_tle::FlagCXTeamKind::INTRA)
      .value("Inter", iluvatar_tle::FlagCXTeamKind::INTER)
      .value("World", iluvatar_tle::FlagCXTeamKind::WORLD)
      .def_static(
          "from_str",
          [](std::string name) {
            return iluvatar_tle::symbolizeFlagCXTeamKind(name);
          },
          py::arg("name"))
      .def_static(
          "from_int",
          [](int value) -> std::optional<iluvatar_tle::FlagCXTeamKind> {
            if (value < 0 ||
                value > iluvatar_tle::getMaxEnumValForFlagCXTeamKind())
              return std::nullopt;
            return static_cast<iluvatar_tle::FlagCXTeamKind>(value);
          },
          py::arg("value"));
  py::enum_<iluvatar_tle::FlagCXCoopKind>(attr, "FlagCXCoopKind")
      .value("Thread", iluvatar_tle::FlagCXCoopKind::THREAD)
      .value("Warp", iluvatar_tle::FlagCXCoopKind::WARP)
      .value("Block", iluvatar_tle::FlagCXCoopKind::BLOCK)
      .def_static(
          "from_str",
          [](std::string name) {
            return iluvatar_tle::symbolizeFlagCXCoopKind(name);
          },
          py::arg("name"));

  py::enum_<iluvatar_tle::SyncScope>(attr, "SyncScope")
      .value("System", iluvatar_tle::SyncScope::SYSTEM)
      .value("Device", iluvatar_tle::SyncScope::DEVICE)
      .value("Block", iluvatar_tle::SyncScope::BLOCK)
      .value("Thread", iluvatar_tle::SyncScope::THREAD)
      .def_static(
          "from_str",
          [](std::string name) {
            return iluvatar_tle::symbolizeSyncScope(name);
          },
          py::arg("name"));
  py::enum_<iluvatar_tle::MemoryOrder>(attr, "MemoryOrder")
      .value("Relaxed", iluvatar_tle::MemoryOrder::RELAXED)
      .value("Acquire", iluvatar_tle::MemoryOrder::ACQUIRE)
      .value("Release", iluvatar_tle::MemoryOrder::RELEASE)
      .value("AcqRel", iluvatar_tle::MemoryOrder::ACQ_REL)
      .def_static(
          "from_str",
          [](std::string name) { return iluvatar_tle::parseMemoryOrder(name); },
          py::arg("name"));

  m.def_submodule("utils");
}

void init_triton_iluvatar_tle_llvm(py::module m) {
  m.def("parse_llvm_ir",
        [](std::string_view text, llvm::LLVMContext &llvmContext,
           mlir::MLIRContext &mlirContext) -> mlir::ModuleOp {
          std::unique_ptr<llvm::MemoryBuffer> buffer =
              llvm::MemoryBuffer::getMemBuffer(text);
          llvm::SMDiagnostic error;
          std::unique_ptr<llvm::Module> llvmModule =
              llvm::parseIR(buffer->getMemBufferRef(), error, llvmContext);
          if (!llvmModule) {
            llvm::report_fatal_error(
                "failed to parse IR: " + error.getMessage() +
                "lineno: " + std::to_string(error.getLineNo()));
          }
          return mlir::translateLLVMIRToModule(std::move(llvmModule),
                                               &mlirContext)
              ->clone();
        });
}

void init_triton_iluvatar_tle_raw_passes(py::module m) {
  m.def(
      "collect_pending_sources",
      [](mlir::ModuleOp &module) {
        py::dict sources;
        module.walk([&](iluvatar_tle::DSLRegionOp op) {
          if (!op.getBody().empty())
            return;
          auto sourceAttr = op->getAttr("tle_raw.source_id");
          if (!sourceAttr)
            return;
          auto sourceId = mlir::dyn_cast<mlir::StringAttr>(sourceAttr);
          if (!sourceId)
            throw py::type_error("tle_raw.source_id must be a string");
          py::str key(sourceId.getValue().str());
          py::dict sourceInfo;

          // Preserve attribute presence; the collector does not supply
          // defaults.
          for (llvm::StringRef name :
               {"region_dialect", "tle_raw.dsl_file_name",
                "tle_raw.extern_func_name"}) {
            auto attr = op->getAttr(name);
            if (!attr)
              continue;
            auto value = mlir::dyn_cast<mlir::StringAttr>(attr);
            if (!value)
              throw py::type_error("raw source " + sourceId.getValue().str() +
                                   ": " + name.str() + " must be a string");
            name.consume_front("tle_raw.");
            sourceInfo[py::str(name.str())] = value.getValue().str();
          }
          if (auto attr = op->getAttr("tle_raw.compile_options")) {
            auto options = mlir::dyn_cast<mlir::DictionaryAttr>(attr);
            if (!options)
              throw py::type_error(
                  "raw source " + sourceId.getValue().str() +
                  ": tle_raw.compile_options must be a dictionary");
            py::dict values;
            for (auto option : options) {
              auto value = mlir::dyn_cast<mlir::StringAttr>(option.getValue());
              if (!value)
                throw py::type_error("raw source " + sourceId.getValue().str() +
                                     ": tle_raw.compile_options." +
                                     option.getName().str() +
                                     " must be a string");
              values[py::str(option.getName().str())] = value.getValue().str();
            }
            sourceInfo["compile_options"] = values;
          }

          if (sources.contains(key)) {
            py::dict existing = sources[key].cast<py::dict>();
            if (!existing.equal(sourceInfo))
              throw std::runtime_error(
                  "raw source " + sourceId.getValue().str() +
                  " has inconsistent compilation attributes");
          } else {
            sources[key] = sourceInfo;
          }
        });
        return sources;
      },
      py::arg("module"));

  ADD_PASS_WRAPPER_0("add_tle_convert_arg_to_memdesc",
                     iluvatar_tle::createTritonIluvatarTleConvertArgToMemDesc);
  ADD_PASS_WRAPPER_0("add_tle_remove_redundant_copy",
                     iluvatar_tle::createTritonIluvatarTleRemoveRedundantCopy);
  ADD_PASS_WRAPPER_0("add_tle_dsl_region_inline",
                     iluvatar_tle::createTritonIluvatarTleDSLRegionInline);
}

void init_triton_iluvatar_tle_passes(py::module m) {
  ADD_PASS_WRAPPER_0("add_params_for_distribution",
                     iluvatar_tle::createTritonIluvatarTleAddDistributedParams);
  ADD_PASS_WRAPPER_0(
      "add_early_assign_memory_space",
      iluvatar_tle::createTritonIluvatarTleEarlyAssignMemorySpace);
  ADD_PASS_OPTION_WRAPPER_2(
      "add_optimize_local_pointer_async_stores",
      iluvatar_tle::createTritonIluvatarTleOptimizeLocalPointerAsyncStores,
      unsigned, int32_t);
  ADD_PASS_OPTION_WRAPPER_1(
      "add_downgrade_invalid_async_copy",
      iluvatar_tle::createTritonIluvatarTleDowngradeInvalidAsyncCopy, int32_t);
  ADD_PASS_OPTION_WRAPPER_1(
      "add_mark_sme_dot_operands",
      iluvatar_tle::createTritonIluvatarTleMarkSmeDotOperands, unsigned);
  ADD_PASS_OPTION_WRAPPER_1(
      "add_promote_local_store_staging",
      iluvatar_tle::createTritonIluvatarTlePromoteLocalStoreStaging, int32_t);
  ADD_PASS_WRAPPER_0(
      "add_insert_local_pointer_barriers",
      iluvatar_tle::createTritonIluvatarTleInsertLocalPointerBarriers);
  ADD_PASS_WRAPPER_0(
      "add_optimize_local_pointer_loads",
      iluvatar_tle::createTritonIluvatarTleOptimizeLocalPointerLoads);
  ADD_PASS_WRAPPER_0(
      "add_optimize_local_pointer_stores",
      iluvatar_tle::createTritonIluvatarTleOptimizeLocalPointerStores);
  ADD_PASS_WRAPPER_0("add_lower_async_load",
                     iluvatar_tle::createTritonIluvatarTleLowerAsyncLoad);
  ADD_PASS_WRAPPER_0(
      "add_optimize_exclusive_cumsum_layouts",
      iluvatar_tle::createTritonIluvatarTleOptimizeExclusiveCumsumLayouts);
  ADD_PASS_WRAPPER_0("add_lower_exclusive_cumsum",
                     iluvatar_tle::createTritonIluvatarTleLowerExclusiveCumsum);
  ADD_PASS_WRAPPER_0("add_lower_pipe_to_barriers",
                     iluvatar_tle::createTritonIluvatarTleLowerPipeToBarriers);
}

#endif // __ILUVATAR_TLE__
