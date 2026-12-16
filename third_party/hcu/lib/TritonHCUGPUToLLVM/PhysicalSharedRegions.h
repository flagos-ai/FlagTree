#ifndef TRITON_HCU_PHYSICAL_SHARED_REGIONS_H
#define TRITON_HCU_PHYSICAL_SHARED_REGIONS_H

#include "Dialect/TritonHCUGPU/IR/Dialect.h"
#include "MemDescProvenance.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "triton/Analysis/Allocation.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/MathExtras.h"
#include <cstdint>
#include <optional>

namespace mlir::triton::HCU {

// Read-only, invocation-local physical byte footprints for ordinary shared
// descriptors. No frontend witness, packet role, model shape, or pipeline
// template grants disjointness. Unknown views/edges and unanchored cycles fail
// closed; dynamic indices denote unions, never presumed distinct iterations.
class PhysicalSharedRegions {
  using MD = triton::gpu::MemDescType;
  struct View {
    triton::gpu::LocalAllocOp root;
    uint64_t base = 0; // bytes relative to the actual allocation
    SmallVector<int32_t> offsets;
  };
  struct Region {
    Operation *root = nullptr;
    llvm::BitVector bytes;
  };
  struct AddressChart {
    LinearLayout inverse;
    bool hasAffineOffset;
    std::optional<uint64_t> contiguousMask;
  };
  ModuleAllocation &allocation;
  mutable llvm::DenseMap<MD, std::optional<AddressChart>> charts;
  llvm::DenseMap<Operation *, Value> accesses;
  llvm::DenseMap<Value, std::optional<Region>> regions;
  static constexpr uint64_t PointBudget = uint64_t(1) << 20;
  static constexpr uint64_t ModulePointBudget = 8 * PointBudget;
  uint64_t producerBudget = ModulePointBudget;
  llvm::DenseMap<std::pair<Value, unsigned>, bool> contiguousViews;

  static std::optional<unsigned> elementBytes(MD type) {
    auto elem = type.getElementType();
    if (!elem.isIntOrFloat())
      return std::nullopt;
    unsigned bits = elem.getIntOrFloatBitWidth();
    if (!bits || bits % 8)
      return std::nullopt;
    return bits / 8;
  }
  static bool ordinary(MD type) {
    if (!type || !elementBytes(type) ||
        !isa<triton::gpu::SharedLinearEncodingAttr,
             triton::gpu::SwizzledSharedEncodingAttr>(type.getEncoding()))
      return false;
    return llvm::all_of(type.getAllocShape(), [](int64_t n) {
      return n > 0 && llvm::isPowerOf2_64(uint64_t(n));
    });
  }
  static std::optional<uint64_t> constant(Value value) {
    auto c = value.getDefiningOp<arith::ConstantOp>();
    auto a = c ? dyn_cast<IntegerAttr>(c.getValue()) : IntegerAttr{};
    if (!a || a.getValue().getBitWidth() > 64 || a.getValue().isNegative())
      return std::nullopt;
    return a.getValue().getZExtValue();
  }
  static std::optional<uint64_t> logicalElements(MD type) {
    uint64_t n = 1;
    for (int64_t dim : type.getShape()) {
      if (dim <= 0 || uint64_t(dim) > PointBudget / n)
        return std::nullopt;
      n *= dim;
    }
    return n;
  }
  // Check the supported chart domain before invoking conversion helpers that
  // assert on rank/extent mismatch (e.g. a whole multibuffer reinterpret).
  // Unmodeled legal views retain the generic memory-dependency analysis.
  static std::optional<LinearLayout> chart(MD type) {
    if (auto shared = dyn_cast<triton::gpu::SharedLinearEncodingAttr>(
            type.getEncoding())) {
      auto ll = shared.getLinearLayout();
      auto shape = type.getAllocShape().take_back(type.getRank());
      if (ll.getNumOutDims() != shape.size() ||
          !llvm::equal(ll.getOutDimSizes(), shape))
        return std::nullopt;
      return ll;
    }
    auto shared =
        dyn_cast<triton::gpu::SwizzledSharedEncodingAttr>(type.getEncoding());
    if (!shared || shared.getOrder().size() != size_t(type.getRank()))
      return std::nullopt;
    return triton::gpu::toLinearLayout(type);
  }
  // A bijective XOR-linear chart maps a power-of-two logical box to an
  // aligned interval if all its varying bases fit in the low address bits.
  static std::optional<uint64_t> contiguousMask(MD type,
                                                const LinearLayout &inverse) {
    auto count = logicalElements(type);
    if (!count || !llvm::isPowerOf2_64(*count))
      return std::nullopt;
    uint64_t bits = 0;
    for (auto [extent, dim] :
         llvm::zip(type.getShape(), inverse.getInDimNames())) {
      if (!llvm::isPowerOf2_64(extent) || extent > inverse.getInDimSize(dim))
        return std::nullopt;
      for (unsigned i = 0; i < llvm::Log2_64(extent); ++i)
        bits |= uint32_t(inverse.getBasis(dim, i)[0]);
    }
    if (bits != *count - 1)
      return std::nullopt;
    return bits;
  }
  const AddressChart *addressChart(MD type) const {
    auto [entry, inserted] = charts.try_emplace(type);
    if (inserted) {
      if (auto layout = chart(type)) {
        auto offset = StringAttr::get(type.getContext(), "offset");
        auto dims = llvm::to_vector(layout->getOutDimNames());
        auto ll = layout->sublayout({offset}, dims);
        if (dims.size() == size_t(type.getRank()) && ll.isSurjective() &&
            ll.getTotalInDimSize() == ll.getTotalOutDimSize()) {
          auto inverse = ll.invert();
          auto mask = contiguousMask(type, inverse);
          entry->second.emplace(AddressChart{
              std::move(inverse),
              LLVM::SharedMemoryObject::isAffineSharedMemoryAccess(type),
              mask});
        }
      }
    }
    return entry->second ? &*entry->second : nullptr;
  }
  // Mirror SharedMemoryObject::getShmemOffset with compile-time offsets.
  static std::optional<uint64_t> affine(const AddressChart &chart,
                                        const View &view) {
    if (view.offsets.size() != chart.inverse.getNumInDims())
      return std::nullopt;
    if (!chart.hasAffineOffset)
      return 0;
    SmallVector<std::pair<StringAttr, int32_t>> inputs;
    for (auto [dim, offset] :
         llvm::zip(chart.inverse.getInDimNames(), view.offsets)) {
      if (offset < 0 || offset >= chart.inverse.getInDimSize(dim))
        return std::nullopt;
      inputs.push_back({dim, offset});
    }
    return uint32_t(chart.inverse.apply(inputs)[0].second);
  }
  std::optional<uint64_t> rootBytes(triton::gpu::LocalAllocOp root) const {
    auto type = root.getType();
    if (!ordinary(type) || !logicalElements(type) ||
        !root.isSharedMemoryAlloc() || type.getAllocShape() != type.getShape())
      return std::nullopt;
    auto function = root->getParentOfType<triton::FuncOp>();
    auto *data = function ? allocation.getFuncData(function) : nullptr;
    if (!data)
      return std::nullopt;
    auto id = data->getBufferId(root.getResult());
    if (id == Allocation::InvalidBufferId)
      return std::nullopt;
    uint64_t size = data->getAllocatedSize(id);
    auto offset = root->getAttrOfType<IntegerAttr>("allocation.offset");
    uint64_t total = allocation.getSharedMemorySize();
    if (!size || size > PointBudget || !offset || offset.getInt() < 0 ||
        uint64_t(offset.getInt()) != data->getOffset(id) ||
        data->getOffset(id) > total || size > total - data->getOffset(id))
      return std::nullopt;
    return size;
  }
  // Evaluate the exact active logical domain through the same inverse shared
  // chart and XOR affine offset used by ordinary LocalLoad/LocalStore lowering.
  std::optional<llvm::BitVector> footprint(MD type, const View &view,
                                           uint64_t &budget) const {
    auto count = logicalElements(type), bytes = rootBytes(view.root);
    auto elem = elementBytes(type);
    if (!count || !bytes || !elem || *count > budget)
      return std::nullopt;
    const auto *chart = addressChart(type);
    if (!chart)
      return std::nullopt;
    auto origin = affine(*chart, view);
    if (!origin)
      return std::nullopt;
    budget -= *count;
    llvm::BitVector result(*bytes, false);
    if (chart->contiguousMask) {
      // XORing an aligned low-bit interval only changes its upper bits.
      uint64_t begin = view.base + (*origin & ~*chart->contiguousMask) * *elem;
      if (begin > *bytes || *count > (*bytes - begin) / *elem)
        return std::nullopt;
      result.set(begin, begin + *count * *elem);
      return result;
    }
    const auto &inverse = chart->inverse;
    auto dims = llvm::to_vector(inverse.getInDimNames());
    SmallVector<std::pair<StringAttr, int32_t>> xy(dims.size());
    for (uint64_t index = 0; index < *count; ++index) {
      uint64_t remainder = index;
      for (int d = type.getRank() - 1; d >= 0; --d) {
        xy[d] = {dims[d], int32_t(remainder % type.getShape()[d])};
        remainder /= type.getShape()[d];
      }
      uint64_t relative = uint32_t(inverse.apply(xy)[0].second) ^ *origin;
      if (relative > (*bytes - std::min<uint64_t>(*bytes, *elem)) / *elem)
        return std::nullopt;
      uint64_t address = view.base + relative * *elem;
      if (address > *bytes || *elem > *bytes - address)
        return std::nullopt;
      result.set(address, address + *elem);
    }
    return result;
  }
  // Resolve straight view chains. Control-flow forwarding is handled separately
  // below, so recursion cannot silently accept a cycle as an allocation root.
  std::optional<SmallVector<View>> views(Value value, unsigned depth,
                                         uint64_t &budget) const {
    value = resolveWarpSpecializeCapture(value);
    auto type = dyn_cast<MD>(value.getType());
    if (depth > 64 || !ordinary(type))
      return std::nullopt;
    if (auto root = value.getDefiningOp<triton::gpu::LocalAllocOp>()) {
      if (!rootBytes(root))
        return std::nullopt;
      return SmallVector<View>{
          View{root, 0, SmallVector<int32_t>(type.getRank(), 0)}};
    }
    if (auto index = value.getDefiningOp<triton::gpu::MemDescIndexOp>()) {
      auto input = views(index.getSrc(), depth + 1, budget);
      auto src = index.getSrc().getType();
      if (!input || src.getRank() != type.getRank() + 1 ||
          src.getElementType() != type.getElementType())
        return std::nullopt;
      uint64_t bound;
      bool singleton = false;
      if (auto c = constant(index.getIndex())) {
        bound = *c;
        singleton = true;
      } else if (auto mask = index.getIndex().getDefiningOp<arith::AndIOp>()) {
        auto c = constant(mask.getLhs());
        if (!c)
          c = constant(mask.getRhs());
        if (!c)
          return std::nullopt;
        bound = *c;
      } else
        return std::nullopt;
      if (bound >= uint64_t(src.getShape()[0]) || bound >= PointBudget ||
          input->size() > PointBudget / (bound + 1))
        return std::nullopt;
      uint64_t viewCount = input->size() * (singleton ? 1 : bound + 1);
      if (viewCount > budget)
        return std::nullopt;
      budget -= viewCount;
      uint64_t stride = product(triton::gpu::getAllocationShapePerCTA(
          type.getEncoding(), type.getAllocShape().take_back(type.getRank())));
      SmallVector<View> output;
      for (auto view : *input) {
        if (view.offsets.size() != size_t(src.getRank()))
          return std::nullopt;
        int32_t leading = view.offsets.front();
        view.offsets.erase(view.offsets.begin());
        for (uint64_t i = singleton ? bound : 0; i <= bound; ++i) {
          View next = view;
          uint64_t effective = i + leading;
          if (leading < 0 ||
              effective >=
                  uint64_t(src.getAllocShape().take_back(src.getRank())[0]) ||
              stride > PointBudget / (effective + 1))
            return std::nullopt;
          next.base += effective * stride * *elementBytes(type);
          output.push_back(std::move(next));
        }
      }
      return output;
    }
    if (auto slice = value.getDefiningOp<triton::gpu::MemDescSubsliceOp>()) {
      auto input = views(slice.getSrc(), depth + 1, budget);
      auto src = slice.getSrc().getType();
      if (!input || src.getRank() != type.getRank() ||
          src.getEncoding() != type.getEncoding() ||
          src.getElementType() != type.getElementType() ||
          src.getAllocShape() != type.getAllocShape() ||
          !shared_view::boundedSlice(src.getShape(), type.getShape(),
                                     slice.getOffsets()))
        return std::nullopt;
      for (auto &view : *input) {
        for (unsigned d = 0; d < view.offsets.size(); ++d) {
          int64_t offset = slice.getOffsets()[d];
          if (offset > INT32_MAX - view.offsets[d])
            return std::nullopt;
          view.offsets[d] += offset;
        }
      }
      return input;
    }
    if (auto cast = value.getDefiningOp<triton::gpu::MemDescReinterpretOp>()) {
      auto input = views(cast.getSrc(), depth + 1, budget);
      auto src = cast.getSrc().getType();
      if (!input || src.getMemorySpace() != type.getMemorySpace() ||
          type.getShape() != type.getAllocShape())
        return std::nullopt;
      auto destCount = logicalElements(type);
      if (!destCount)
        return std::nullopt;
      for (auto &view : *input) {
        auto region = footprint(src, view, budget);
        if (!region || region->none())
          return std::nullopt;
        auto origin = affine(*addressChart(src), view);
        if (!origin)
          return std::nullopt;
        uint64_t base = view.base + *origin * *elementBytes(src);
        uint64_t size = region->count();
        // The reinterpret contract requires contiguous source storage. Prove
        // both its origin and complete interval; no shape-name inference.
        if (uint64_t(region->find_first()) != base ||
            uint64_t(region->find_last()) + 1 != base + size ||
            *destCount > size / *elementBytes(type))
          return std::nullopt;
        view.base = base;
        view.offsets.assign(type.getRank(), 0);
      }
      return input;
    }
    return std::nullopt;
  }
  std::optional<Region> resolve(Value source, uint64_t &budget) const {
    llvm::DenseSet<Value> seen, anchored;
    llvm::DenseMap<Value, SmallVector<Value>> dependents;
    SmallVector<Value> pending{source}, seeds;
    Region result;
    while (!pending.empty()) {
      Value v = pending.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      if (seen.size() > 4096 || !budget)
        return std::nullopt;
      --budget;
      auto follow = [&](Value input) {
        dependents[input].push_back(v);
        pending.push_back(input);
      };
      if (auto edges = shared_view::incoming(v)) {
        for (Value input : *edges)
          follow(input);
      } else if (auto select = v.getDefiningOp<arith::SelectOp>()) {
        follow(select.getTrueValue());
        follow(select.getFalseValue());
      } else if (isa<BlockArgument>(v)) {
        return std::nullopt;
      } else {
        auto states = views(v, 0, budget);
        if (!states)
          return std::nullopt;
        auto type = cast<MD>(v.getType());
        for (auto view : *states) {
          auto bytes = footprint(type, view, budget);
          if (!bytes ||
              (result.root && result.root != view.root.getOperation()))
            return std::nullopt;
          if (!result.root) {
            result.root = view.root;
            result.bytes = *bytes;
          } else
            result.bytes |= *bytes;
        }
        seeds.push_back(v);
      }
    }
    while (!seeds.empty()) {
      Value v = seeds.pop_back_val();
      if (!anchored.insert(v).second)
        continue;
      for (Value dependent : dependents[v])
        seeds.push_back(dependent);
    }
    if (!result.root || result.bytes.none() || anchored.size() != seen.size())
      return std::nullopt;
    return result;
  }

public:
  PhysicalSharedRegions(ModuleOp mod, ModuleAllocation &allocation)
      : allocation(allocation) {
    if (triton::gpu::TritonGPUDialect::getNumCTAs(mod) != 1)
      return;
    uint64_t remaining = ModulePointBudget;
    mod.walk([&](Operation *op) {
      Value value;
      if (auto load = dyn_cast<triton::gpu::LocalLoadOp>(op))
        value = load.getSrc();
      else if (auto store = dyn_cast<triton::gpu::LocalStoreOp>(op))
        value = store.getDst();
      else if (auto copy = dyn_cast<triton::hcugpu::BufferLoadToLocalOp>(op))
        value = copy.getDest();
      else if (auto copy = dyn_cast<triton::hcugpu::MatrixLoadToLocalOp>(op))
        value = copy.getDest();
      else
        return;
      auto [entry, inserted] = regions.try_emplace(value);
      if (inserted && remaining) {
        uint64_t limit = std::min(remaining, PointBudget);
        uint64_t budget = limit;
        entry->second = resolve(value, budget);
        remaining -= limit - budget;
      }
      if (entry->second)
        accesses[op] = value;
    });
  }
  // Producer eligibility needs each possible view to be a contiguous actual
  // byte interval, rather than treating the union of ring slots as one view.
  bool contiguousAligned(Value source, unsigned alignment) {
    auto [entry, inserted] = contiguousViews.try_emplace({source, alignment});
    if (inserted && producerBudget) {
      uint64_t limit = std::min(producerBudget, PointBudget);
      uint64_t budget = limit;
      entry->second = proveContiguousAlignment(source, alignment, budget);
      producerBudget -= limit - budget;
    }
    return entry->second;
  }

private:
  bool proveContiguousAlignment(Value source, unsigned alignment,
                                uint64_t &budget) const {
    auto type = dyn_cast<MD>(source.getType());
    if (!ordinary(type) || !alignment)
      return false;
    auto states = views(source, 0, budget);
    auto count = logicalElements(type);
    if (!states || !count || states->empty())
      return false;
    for (auto view : *states) {
      auto bytes = footprint(type, view, budget);
      auto rootOffset =
          view.root->getAttrOfType<IntegerAttr>("allocation.offset");
      if (!bytes || bytes->none() || !rootOffset ||
          view.root.getAlignmentOrDefault() < alignment ||
          view.root.getAlignmentOrDefault() % alignment ||
          (uint64_t(bytes->find_first()) + rootOffset.getInt()) % alignment ||
          bytes->count() != *count * *elementBytes(type) ||
          uint64_t(bytes->find_last() - bytes->find_first()) + 1 !=
              bytes->count())
        return false;
    }
    return true;
  }

public:
  bool disjoint(Operation *before, Operation *after) const {
    auto a = accesses.find(before), b = accesses.find(after);
    if (a == accesses.end() || b == accesses.end() || a->second == b->second)
      return false;
    const Region &lhs = *regions.find(a->second)->second;
    const Region &rhs = *regions.find(b->second)->second;
    return lhs.root == rhs.root && !lhs.bytes.anyCommon(rhs.bytes);
  }
};
} // namespace mlir::triton::HCU
#endif
