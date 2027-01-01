// Keep the KL3 storage ABI independent of compute-type promotion.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/TypeUtilities.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::triton {
namespace {
constexpr StringLiteral kDescRead = "flagtree.descriptor_read";

constexpr StringLiteral kDescWrite = "flagtree.descriptor_write";

// A one-row descriptor and a contiguous vector have identical lane order.
// Keep the row throughout a direct copy. This avoids asking the cluster
// layout pass for a cross-rank reshape or promoting BF16 just for a view.
bool keepDescriptorRow(StoreOp store) {
  auto view = store.getValue().getDefiningOp<ReshapeOp>();
  if (!view || !view->hasOneUse() || view.getAllowReorder())
    return false;
  auto load = view.getSrc().getDefiningOp<LoadOp>();
  if (!load || !load->hasOneUse())
    return false;
  auto from = dyn_cast<RankedTensorType>(load.getType());
  auto to = dyn_cast<RankedTensorType>(view.getType());
  if (!from || !to || from.getEncoding() || to.getEncoding())
    return false;
  if (from.getRank() == 2 && from.getDimSize(0) == 1 && to.getRank() == 1 &&
      load->hasAttr(kDescRead) && !store.getMask()) {
    OpBuilder b(store);
    store.getPtrMutable().set(
        ExpandDimsOp::create(b, store.getLoc(), store.getPtr(), 0));
  } else if (from.getRank() == 1 && to.getRank() == 2 &&
             to.getDimSize(0) == 1 && store->hasAttr(kDescWrite) &&
             !load.getMask()) {
    OpBuilder b(load);
    load.getPtrMutable().set(
        ExpandDimsOp::create(b, load.getLoc(), load.getPtr(), 0));
    load.getResult().setType(to);
  } else {
    return false;
  }
  store.getValueMutable().set(load.getResult());
  view.erase();
  return true;
}

Type withElement(Type type, Type element) {
  if (auto tensor = dyn_cast<RankedTensorType>(type))
    return tensor.clone(element);
  return element;
}

// A storage-only kernel must not round or flush a BF16 payload. Reuse the
// supported f16 DMA and fill instructions with the exact bits of the constant.
// In particular, never introduce a pointer bitcast into a split address chain.
DenseFPElementsAttr splat(Value v) {
  auto c = v.getDefiningOp<arith::ConstantOp>();
  if (!c)
    return {};
  auto attr = dyn_cast<DenseFPElementsAttr>(c.getValue());
  return attr && attr.isSplat() && attr.getElementType().isBF16()
             ? attr
             : DenseFPElementsAttr();
}

bool isPadding(Value v) {
  if (!v || splat(v))
    return true;
  auto sel = v.getDefiningOp<arith::SelectOp>();
  return sel && splat(sel.getTrueValue()) && splat(sel.getFalseValue());
}

Value payload(OpBuilder &b, Value v) {
  if (auto c = splat(v)) {
    auto type = cast<RankedTensorType>(v.getType()).clone(b.getF16Type());
    auto bits = c.getSplatValue<APFloat>().bitcastToAPInt();
    APFloat raw(APFloat::IEEEhalf(), bits);
    return arith::ConstantOp::create(b, v.getLoc(),
                                     DenseElementsAttr::get(type, raw));
  }
  auto sel = v.getDefiningOp<arith::SelectOp>();
  auto yes = payload(b, sel.getTrueValue());
  auto no = payload(b, sel.getFalseValue());
  return arith::SelectOp::create(b, sel.getLoc(), sel.getCondition(), yes, no);
}

bool lowerStorageGroup(FuncOp fn, SmallVector<Value> pointers) {
  SmallVector<LoadOp> loads;
  SmallVector<StoreOp> stores;
  // Prove all uses before changing any type. A dot, reduction, atomic, call
  // or other computation leaves the original lowering untouched.
  for (size_t i = 0; i < pointers.size(); ++i) {
    for (OpOperand &use : pointers[i].getUses()) {
      Operation *op = use.getOwner();
      if (use.getOperandNumber() != 0 || op->getBlock() != &fn.front())
        return false;
      if (isa<SplatOp, AddPtrOp, BroadcastOp, ExpandDimsOp>(op)) {
        pointers.push_back(op->getResult(0));
      } else if (auto ld = dyn_cast<LoadOp>(op)) {
        if (!ld->hasAttr(kDescRead) || !isPadding(ld.getOther()))
          return false;
        loads.push_back(ld);
      } else if (auto st = dyn_cast<StoreOp>(op)) {
        stores.push_back(st);
      } else {
        return false;
      }
    }
  }
  if (stores.empty())
    return false;
  for (auto ld : loads)
    for (auto *user : ld->getUsers())
      if (!isa<StoreOp>(user) ||
          !llvm::is_contained(stores, cast<StoreOp>(user)))
        return false;
  for (auto st : stores) {
    auto v = st.getValue();
    if (!splat(v) && !llvm::is_contained(loads, v.getDefiningOp<LoadOp>()))
      return false;
  }

  OpBuilder b(fn);
  auto word = b.getF16Type();
  auto ptr = PointerType::get(word, 1);
  for (Value v : pointers)
    v.setType(withElement(v.getType(), ptr));
  auto params = llvm::to_vector(fn.front().getArgumentTypes());
  fn.setType(b.getFunctionType(params, fn.getFunctionType().getResults()));
  for (auto ld : loads) {
    b.setInsertionPoint(ld);
    if (Value other = ld.getOther())
      ld.getOtherMutable().assign(payload(b, other));
    ld.getResult().setType(withElement(ld.getType(), word));
  }
  for (auto st : stores) {
    if (splat(st.getValue())) {
      b.setInsertionPoint(st);
      st.getValueMutable().set(payload(b, st.getValue()));
    }
  }
  return true;
}

bool lowerStorage(FuncOp fn) {
  if (!fn.isPublic() || !llvm::hasSingleElement(fn.getBody()))
    return false;
  SmallVector<Value> pointers;
  for (auto arg : fn.getArguments()) {
    auto ptr = dyn_cast<PointerType>(arg.getType());
    if (ptr && ptr.getAddressSpace() == 1 && ptr.getPointeeType().isBF16())
      pointers.push_back(arg);
  }
  // A descriptor copy can join two parameters. Prove those chains
  // together first. An unrelated arithmetic argument must not prevent an
  // independent constant store from preserving its BF16 payload.
  if (lowerStorageGroup(fn, pointers))
    return true;
  if (pointers.size() < 2)
    return false;
  bool changed = false;
  for (Value arg : pointers)
    changed |= lowerStorageGroup(fn, {arg});
  return changed;
}
} // namespace

// Only the host descriptor ABI needs expanding. TLE is handled separately.
bool markKL3Descriptors(ModuleOp mod) {
  bool host = llvm::any_of(mod.getOps<FuncOp>(), [](FuncOp fn) {
    return fn.isPublic() && llvm::any_of(fn.getArgumentTypes(), [](Type t) {
             return isa<TensorDescType>(t);
           });
  });
  if (!host)
    return false;
  bool found = false;
  mod.walk([&](Operation *op) {
    if (isa<DescriptorLoadOp>(op))
      op->setAttr(kDescRead, UnitAttr::get(mod.getContext()));
    if (isa<DescriptorStoreOp>(op))
      op->setAttr(kDescWrite, UnitAttr::get(mod.getContext()));
    found |= isa<DescriptorLoadOp, DescriptorStoreOp>(op);
  });
  return found;
}

bool prepareKL3Storage(ModuleOp mod, bool sdnn) {
  bool changed = false;
  mod.walk([&](StoreOp store) {
    changed |= keepDescriptorRow(store);
    store->removeAttr(kDescWrite);
  });
  if (sdnn) {
    for (auto fn : mod.getOps<FuncOp>())
      changed |= lowerStorage(fn);
  }
  mod.walk([&](LoadOp ld) {
    if (!ld->removeAttr(kDescRead) || !ld.getMask() || !ld.getOther())
      return;
    // SDNN short DMA leaves the tail untouched for i32 descriptor loads
    // with constant zero padding. Keep the native fill for other types.
    if (sdnn && !getElementTypeOrSelf(ld.getType()).isInteger(32))
      return;
    // A descriptor can read a short row and write a full one. Use the
    // predicate to guard memory and select the actual padding independently.
    auto fill = ld.getOther();
    ld.getOtherMutable().clear();
    OpBuilder b(ld);
    b.setInsertionPointAfter(ld);
    auto value = arith::SelectOp::create(b, ld.getLoc(), ld.getMask(),
                                         ld.getResult(), fill);
    ld.getResult().replaceAllUsesExcept(value.getResult(), value);
    changed = true;
  });
  return changed;
}
} // namespace mlir::triton
