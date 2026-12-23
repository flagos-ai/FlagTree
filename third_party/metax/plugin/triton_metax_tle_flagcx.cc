// Shared FlagCX-backed TLE frontend bindings.
//
// The same binding surface is needed by two different libraries:
//   * the full TLE plugin (third_party/tle/triton_tle.cc), used by the backends
//     that build the standalone TLE stack, and
//   * the MetaX backend, which keeps the slim CommonIR path and compiles the
//     bindings into libtriton, joining the existing triton._C.libtriton.tle
//     module, because they extend the global TritonOpBuilder class through
//     ir::getBuilderClass(), which libtriton does not export.
// Keeping the bodies here means there is exactly one definition of the
// tle.attr/tle.utils surface and of the distributed builder methods.
//
// Self-contained: it declares its own `namespace py` alias (repeating an alias
// to the same namespace is legal) so it can be included before or after the
// includer's own alias. The bindings are unconditional: the enums and ops they
// register are part of TleIR itself, not of the FlagCX runtime.

// MetaX-local copy of the FlagCx frontend bindings.
//
// Kept here, like the AMD and Iluvatar barrier lowering and the MThreads FlagCx
// bindings, so the shared TLE sources do not have to change shape for one
// backend. The bodies mirror third_party/tle/triton_tle.cc and must be kept in
// sync with TleIR when the binding surface moves.

#include "ir.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "tle/dialect/include/IR/Dialect.h"
#include "tle/dialect/include/IR/VerifyUtils.h"

#include <optional>
#include <string>
#include <vector>

namespace py = pybind11;

namespace tle_flagcx_bindings {

namespace tle = mlir::triton::tle;

using ::TritonOpBuilder;
using mlir::DenseI32ArrayAttr;
using mlir::IntegerAttr;
using mlir::OpState;
using mlir::StringAttr;
using mlir::Type;
using mlir::UnitAttr;
using mlir::Value;

// tle.attr: enums used by tle.language (SignalOpKind, team/coop kinds, scopes).
void addAttrBindings(py::module &m) {
  py::enum_<tle::SignalOpKind>(m, "SignalOpKind")
      .value("Inc", tle::SignalOpKind::INC)
      .value("Add", tle::SignalOpKind::ADD)
      .def_static(
          "from_str",
          [](std::string name) { return tle::symbolizeSignalOpKind(name); },
          py::arg("name"));
  py::enum_<tle::FlagCXTeamKind>(m, "FlagCXTeamKind")
      .value("Intra", tle::FlagCXTeamKind::INTRA)
      .value("Inter", tle::FlagCXTeamKind::INTER)
      .value("World", tle::FlagCXTeamKind::WORLD)
      .def_static(
          "from_str",
          [](std::string name) { return tle::symbolizeFlagCXTeamKind(name); },
          py::arg("name"))
      .def_static(
          "from_int",
          [](int value) -> std::optional<tle::FlagCXTeamKind> {
            if (value < 0 || value > tle::getMaxEnumValForFlagCXTeamKind())
              return std::nullopt;
            else
              return static_cast<tle::FlagCXTeamKind>(value);
          },
          py::arg("value"));
  py::enum_<tle::FlagCXCoopKind>(m, "FlagCXCoopKind")
      .value("Thread", tle::FlagCXCoopKind::THREAD)
      .value("Warp", tle::FlagCXCoopKind::WARP)
      .value("Block", tle::FlagCXCoopKind::BLOCK)
      .def_static(
          "from_str",
          [](std::string name) { return tle::symbolizeFlagCXCoopKind(name); },
          py::arg("name"));
  py::enum_<tle::SignalWaitKind>(m, "SignalWaitKind")
      .value("Signal", tle::SignalWaitKind::SIGNAL)
      .value("Shadow", tle::SignalWaitKind::SHADOW)
      .value("Counter", tle::SignalWaitKind::COUNTER)
      .def_static(
          "from_str",
          [](std::string name) { return tle::symbolizeSignalWaitKind(name); },
          py::arg("name"));
  py::enum_<tle::SyncScope>(m, "SyncScope")
      .value("System", tle::SyncScope::SYSTEM)
      .value("Device", tle::SyncScope::DEVICE)
      .value("Block", tle::SyncScope::BLOCK)
      .value("Thread", tle::SyncScope::THREAD)
      .def_static(
          "from_str",
          [](std::string name) { return tle::symbolizeSyncScope(name); },
          py::arg("name"));
  py::enum_<tle::MemoryOrder>(m, "MemoryOrder")
      .value("Relaxed", tle::MemoryOrder::RELAXED)
      .value("Acquire", tle::MemoryOrder::ACQUIRE)
      .value("Release", tle::MemoryOrder::RELEASE)
      .value("AcqRel", tle::MemoryOrder::ACQ_REL)
      .def_static(
          "from_str",
          [](std::string name) { return tle::parseMemoryOrder(name); },
          py::arg("name"));
}

// tle.utils: op verification helpers used by tle.language.
void addUtilsBindings(py::module &m) {
  m.def(
      "verify_signal",
      [](tle::SignalOpKind kind, std::optional<Value> value,
         tle::SyncScope scope) {
        if (auto err = tle::Signal::verifySignalOp(
                kind, value.value_or(Value()), scope)) {
          throw py::value_error(*err);
        }
      },
      py::arg("kind"), py::arg("value") = py::none(),
      py::arg("scope") = tle::SyncScope::SYSTEM,
      "Validate a signal op's (kind, value, scope) combination; returns an "
      "error message or None");
  m.def(
      "verify_signal_wait",
      [](tle::SignalWaitKind kind, std::optional<Value> target,
         tle::MemoryOrder order) {
        if (auto err = tle::Signal::verifySignalWaitOp(
                kind, target.value_or(Value()), order)) {
          throw py::value_error(*err);
        }
      },
      py::arg("kind"), py::arg("target") = py::none(),
      py::arg("order") = tle::MemoryOrder::ACQUIRE,
      "Validate a signal_wait op's (kind, target, order) combination; "
      "returns an error message or None");
}

// Builder methods for the distributed ops, attached to TritonOpBuilder.
void addBuilderBindings(py::class_<TritonOpBuilder> &builderClass) {
  builderClass
      .def("create_distributed_barrier",
           [](TritonOpBuilder &self) -> void {
             self.create<tle::DistributedBarrierOp>(
                 Value(), StringAttr(), StringAttr(), tle::MemoryOrderAttr(),
                 StringAttr(), IntegerAttr(), IntegerAttr(),
                 tle::SyncScopeAttr(), IntegerAttr(), DenseI32ArrayAttr(),
                 DenseI32ArrayAttr(), DenseI32ArrayAttr(), DenseI32ArrayAttr());
           })
      .def(
          "create_distributed_barrier",
          [](TritonOpBuilder &self, std::optional<Value> src,
             size_t barrier_index = 0, const std::string &space = "device",
             const std::string &group_kind = "block",
             tle::MemoryOrder order = tle::MemoryOrder::ACQ_REL,
             const std::string &barrier_kind = "sync", size_t context_id = 0,
             tle::SyncScope memory_scope = tle::SyncScope::SYSTEM) -> void {
            auto &builder = self.getBuilder();
            auto getOptStrAttr = [&](const std::string &s) -> StringAttr {
              return s.empty() ? StringAttr() : builder.getStringAttr(s);
            };
            auto spaceAttr = getOptStrAttr(space);
            auto kindAttr = getOptStrAttr(group_kind);
            auto orderAttr = builder.getAttr<tle::MemoryOrderAttr>(order);
            auto barrierTypeAttr = getOptStrAttr(barrier_kind);
            auto memoryScopeAttr =
                builder.getAttr<tle::SyncScopeAttr>(memory_scope);
            auto barrierIndexAttr =
                builder.getI32IntegerAttr(static_cast<int32_t>(barrier_index));
            auto contextIdAttr =
                builder.getI32IntegerAttr(static_cast<int32_t>(context_id));

            self.create<tle::DistributedBarrierOp>(
                src.value_or(Value()), spaceAttr, barrierTypeAttr, orderAttr,
                kindAttr, barrierIndexAttr, contextIdAttr, memoryScopeAttr,
                IntegerAttr(), DenseI32ArrayAttr(), DenseI32ArrayAttr(),
                DenseI32ArrayAttr(), DenseI32ArrayAttr());
          },
          py::arg("src") = py::none(), py::arg("barrier_index"),
          py::arg("space"), py::arg("group_kind"), py::arg("order"),
          py::arg("barrier_kind"), py::arg("context_id") = 0,
          py::arg("memory_scope") = "system")
      .def(
          "create_signal",
          [](TritonOpBuilder &self, Value comm, Value peer, Value slotId,
             std::optional<Value> value, tle::SignalOpKind signalOp,
             tle::FlagCXTeamKind teamKind, tle::FlagCXCoopKind coopKind,
             int32_t contextIdx, tle::SyncScope scope) -> void {
            auto &builder = self.getBuilder();
            if (auto err = tle::Signal::verifySignalOp(
                    signalOp, value.value_or(Value()), scope))
              throw py::value_error(*err);
            self.create<tle::SignalOp>(
                comm, peer, slotId, value.value_or(Value()),
                builder.getAttr<tle::SignalOpKindAttr>(signalOp),
                builder.getAttr<tle::FlagCXTeamKindAttr>(teamKind),
                builder.getAttr<tle::FlagCXCoopKindAttr>(coopKind),
                builder.getI32IntegerAttr(contextIdx),
                builder.getAttr<tle::SyncScopeAttr>(scope));
          },
          py::arg("comm"), py::arg("peer"), py::arg("slot_id"),
          py::arg("value"), py::arg("signal_op"), py::arg("team_kind"),
          py::arg("coop_kind"), py::arg("context_idx"), py::arg("scope"),
          "Create a standalone remote signal operation")
      .def(
          "create_signal_wait",
          [](TritonOpBuilder &self, Value comm_dev_ptr, Value slot_id,
             tle::SignalWaitKind wait_kind, std::optional<Value> target,
             tle::FlagCXCoopKind coop_kind, int32_t context_idx,
             tle::MemoryOrder order) -> void {
            auto &builder = self.getBuilder();
            if (auto err = tle::Signal::verifySignalWaitOp(
                    wait_kind, target.value_or(Value()), order))
              throw py::value_error(*err);
            auto wait_kind_attr =
                builder.getAttr<tle::SignalWaitKindAttr>(wait_kind);
            auto coop_kind_attr =
                builder.getAttr<tle::FlagCXCoopKindAttr>(coop_kind);
            auto context_idx_attr = builder.getI32IntegerAttr(context_idx);
            auto order_attr = builder.getAttr<tle::MemoryOrderAttr>(order);
            self.create<tle::SignalWaitOp>(
                comm_dev_ptr, slot_id, wait_kind_attr, target.value_or(Value()),
                coop_kind_attr, context_idx_attr, order_attr);
          },
          py::arg("comm"), py::arg("slot_id"), py::arg("wait_kind"),
          py::arg("target"), py::arg("coop_kind"), py::arg("context_idx"),
          py::arg("order"), "Create a standalone remote signal_wait operation")
      .def(
          "create_distributed_barrier",
          [](TritonOpBuilder &self, const std::string &groupKind,
             const std::vector<int32_t> &groupShape,
             const std::vector<int32_t> &groupAxes,
             const std::vector<int32_t> &groupMask,
             const std::vector<int32_t> &groupDomainShape) -> void {
            auto &builder = self.getBuilder();
            auto *ctx = builder.getContext();
            StringAttr kindAttr;
            IntegerAttr rankAttr;
            DenseI32ArrayAttr shapeAttr;
            DenseI32ArrayAttr axesAttr;
            DenseI32ArrayAttr maskAttr;
            DenseI32ArrayAttr domainShapeAttr;

            if (!groupKind.empty()) {
              kindAttr = builder.getStringAttr(groupKind);
            }
            // Only materialize subgroup metadata when provided.
            // This allows kind-only barriers (e.g. group_kind="grid").
            if (!groupShape.empty() || !groupAxes.empty() ||
                !groupMask.empty() || !groupDomainShape.empty()) {
              rankAttr = builder.getI32IntegerAttr(
                  static_cast<int32_t>(groupShape.size()));
              if (!groupShape.empty()) {
                shapeAttr = DenseI32ArrayAttr::get(ctx, groupShape);
              }
              if (!groupAxes.empty()) {
                axesAttr = DenseI32ArrayAttr::get(ctx, groupAxes);
              }
              if (!groupMask.empty()) {
                maskAttr = DenseI32ArrayAttr::get(ctx, groupMask);
              }
              if (!groupDomainShape.empty()) {
                domainShapeAttr = DenseI32ArrayAttr::get(ctx, groupDomainShape);
              }
            }

            self.create<tle::DistributedBarrierOp>(
                Value(), StringAttr(), StringAttr(), tle::MemoryOrderAttr(),
                kindAttr, IntegerAttr(), IntegerAttr(), tle::SyncScopeAttr(),
                rankAttr, shapeAttr, axesAttr, maskAttr, domainShapeAttr);
          },
          py::arg("group_kind"), py::arg("group_shape"), py::arg("group_axes"),
          py::arg("group_mask"),
          py::arg("group_domain_shape") = std::vector<int32_t>{})
      .def(
          "create_remote_pointers",
          [](TritonOpBuilder &self, Type resultTy, std::optional<Value> src,
             Value shardId, const std::string &space,
             std::optional<Value> offset, std::optional<Value> comm,
             std::optional<int64_t> contextId,
             std::optional<tle::FlagCXCoopKind> coopKind, bool transfer,
             std::optional<tle::MemoryOrder> order) -> OpState {
            auto &builder = self.getBuilder();
            static const std::unordered_set<std::string> valid = {
                "cluster", "chiplet", "device", "node"};
            if (valid.find(space) == valid.end()) {
              throw std::invalid_argument(
                  "Invalid space: " + space +
                  ". Expected one of: cluster, chiplet, device, node.");
            }

            auto spaceAttr = builder.getStringAttr(space);
            IntegerAttr contextIdAttr =
                contextId ? builder.getI32IntegerAttr(
                                static_cast<int32_t>(*contextId))
                          : IntegerAttr();
            tle::FlagCXCoopKindAttr coopKindAttr =
                coopKind ? builder.getAttr<tle::FlagCXCoopKindAttr>(*coopKind)
                         : tle::FlagCXCoopKindAttr();
            tle::MemoryOrderAttr orderAttr =
                order ? builder.getAttr<tle::MemoryOrderAttr>(*order)
                      : tle::MemoryOrderAttr();
            return self.create<tle::RemotePointersOp>(
                resultTy, src.value_or(Value()), comm.value_or(Value()),
                shardId, spaceAttr, offset.value_or(Value()), contextIdAttr,
                coopKindAttr, transfer ? builder.getUnitAttr() : UnitAttr(),
                orderAttr);
          },
          py::arg("resultTy"), py::arg("src") = py::none(), py::arg("shardId"),
          py::arg("space"), py::arg("offset") = py::none(),
          py::arg("comm") = py::none(), py::arg("context_id") = py::none(),
          py::arg("coop_kind") = py::none(), py::arg("transfer") = false,
          py::arg("order") = py::none())
      .def("get_device_id",
           [](TritonOpBuilder &self, Type resultTy,
              std::optional<Value> src) -> Value {
             auto &builder = self.getBuilder();
             return self.create<tle::GetDeviceIdOp>(resultTy,
                                                    src.value_or(Value()));
           })
      .def("get_world_rank",
           [](TritonOpBuilder &self, Type resultTy, Value src) -> Value {
             auto &builder = self.getBuilder();
             return self.create<tle::GetWorldRankOp>(resultTy, src);
           })
      .def("get_n_pes",
           [](TritonOpBuilder &self, Type resultTy,
              std::optional<Value> src) -> Value {
             auto &builder = self.getBuilder();
             return self.create<tle::GetNumPesOp>(resultTy,
                                                  src.value_or(Value()));
           });
}

void initBindings(py::module &m, py::class_<TritonOpBuilder> &builderClass) {
  // def_submodule() returns a temporary, so the submodules need names.
  py::module attrModule = m.def_submodule("attr");
  py::module utilsModule = m.def_submodule("utils");
  addAttrBindings(attrModule);
  addUtilsBindings(utilsModule);
  addBuilderBindings(builderClass);
}

} // namespace tle_flagcx_bindings
