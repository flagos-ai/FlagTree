# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
# Build public FLIR's C++ libraries; it retains the TRITON_SHARED_* names.
set(TRITON_SHARED_SOURCE_DIR "${PROJECT_SOURCE_DIR}/third_party/flir")
set(TRITON_SHARED_BINARY_DIR "${PROJECT_BINARY_DIR}/third_party/flir")
set(TRITON_SHARED_BUILD_CPU_BACKEND OFF)
set(FLIR_BUILD_INCUBATED OFF)
# The pinned FLIR revision links against the Registrar target alias.
if(NOT TARGET Registrar)
  add_library(Registrar ALIAS Common)
endif()
add_subdirectory("${TRITON_SHARED_SOURCE_DIR}" "${TRITON_SHARED_BINARY_DIR}")

# FLIR e64025a's common analysis accepts lane masks in MaskState::dims, but
# tts.load/store require scalar index extents. Preserve these memory operations
# for EVAS's subsequent unstructured lowering. Build a guarded source copy so
# configuring EVAS never changes an existing dependency checkout.
set(evas_flir_analysis "${TRITON_SHARED_SOURCE_DIR}/lib/AnalysisStructured/PtrAnalysis.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${evas_flir_analysis}")
file(READ "${evas_flir_analysis}" evas_flir_analysis_text)
set(evas_flir_mask_assignment "    dims = mstate.dims;")
string(REGEX MATCHALL "dims = mstate[.]dims" evas_flir_mask_sites "${evas_flir_analysis_text}")
list(LENGTH evas_flir_mask_sites evas_flir_mask_site_count)
if(NOT evas_flir_mask_site_count EQUAL 2)
  message(FATAL_ERROR "Review the EVAS lane-mask compatibility guard for this FLIR revision")
endif()
string(REPLACE "${evas_flir_mask_assignment}"
  "    // Lane masks are not rectangular load/store extents.\n    if (mstate.hasNonContinuousDim())\n      return failure();\n${evas_flir_mask_assignment}"
  evas_flir_analysis_text "${evas_flir_analysis_text}")
set(evas_flir_guarded_analysis "${CMAKE_CURRENT_BINARY_DIR}/flir/PtrAnalysis.cpp")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/flir")
if(EXISTS "${evas_flir_guarded_analysis}")
  file(READ "${evas_flir_guarded_analysis}" evas_flir_previous_analysis)
endif()
if(NOT evas_flir_previous_analysis STREQUAL evas_flir_analysis_text)
  file(WRITE "${evas_flir_guarded_analysis}" "${evas_flir_analysis_text}")
endif()
get_target_property(evas_flir_analysis_sources TritonSharedAnalysisStructured SOURCES)
set(evas_flir_guarded_sources "")
set(evas_flir_analysis_replaced FALSE)
foreach(evas_flir_source IN LISTS evas_flir_analysis_sources)
  if(evas_flir_source STREQUAL "PtrAnalysis.cpp" OR
     evas_flir_source STREQUAL evas_flir_analysis)
    list(APPEND evas_flir_guarded_sources "${evas_flir_guarded_analysis}")
    set(evas_flir_analysis_replaced TRUE)
  else()
    list(APPEND evas_flir_guarded_sources "${evas_flir_source}")
  endif()
endforeach()
if(NOT evas_flir_analysis_replaced)
  message(FATAL_ERROR "Cannot locate FLIR's common pointer analysis source for the EVAS lane-mask guard")
endif()
set_property(TARGET TritonSharedAnalysisStructured PROPERTY SOURCES "${evas_flir_guarded_sources}")

# FLIR e64025a's MaskState::addStateScalar/subStateScalar mistakenly shift
# lane-index `offsets` by value-space scalars (corrupting non-range dims and
# emitting `0 - scalar` that underflows EvoFC's unsigned size_t index lowering),
# MaskState::parseCmp(sge) subtracts `rhs - start` in index type before
# clamping, and MaskState::parseSplat rejects dynamic scalar i1 masks instead
# of modeling them as [0, select(cond, dim, 0)) intervals (forcing i64-offset
# loads into unstructured gather which EvoFC cannot select in i64). Guard a
# build-dir copy of MaskAnalysis.cpp without mutating the pinned FLIR checkout.
set(evas_flir_mask_analysis "${TRITON_SHARED_SOURCE_DIR}/lib/Analysis/MaskAnalysis.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${evas_flir_mask_analysis}")
file(READ "${evas_flir_mask_analysis}" evas_flir_mask_analysis_text)

set(evas_flir_add_scalar_old
"  // Adding `scalar` to every lane value shifts a valid interval [lo, hi) in\n  // value space to [lo - scalar, hi - scalar). Clamp the lower bound at 0.\n  for (auto &off : offsets)\n    off = maxOFRs(subOFRs(off, scalar, loc, builder),\n                  builder.getIndexAttr(0), loc, builder);")
string(FIND "${evas_flir_mask_analysis_text}" "${evas_flir_add_scalar_old}" evas_flir_add_scalar_pos)
if(evas_flir_add_scalar_pos EQUAL -1)
  message(FATAL_ERROR "Review the EVAS addStateScalar mask-offset guard for this FLIR revision")
endif()
string(REPLACE "${evas_flir_add_scalar_old}"
  "  // Adding `scalar` shifts value-space [start, end) without altering\n  // lane-index offsets."
  evas_flir_mask_analysis_text "${evas_flir_mask_analysis_text}")

set(evas_flir_sub_scalar_old
"  // Subtracting `scalar` shifts the interval to [lo + scalar, hi + scalar).\n  for (auto &off : offsets)\n    off = addOFRs(off, scalar, loc, builder);")
string(FIND "${evas_flir_mask_analysis_text}" "${evas_flir_sub_scalar_old}" evas_flir_sub_scalar_pos)
if(evas_flir_sub_scalar_pos EQUAL -1)
  message(FATAL_ERROR "Review the EVAS subStateScalar mask-offset guard for this FLIR revision")
endif()
string(REPLACE "${evas_flir_sub_scalar_old}"
  "  // Subtracting `scalar` shifts value-space [start, end) without altering\n  // lane-index offsets."
  evas_flir_mask_analysis_text "${evas_flir_mask_analysis_text}")

set(evas_flir_sge_old
"    auto fullDim = lhsState.dims[cmpDim];\n    newOffset = subOFRs(rhsState.scalar, lhsState.start, loc, builder);\n    newOffset = maxOFRs(newOffset, builder.getIndexAttr(0), loc, builder);\n    newOffset = minOFRs(newOffset, fullDim, loc, builder);\n    newDim = subOFRs(fullDim, newOffset, loc, builder);\n    newOffset = canonicalizeEmptyInterval(newDim, newOffset, builder);")
string(FIND "${evas_flir_mask_analysis_text}" "${evas_flir_sge_old}" evas_flir_sge_pos)
if(evas_flir_sge_pos EQUAL -1)
  message(FATAL_ERROR "Review the EVAS sge signed-clamp mask guard for this FLIR revision")
endif()
set(evas_flir_sge_new
"    // Clamp rhs to [start, end] in signed i64 before converting to index so\n    // EvoFC's unsigned size_t index lowering never underflows.\n    auto fullDim = lhsState.dims[cmpDim];\n    auto rhsInt = getIntAttr(rhsState.scalar);\n    auto startInt = getIntAttr(lhsState.start);\n    auto endInt = getIntAttr(lhsState.end);\n    auto dimInt = getIntAttr(fullDim);\n    if (rhsInt && startInt && endInt && dimInt) {\n      int64_t offVal = 0;\n      if (*rhsInt >= *endInt)\n        offVal = *dimInt;\n      else if (*rhsInt > *startInt)\n        offVal = *rhsInt - *startInt;\n      int64_t dimVal = *dimInt - offVal;\n      newOffset = builder.getIndexAttr(dimVal == 0 ? 0 : offVal);\n      newDim = builder.getIndexAttr(dimVal);\n    } else {\n      auto i64Ty = builder.getI64Type();\n      auto toI64 = [&](OpFoldResult ofr) -> Value {\n        if (auto cst = getIntAttr(ofr))\n          return arith::ConstantOp::create(builder, loc,\n                                           builder.getI64IntegerAttr(*cst));\n        return arith::IndexCastOp::create(builder, loc, i64Ty,\n                                          ofrToIndexValue(ofr, loc, builder));\n      };\n      Value rhs64 = toI64(rhsState.scalar);\n      Value start64 = toI64(lhsState.start);\n      Value end64 = toI64(lhsState.end);\n      Value fullDim64 = toI64(fullDim);\n      Value lo64 = arith::MaxSIOp::create(builder, loc, rhs64, start64);\n      lo64 = arith::MinSIOp::create(builder, loc, lo64, end64);\n      Value off64 = arith::SubIOp::create(builder, loc, lo64, start64);\n      Value dim64 = arith::SubIOp::create(builder, loc, fullDim64, off64);\n      Value zero64 = arith::ConstantOp::create(builder, loc,\n                                               builder.getI64IntegerAttr(0));\n      Value isEmpty = arith::CmpIOp::create(\n          builder, loc, arith::CmpIPredicate::eq, dim64, zero64);\n      off64 = arith::SelectOp::create(builder, loc, isEmpty, zero64, off64);\n      newOffset = arith::IndexCastOp::create(builder, loc,\n                                             builder.getIndexType(), off64)\n                      .getResult();\n      newDim = arith::IndexCastOp::create(builder, loc, builder.getIndexType(),\n                                          dim64)\n                   .getResult();\n    }")
string(REPLACE "${evas_flir_sge_old}" "${evas_flir_sge_new}"
  evas_flir_mask_analysis_text "${evas_flir_mask_analysis_text}")

set(evas_flir_bcast_old
"    else if (srcShape[i] < dstShape[i]) {\n      this->dims[i] = builder.getIndexAttr(dstShape[i]);\n      this->offsets[i] = builder.getIndexAttr(0);\n    } else")
string(FIND "${evas_flir_mask_analysis_text}" "${evas_flir_bcast_old}" evas_flir_bcast_pos)
if(evas_flir_bcast_pos EQUAL -1)
  message(FATAL_ERROR "Review the EVAS parseBroadcast mask-dim guard for this FLIR revision")
endif()
set(evas_flir_bcast_new
"    else if (srcShape[i] < dstShape[i]) {\n      auto curDim = getIntAttr(this->dims[i]);\n      if (curDim && curDim.value() == srcShape[i]) {\n        this->dims[i] = builder.getIndexAttr(dstShape[i]);\n      } else if (curDim && curDim.value() == 0) {\n        this->dims[i] = builder.getIndexAttr(0);\n      } else if (srcShape[i] == 1) {\n        this->dims[i] = mulOFRs(this->dims[i],\n                                builder.getIndexAttr(dstShape[i]), loc,\n                                builder);\n      } else {\n        return failure();\n      }\n      this->offsets[i] = builder.getIndexAttr(0);\n    } else")
string(REPLACE "${evas_flir_bcast_old}" "${evas_flir_bcast_new}"
  evas_flir_mask_analysis_text "${evas_flir_mask_analysis_text}")

set(evas_flir_splat_old
"  // A boolean splat is a lane predicate, which the interval model cannot\n  // express: `minStates` only intersects dims and ignores `scalar`, so the\n  // predicate would be silently dropped and the whole tile accessed anyway.\n  // Reject it so PtrAnalysis falls back to gather/scatter. Only a literal\n  // `true` splat really means \"all lanes valid\".\n  if (src.getType().isInteger(1)) {\n    bool isConstTrue = false;\n    if (auto constOp = src.getDefiningOp<arith::ConstantOp>())\n      if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue()))\n        isConstTrue = !intAttr.getValue().isZero();\n    if (!isConstTrue) {\n      InFlightDiagnostic diag =\n          splatOp->emitWarning(\"scalar boolean mask is not supported by the \"\n                               \"structured interval model; using gather/scatter\");\n      return failure();\n    }\n  }")
string(FIND "${evas_flir_mask_analysis_text}" "${evas_flir_splat_old}" evas_flir_splat_pos)
if(evas_flir_splat_pos EQUAL -1)
  message(FATAL_ERROR "Review the EVAS parseSplat scalar-bool mask guard for this FLIR revision")
endif()
set(evas_flir_splat_new
"  // A scalar boolean splat is a uniform prefix interval: [0, s) when true,\n  // [0, 0) when false. Keep it in the structured interval model without\n  // setting `scalar` so `parseAnd` intersects every axis via `minStates`.\n  if (src.getType().isInteger(1)) {\n    if (auto constOp = src.getDefiningOp<arith::ConstantOp>()) {\n      if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {\n        bool val = !intAttr.getValue().isZero();\n        for (auto s : dstShape) {\n          this->dims.push_back(builder.getIndexAttr(val ? s : 0));\n          this->offsets.push_back(builder.getIndexAttr(0));\n        }\n        return success();\n      }\n    }\n    Value zero = arith::ConstantIndexOp::create(builder, loc, 0);\n    for (auto s : dstShape) {\n      Value full = arith::ConstantIndexOp::create(builder, loc, s);\n      Value dim = arith::SelectOp::create(builder, loc, src, full, zero);\n      this->dims.push_back(dim);\n      this->offsets.push_back(builder.getIndexAttr(0));\n    }\n    return success();\n  }")
string(REPLACE "${evas_flir_splat_old}" "${evas_flir_splat_new}"
  evas_flir_mask_analysis_text "${evas_flir_mask_analysis_text}")

set(evas_flir_guarded_mask_analysis "${CMAKE_CURRENT_BINARY_DIR}/flir/MaskAnalysis.cpp")
if(EXISTS "${evas_flir_guarded_mask_analysis}")
  file(READ "${evas_flir_guarded_mask_analysis}" evas_flir_previous_mask_analysis)
endif()
if(NOT evas_flir_previous_mask_analysis STREQUAL evas_flir_mask_analysis_text)
  file(WRITE "${evas_flir_guarded_mask_analysis}" "${evas_flir_mask_analysis_text}")
endif()
get_target_property(evas_flir_mask_sources TritonSharedAnalysis SOURCES)
set(evas_flir_guarded_mask_sources "")
set(evas_flir_mask_replaced FALSE)
foreach(evas_flir_source IN LISTS evas_flir_mask_sources)
  if(evas_flir_source STREQUAL "MaskAnalysis.cpp" OR
     evas_flir_source STREQUAL evas_flir_mask_analysis)
    list(APPEND evas_flir_guarded_mask_sources "${evas_flir_guarded_mask_analysis}")
    set(evas_flir_mask_replaced TRUE)
  else()
    list(APPEND evas_flir_guarded_mask_sources "${evas_flir_source}")
  endif()
endforeach()
if(NOT evas_flir_mask_replaced)
  message(FATAL_ERROR "Cannot locate FLIR's mask analysis source for the EVAS mask-offset guard")
endif()
set_property(TARGET TritonSharedAnalysis PROPERTY SOURCES "${evas_flir_guarded_mask_sources}")
