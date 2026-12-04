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

# FLIR 4ad96ef's common analysis accepts lane masks in MaskState::dims, but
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

# MLIR's 1-to-N conversion checks that source materialization returns the
# requested tuple type. The pinned FLIR pass returns its first component.
set(evas_flir_structured_pass
  "${TRITON_SHARED_SOURCE_DIR}/lib/Conversion/TritonToStructured/TritonToStructuredPass.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${evas_flir_structured_pass}")
file(READ "${evas_flir_structured_pass}" evas_flir_structured_text)
set(evas_flir_materialization "Location loc) { return inputs[0]; };")
string(FIND "${evas_flir_structured_text}" "${evas_flir_materialization}" evas_flir_materialization_site)
if(evas_flir_materialization_site EQUAL -1)
  # Newer FLIR revisions materialize through a typed unrealized cast instead of
  # returning the first input. That already satisfies the 1-to-N materialization
  # requirement, so only reject revisions with neither form.
  string(FIND "${evas_flir_structured_text}"
    "inputs.front().getType() == resultType" evas_flir_materialization_fixed)
  if(evas_flir_materialization_fixed EQUAL -1)
    message(FATAL_ERROR "Review EVAS pointer tuple materialization for this FLIR revision")
  endif()
else()
  string(REPLACE "${evas_flir_materialization}" [=[Location loc) {
    return builder.create<UnrealizedConversionCastOp>(loc, resultType, inputs)
        .getResult(0);
  };]=] evas_flir_structured_text "${evas_flir_structured_text}")
endif()
# Restore the pointer projection before FLIR analyses the decomposed loops.
set(evas_flir_reconcile "    pm.addPass(mlir::createReconcileUnrealizedCastsPass());")
string(FIND "${evas_flir_structured_text}" "${evas_flir_reconcile}" evas_flir_reconcile_site)
if(evas_flir_reconcile_site EQUAL -1)
  message(FATAL_ERROR "Review EVAS pointer tuple projection for this FLIR revision")
endif()
string(REPLACE "${evas_flir_reconcile}" [=[
    moduleOp.walk([](UnrealizedConversionCastOp projection) {
      if (projection.getInputs().size() != 1 || projection.getNumResults() != 1)
        return;
      Value tuple = projection.getInputs().front();
      auto packed = tuple.getDefiningOp<UnrealizedConversionCastOp>();
      auto tupleType = dyn_cast<TupleType>(tuple.getType());
      if (!tupleType || !packed || packed.getInputs().empty())
        return;
      SmallVector<Type> componentTypes;
      tupleType.getFlattenedTypes(componentTypes);
      if (!llvm::equal(packed.getInputs().getTypes(), componentTypes))
        return;
      Value base = packed.getInputs().front();
      if (base.getType() != projection.getResult(0).getType())
        return;
      projection.getResult(0).replaceAllUsesWith(base);
      projection.erase();
      if (packed->use_empty())
        packed.erase();
    });
    pm.addPass(mlir::createReconcileUnrealizedCastsPass());]=]
  evas_flir_structured_text "${evas_flir_structured_text}")
set(evas_flir_guarded_structured "${CMAKE_CURRENT_BINARY_DIR}/flir/TritonToStructuredPass.cpp")
if(EXISTS "${evas_flir_guarded_structured}")
  file(READ "${evas_flir_guarded_structured}" evas_flir_previous_structured)
endif()
if(NOT evas_flir_previous_structured STREQUAL evas_flir_structured_text)
  file(WRITE "${evas_flir_guarded_structured}" "${evas_flir_structured_text}")
endif()
get_target_property(evas_flir_structured_sources TritonToStructured SOURCES)
list(TRANSFORM evas_flir_structured_sources REPLACE "^(.*/)?TritonToStructuredPass[.]cpp$"
  "${evas_flir_guarded_structured}")
if(NOT evas_flir_guarded_structured IN_LIST evas_flir_structured_sources)
  message(FATAL_ERROR "Cannot locate FLIR's structured pointer conversion source")
endif()
set_property(TARGET TritonToStructured PROPERTY SOURCES "${evas_flir_structured_sources}")
