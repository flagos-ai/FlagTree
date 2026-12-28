# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT

add_triton_library(EvasIR
  EvasDialect.cpp
  EvasOps.cpp

  DEPENDS
  EvasTableGen

  LINK_LIBS PUBLIC
  MLIRIR
)
