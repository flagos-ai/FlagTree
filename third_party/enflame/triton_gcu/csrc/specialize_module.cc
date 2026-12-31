// Copyright 2024-2026 Enflame. All Rights Reserved.
#include <pybind11/pybind11.h>

void init_native_specialize(pybind11::module &m);

PYBIND11_MODULE(_triton_specialize, m) { init_native_specialize(m); }
