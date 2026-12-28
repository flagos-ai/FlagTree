// Copyright 2025-     FlagOS Contributors
// SPDX-License-Identifier: MIT

#ifndef EVAS_TOOLS_REGISTEREVASDIALECTS_H
#define EVAS_TOOLS_REGISTEREVASDIALECTS_H

namespace mlir {
class DialectRegistry;
} // namespace mlir

namespace mlir::triton::evas {
// Shared by the Python frontend and the command-line optimizer. Does not
// register global command-line passes or options.
void registerEvasDialects(DialectRegistry &registry);
} // namespace mlir::triton::evas

#endif // EVAS_TOOLS_REGISTEREVASDIALECTS_H
