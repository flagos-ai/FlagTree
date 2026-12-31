#!/bin/bash
# Build reference_cpp/op.cpp and run it on the QCS8550 board. Uses the toolchain, FTT headers and FastRPC files in ~/armfm.
set -e
cd "$(dirname "$0")"
HERE=$(pwd)
source "$HERE/../../runtime/env.sh"

FTT=$CLIKE_HEXAGON_ROOT/src/triton/flagmega/codegen/cpp/ftt/include
PIC=$HEXAGON_TOOLS_ROOT/target/hexagon/lib/v73/G0/pic
mkdir -p build

# QCS8550 has no IEEE-float HVX arithmetic, so build with qfloat and the noieee_v73.h compatibility layer.
"$HEXAGON_TOOLS_ROOT/bin/hexagon-clang++" \
  -mv73 -mhvx -mhvx-length=128B -mhvx-qfloat -mno-hvx-ieee-fp \
  -DFTT_HEXAGON_NOIEEE=1 -include "$FTT/ftt/arch/hexagon/noieee_v73.h" -G0 \
  -DFTT_HEXAGON_FASTRPC -I"$HEXAGON_SDK_ROOT/incs" -I"$HEXAGON_SDK_ROOT/incs/stddef" \
  -I"$HEXAGON_SDK_ROOT/rtos/qurt/computev73/include/qurt" \
  -fno-exceptions -fno-rtti -std=c++20 -O3 -fPIC -shared \
  -DFTT_ARCH_HEXAGON -I"$FTT" \
  "$HERE/reference_cpp/op.cpp" -o "$HERE/build/librms_norm_apply.so" \
  -nostdlib "$PIC/libgcc.a" -Wl,--no-as-needed "$PIC/libc.so"

clike_hexagon_run "$HERE/run_reference_cpp.py"
