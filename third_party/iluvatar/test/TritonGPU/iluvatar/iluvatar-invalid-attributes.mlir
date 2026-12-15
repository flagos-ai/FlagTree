// RUN: triton-opt %s -split-input-file -verify-diagnostics

// expected-error@+1 {{Iluvatar MMA result layout only supports a 16x16 instruction tile}}
#mma = #ttg.iluvatar_mma<{versionMajor = 1, versionMinor = 0, warpsPerCTA = [1, 1], instrShape = [32, 16, 16]}>
