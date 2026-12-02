#!/bin/sh
# Build the native Tier-2 helper with GCC or Clang into the package folder: libej2k_t2.so (Linux) or
# libej2k_t2.dylib (macOS). Without it, Tier-2 runs on the GPU (slower for single-tile images; the samples are the
# same, and device_report() says which path runs and why). Not yet run on Linux or macOS: see docs.
set -e
cd "$(dirname "$0")/../native"
CXX=${CXX:-c++}
case "$(uname -s)" in
  Darwin) OUT=../src/exact_gpu_jpeg2000/libej2k_t2.dylib; SHARED="-dynamiclib" ;;
  *)      OUT=../src/exact_gpu_jpeg2000/libej2k_t2.so;    SHARED="-shared" ;;
esac
# -ffp-contract=off is not needed (Tier-2 is integer only) but keeps the build free of surprises.
$CXX -O2 -fPIC $SHARED -fvisibility=hidden -ffp-contract=off -o "$OUT" ej2k_t2.cpp
echo "built $OUT"
