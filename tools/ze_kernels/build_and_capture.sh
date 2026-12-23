#!/usr/bin/env bash
# Build-time only: compiles Aurex DG2 AOT kernels and captures native modules.
# Runtime inference does not use any C++ library or script from this directory.
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SRC_DIR/../.." && pwd)"
ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
AUREX_DIR="${AUREX_DIR:-}"
AUREX_BUILD="${AUREX_BUILD:-$REPO_ROOT/target/aurex-aot}"
WORK="${WORK:-$REPO_ROOT/target/ze_kernels}"
OUT="${OUT:-$WORK/out}"

if [ -z "$AUREX_DIR" ] || [ ! -d "$AUREX_DIR/src" ]; then
    echo "请设置 AUREX_DIR 指向 Aurex 源码目录（构建期参考，不会链接进运行时）" >&2
    exit 1
fi

C="$ONEAPI_ROOT/opt/intel/oneapi/compiler/${ONEAPI_COMPILER_VER:-latest}"
TBB_LIB="$(ls -d "$ONEAPI_ROOT"/opt/intel/oneapi/tbb/*/lib/intel64/gcc4.8 | head -1)"
export PATH="$C/bin:$C/bin/compiler:$PATH"
export LD_LIBRARY_PATH="$C/lib:$C/lib/x86_64-linux-gnu:$TBB_LIB:${LD_LIBRARY_PATH:-}"

mkdir -p "$WORK" "$OUT"

g++ -O2 -shared -fPIC -std=c++17 \
    -I"$ONEAPI_ROOT/l0dev/include" \
    "$SRC_DIR/l0_capture.cpp" -o "$WORK/l0_capture.so" -ldl

FINALIZER="-Xfinalizer -SBIDBundle -Xfinalizer -SWSBDepReduction -Xfinalizer -nopresched -Xfinalizer -twoSrcBundleBCR"
XS="-device dg2 -options \"-ze-intel-enable-auto-large-GRF-mode $FINALIZER\""

icpx -O2 -std=c++20 -fno-fast-math \
    -c -fsycl -fsycl-targets=spir64_gen -fno-sycl-rdc \
    -fsycl-device-code-split=per_kernel \
    -Xs "$XS" \
    -I"$AUREX_DIR/include" -I"$AUREX_DIR/src" \
    -I"$SRC_DIR" -I"$ONEAPI_ROOT/l0dev/include" \
    "$SRC_DIR/capture_driver.cpp" -o "$WORK/capture_driver.o"

icpx -O2 -fsycl \
    "$WORK/capture_driver.o" \
    -Wl,--whole-archive "$AUREX_BUILD/libaurex.a" -Wl,--no-whole-archive \
    -L"$ONEAPI_ROOT/l0dev/lib" -lze_loader \
    -Wl,-rpath,"$C/lib" -Wl,-rpath,"$C/lib/x86_64-linux-gnu" \
    -o "$WORK/capture_driver"

LD_PRELOAD="$WORK/l0_capture.so" "$WORK/capture_driver" "$OUT"

# Static native module extraction (covers all SYCL kernels as well).
mkdir -p "$WORK/static"
echo 'int main(){return 0;}' > "$WORK/dummy_main.cpp"
icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device dg2" "$WORK/dummy_main.cpp" \
    -Wl,--whole-archive "$AUREX_BUILD/libaurex.a" -Wl,--no-whole-archive \
    -L"$ONEAPI_ROOT/l0dev/lib" -lze_loader -o "$WORK/aurex_full_exec"
(cd "$WORK/static" && clang-offload-extract "$WORK/aurex_full_exec" --stem=aurex >/dev/null 2>&1)
(cd "$WORK/static" && clang-offload-extract "$WORK/capture_driver" --stem=driver >/dev/null 2>&1)
echo "static modules: $(ls "$WORK"/static/*.zebin "$WORK"/static/aurex.* "$WORK"/static/driver.* 2>/dev/null | wc -l)"
