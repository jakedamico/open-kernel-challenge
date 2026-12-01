#!/bin/bash
# Offline, CPU-only sm_90a compile of a module in the judge image, as load_inline builds it (torch's include
# paths and flags, the CuTe/CUTLASS include root that cuda/common/build.py picks), then ptxas's resource report
# and the SASS census from cuda/verify. Nothing runs on a GPU.
#
#   docker run --rm -v <repo>:/work -v <outdir>:/out -w /work <image> \
#       bash kernels/muse_attention_decode/cuda/common/compile_offline.sh <file.cu> [extra nvcc flags, e.g. -DOKC_HOPPER_CUTLASS=0]
#
# The source may `#include "okc_hopper.cuh"`: this directory is on the include path here, and build.embed()
# inlines it for a single-file submission.
set -u
SRC=${1:-kernels/muse_attention_decode/cuda/common/selftest.cu}
shift || true
EXTRA="$*"
OUT=${OUT:-/out}
NAME=$(basename "$SRC" .cu)
TAG=$(echo "$EXTRA" | tr -c 'A-Za-z0-9' '_' | sed 's/_*$//')
mkdir -p "$OUT"
COMMON_DIR=$(cd "$(dirname "$0")" && pwd)
read -r INC PYINC COMMON CUTLASS <<< "$(cd /work && python3 -I -c "
import sys; sys.path.insert(0, 'kernels/muse_attention_decode/cuda/common')
from torch.utils.cpp_extension import include_paths, COMMON_NVCC_FLAGS
import sysconfig, build
print(','.join(include_paths(device_type='cuda')), sysconfig.get_paths()['include'], ','.join(COMMON_NVCC_FLAGS), ','.join(build.cutlass_include()) or '-')
")"
IFLAGS="-I$COMMON_DIR"
for d in ${INC//,/ } $PYINC; do IFLAGS="$IFLAGS -isystem $d"; done
[ "$CUTLASS" != "-" ] && IFLAGS="$IFLAGS -I$CUTLASS"
FLAGS="-DTORCH_EXTENSION_NAME=okc_$NAME -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=1 $IFLAGS ${COMMON//,/ } --compiler-options -fPIC -std=c++20 -O3 -gencode=arch=compute_90a,code=sm_90a --expt-relaxed-constexpr $EXTRA"
echo "nvcc: $(nvcc --version | tail -1) | cutlass include: $CUTLASS | extra: ${EXTRA:-none}"
T0=$(date +%s.%N)
nvcc $FLAGS -Xptxas -v -c "$SRC" -o "$OUT/$NAME$TAG.o" > "$OUT/compile_stdout$TAG.txt" 2> "$OUT/compile_stderr$TAG.txt"
RC=$?
T1=$(date +%s.%N)
echo "compile: exit $RC in $(awk "BEGIN{printf \"%.1f\", $T1-$T0}") s"
if [ $RC -ne 0 ]; then
  echo "---- errors"
  grep -v "warning #" "$OUT/compile_stderr$TAG.txt" | grep -B2 -A6 -i "error" | head -80
  exit $RC
fi
echo "---- ptxas"
grep -E "Function properties|Used [0-9]+ registers|spill|C7515" "$OUT/compile_stderr$TAG.txt" | head -40
cuobjdump -sass "$OUT/$NAME$TAG.o" > "$OUT/$NAME$TAG.sass" 2> /dev/null
cuobjdump -res-usage "$OUT/$NAME$TAG.o" > "$OUT/$NAME$TAG.res" 2> /dev/null
echo "---- census"
python3 -I /work/kernels/muse_attention_decode/cuda/verify/sass_census.py "$OUT/$NAME$TAG.sass" "$OUT/$NAME$TAG.res" | head -40
