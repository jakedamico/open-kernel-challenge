#!/bin/bash
# Offline, CPU-only compile of the decode kernel with the judge image's nvcc, exactly as torch's load_inline
# would build it (torch include paths and common flags), then the ptxas report and a SASS census of the
# main loops. Nothing runs on a GPU. Run inside the image with the repo at /work and an output dir at /out:
#
#   docker run --rm --network none -v <repo>:/work -v <outdir>:/out -w /work <image> \
#       bash kernels/muse_attention_decode/cuda/decode/compile.sh [path/to/kernel.cu] [sm_90a|sm_120]
#
set -u
SRC=${1:-kernels/muse_attention_decode/cuda/decode/decode_kernel.cu}
ARCH=${2:-sm_90a}
OUT=${OUT:-/out}
NAME=$(basename "$SRC" .cu)_$ARCH
mkdir -p "$OUT"
read -r INC PYINC COMMON <<< "$(python3 -I -c "
from torch.utils.cpp_extension import include_paths, COMMON_NVCC_FLAGS
import sysconfig
print(','.join(include_paths(device_type='cuda')), sysconfig.get_paths()['include'], ','.join(COMMON_NVCC_FLAGS))
" 2>/dev/null | tail -1)"
IFLAGS=""
for d in ${INC//,/ } $PYINC; do IFLAGS="$IFLAGS -isystem $d"; done
COMPUTE=${ARCH/sm_/compute_}
FLAGS="-I kernels/muse_attention_decode/cuda/common -DTORCH_EXTENSION_NAME=okc_decode -DTORCH_API_INCLUDE_EXTENSION_H -D_GLIBCXX_USE_CXX11_ABI=1 $IFLAGS ${COMMON//,/ } --compiler-options -fPIC -std=c++20 -O3 -gencode=arch=$COMPUTE,code=$ARCH --expt-relaxed-constexpr"
echo "nvcc: $(nvcc --version | tail -1) | $ARCH"
T0=$(date +%s.%N)
nvcc $FLAGS -Xptxas -v -c "$SRC" -o "$OUT/$NAME.o" > "$OUT/compile_stdout.txt" 2> "$OUT/compile_stderr.txt"
RC=$?
T1=$(date +%s.%N)
echo "compile: exit $RC in $(awk "BEGIN{printf \"%.1f\", $T1-$T0}") s"
if [ $RC -ne 0 ]; then
  echo "---- errors"
  grep -v "warning #" "$OUT/compile_stderr.txt" | grep -B2 -A6 -i "error" | head -120
  exit $RC
fi
echo "---- ptxas"
grep -E "Compiling entry|Function properties|Used [0-9]+ registers|spill|C7515|warning" "$OUT/compile_stderr.txt" | grep -v "declared but never referenced" | head -60
cuobjdump -sass "$OUT/$NAME.o" > "$OUT/$NAME.sass" 2> "$OUT/cuobjdump_err.txt"
cuobjdump -res-usage "$OUT/$NAME.o" > "$OUT/$NAME.res" 2>> "$OUT/cuobjdump_err.txt"
echo "---- resource usage"
grep -E "Function|REG" "$OUT/$NAME.res" | sed 's/_ZN4okcd13decode_kernelILi\([0-9]\)EEEvNS_6ParamsE/decode_kernel<\1>/' | head -20
echo "---- SASS census (whole file)"
python3 -I - "$OUT/$NAME.sass" <<'EOF'
import collections, re, sys
sass = open(sys.argv[1], encoding="utf-8", errors="replace").read()
for fn in re.split(r"\n\s*Function : ", sass)[1:]:
    name, body = fn.split("\n", 1)
    insts = [(int(m.group(1), 16), m.group(2).strip()) for m in re.finditer(r"/\*([0-9a-f]{4,})\*/\s+(.*?);", body)]
    ops = collections.Counter(re.sub(r"^@!?U?P[T0-9]+\s+", "", t).split()[0].split(".")[0] for _, t in insts)
    keys = ["HMMA", "LDGSTS", "LDS", "STS", "LDG", "STG", "RED", "ATOM", "F2FP", "MUFU", "PRMT", "SHFL", "BAR", "SYNCS", "DEPBAR", "BRA", "I2F", "FMUL", "FFMA", "FADD", "IMAD", "FMNMX"]
    short = re.sub(r"_ZN4okcd13decode_kernelILi(\d)EEEvNS_6ParamsE", r"decode_kernel<\1>", name.strip())
    print(f"{short}: {len(insts)} instructions; " + ", ".join(f"{k}:{ops[k]}" for k in keys if ops.get(k)))
    # the largest backward-branch loop: the consumer tile loop
    index = {a: i for i, (a, _) in enumerate(insts)}
    loops = []
    for i, (addr, t) in enumerate(insts):
        m = re.search(r"\bBRA\s+(?:0x)?([0-9a-f]+)", t)
        if m and "BRA" in t:
            tgt = int(m.group(1), 16)
            if tgt < addr and tgt in index:
                loops.append((i - index[tgt] + 1, index[tgt], i))
    loops.sort(reverse=True)
    for n, s, e in loops[:3]:
        body_ops = collections.Counter(re.sub(r"^@!?U?P[T0-9]+\s+", "", t).split()[0].split(".")[0] for _, t in insts[s:e + 1])
        print(f"   loop {insts[s][0]:#06x}-{insts[e][0]:#06x}: {n} instr; " + ", ".join(f"{k}:{body_ops[k]}" for k in keys if body_ops.get(k)))
EOF
