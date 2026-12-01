#!/bin/bash
# Offline, CPU-only sm_90a compile of the verify kernel in the judge image: cuda/common/compile_offline.sh with
# this kernel as the source (torch's include paths and flags, the image's CuTe/CUTLASS root for the header's CUTLASS
# backend, ptxas's report and the SASS census). Pass -DOKC_HOPPER_CUTLASS=0 for the inline-PTX backend.
#
#   docker run --rm -v <repo>:/work -v <outdir>:/out -w /work <image> \
#       bash kernels/muse_attention_decode/cuda/verify/compile.sh [extra nvcc flags]
exec bash "$(dirname "$0")/../common/compile_offline.sh" kernels/muse_attention_decode/cuda/verify/verify_kernel.cu "$@"
