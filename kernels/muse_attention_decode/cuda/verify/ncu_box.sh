#!/bin/bash
# Nsight Compute on the CUDA verify kernel, inside the box's `okc` container (it has CAP_SYS_ADMIN), under the
# harness's GPU lock (harness/remote.py: timing-class work must hold it). From the local repo:
#
#   python -m harness box sync
#   python -m harness box ssh -- docker exec okc bash /work/kernels/muse_attention_decode/cuda/verify/ncu_box.sh b32
#
# Prints the SpeedOfLight, memory, scheduler, warp-state and occupancy sections of the second launch and keeps
# the report at /work/runs/ncu_verify_<shape>.ncu-rep.
set -u
SHAPE=${1:-b32}
MODE=${2:-sections}   # sections: the overview pages; stalls: the warp-stall breakdown and pipe utilizations as raw metrics
cd /work
python3 - "$SHAPE" "$MODE" <<'EOF'
import subprocess, sys
sys.path.insert(0, "/work")
from harness.remote import gpu_lock
shape, mode = sys.argv[1], sys.argv[2]
STALLS = ["barrier", "long_scoreboard", "short_scoreboard", "wait", "mio_throttle", "math_pipe_throttle", "membar",
          "not_selected", "selected", "no_instruction", "dispatch_stall", "drain", "lg_throttle", "tex_throttle",
          "branch_resolving", "sleeping", "misc", "imc_miss"]
if mode == "stalls":
    metrics = [f"smsp__warp_issue_stalled_{s}_per_warp_active.pct" for s in STALLS]
    metrics += [f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio" for s in STALLS]
    metrics += ["smsp__inst_executed.sum", "smsp__issue_active.avg.pct_of_peak_sustained_active",
                "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
                "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
                "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
                "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
                "sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active",
                "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", "smsp__warps_active.avg.per_cycle_active",
                "dram__bytes_read.sum", "gpu__time_duration.sum"]
    opts = ["--metrics", ",".join(metrics)]
elif mode == "source":
    # Where the stalls sit: PC sampling by SASS offset (the module has no line info), top locations per stall reason.
    opts = ["--section", "SourceCounters", "--section", "WarpStateStats", "--import-source", "no"]
else:
    opts = ["--section", "SpeedOfLight", "--section", "MemoryWorkloadAnalysis", "--section", "SchedulerStats",
            "--section", "WarpStateStats", "--section", "Occupancy", "--section", "LaunchStats"]
cmd = ["ncu", "--kernel-name", "regex:verify_kernel", "--launch-skip", "1", "--launch-count", "1", *opts,
       "-f", "-o", f"/work/runs/ncu_verify_{shape}_{mode}",
       "python", "kernels/muse_attention_decode/cuda/verify/profile_box.py", "--shape", shape, "--launches", "3"]
with gpu_lock(f"cuda-verify ncu {shape} {mode}"):
    subprocess.run(cmd, check=False)
show = ["--page", "raw"] if mode == "stalls" else (["--page", "details", "--print-details", "all"] if mode == "source" else ["--page", "details"])
subprocess.run(["ncu", "-i", f"/work/runs/ncu_verify_{shape}_{mode}.ncu-rep", *show], check=False)
EOF
