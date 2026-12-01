#!/bin/bash
# ncu on the decode kernel, on the box, inside the okc container (which has SYS_ADMIN), holding the harness's GPU
# lock by its convention (runs/.gpu-lock names the holder; timing jobs queue behind it) while it runs. Used while
# `python -m harness profile` cannot render this kernel (Oct 30: a None spill field). Run on the box's host:
#
#   docker exec -w /work okc bash kernels/muse_attention_decode/cuda/decode/ncu_box.sh [case index, default 6 = b32 full]
#
# Prints the DRAM/SM/issue summary, the stall reasons, occupancy and shared-memory bank conflicts per launch.
set -u
CASE=${1:-6}
LOCK=/work/runs/.gpu-lock
OUT=/tmp/okc-ncu-decode
mkdir -p "$OUT"
for i in $(seq 1 120); do
  if [ ! -f "$LOCK" ]; then break; fi
  [ $((i % 6)) -eq 0 ] && echo "[lock] waiting: $(cat "$LOCK" 2>/dev/null)"
  sleep 5
done
if [ -f "$LOCK" ]; then echo "[lock] still held after 10 minutes: $(cat "$LOCK")"; exit 2; fi
echo "cuda-decode: ncu decode_kernel case $CASE $(date -u +%H:%M:%S)" > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
ncu --target-processes all -k regex:decode_kernel -c 2 --clock-control none \
    --section SpeedOfLight --section Occupancy --section WarpStateStats --section SchedulerStats --section LaunchStats \
    --metrics dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,\
smsp__inst_executed.sum,sm__inst_executed_pipe_tensor.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sector_hit_rate.pct,\
smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_wait_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_membar_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio,smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_selected_per_issue_active.ratio,smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio,smsp__average_warps_issue_stalled_drain_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_imc_miss_per_issue_active.ratio,smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_misc_per_issue_active.ratio,smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio \
    --csv --log-file "$OUT/ncu.csv" \
    python kernels/muse_attention_decode/cuda/decode/check_box.py --time --cases "$CASE" --reps 2 > "$OUT/run.txt" 2>&1
RC=$?
rm -f "$LOCK"
echo "ncu exit $RC; $(wc -l < "$OUT/ncu.csv") csv lines"
python3 - "$OUT/ncu.csv" <<'EOF'
import csv, sys, collections
rows = list(csv.reader(open(sys.argv[1], encoding="utf-8", errors="replace")))
hdr = None
for i, r in enumerate(rows):
    if r and r[0] == "ID":
        hdr = i
        break
if hdr is None:
    print("no csv header; head of file:")
    print("\n".join(",".join(r) for r in rows[:15]))
    sys.exit(0)
h = rows[hdr]
col = {name: j for j, name in enumerate(h)}
per = collections.OrderedDict()
for r in rows[hdr + 1:]:
    if len(r) < len(h):
        continue
    key = (r[col["ID"]], r[col["Kernel Name"]][:40])
    per.setdefault(key, []).append((r[col["Metric Name"]], r[col["Metric Unit"]], r[col["Metric Value"]]))
for key, ms in per.items():
    print(f"== launch {key[0]} {key[1]}")
    for name, unit, val in ms:
        if any(k in name for k in ("stalled", "dram__", "gpu__time", "bank_conflicts", "wavefronts_mem_shared", "inst_executed", "lts__", "Occupancy", "occupancy", "Issue", "issue", "Registers", "Block Limit", "Waves", "Theoretical", "Achieved", "SM Busy", "Memory Throughput", "DRAM Throughput", "Duration", "Compute (SM) Throughput", "Eligible", "Active Warps", "No Eligible", "One or More")):
            print(f"   {name:75s} {val:>14s} {unit}")
EOF
