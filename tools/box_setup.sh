#!/usr/bin/env bash
# Turn a fresh Hopper VM into "the box" (PLAN.md, The box), or bring it back after a pause and
# resume. Idempotent: every step checks before it acts, so a rerun on a ready box takes seconds.
# Run from the local checkout with `python -m harness box up`, which uploads this file to /tmp and
# runs it; on the box, `bash ~/okc/box_setup.sh` does the same.
# Needs: Ubuntu 22.04/24.04, a user with passwordless sudo, an NVIDIA driver.
#
# Everything that must survive a pause lives under $HOME, because a Jarvislabs resume may hand the
# disk to a fresh VM and is only guaranteed to keep /home:
#   ~/okc         the box's state: the repo mirror (work/), the compile caches, box.json, cost.json;
#                 /opt/okc is a symlink to it (the harness and the container use /opt/okc paths)
#   ~/docker      dockerd's data-root (/etc/docker/daemon.json "data-root")
#   ~/containerd  containerd's root (/etc/containerd/config.toml "root"): with Docker 29's containerd
#                 image store THIS is where the 77 GB judge image lives, not in the data-root
# Every run re-applies both configs and the link, so a resume that reset / (or reinstalled Docker)
# finds the image and caches again; the first run moves /opt/okc, /var/lib/docker and
# /var/lib/containerd there (a rename on the same filesystem: seconds, not a copy).
#
# What it does, in order:
#   1. the GPU: part name, driver (CUDA 13.0 needs 580 or newer), clocks; persistence mode on
#   2. Docker and the NVIDIA container toolkit, installed if missing; the user in the docker group
#   3. storage under $HOME: the state dir and /opt/okc link; Docker's and containerd's roots
#   4. the judge's image by digest (about 24 GB compressed; a pull already running is waited for)
#   5. one container `okc`: --gpus all, --cap-add SYS_ADMIN (ncu), --ipc=host, ~/okc/work at /work,
#      the Triton, torch-extension and Inductor caches under ~/okc/cache. No restart policy: after a
#      resume the old container cannot reach the GPU ("Failed to initialize NVML: Unknown Error",
#      Oct 30), so it stays stopped and this script recreates it; it holds no state of its own.
#   6. proofs: torch sees the GPU (SM count), ncu reads counters, compute-sanitizer runs
#   7. ~/okc/box.json: GPU, driver, clocks, SM count, image, container, roots, when
#
# Environment: OKC_IMAGE (the digest; default below, kept equal to harness/__init__.py IMAGE),
# OKC_HOME, OKC_DOCKER_ROOT, OKC_CONTAINERD_ROOT (defaults above), OKC_UPGRADE_DRIVER=1 to install
# the 580 driver and reboot when the driver is older (untested: this box came with 580.126.20),
# OKC_SKIP_PROOFS=1 to skip step 6, OKC_FORCE=1 to restart Docker even with harness jobs running.
set -uo pipefail

IMAGE="${OKC_IMAGE:-lmsysorg/sglang@sha256:a0ae9cefecc0fb68e74a6f3b7f338eb80a53e3e6df4637ec2f024abc5fec07af}"
NAME=okc
OKC_HOME="${OKC_HOME:-$HOME/okc}"
DOCKER_ROOT="${OKC_DOCKER_ROOT:-$HOME/docker}"
CONTAINERD_ROOT="${OKC_CONTAINERD_ROOT:-$HOME/containerd}"
LINK=/opt/okc
BASE=$OKC_HOME
WORK=$BASE/work
CACHE=$BASE/cache
RATE=${OKC_RATE:-3.49}
T0=$(date +%s)
step() { printf '\n[box_setup %4ss] %s\n' "$(( $(date +%s) - T0 ))" "$*"; }
die() { echo "[box_setup] FAIL: $*" >&2; exit 1; }
# docker without sudo once the group is live (a new login), with sudo until then
dk() { if docker info >/dev/null 2>&1; then docker "$@"; else sudo docker "$@"; fi; }

# ---- 1. the GPU ------------------------------------------------------------------------------
step "GPU"
command -v nvidia-smi >/dev/null || die "no nvidia-smi: install an NVIDIA driver (580 or newer) first"
GPU_LINE=$(nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.memory,power.limit,memory.total,pci.bus_id --format=csv,noheader) || die "nvidia-smi failed"
echo "  $GPU_LINE"
GPU_NAME=$(echo "$GPU_LINE" | cut -d, -f1 | sed 's/^ *//')
DRIVER=$(echo "$GPU_LINE" | cut -d, -f2 | tr -d ' ')
DRIVER_MAJOR=${DRIVER%%.*}
if [ "$DRIVER_MAJOR" -lt 580 ]; then
  echo "  driver $DRIVER is older than 580: the judge's image is CUDA 13.0 and needs 580+ (the judge runs 580.178.04)"
  if [ "${OKC_UPGRADE_DRIVER:-0}" = 1 ]; then
    step "upgrading the driver to the 580 server branch, then rebooting (rerun this script after)"
    sudo apt-get update -qq && sudo apt-get install -y -qq ubuntu-drivers-common
    sudo ubuntu-drivers install --gpgpu nvidia:580-server || die "driver install failed; install nvidia-driver-580-server by hand"
    sudo reboot
    exit 0
  fi
  die "rerun with OKC_UPGRADE_DRIVER=1 to install the 580 driver and reboot"
fi
echo "  driver $DRIVER: runs CUDA 13.0"
sudo nvidia-smi -pm 1 >/dev/null 2>&1 && echo "  persistence mode on" || echo "  persistence mode: could not set (fine)"
case "$GPU_NAME" in *H100*|*H200*) echo "  Hopper (sm_90): the judge's architecture" ;; *) echo "  WARNING: not a Hopper part; code paths and rankings will not transfer" ;; esac

# ---- 2. Docker and the NVIDIA container toolkit -------------------------------------------
step "Docker"
if ! command -v docker >/dev/null; then
  echo "  installing Docker (get.docker.com)"
  curl -fsSL https://get.docker.com | sudo sh >/dev/null || die "Docker install failed"
fi
echo "  $(docker --version)"
if ! command -v nvidia-ctk >/dev/null; then
  echo "  installing the NVIDIA container toolkit"
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -sL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  sudo apt-get update -qq && sudo apt-get install -y -qq nvidia-container-toolkit || die "toolkit install failed"
fi
echo "  nvidia-ctk $(nvidia-ctk --version 2>/dev/null | head -1 | sed 's/.*version //')"
if ! id -nG "$USER" | grep -qw docker; then
  sudo usermod -aG docker "$USER" && echo "  $USER added to the docker group (live at the next login; sudo until then)"
fi

# ---- 3. storage under $HOME ------------------------------------------------------------------
step "storage under $HOME (a resume keeps /home)"
# 3a. the box's state and the /opt/okc link
if [ -L "$LINK" ]; then
  if [ "$(readlink -f "$LINK")" != "$(readlink -f "$OKC_HOME" 2>/dev/null || echo "$OKC_HOME")" ]; then
    sudo rm -f "$LINK" && echo "  $LINK pointed elsewhere; relinked"
  fi
elif [ -d "$LINK" ]; then
  # a real /opt/okc: the first run after this change, or a stray mkdir. The container binds it; stop it first.
  dk stop -t 5 "$NAME" >/dev/null 2>&1 || true
  if [ ! -e "$OKC_HOME" ]; then
    sudo mv "$LINK" "$OKC_HOME" || die "could not move $LINK to $OKC_HOME"
    echo "  moved $LINK to $OKC_HOME"
  else
    # both exist: keep $OKC_HOME's copy of anything in both; move the rest over, park the remainder
    for e in "$LINK"/* "$LINK"/.[!.]*; do
      [ -e "$e" ] || continue
      if [ ! -e "$OKC_HOME/$(basename "$e")" ]; then sudo mv "$e" "$OKC_HOME/" && echo "  moved $(basename "$e") into $OKC_HOME"; fi
    done
    STALE="$LINK.stale.$(date +%Y%m%d-%H%M%S)"
    sudo mv "$LINK" "$STALE" && echo "  parked the rest of the old $LINK at $STALE (delete it once you have looked)"
  fi
fi
mkdir -p "$OKC_HOME" "$WORK/runs" "$CACHE/triton" "$CACHE/torch_extensions" "$CACHE/inductor" 2>/dev/null \
  || { sudo mkdir -p "$OKC_HOME" "$WORK/runs" "$CACHE/triton" "$CACHE/torch_extensions" "$CACHE/inductor"; sudo chown "$USER" "$OKC_HOME" "$WORK" "$CACHE"; }
[ -L "$LINK" ] || { sudo ln -s "$OKC_HOME" "$LINK" && echo "  linked $LINK -> $OKC_HOME"; }
echo "  state: $LINK -> $(readlink -f "$LINK") ($(du -sh "$OKC_HOME" 2>/dev/null | cut -f1))"
[ "$(readlink -f "$0")" != "$(readlink -f "$OKC_HOME/box_setup.sh")" ] && cp "$0" "$OKC_HOME/box_setup.sh" 2>/dev/null; chmod +x "$OKC_HOME/box_setup.sh" 2>/dev/null

# 3b. Docker's data-root and containerd's root (the image store)
sudo mkdir -p /etc/docker /etc/containerd
# the containerd.io package ships this file (Docker's minimal one); recreate that if a reset lost it
[ -f /etc/containerd/config.toml ] || echo 'disabled_plugins = ["cri"]' | sudo tee /etc/containerd/config.toml >/dev/null
CFG_CHANGE=$(sudo python3 - "$DOCKER_ROOT" "$CONTAINERD_ROOT" <<'EOF'
import copy, json, os, re, sys
docker_root, ctrd_root = sys.argv[1], sys.argv[2]
changed = []
# /etc/docker/daemon.json: data-root, and the nvidia runtime (kept if nvidia-ctk wrote it, added if not)
p = "/etc/docker/daemon.json"
try:
    d = json.load(open(p))
except Exception:
    d = {}
want = copy.deepcopy(d)
want["data-root"] = docker_root
want.setdefault("runtimes", {}).setdefault("nvidia", {"args": [], "path": "nvidia-container-runtime"})
if want != d:
    json.dump(want, open(p, "w"), indent=4)
    changed.append("daemon.json")
# /etc/containerd/config.toml: a top-level `root = "..."` ahead of every table
p = "/etc/containerd/config.toml"
lines = open(p).read().splitlines()
first_table = next((i for i, l in enumerate(lines) if l.lstrip().startswith("[")), len(lines))
top = [i for i in range(first_table) if re.match(r"\s*root\s*=", lines[i])]
line = f'root = "{ctrd_root}"'
if [lines[i].strip() for i in top] != [line]:
    lines = [l for i, l in enumerate(lines) if i not in top]
    lines.insert(0, line)
    open(p, "w").write("\n".join(lines) + "\n")
    changed.append("containerd config.toml")
print(" ".join(changed))
EOF
) || die "could not write the Docker or containerd config"
MOVE=""
sudo test -d /var/lib/docker && ! sudo test -e "$DOCKER_ROOT" && MOVE="$MOVE docker"
sudo test -d /var/lib/containerd && ! sudo test -e "$CONTAINERD_ROOT" && MOVE="$MOVE containerd"
HAVE_ROOT=$(sudo docker info -f '{{.DockerRootDir}}' 2>/dev/null)
TODO=""
[ -n "$CFG_CHANGE" ] && TODO="rewrote $CFG_CHANGE"
[ -n "$MOVE" ] && TODO="${TODO:+$TODO; }move$MOVE"
[ "$HAVE_ROOT" != "$DOCKER_ROOT" ] && TODO="${TODO:+$TODO; }Docker runs from ${HAVE_ROOT:-nothing (not running)}"
if [ -n "$TODO" ]; then
  echo "  $TODO: restarting Docker and containerd"
  if [ "${OKC_FORCE:-0}" != 1 ] && sudo docker exec "$NAME" sh -c 'ps -eo args | grep -E "harness\.(remote|worker|gate|bench|table|profile)" | grep -v grep' 2>/dev/null | grep -q .; then
    die "harness jobs are running in $NAME and restarting Docker would kill them; rerun when they finish, or with OKC_FORCE=1"
  fi
  sudo systemctl stop docker.socket docker containerd || die "could not stop Docker and containerd"
  if [ -n "$MOVE" ] && mount | grep -qE " on /var/lib/(docker|containerd)/"; then
    sudo systemctl start containerd docker
    die "mounts remain under /var/lib/docker or /var/lib/containerd after stopping Docker ($(mount | grep -cE ' on /var/lib/(docker|containerd)/')); moved nothing, look first"
  fi
  for what in $MOVE; do
    case $what in
      docker) sudo mv /var/lib/docker "$DOCKER_ROOT" && echo "  moved /var/lib/docker to $DOCKER_ROOT" || die "move of /var/lib/docker failed" ;;
      containerd) sudo mv /var/lib/containerd "$CONTAINERD_ROOT" && echo "  moved /var/lib/containerd to $CONTAINERD_ROOT" || die "move of /var/lib/containerd failed" ;;
    esac
  done
  sudo systemctl start containerd docker || die "Docker or containerd did not start (journalctl -u docker -u containerd)"
fi
sudo docker info 2>/dev/null | grep -q "Runtimes:.*nvidia" || { sudo nvidia-ctk runtime configure --runtime=docker >/dev/null && sudo systemctl restart docker; }
NOW_ROOT=$(sudo docker info -f '{{.DockerRootDir}}' 2>/dev/null)
[ "$NOW_ROOT" = "$DOCKER_ROOT" ] || die "Docker runs from $NOW_ROOT, not $DOCKER_ROOT"
echo "  Docker data-root $NOW_ROOT; containerd root $(sudo grep -m1 -E '^root *=' /etc/containerd/config.toml | sed 's/.*= *//' | tr -d '"') ($(sudo du -sh "$CONTAINERD_ROOT" 2>/dev/null | cut -f1))"
for old in /var/lib/docker /var/lib/containerd; do
  sudo test -d "$old" && echo "  note: $old exists again ($(sudo du -sh "$old" 2>/dev/null | cut -f1)), left by a Docker reinstall; unused, safe to delete"
done

# ---- 4. the judge's image ------------------------------------------------------------------
step "image $IMAGE"
if dk image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "  present"
else
  if pgrep -f "docker pull" >/dev/null; then
    echo "  a pull is already running; waiting for it"
    while pgrep -f "docker pull" >/dev/null; do sleep 10; printf '.'; done; echo
  fi
  if ! dk image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "  pulling (about 24 GB compressed; minutes on a fast link)"
    dk pull "$IMAGE" | grep -E "Pull complete|Status|Digest" | tail -3 || die "pull failed"
  fi
  dk image inspect "$IMAGE" >/dev/null 2>&1 || die "the image is not present after the pull"
fi
dk image inspect "$IMAGE" --format '  id {{.Id}}  size {{.Size}} B'

# ---- 5. the container -------------------------------------------------------------------------
step "container $NAME"
RUN_ARGS=(--name "$NAME" --init --gpus all --cap-add SYS_ADMIN --ipc=host --restart no
  -v "$WORK:/work" -w /work
  -v "$CACHE/triton:/root/.triton" -v "$CACHE/torch_extensions:/root/.cache/torch_extensions" -v "$CACHE/inductor:/root/.cache/inductor"
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1
  -e TRITON_CACHE_DIR=/root/.triton -e TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/inductor
  -e OKC_BOX=1)
WANT_ID=$(dk image inspect "$IMAGE" --format '{{.Id}}')
if dk container inspect "$NAME" >/dev/null 2>&1; then
  WHY=""
  [ "$(dk container inspect "$NAME" --format '{{.Image}}')" = "$WANT_ID" ] || WHY="another image"
  [ "$(dk container inspect "$NAME" --format '{{.HostConfig.Init}}')" = true ] || WHY="${WHY:+$WHY, }no --init"
  dk container inspect "$NAME" --format '{{range .HostConfig.Binds}}{{println .}}{{end}}' | grep -qx "$WORK:/work" || WHY="${WHY:+$WHY, }binds outside $OKC_HOME"
  [ "$(dk container inspect "$NAME" --format '{{.HostConfig.RestartPolicy.Name}}')" = no ] || WHY="${WHY:+$WHY, }a restart policy"
  if [ "$(dk container inspect "$NAME" --format '{{.State.Running}}')" != true ]; then
    WHY="${WHY:+$WHY, }stopped (after a resume it cannot reach the GPU)"
  elif ! dk exec "$NAME" nvidia-smi -L 2>/dev/null | grep -q "^GPU 0"; then
    WHY="${WHY:+$WHY, }no GPU inside ($(dk exec "$NAME" nvidia-smi -L 2>&1 | head -1))"
  fi
  if [ -n "$WHY" ]; then
    echo "  recreating: $WHY"
    dk rm -f "$NAME" >/dev/null
  else
    echo "  running and healthy (started $(dk container inspect "$NAME" --format '{{.State.StartedAt}}' | cut -c1-19)Z)"
  fi
fi
if ! dk container inspect "$NAME" >/dev/null 2>&1; then
  dk run -d "${RUN_ARGS[@]}" "$IMAGE" sleep infinity >/dev/null || die "docker run failed"
  echo "  created"
fi
dk exec "$NAME" nvidia-smi -L 2>&1 | grep -q "^GPU 0" || die "the container cannot see the GPU: $(dk exec "$NAME" nvidia-smi -L 2>&1 | head -1)"
echo "  $(dk exec "$NAME" nvidia-smi -L | head -1 | cut -d'(' -f1)visible inside"

# ---- 6. proofs ----------------------------------------------------------------------------------
SMS=?; NCU_OK=no; SAN_OK=no
if [ "${OKC_SKIP_PROOFS:-0}" != 1 ]; then
  step "torch sees the GPU"
  TORCH_LINE=$(dk exec "$NAME" python -c "
import torch, json
p = torch.cuda.get_device_properties(0)
print(json.dumps({'name': p.name, 'sms': p.multi_processor_count, 'cc': f'{p.major}.{p.minor}', 'mem_gb': round(p.total_memory / 1e9, 1),
                  'torch': torch.__version__, 'cuda': torch.version.cuda}))") || die "torch could not see the GPU in the container"
  echo "  $TORCH_LINE"
  SMS=$(echo "$TORCH_LINE" | sed 's/.*"sms": \([0-9]*\).*/\1/')
  [ "$SMS" = 132 ] && echo "  132 SMs: the judge's count" || echo "  WARNING: $SMS SMs, the judge's H200 has 132"

  step "ncu reads counters (SYS_ADMIN)"
  NCU_OUT=$(dk exec "$NAME" ncu --launch-count 1 --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed --csv \
    python -c "import torch; x = torch.ones(1 << 24, device='cuda'); y = x + 1; torch.cuda.synchronize()" 2>&1)
  if echo "$NCU_OUT" | grep -q "dram__throughput"; then
    NCU_OK=yes; echo "  ok: $(echo "$NCU_OUT" | grep dram__throughput | head -1 | awk -F'","' '{print $(NF-2) " = " $NF}' | tr -d '"')"
  else
    echo "  FAIL: $(echo "$NCU_OUT" | grep -iE "ERR|permission|not supported" | head -2)"
  fi

  step "compute-sanitizer runs"
  SAN_OUT=$(dk exec "$NAME" compute-sanitizer --tool memcheck python -c "import torch; x = torch.ones(4096, device='cuda'); print(float((x * 2).sum()))" 2>&1)
  if echo "$SAN_OUT" | grep -q "ERROR SUMMARY: 0 errors"; then SAN_OK=yes; echo "  ok: $(echo "$SAN_OUT" | grep 'ERROR SUMMARY')"; else echo "  FAIL: $(echo "$SAN_OUT" | tail -3)"; fi
fi

# ---- 7. the record --------------------------------------------------------------------------------
step "record"
CLOCKS=$(nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks.max.sm,clocks.max.memory,temperature.gpu,power.draw --format=csv,noheader)
BOOT_ID=$(cat /proc/sys/kernel/random/boot_id)
UP_S=$(cut -d. -f1 /proc/uptime)
python3 - "$GPU_NAME" "$DRIVER" "$SMS" "$IMAGE" "$NAME" "$CLOCKS" "$NCU_OK" "$SAN_OK" "$BOOT_ID" "$UP_S" "$RATE" "$OKC_HOME" "$DOCKER_ROOT" "$CONTAINERD_ROOT" "$(hostname)" <<'EOF'
import json, sys, time
gpu, driver, sms, image, name, clocks, ncu, san, boot, up, rate, home, droot, croot, host = sys.argv[1:]
cur_sm, cur_mem, max_sm, max_mem, temp, power = [c.strip() for c in clocks.split(",")]
rec = {"gpu": gpu, "driver": driver, "sms": int(sms) if sms.isdigit() else None, "image": image, "container": name,
       "clocks": {"sm_mhz": cur_sm.split()[0], "mem_mhz": cur_mem.split()[0], "max_sm_mhz": max_sm.split()[0], "max_mem_mhz": max_mem.split()[0]},
       "temperature_c": temp, "power_w": power, "ncu": ncu == "yes", "sanitizer": san == "yes",
       "setup_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "boot_id": boot, "uptime_s_at_setup": int(up), "rate_per_hour": float(rate),
       "hostname": host, "state": home, "docker_root": droot, "containerd_root": croot,
       "host": f"/opt/okc -> {home}; {home}/work is /work in the container; caches under {home}/cache"}
json.dump(rec, open(f"{home}/box.json", "w"), indent=1)
print(f"  {home}/box.json:", json.dumps({k: rec[k] for k in ("gpu", "driver", "sms", "hostname", "ncu", "sanitizer")}))
EOF
printf '[box_setup] ready in %ss: %s, driver %s, %s SMs, container %s on %s; ncu %s, sanitizer %s; state, image and caches under %s\n' \
  "$(( $(date +%s) - T0 ))" "$GPU_NAME" "$DRIVER" "$SMS" "$NAME" "${IMAGE##*@}" "$NCU_OK" "$SAN_OK" "$HOME" | cut -c1-260
