#!/usr/bin/env bash
# Local runner for the ACT vs Diffusion Policy demo on one Linux NVIDIA GPU.
#
# Usage:
#   imitation/run_local.sh STEP [STEP ...]        run steps in this shell
#   imitation/run_local.sh bg STEP [STEP ...]     run steps with nohup; log to imitation/logs/
#
# Steps, in order:
#   setup        make the lerobot 0.7.0 venv (CUDA 12.8 wheels) outside the repo
#   check        Python, lerobot and torch versions, GPU compute capability
#   gate         only the GPU-free check (nvidia-smi, and GPU_FREE_CMD if set)
#   episodes     find the episode ids of the task (writes $OUT/${TAG}_episodes.json)
#   smoke        200-step ACT training, a short 1-episode eval, and the image/state check (check_obs.py)
#   smoke-dp     300-step Diffusion Policy training, to measure its time per step
#   train-act    ACT training ($ACT_STEPS steps)
#   train-dp     Diffusion Policy training ($DP_STEPS steps)
#   resume-act   continue ACT training from checkpoints/last
#   resume-dp    continue DP training from checkpoints/last
#   eval-act     50 episodes, the same init states for every eval
#   eval-dp
#   eval-act-te  ACT with temporal ensembling (n_action_steps=1, coeff 0.01), eval only
#   eval-dp-k10  DP with 10 denoising steps, eval only
#   eval-act-settle, eval-dp-settle
#                the env waits SETTLE_STEPS (20) no-op steps after reset, not 10, eval only.
#                In libero_10 task 0 some objects still fall after 10.
#   eval-act-render, eval-dp-render
#                the same eval, but it saves the videos of all episodes (for make_demo_video.sh)
#   prune-act    drop the optimizer state of old ACT checkpoints (resume needs only the latest)
#   prune-dp
#   results      results table and bar chart (imitation/results/)
#   all          train-act train-dp eval-act eval-dp eval-act-te eval-dp-k10 results
#
# TASK picks the task: obj0 (libero_object task 0, the default) or long0 (libero_10 task 0).
# Example: TASK=long0 imitation/run_local.sh bg train-act
#
# N_DEMOS trains on a fixed random subset of the task demonstrations (data efficiency).
# The run names end in _n$N_DEMOS, for example act_obj0_n10. Smaller subsets are inside larger ones.
# Example: N_DEMOS=10 imitation/run_local.sh bg train-act
#
# EVAL_CKPT evaluates an earlier checkpoint, not checkpoints/last. Give the folder name of
# the checkpoint. The eval name ends in _c$EVAL_CKPT, for example dp_obj0_n25_c100000.
# Example: N_DEMOS=25 EVAL_CKPT=100000 imitation/run_local.sh eval-dp
#
# Each GPU step first checks that the GPU is free (see gpu_gate). Set FORCE_GPU=1 to skip it.
# If the machine has a job queue, put a check in GPU_FREE_CMD: a shell command that exits 0
# only when the queue leaves the GPU free. GPU_NOT_BEFORE (a `date -d` string) blocks GPU
# steps before a time. GPU_SHARE=1 lets steps run beside light jobs: it raises the memory
# limit to GPU_SHARE_MAX_MB, drops the utilization limit, and uses GPU_SHARE_CMD for the
# queue. eval_timed.py records other-process GPU use, so shared timing shows in the results.
# imitation/local.env (gitignored) can set all of these.
set -euo pipefail

REPO=${RUN_LOCAL_REPO:-$(cd "$(dirname "$0")/.." && pwd)}
VENV=${LEROBOT_VENV:-$HOME/.venvs/lerobot-0.7.0}
OUT=${OUT:-$REPO/runs/imitation}
LOGS=$REPO/imitation/logs
ACT_STEPS=${ACT_STEPS:-260000}
DP_STEPS=${DP_STEPS:-150000}
BATCH=${BATCH:-32}
SAVE_FREQ=${SAVE_FREQ:-25000}
WORKERS=${WORKERS:-8}
SEED=${SEED:-1000}
EVAL_EPISODES=${EVAL_EPISODES:-50}
# The task. TASK=long0 selects libero_10 task 0. Run names end in the tag: act_obj0, dp_long0, ...
TASK=${TASK:-obj0}
case $TASK in
  obj0) SUITE=libero_object TASK_ID=0 ;;
  long0) SUITE=libero_10 TASK_ID=0 ;;
  *) echo "Unknown TASK: $TASK (obj0 or long0)" >&2; exit 2 ;;
esac
N_DEMOS=${N_DEMOS:-}
TAG=$TASK${N_DEMOS:+_n$N_DEMOS}
export TASK
EVAL_BATCH=${EVAL_BATCH:-10}
SETTLE_STEPS=${SETTLE_STEPS:-20}
GPU_MAX_USED_MB=${GPU_MAX_USED_MB:-4096}
GPU_MAX_UTIL=${GPU_MAX_UTIL:-30}
GPU_SHARE_MAX_MB=${GPU_SHARE_MAX_MB:-12288}

[ -f "$REPO/imitation/local.env" ] && . "$REPO/imitation/local.env"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$HOME/.libero}
npp=$("$VENV/bin/python" -c 'import nvidia.npp, os; print(os.path.join(nvidia.npp.__path__[0], "lib"))' 2>/dev/null || true)
[ -n "$npp" ] && export LD_LIBRARY_PATH="$npp${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

mkdir -p "$OUT" "$LOGS"
cd "$REPO"

say() { printf '[%s] %s\n' "$(TZ=Asia/Kolkata date '+%F %H:%M:%S IST')" "$*"; }

gpu_busy() {  # prints the reason and returns 0 if the GPU is busy
  local used util max_mb=$GPU_MAX_USED_MB check=${GPU_FREE_CMD:-}
  used=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
  say "GPU: ${used} MiB used by other processes, ${util}% utilization"
  if [ "${GPU_SHARE:-0}" = 1 ]; then
    # Light jobs may share the GPU. A large job (or a queued one) still blocks.
    max_mb=$GPU_SHARE_MAX_MB util=0 check=${GPU_SHARE_CMD:-}
    say "GPU_SHARE=1: light jobs may share (limit ${max_mb} MiB, no utilization limit)"
  fi
  if [ "$used" -gt "$max_mb" ] || [ "$util" -gt "$GPU_MAX_UTIL" ]; then
    say "GPU busy (limit ${max_mb} MiB, ${GPU_MAX_UTIL}%)."
    return 0
  fi
  if [ -n "$check" ] && ! bash -c "$check"; then
    say "The queue check says another job holds or waits for the GPU."
    return 0
  fi
  return 1
}

gpu_gate() {  # exit 3 unless the GPU stays free; retry for GATE_WAIT_MIN minutes first
  [ "${FORCE_GPU:-0}" = 1 ] && { say "FORCE_GPU=1: GPU check skipped"; return 0; }
  if [ -n "${GPU_NOT_BEFORE:-}" ] && [ "$(date +%s)" -lt "$(date -d "$GPU_NOT_BEFORE" +%s)" ]; then
    say "No GPU run before $GPU_NOT_BEFORE. Not starting."
    exit 3
  fi
  local deadline=$(( $(date +%s) + 60 * ${GATE_WAIT_MIN:-5} ))
  while gpu_busy; do
    if [ "$(date +%s)" -ge "$deadline" ]; then
      say "GPU still busy. Not starting."
      exit 3
    fi
    sleep 60
  done
  say "GPU free"
}

episodes_arg() {
  local f=$OUT/${TAG}_episodes.json
  [ -f "$f" ] || step_episodes >&2
  "$VENV/bin/python" -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['episode_ids']).replace(' ', ''))" "$f"
}

gpu_hours() {  # append the hours of one training segment to <train_dir>/gpu_hours.txt
  local dir=$1 t0=$2
  mkdir -p "$dir"
  awk -v s=$(( $(date +%s) - t0 )) 'BEGIN {printf "%.4f\n", s/3600}' >> "$dir/gpu_hours.txt"
}

train() {  # train NAME STEPS POLICY_FLAGS...
  local name=$1 steps=$2; shift 2
  local dir=$OUT/train/$name
  if [ -d "$dir/checkpoints" ]; then
    say "$dir has checkpoints. Use resume-${name%%_*}, or move the folder away."
    exit 1
  fi
  gpu_gate
  local eps t0
  eps=$(episodes_arg)
  t0=$(date +%s)
  say "Train $name for $steps steps"
  "$VENV/bin/lerobot-train" \
    --dataset.repo_id=lerobot/libero --dataset.episodes="$eps" \
    "$@" \
    --policy.push_to_hub=false --policy.device=cuda \
    --batch_size="$BATCH" --num_workers="$WORKERS" --steps="$steps" --save_freq="$SAVE_FREQ" \
    --seed="$SEED" --output_dir="$dir" --job_name="$name"
  gpu_hours "$dir" "$t0"
}

resume() {  # resume NAME STEPS
  local name=$1 steps=$2 dir=$OUT/train/$1
  local cfg=$dir/checkpoints/last/pretrained_model/train_config.json
  [ -f "$cfg" ] || { say "No checkpoint at $cfg"; exit 1; }
  gpu_gate
  local t0
  t0=$(date +%s)
  say "Resume $name from $(readlink "$dir/checkpoints/last") to $steps steps"
  "$VENV/bin/lerobot-train" --config_path="$cfg" --resume=true --steps="$steps"
  gpu_hours "$dir" "$t0"
}

evaluate() {  # evaluate TRAIN_NAME EVAL_NAME [EXTRA_FLAGS...]
  local train_name=$1 eval_name=$2${EVAL_CKPT:+_c$EVAL_CKPT}; shift 2
  local step=${EVAL_CKPT:-$(readlink "$OUT/train/$train_name/checkpoints/last")}
  local ckpt=$OUT/train/$train_name/checkpoints/$step/pretrained_model
  [ -d "$ckpt" ] || { say "No checkpoint at $ckpt"; exit 1; }
  gpu_gate
  say "Eval $eval_name from $step"
  "$VENV/bin/python" imitation/eval_timed.py \
    --policy.path="$ckpt" "$@" \
    --env.type=libero --env.task="$SUITE" --env.task_ids="[$TASK_ID]" --env.init_states=true \
    --env.observation_height=256 --env.observation_width=256 \
    --eval.n_episodes="$EVAL_EPISODES" --eval.batch_size="$EVAL_BATCH" \
    --policy.device=cuda --seed="$SEED" --output_dir="$OUT/eval/$eval_name"
}

ACT_FLAGS=(--policy.type=act --policy.chunk_size=20 --policy.n_action_steps=20)
DP_FLAGS=(--policy.type=diffusion --policy.horizon=16 --policy.n_action_steps=8 --policy.crop_shape='[224,224]')

step_setup() {
  if [ -x "$VENV/bin/lerobot-train" ]; then say "$VENV exists"; return; fi
  uv venv -p 3.12 "$VENV"
  uv pip install --python "$VENV/bin/python" --torch-backend=cu128 "lerobot[training,diffusion,libero]==0.7.0" nvidia-npp-cu12
}

step_check() {
  "$VENV/bin/python" - <<'EOF'
import sys
assert sys.version_info >= (3, 12), f"Python {sys.version} is too old: LeRobot 0.7.0 needs 3.12 or newer"
import lerobot, torch
print("python", sys.version.split()[0], "| lerobot", lerobot.__version__, "| torch", torch.__version__, "cuda", torch.version.cuda)
assert torch.cuda.is_available(), "CUDA is not available"
cap = torch.cuda.get_device_capability()
arch = f"sm_{cap[0]}{cap[1]}"
print("GPU", torch.cuda.get_device_name(), arch, "| wheel archs", torch.cuda.get_arch_list())
assert arch in torch.cuda.get_arch_list(), f"This torch wheel has no {arch} kernels. Use a CUDA 12.8+ wheel."
from torchcodec.decoders import VideoDecoder  # noqa: F401
print("torchcodec ok")
EOF
}

step_episodes() {
  "$VENV/bin/python" imitation/find_episodes.py --suite "$SUITE" --task-id "$TASK_ID" --split-name "$TAG" ${N_DEMOS:+--n-demos "$N_DEMOS"} --out "$OUT/${TAG}_episodes.json" < /dev/null
}

step_smoke() {
  rm -rf "$OUT/train/smoke_act_$TAG" "$OUT/eval/smoke_act_$TAG"
  local t0
  t0=$(date +%s)
  SAVE_FREQ=200 train "smoke_act_$TAG" 200 "${ACT_FLAGS[@]}"
  say "Smoke train took $(( $(date +%s) - t0 )) s"
  EVAL_EPISODES=1 EVAL_BATCH=1 evaluate "smoke_act_$TAG" "smoke_act_$TAG" --eval.max_episode_steps=50
  "$VENV/bin/python" imitation/check_obs.py "$OUT/eval/smoke_act_$TAG/first_obs.npz" --episodes "$OUT/${TAG}_episodes.json"
  say "Smoke test done"
}

step_smoke_dp() {  # 300 DP steps: the steady step time sets DP_STEPS (its LR schedule needs the count up front)
  rm -rf "$OUT/train/smoke_dp_$TAG"
  SAVE_FREQ=300 train "smoke_dp_$TAG" 300 "${DP_FLAGS[@]}"
}

prune() {  # prune NAME: drop the optimizer state of the checkpoints before the latest (weights stay)
  local dir=$OUT/train/$1/checkpoints keep d
  [ -L "$dir/last" ] || return 0
  keep=$(basename "$(readlink "$dir/last")")
  for d in "$dir"/[0-9]*; do
    # Only older checkpoints: a newer one may still be in writing.
    [ "$((10#$(basename "$d")))" -lt "$((10#$keep))" ] && rm -rf "$d/training_state"
  done
  say "Pruned the optimizer state of $1 except $keep. $(du -sh "$dir" | cut -f1) left."
}

case ${1:-} in
  "" | -h | --help) awk 'NR > 1 && /^set -euo/ { exit } NR > 1' "$0"; exit 0 ;;
  bg)
    shift
    steps="$*"
    log=$LOGS/$(date +%Y%m%d-%H%M%S)_${steps// /_}.log
    # Run a copy, so that an edit of this file cannot change a long run in flight.
    snap=${log%.log}.sh
    cp "$0" "$snap"
    RUN_LOCAL_REPO=$REPO nohup bash "$snap" "$@" > "$log" 2>&1 &
    echo "Started PID $! with log $log"
    exit 0 ;;
esac

for s in "$@"; do
  case $s in
    setup) step_setup ;;
    check) step_check ;;
    gate) gpu_gate ;;
    episodes) step_episodes ;;
    smoke) step_smoke ;;
    smoke-dp) step_smoke_dp ;;
    train-act) train "act_$TAG" "$ACT_STEPS" "${ACT_FLAGS[@]}" ;;
    train-dp) train "dp_$TAG" "$DP_STEPS" "${DP_FLAGS[@]}" ;;
    resume-act) resume "act_$TAG" "$ACT_STEPS" ;;
    resume-dp) resume "dp_$TAG" "$DP_STEPS" ;;
    eval-act) evaluate "act_$TAG" "act_$TAG" ;;
    eval-dp) evaluate "dp_$TAG" "dp_$TAG" ;;
    eval-act-te) evaluate "act_$TAG" "act_${TAG}_te" --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01 ;;
    eval-dp-k10) evaluate "dp_$TAG" "dp_${TAG}_k10" --policy.num_inference_steps=10 ;;
    eval-act-settle) evaluate "act_$TAG" "act_${TAG}_settle$SETTLE_STEPS" --settle_steps="$SETTLE_STEPS" ;;
    eval-dp-settle) evaluate "dp_$TAG" "dp_${TAG}_settle$SETTLE_STEPS" --settle_steps="$SETTLE_STEPS" ;;
    eval-act-render) evaluate "act_$TAG" "act_${TAG}_render" --render_episodes="$EVAL_EPISODES" ;;
    eval-dp-render) evaluate "dp_$TAG" "dp_${TAG}_render" --render_episodes="$EVAL_EPISODES" ;;
    prune-act) prune "act_$TAG" ;;
    prune-dp) prune "dp_$TAG" ;;
    results) "$VENV/bin/python" imitation/make_results.py --base "$REPO" ;;
    all) bash "$0" train-act train-dp eval-act eval-dp eval-act-te eval-dp-k10 results ;;
    *) echo "Unknown step: $s" >&2; exit 2 ;;
  esac
done
