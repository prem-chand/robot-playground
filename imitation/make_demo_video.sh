#!/usr/bin/env bash
# Draft demo video for the ACT vs Diffusion Policy demo: about 90 s, 1920x1080, 30 fps, no audio.
#
# Usage:
#   imitation/make_demo_video.sh [OUT.mp4]      default: runs/imitation/video/demo_draft.mp4
#
# Segments (seconds):
#   0-5    title card
#   5-15   three dataset demos in a grid (2x speed)
#   15-35  ACT and DP side by side from the same start state, both succeed (easy task, then long task)
#   35-50  one failure of each on the long task (2x speed), with a failure label
#   50-65  results chart: success with 95% interval, time per action, GPU hours
#   65-80  one finding
#   80-90  end card
#
# Inputs: the eval outputs in runs/imitation/eval/ and the lerobot venv (dataset frames, chart).
# The failure clips come from act_long0_render and dp_long0_render, which save all 50 episodes:
#   TASK=long0 imitation/run_local.sh eval-act-render eval-dp-render
# Edit the texts below, or set them in the environment. The failure labels come from watching
# the clips, so check them again if the picked episodes change.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
VENV=${VENV:-$HOME/.venvs/lerobot-0.7.0}
OUT=${1:-$REPO/runs/imitation/video/demo_draft.mp4}
EVAL=$REPO/runs/imitation/eval
WORK=$REPO/runs/imitation/video/demo_work
FONT=${FONT:-/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf}
FONT_BOLD=${FONT_BOLD:-/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf}

AUTHOR=${AUTHOR:-"[Your name]"}
LINK=${LINK:-"github.com/prem-chand/robot-playground"}
# The labels describe ACT start state 14 and DP start state 18 (the first failures with video).
ACT_FAIL_LABEL=${ACT_FAIL_LABEL:-"Drops the soup beside the basket"}
DP_FAIL_LABEL=${DP_FAIL_LABEL:-"Soup in, then misses the sauce"}

BG=0x191919 FG=0xefefef DIM=0x9c9c9c
ENC=(-c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -r 30 -an -map_metadata -1)

command -v ffmpeg >/dev/null || { echo "ffmpeg is not installed" >&2; exit 1; }
for f in "$FONT" "$FONT_BOLD"; do [ -f "$f" ] || { echo "Missing font: $f" >&2; exit 1; }; done
mkdir -p "$WORK" "$(dirname "$OUT")"
cd "$REPO"

# Dataset demo clips, the chart and the picked failure episodes.
export LD_LIBRARY_PATH="$VENV/lib/python3.12/site-packages/nvidia/npp/lib:${LD_LIBRARY_PATH:-}"
"$VENV/bin/python" - "$WORK" "$EVAL" <<'EOF'
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

work, ev = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, "imitation")
from make_results import load_row  # noqa: E402

# Three demos: the first episode of the easy task and the first two of the long task.
import lerobot.datasets.lerobot_dataset as lds  # noqa: E402

picks = [("obj0", 0), ("long0", 0), ("long0", 1)]
for k, (task, j) in enumerate(picks):
    out = work / f"demo_{k}.mp4"
    if out.exists():
        continue
    meta = json.loads(Path(f"runs/imitation/{task}_episodes.json").read_text())
    ep = meta["episode_ids"][j]
    ds = lds.LeRobotDataset(meta["repo_id"], episodes=[ep])
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "256x256", "-r", "20",
         "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for i in range(len(ds)):
        img = ds[i]["observation.images.image"].numpy().transpose(1, 2, 0)
        proc.stdin.write((np.clip(img, 0, 1) * 255).astype(np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"demo {k}: {task} episode {ep}, {len(ds)} frames")

# Chart: three panels on the video's dark surface.
cfg = json.loads(Path("imitation/results_config.json").read_text())
rows = {t["short"]: {e["label"]: load_row(e, Path(".")) for e in t["runs"]} for t in cfg["tasks"]}
easy, long_ = (rows[t["short"]] for t in cfg["tasks"])
bg, fg, dim, grid = "#191919", "#efefef", "#9c9c9c", "#383838"
act_c, dp_c, dp10_c = "#338ced", "#e76624", "#00a888"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 20, "text.color": fg, "axes.labelcolor": dim,
                     "xtick.color": dim, "ytick.color": dim, "axes.edgecolor": grid})
fig, axes = plt.subplots(1, 3, figsize=(19.2, 10.8), dpi=100, gridspec_kw={"width_ratios": [1.3, 1.2, 1]})
fig.patch.set_facecolor(bg)
for ax in axes:
    ax.set_facecolor(bg)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=grid, linewidth=1)
    ax.set_axisbelow(True)

ax = axes[0]
x = np.arange(2)
for off, label, color in ((-0.2, "ACT", act_c), (0.2, "Diffusion Policy", dp_c)):
    rs = [easy[label], long_[label]]
    p = np.array([r.k / r.n for r in rs]) * 100
    err = np.array([[pi - r.lo * 100 for pi, r in zip(p, rs)], [r.hi * 100 - pi for pi, r in zip(p, rs)]])
    ax.bar(x + off, p, 0.36, color=color, label=label)
    ax.errorbar(x + off, p, yerr=err, fmt="none", ecolor=fg, capsize=8, linewidth=2)
    for xi, r in zip(x + off, rs):
        ax.text(xi, 4, f"{r.k}/{r.n}", ha="center", color=bg, fontsize=18, fontweight="bold")
ax.set_xticks(x, ["Easy task", "Long task"])
ax.set_ylim(0, 105)
ax.set_title("Success, 50 start states\n(bar: 95% interval)", fontsize=22, color=fg, pad=16)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False, fontsize=18)

ax = axes[1]
bars = [("ACT", easy["ACT"].call_ms_mean, act_c), ("DP", easy["Diffusion Policy"].call_ms_mean, dp_c),
        ("DP,\n10 steps", easy["DP, 10 denoising steps"].call_ms_mean, dp10_c)]
ax.bar(range(3), [b[1] for b in bars], 0.6, color=[b[2] for b in bars])
for i, (_, v, _) in enumerate(bars):
    ax.text(i, v * 1.15, f"{v:.1f} ms", ha="center", fontsize=20, color=fg)
ax.set_yscale("log")
ax.set_ylim(0.3, 200)
ax.set_yticks([1, 10, 100], ["1", "10", "100"])
ax.minorticks_off()
ax.set_xticks(range(3), [b[0] for b in bars])
ax.set_title("Time per action, ms (log)\nbatch 10, RTX 5090", fontsize=22, color=fg, pad=16)

ax = axes[2]
gh = [easy["ACT"].gpu_hours, easy["Diffusion Policy"].gpu_hours, long_["ACT"].gpu_hours,
      long_["Diffusion Policy"].gpu_hours]
pos = [0, 0.7, 1.7, 2.4]
ax.bar(pos, gh, 0.6, color=[act_c, dp_c, act_c, dp_c])
for p_, v in zip(pos, gh):
    ax.text(p_, v + 0.08, f"{v:.1f}", ha="center", fontsize=20, color=fg)
ax.set_xticks([0.35, 2.05], ["Easy task", "Long task"])
ax.set_ylim(0, 4)
ax.set_title("Training GPU hours\none RTX 5090", fontsize=22, color=fg, pad=16)

fig.subplots_adjust(left=0.05, right=0.98, top=0.82, bottom=0.2, wspace=0.28)
fig.savefig(work / "chart.png", facecolor=bg)
print("chart written")

# Failures: the first failed episode of each long-task render that has a video.
lines = []
for name, key in (("act_long0_render", "ACT"), ("dp_long0_render", "DP")):
    eps = json.loads((ev / name / "timing.json").read_text())["episodes"]
    vids = ev / name / "videos" / "libero_10_0"
    fails = [i for i, e in enumerate(eps) if not e["success"] and (vids / f"eval_episode_{i}.mp4").exists()]
    if not fails:
        sys.exit(f"{name}: no failed episode with a video")
    lines.append(f"{key}_FAIL={vids}/eval_episode_{fails[0]}.mp4")
    lines.append(f"{key}_FAIL_EP={fails[0]}")
    print(f"{key} failures with video: {fails}")
(work / "picks.sh").write_text("\n".join(lines) + "\n")
EOF
# shellcheck disable=SC1091
source "$WORK/picks.sh"

txt() {  # txt NAME TEXT: write a drawtext text file, so no text needs escaping
  printf '%s' "$2" > "$WORK/$1.txt"
  echo "$WORK/$1.txt"
}
dt() {  # dt TEXTFILE SIZE COLOR Y [FONT]: one centered drawtext filter
  echo "drawtext=expansion=none:fontfile=${5:-$FONT}:textfile=$1:fontsize=$2:fontcolor=$3:x=(w-text_w)/2:y=$4:line_spacing=14"
}
fade() {  # fade DURATION
  echo "fade=t=in:st=0:d=0.4,fade=t=out:st=$(awk "BEGIN { print $1 - 0.4 }"):d=0.4"
}
card() {  # card OUT DURATION FILTERS
  ffmpeg -v error -y -f lavfi -i "color=c=$BG:s=1920x1080:r=30:d=$2" -vf "$3,$(fade "$2")" "${ENC[@]}" "$1"
}
sbs() {  # sbs OUT DURATION SPEED LEFT RIGHT HEADER LEFT_LABEL RIGHT_LABEL [LEFT_NOTE RIGHT_NOTE]
  local out=$1 dur=$2 speed=$3 left=$4 right=$5
  local h l r ln rn
  h=$(txt "${out##*/}_h" "$6"); l=$(txt "${out##*/}_l" "$7"); r=$(txt "${out##*/}_r" "$8")
  ln=$(txt "${out##*/}_ln" "${9:-}"); rn=$(txt "${out##*/}_rn" "${10:-}")
  ffmpeg -v error -y -i "$left" -i "$right" -f lavfi -i "color=c=$BG:s=1920x1080:r=30:d=$dur" -filter_complex "
    [0:v]setpts=PTS/$speed,fps=30,scale=800:800:flags=lanczos,tpad=stop_mode=clone:stop_duration=$dur[a];
    [1:v]setpts=PTS/$speed,fps=30,scale=800:800:flags=lanczos,tpad=stop_mode=clone:stop_duration=$dur[b];
    [2:v][a]overlay=120:200:shortest=1[c];[c][b]overlay=1000:200:shortest=1,
    $(dt "$h" 40 "$FG" 50 "$FONT_BOLD"),
    drawtext=expansion=none:fontfile=$FONT_BOLD:textfile=$l:fontsize=40:fontcolor=$FG:x=120+(800-text_w)/2:y=135,
    drawtext=expansion=none:fontfile=$FONT_BOLD:textfile=$r:fontsize=40:fontcolor=$FG:x=1000+(800-text_w)/2:y=135,
    drawtext=expansion=none:fontfile=$FONT:textfile=$ln:fontsize=32:fontcolor=$DIM:x=120+(800-text_w)/2:y=1022,
    drawtext=expansion=none:fontfile=$FONT:textfile=$rn:fontsize=32:fontcolor=$DIM:x=1000+(800-text_w)/2:y=1022,
    $(fade "$dur")" -t "$dur" "${ENC[@]}" "$out"
}

S=$WORK/seg
# 0-5 s: title card.
card "${S}1.mp4" 5 "$(dt "$(txt t1 'ACT vs Diffusion Policy')" 96 "$FG" 400 "$FONT_BOLD"),$(dt "$(txt t2 'on a Franka Panda (LIBERO, MuJoCo)')" 56 "$FG" 540),$(dt "$(txt t3 'Two imitation-learning policies, the same demos, the same test')" 36 "$DIM" 680)"

# 5-15 s: three dataset demos in a grid, 2x speed.
ffmpeg -v error -y -i "$WORK/demo_0.mp4" -i "$WORK/demo_1.mp4" -i "$WORK/demo_2.mp4" \
  -f lavfi -i "color=c=$BG:s=1920x1080:r=30:d=10" -filter_complex "
  [0:v]setpts=PTS/2,fps=30,scale=560:560:flags=lanczos,tpad=stop_mode=clone:stop_duration=10[a];
  [1:v]setpts=PTS/2,fps=30,scale=560:560:flags=lanczos,tpad=stop_mode=clone:stop_duration=10[b];
  [2:v]setpts=PTS/2,fps=30,scale=560:560:flags=lanczos,tpad=stop_mode=clone:stop_duration=10[c];
  [3:v][a]overlay=60:250:shortest=1[x];[x][b]overlay=680:250:shortest=1[y];[y][c]overlay=1300:250:shortest=1,
  $(dt "$(txt d1 'Public LIBERO demos, two tasks')" 56 "$FG" 70 "$FONT_BOLD"),
  $(dt "$(txt d2 'Human teleoperation, 2x speed')" 34 "$DIM" 150),
  drawtext=expansion=none:fontfile=$FONT:textfile=$(txt d3 'Pick and place the soup'):fontsize=32:fontcolor=$FG:x=60+(560-text_w)/2:y=840,
  drawtext=expansion=none:fontfile=$FONT:textfile=$(txt d4 'Soup and sauce in the basket'):fontsize=32:fontcolor=$FG:x=680+(560-text_w)/2:y=840,
  drawtext=expansion=none:fontfile=$FONT:textfile=$(txt d5 'Soup and sauce in the basket'):fontsize=32:fontcolor=$FG:x=1300+(560-text_w)/2:y=840,
  drawtext=expansion=none:fontfile=$FONT:textfile=$(txt d6 'LIBERO-Object task 0'):fontsize=28:fontcolor=$DIM:x=60+(560-text_w)/2:y=890,
  drawtext=expansion=none:fontfile=$FONT:textfile=$(txt d7 'LIBERO-10 task 0'):fontsize=28:fontcolor=$DIM:x=680+(560-text_w)/2:y=890,
  drawtext=expansion=none:fontfile=$FONT:textfile=$(txt d8 'LIBERO-10 task 0'):fontsize=28:fontcolor=$DIM:x=1300+(560-text_w)/2:y=890,
  $(fade 10)" -t 10 "${ENC[@]}" "${S}2.mp4"

# 15-35 s: both succeed from the same start state, real time.
V=$EVAL
sbs "${S}3.mp4" 7.6 1 "$V/act_obj0/videos/libero_object_0/eval_episode_0.mp4" \
  "$V/dp_obj0/videos/libero_object_0/eval_episode_0.mp4" \
  "Easy task: same start state, both succeed" "ACT" "Diffusion Policy" "127 steps (6.4 s)" "144 steps (7.2 s)"
sbs "${S}4.mp4" 12.4 1 "$V/act_long0/videos/libero_10_0/eval_episode_0.mp4" \
  "$V/dp_long0/videos/libero_10_0/eval_episode_0.mp4" \
  "Long task: same start state, both succeed" "ACT" "Diffusion Policy" "248 steps (12.4 s)" "242 steps (12.1 s)"

# 35-50 s: one failure of each on the long task, 2x speed (520 steps = 26 s real time).
sbs "${S}5.mp4" 15 2 "$ACT_FAIL" "$DP_FAIL" \
  "Long task: one failure of each (different start states, 2x speed)" \
  "ACT, start state $ACT_FAIL_EP" "Diffusion Policy, start state $DP_FAIL_EP" "$ACT_FAIL_LABEL" "$DP_FAIL_LABEL"

# 50-65 s: results chart.
ffmpeg -v error -y -loop 1 -framerate 30 -t 15 -i "$WORK/chart.png" \
  -vf "scale=1920:1080,$(dt "$(txt c1 'Results')" 48 "$FG" 30 "$FONT_BOLD"),$(fade 15)" "${ENC[@]}" "${S}6.mp4"

# 65-80 s: one finding.
card "${S}7.mp4" 15 "$(dt "$(txt f1 'ACT is about 75x cheaper per action')" 72 "$FG" 300 "$FONT_BOLD"),$(dt "$(txt f2 'ACT 0.7 ms    Diffusion Policy 54 ms (100 denoising steps)')" 44 "$FG" 450),$(dt "$(txt f3 'With 10 denoising steps, DP takes 5.7 ms: most of the gap closes,
and it still succeeds 50 of 50 times on the easy task.')" 44 "$FG" 560),$(dt "$(txt f4 'Success: no clear winner on either task (95% intervals overlap).')" 36 "$DIM" 800)"

# 80-90 s: end card.
card "${S}8.mp4" 10 "$(dt "$(txt e1 'robot-playground')" 88 "$FG" 330 "$FONT_BOLD"),$(dt "$(txt e2 "$LINK")" 52 "$FG" 470),$(dt "$(txt e3 'Code, results and limits: imitation/README.md')" 36 "$DIM" 580),$(dt "$(txt e4 "$AUTHOR")" 48 "$FG" 760)"

for i in 1 2 3 4 5 6 7 8; do echo "file '${S}$i.mp4'"; done > "$WORK/list.txt"
ffmpeg -v error -y -f concat -safe 0 -i "$WORK/list.txt" "${ENC[@]}" -movflags +faststart "$OUT"
echo "Wrote $OUT ($(ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT") s)"
