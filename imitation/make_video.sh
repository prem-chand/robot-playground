#!/usr/bin/env bash
# Put two rollout MP4s side by side with a caption above each, for the demo video.
#
# Usage:
#   imitation/make_video.sh LEFT.mp4 "LEFT CAPTION" RIGHT.mp4 "RIGHT CAPTION" OUT.mp4 [HEIGHT]
#
# Example (the same start state, episode 0, from both evals):
#   imitation/make_video.sh runs/imitation/eval/act_obj0/videos/libero_object_0/eval_episode_0.mp4 "ACT" \
#     runs/imitation/eval/dp_obj0/videos/libero_object_0/eval_episode_0.mp4 "Diffusion Policy" \
#     runs/imitation/video/success_ep0.mp4
#
# Both clips are scaled to HEIGHT (default 480) and padded at the top for the
# caption. The shorter clip holds its last frame until the longer one ends.
# Join the clips later with any editor, or with the ffmpeg concat demuxer.
set -euo pipefail

if [ $# -lt 5 ]; then
  sed -n '2,15p' "$0"
  exit 2
fi
left=$1 left_cap=$2 right=$3 right_cap=$4 out=$5 height=${6:-480}
for f in "$left" "$right"; do
  [ -f "$f" ] || { echo "Missing file: $f" >&2; exit 1; }
done
command -v ffmpeg >/dev/null || { echo "ffmpeg is not installed" >&2; exit 1; }

# drawtext reads the captions from files, so quotes and colons need no escaping.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf '%s' "$left_cap" > "$tmp/left.txt"
printf '%s' "$right_cap" > "$tmp/right.txt"

font=${FONT:-}
if [ -z "$font" ]; then
  font=$(fc-match -f '%{file}' 'DejaVu Sans:bold' 2>/dev/null || true)
fi
fontopt=""
[ -n "$font" ] && fontopt="fontfile='$font':"

dur() { ffprobe -v error -show_entries format=duration -of csv=p=0 "$1"; }
longest=$(printf '%s\n%s\n' "$(dur "$left")" "$(dur "$right")" | sort -g | tail -1)

pad=$((height / 8))
# Shrink a long caption so that it fits a square panel of width HEIGHT.
fsize() { local n=${#1} big=$((pad / 2)); local fit=$((18 * height / (10 * (n > 0 ? n : 1)))); echo $((fit < big ? fit : big)); }
cap="${fontopt}fontcolor=white:x=(w-text_w)/2:y=($pad-text_h)/2"
mkdir -p "$(dirname "$out")"
ffmpeg -hide_banner -loglevel error -y -i "$left" -i "$right" -filter_complex "
  [0:v]scale=-2:$height,setsar=1,fps=30,tpad=stop_mode=clone:stop_duration=600,
       pad=iw:ih+$pad:0:$pad:black,drawtext=${cap}:fontsize=$(fsize "$left_cap"):textfile='$tmp/left.txt'[l];
  [1:v]scale=-2:$height,setsar=1,fps=30,tpad=stop_mode=clone:stop_duration=600,
       pad=iw:ih+$pad:0:$pad:black,drawtext=${cap}:fontsize=$(fsize "$right_cap"):textfile='$tmp/right.txt'[r];
  [l][r]hstack=inputs=2,format=yuv420p[v]" \
  -map "[v]" -t "$longest" -c:v libx264 -crf 20 -preset medium -movflags +faststart "$out"
echo "Wrote $out ($(dur "$out") s)"
