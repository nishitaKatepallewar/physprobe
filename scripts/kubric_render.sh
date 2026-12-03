#!/usr/bin/env bash
# Render the paper's ball datasets with Kubric, then import them into physprobe.
#   bash scripts/kubric_render.sh <out_root> [jobs]
# Needs Docker. Renders on the CPU; interrupted runs resume where they stopped.
set -euo pipefail
OUT=${1:-kubric_out}
JOBS=${2:-2}
IMG=kubricdockerhub/kubruntu
docker pull "$IMG"
render() {  # set variant first last
  docker run --rm --user "$(id -u):$(id -g)" -v "$(pwd):/kubric" -w /kubric "$IMG" \
    /usr/bin/python3 scripts/kubric_ball.py --set "$1" --variant "$2" --out "$OUT/$1_$2" \
    --start "$3" --stop "$4"
}
for spec in "velocity ordinary 392" "velocity stepped 392" "acceleration ordinary 280"; do
  set -- $spec
  n=$3; chunk=$(( (n + JOBS - 1) / JOBS ))
  for ((j = 0; j < JOBS; j++)); do
    render "$1" "$2" $((j * chunk)) $(( (j + 1) * chunk < n ? (j + 1) * chunk : n )) &
  done
  wait
done
echo "rendered -> $OUT; now import:  bash scripts/kubric_import.sh $OUT"
