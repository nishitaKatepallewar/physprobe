#!/usr/bin/env bash
# Turn Kubric renders into physprobe datasets (run in the physprobe environment).
#   bash scripts/kubric_import.sh <out_root> [data_root]
set -euo pipefail
OUT=${1:-kubric_out}
DATA=${2:-data}
python -m physprobe make-folder --csv "$OUT/velocity_ordinary/manifest.csv" --out "$DATA/kubric_velocity" \
  --target direction_deg:circular speed:scalar vx,vy:vector --group start_id
python -m physprobe make-folder --csv "$OUT/velocity_stepped/manifest.csv" --out "$DATA/kubric_velocity_stepped" \
  --target direction_deg:circular speed:scalar vx,vy:vector --group start_id
python -m physprobe make-folder --csv "$OUT/acceleration_ordinary/manifest.csv" --out "$DATA/kubric_acceleration" \
  --target direction_deg:circular accel:scalar ax,ay:vector --group start_id
