#!/bin/bash
# Fixed follow-up. Re-use the original ten-way batch shape.
set -euo pipefail
model=$1
case "$model" in
    q05) batch=14; budget=11100 ;;
    q7) batch=12; budget=4900 ;;
    *) echo "Choose q05 or q7." >&2; exit 2 ;;
esac
"${PY:-python}" -u scripts/evaluate.py "$model" sql tool qa --tag ceiling --count 512 --split common \
    --max-batch "$batch" --token-budget "$budget" --check --probes 112 --exported \
    --methods native raw even32 select32 even64 select64 even128 select128 frame self
