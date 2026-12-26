#!/bin/bash
# Run after studies.sh. All stages use the same trained adapters.
set -euo pipefail
model=$1
case "$model" in
    q05|q7) ;;
    *) echo "Choose q05 or q7." >&2; exit 2 ;;
esac
python -u scripts/feedback.py "$model" --pilot
python -u scripts/feedback.py "$model"
bash cloud/compact.sh "$model"
bash cloud/ceiling.sh "$model"
