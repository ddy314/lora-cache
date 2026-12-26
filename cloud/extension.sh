#!/bin/bash
# Run after studies.sh. All stages use the same trained adapters.
set -euo pipefail
model=$1
case "$model" in
    q05) opts=(--group 7 --token-budget 12500) ;;
    q7) opts=() ;;
    *) echo "Choose q05 or q7." >&2; exit 2 ;;
esac
python -u scripts/feedback.py "$model" --pilot
python -u scripts/feedback.py "$model"
python -u scripts/intervene.py "$model" --capacity "${opts[@]}"
bash cloud/compact.sh "$model"
bash cloud/ceiling.sh "$model"
python -u scripts/history.py "$model"
