#!/bin/bash
set -euo pipefail
model=$1
shift
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --exported ) ]]; then exit 2; fi
case "$model" in
    q05) batch=14; budget=11100 ;;
    q4) batch=12; budget=6300 ;;
    q7) batch=12; budget=4900 ;;
    sm17) exec bash cloud/split.sh ;;
    *) exit 2 ;;
esac
"${PY:-python}" -u scripts/evaluate.py "$model" sql tool qa --tag main --count 512 --split common --max-batch "$batch" --token-budget "$budget" --check --probes 112 "$@"
