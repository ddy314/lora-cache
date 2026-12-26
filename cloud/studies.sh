#!/bin/bash
# The compact records cover these additional experiments on the endpoint banks.
set -euo pipefail
model=$1
case "$model" in
    q05) budget=15400; options=(--group 7 --token-budget 12500) ;;
    q7) budget=7800; options=() ;;
    *) echo "Choose q05 or q7 for the additional studies" >&2; exit 2 ;;
esac
python -u scripts/dialogue.py "$model" --condition both --mass --tag audited- --max-batch 8 --budget "$budget"
python -u scripts/lookup.py "$model"
python -u scripts/intervene.py "$model" "${options[@]}"
python -u scripts/pairfit.py "$model"
python -u scripts/intervene.py "$model" --ordered "${options[@]}"
if [[ "$model" = q7 ]]; then python -u scripts/pairfit.py q7 --return-legs; fi
python -u scripts/rewrite.py "$model"
python -u scripts/document.py "$model"
python -u scripts/timing.py "$model"
if [[ "$model" = q7 ]]; then
    bash cloud/followup.sh
    if ! test -s results/q7/compiled.json || ! test -s tmp/compiled/q7/rag/adapter_model.safetensors; then
        python -u scripts/compiled.py q7 --save
    fi
    python -u scripts/peft_timing.py q7
    python -u scripts/peft_documents.py q7
else
    python -u scripts/compiled.py q05 --device cpu
fi
