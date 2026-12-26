#!/bin/bash
# Follow-up under ceilings on the rank of each exported projection.
set -euo pipefail
model=$1
case "$model" in
    q05) opts=(--group 7 --token-budget 12500) ;;
    q7) opts=() ;;
    *) echo "Choose q05 or q7" >&2; exit 2 ;;
esac
python -u scripts/compress.py "$model"
python -u scripts/intervene.py "$model" --budgeted "${opts[@]}"
if [[ "$model" = q7 ]]; then
    if ! test -s results/q7/compiled64.json || ! test -s tmp/compiled/q7-select64/rag/adapter_model.safetensors; then
        python -u scripts/compiled.py q7 --save --compact
    fi
    python -u scripts/peft_documents.py q7 --compact
else
    python -u scripts/compiled.py q05 --device cpu --compact
fi
