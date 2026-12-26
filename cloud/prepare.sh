#!/bin/bash
# From a clean project root with the model environment activated.
set -euo pipefail
model=$1
case "$model" in
    q05|q4|sm17|q7) ;;
    *) echo "Choose q05, sm17, q4 or q7" >&2; exit 2 ;;
esac
python scripts/frozen.py "$model" --before-fit
python scripts/fetch.py "$model" squad boolq hermes spider spidersrc hotpot db bfcl
if [[ "$model" = q05 || "$model" = q7 ]]; then
    python scripts/fetch.py bfturn coqa longbench
fi
names=("$model-tool" "$model-sql" "$model-qa")
case "$model" in
    q05) bash cloud/controlled.sh q05 ;;
    q4) bash cloud/controlled.sh q4 --rank 16 --all-linear --max-tokens 1536 --checkpoint ;;
    sm17)
        for task in sql qa tool; do
            options=(--limit 768)
            if [[ "$task" = tool ]]; then options=(--limit 2048 --checkpoint); fi
            if ! test -f "results/sm17/train/sm17-$task.json" || ! test -f "tmp/models/sm17-$task/adapter_model.safetensors"; then
                python -u scripts/train.py sm17 "$task" --lr .00015 --max-tokens 1024 "${options[@]}"
            fi
        done
        python -u scripts/collect.py sm17 "${names[@]}" --start-batch 16
        python -u scripts/readfit.py sm17 "${names[@]}" --save-token
        ;;
    q7)
        names=(tool sql rag call sql2)
        python scripts/fetch.py "${names[@]}"
        python -u scripts/collect.py q7 "${names[@]}"
        python -u scripts/moments.py q7 "${names[@]}"
        python -u scripts/readfit.py q7 "${names[@]}"
        ;;
esac
python -u scripts/chatfit.py "$model"
python -u scripts/export.py "$model"
if [[ "$model" = sm17 ]]; then python scripts/auxiliary.py sm17; fi
python -u scripts/width.py "$model"
python -u scripts/parity.py "$model"
if [[ "$model" = q05 || "$model" = q7 ]]; then
    python -u scripts/devread.py "$model" "${names[@]}"
fi
