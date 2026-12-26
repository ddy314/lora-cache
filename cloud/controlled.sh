#!/bin/bash
set -euo pipefail
model="$1"
shift
python scripts/frozen.py "$model" --before-fit
for expert in sql qa tool; do
  budget=768
  if [ "$expert" = tool ]; then budget=2048; fi
  if ! test -f "results/$model/train/$model-$expert.json" || ! test -f "tmp/models/$model-$expert/adapter_model.safetensors"; then
    python -u scripts/train.py "$model" "$expert" --limit "$budget" "$@"
  fi
  if [[ -n "${DRIVE_DIR:-}" ]]; then
    mkdir -p "$DRIVE_DIR/checkpoints/$model-$expert"
    cp tmp/models/"$model-$expert"/adapter_{config.json,model.safetensors} "$DRIVE_DIR/checkpoints/$model-$expert/"
    cmp tmp/models/"$model-$expert"/adapter_model.safetensors "$DRIVE_DIR/checkpoints/$model-$expert/adapter_model.safetensors"
  fi
done
python scripts/frozen.py "$model" --before-fit
experts=("$model-tool" "$model-sql" "$model-qa")
python -u scripts/collect.py "$model" "${experts[@]}"
python -u scripts/moments.py "$model" "${experts[@]}"
python -u scripts/readfit.py "$model" "${experts[@]}"
