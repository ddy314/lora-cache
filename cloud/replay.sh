#!/bin/bash
# In a fresh project, unpack adapters.zip and controls.zip before this command.
set -euo pipefail
model=$1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false
export PY="${PY:-python}"
"$PY" scripts/frozen.py "$model"
sources=("$model" spider spidersrc db bfcl hotpot)
if [[ "$model" == q7 ]]; then sources+=(tool sql rag call sql2); fi
"$PY" scripts/fetch.py "${sources[@]}"
bash cloud/main.sh "$model" --exported
"$PY" scripts/pack.py --primary-only --models "$model" --out tmp/replay
"$PY" scripts/compare.py "$model" tmp/replay --output "tmp/replay/$model-comparison.json"
