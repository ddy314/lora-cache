#!/bin/bash
# Build a new two-adapter example from public files, separately from any research run.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset DRIVE_DIR
device=${1:-cuda}
case "$device" in
    cuda)
        python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Choose a CUDA GPU with bfloat16 or run the CPU example"'
        opts=(--steps 16 --batch 4 --max-tokens 1536) ;;
    cpu) opts=(--steps 2 --batch 1 --max-tokens 1024) ;;
    *) echo "Use bash examples/quickstart.sh [cuda|cpu]" >&2; exit 2 ;;
esac
python scripts/fetch.py q05 squad hermes
mkdir -p tmp
run=$(mktemp -d "$root/tmp/quickstart-$device-XXXXXX")
echo "Example directory: $run"
cd "$run"
mkdir -p tmp/models tmp/frames/q05
ln -s "$root/tmp/models/q05" tmp/models/q05
ln -s "$root/configs" configs
for task in tool qa; do
    limit=768
    if [[ "$task" == tool ]]; then limit=1536; fi
    python -u "$root/scripts/train.py" q05 "$task" --device "$device" --limit "$limit" "${opts[@]}"
    python "$root/examples/calibrate_peft.py" --device "$device" \
        --base tmp/models/q05 --adapter "tmp/models/q05-$task" \
        --input "$root/examples/blocks.jsonl" --out "tmp/frames/q05/q05-$task.safetensors" \
        --ceiling 64 --compile "compiled/$task"
done
python "$root/examples/peft_handoff.py" --device "$device"
python "$root/examples/compiled_handoff.py" --base tmp/models/q05 --device "$device" \
    --writer compiled/tool --reader compiled/qa --verify
echo "Your PEFT adapters are in $run/compiled"
