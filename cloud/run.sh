#!/bin/bash
# Run a resumable experiment as a child of a persistent runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/.deps:$PWD" USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/lora-cache-20261226}"
mkdir -p tmp/logs
tag="$1"
shift
trap 'echo $? >"tmp/logs/$tag.exit"' EXIT
"$@"
