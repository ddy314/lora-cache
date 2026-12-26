#!/bin/bash
set -euo pipefail
for reader in sql sql2; do
    python -u scripts/evaluate.py q7 sql --reader "$reader" --tag "long-${reader}" \
        --generation 256 --cut 96 --count 512 --probes 16 --max-batch 24 --token-budget 7800 \
        --check --methods native raw frame
done
python -u scripts/evaluate.py q7 sql --reader base --writer rag --tag long-base \
    --generation 256 --cut 96 --count 512 --probes 1 --max-batch 40 --token-budget 10000 --methods native
