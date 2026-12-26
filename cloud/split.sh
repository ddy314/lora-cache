#!/bin/bash
# Keep the native replay in every equal-size partition on small devices.
set -euo pipefail
model=sm17
export PYTORCH_ALLOC_CONF=expandable_segments:True
for k in 1 2 3;do
  case "$k" in
      1) methods=(native raw frame self);;
      2) methods=(native pre neutral rebase);;
      3) methods=(native tail32 matched r8);;
  esac
  "${PY:-python}" -u scripts/evaluate.py "$model" sql tool qa --tag "slice$k" --count 512 \
      --max-batch 12 --token-budget 3200 --check --probes 112 --lock-probes --exported --methods "${methods[@]}"
done
"${PY:-python}" scripts/join.py
