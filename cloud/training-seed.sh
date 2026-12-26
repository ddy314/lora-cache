#!/bin/bash
# Work on a separate copy so that an alternate seed can never change the main bank.
set -euo pipefail
case "$1" in
    2203|3203|4203) seed=$1 ;;
    *) echo "Choose one of the three additional 0.5B seeds." >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
unset DRIVE_DIR PY
export PYTHONPATH=. USE_TF=0 USE_FLAX=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
python scripts/fetch.py q05 squad boolq hermes spider spidersrc hotpot db bfcl bfturn coqa
where="$PWD/tmp/seed-$seed"
dest="$PWD/tmp/rebuilt-replications/seed-$seed"
if [[ ! -d "$where" ]]; then
    mkdir -p "$where/tmp/models"
    ln -s "$PWD/tmp/data" "$where/tmp/data"
    ln -s "$PWD/tmp/models/q05" "$where/tmp/models/q05"
fi
tar --exclude=__pycache__ -cf - src scripts configs cloud analysis value_frames | (cd "$where" && tar -xf -)
cd "$where"
bash cloud/controlled.sh q05 --seed "$seed"
python -u scripts/chatfit.py q05
python -u scripts/export.py q05
python -u scripts/width.py q05
python -u scripts/parity.py q05
bash cloud/main.sh q05
python -u scripts/dialogue.py q05 --condition both --mass --tag audited- --max-batch 8 --budget 15400
python scripts/regrade.py --models q05 --allow-missing
python scripts/pack.py --models q05 --seed-study "$seed" --out "$dest"
echo "Finished seed $seed in $dest"
