#!/bin/bash
set -euo pipefail
python -u scripts/collect.py sm17 --audit-only
python -u scripts/readfit.py sm17 sm17-tool sm17-sql sm17-qa --save-token
python -u scripts/chatfit.py sm17
