#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then echo "usage: $0 <stage2b_train.py arguments>" >&2; exit 2; fi
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}."
exec python scripts/train_stage2b.py "$@"
