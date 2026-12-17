#!/usr/bin/env bash
set -euo pipefail
# Forward explicit parent/cache/output paths to either LoRA recipe.
STAGE="${1:?Usage: lora_worker.sh <expansion|balance> [training arguments]}"
shift
case "$STAGE" in
  expansion) MODULE=scripts.train_stage2c ;;
  balance) MODULE=scripts.train_stage2d ;;
  *) exit 2 ;;
esac
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}."
exec python -m "$MODULE" "$@"
