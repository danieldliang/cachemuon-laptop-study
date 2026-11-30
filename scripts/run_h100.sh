#!/usr/bin/env bash
# Train the named configs one at a time. Re-run the same command to resume.
#   scripts/run_h100.sh configs/h100/gram_bf16.json [more configs...]
# Stops at the first failure; it never changes the run settings.
# To pause: touch runs/h100/STOP (checkpoints after the current step).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then
  echo "usage: $0 CONFIG [CONFIG...]" >&2
  exit 2
fi
PYTHON="${PYTHON:-python}"
"$PYTHON" -m cachemuon.preflight "$@"
for config in "$@"; do
  echo "=== $config"
  run_dir=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_dir"])' "$config")
  mkdir -p "$run_dir"
  "$PYTHON" -u -m cachemuon.train_long --config "$config" 2>&1 | tee -a "$run_dir/console.log"
done
