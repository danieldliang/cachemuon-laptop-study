#!/usr/bin/env bash
# Checks to pass on the H100 before the three full runs:
#   scripts/preflight_h100.sh
# Runs the data and optimizer tests, then a 20-step smoke run of each method,
# and checks that all three start from the same losses. Prints an estimate of
# each full run's time. Earlier smoke results are moved aside, not deleted.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHON
smoke=(configs/h100/smoke_gram_bf16.json configs/h100/smoke_cache_bf16.json configs/h100/smoke_cache_sync_bf16.json)
full=(configs/h100/gram_bf16.json configs/h100/cache_bf16.json configs/h100/cache_sync_bf16.json)
"$PYTHON" -m tests.test_data
"$PYTHON" -m tests.test_optimizers
stamp=$(date +%Y%m%d-%H%M%S)
for config in "${smoke[@]}"; do
  run_dir=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_dir"])' "$config")
  if [ -e "$run_dir" ]; then mv "$run_dir" "$run_dir.$stamp"; fi
done
scripts/run_h100.sh "${smoke[@]}"
"$PYTHON" scripts/preflight_check.py --smoke "${smoke[@]}" --full "${full[@]}"
