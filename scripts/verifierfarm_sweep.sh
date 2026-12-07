#!/usr/bin/env bash
# Sweep AdamW and GramMuon learning rates on graph navigation and scheduling.
#   SFT_DIR=/path/to/sft bash scripts/verifierfarm_sweep.sh
# CacheMuon uses the GramMuon rate with the best discovery score.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
assets="$root/handoff/verifierfarm"
py="${PYTHON:-$root/.venv/bin/python}"
model="${MODEL_DIR:-$root/models/gpt2-607a30d}"
sft="${SFT_DIR:?Set SFT_DIR to a completed verifierfarm_sft.py output directory}"
out="${RUN_DIR:-$root/runs/verifierfarm-sweep}"
updates="${RL_UPDATES:-400}"
read -r -a seeds <<< "${SEEDS:-73109 73110 73111 73112}"
read -r -a adam_lrs <<< "${ADAM_LRS:-1e-6 3e-6 1e-5}"
read -r -a muon_lrs <<< "${MUON_LRS:-3e-5 1e-4 3e-4}"
mkdir -p "$out"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
data="$assets/scaling_src"
panels="$assets/panels"

run_seed() {
  local arm="$1" lr="$2" seed="$3"
  local config_dir="$out/$arm-lr$lr"
  local run_dir="$config_dir/seed-$seed" log="$config_dir/seed-$seed.log"
  if [[ -e "$run_dir/summary.json" ]]; then
    return
  fi
  rm -rf "$run_dir"  # Restart any partial run. Its log stays in the parent directory.
  local lr_flag=--muon-lr
  if [[ "$arm" == adamw ]]; then
    lr_flag=--adam-lr
  fi
  mkdir -p "$config_dir"
  "$py" "$root/verifierfarm_grpo.py" --scaling-repo "$data" --confirmation "$panels/confirmation.jsonl" \
    --discovery "$panels/discovery.jsonl" --extra-rl-panel "$panels/rl-extra.jsonl" --pretrained-gpt2 "$model" \
    --sft-gpt2 "$sft" --out "$run_dir" --rollout-seed "$seed" --batches "$((updates / 2))" --test-per-family 24 \
    --families graph_navigation scheduling --arms "$arm" "$lr_flag" "$lr" --eval-every 100 --selection-eval \
    2>&1 | tee -a "$log" | grep -E "updates (200|400) |Traceback|Error" || true
  if [[ ! -e "$run_dir/summary.json" ]]; then
    echo "$arm lr=$lr seed=$seed failed; see $log" >&2
    exit 1
  fi
  echo "done $arm lr=$lr seed=$seed $(date +%s)"
}

for seed in "${seeds[@]}"; do
  for lr in "${adam_lrs[@]}"; do
    run_seed adamw "$lr" "$seed"
  done
  for lr in "${muon_lrs[@]}"; do
    run_seed gram "$lr" "$seed"
  done
done
best="$("$py" "$assets/sweep_report.py" "$out" --best gram)"
echo "GramMuon's best learning rate on the discovery panel: $best"
for seed in "${seeds[@]}"; do
  run_seed cache_async "$best" "$seed"
done
for config in "$out"/*-lr*/; do
  "$py" "$root/audit_verifierfarm_rewards.py" --repo "$data" --panel "$panels/confirmation.jsonl" \
    --extra-rl-panel "$panels/rl-extra.jsonl" --root "$config" > "${config%/}/reward-audit.log"
done
"$py" "$assets/sweep_report.py" "$out"
