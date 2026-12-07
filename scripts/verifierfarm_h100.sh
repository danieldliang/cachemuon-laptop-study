#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
assets="$root/handoff/verifierfarm"
stage="${1:-help}"
case "$stage" in
  setup|prepare|smoke|all|sft|rl|report) ;;
  *)
    echo "Usage: bash scripts/verifierfarm_h100.sh {setup|prepare|smoke|sft|rl|all|report}"
    exit 2
    ;;
esac

if [[ "$stage" == setup ]]; then
  "${SYSTEM_PYTHON:-python3}" -m venv "$root/.venv"
  py="$root/.venv/bin/python"
  "$py" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12), "Use Python 3.11 or 3.12"'
  "$py" -m pip install --upgrade pip
  # Match the PyTorch build and solver kernels used in the async-gate H100 runs.
  "$py" -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1
  "$py" -m pip install -r "$root/requirements.txt" --no-build-isolation
  "$py" -m pip install transformers==4.57.3 huggingface-hub==0.36.0 safetensors==0.6.2 tokenizers==0.22.0
  "$py" -c 'import torch, transformers, gram_newton_schulz, quack; print(torch.__version__, transformers.__version__)'
  exit 0
fi

py="${PYTHON:-$root/.venv/bin/python}"
model="${MODEL_DIR:-$root/models/gpt2-607a30d}"
out="${RUN_DIR:-$root/runs/verifierfarm-h100}"
per_family="${SFT_PER_FAMILY:-320}"
epochs="${SFT_EPOCHS:-6}"
batch_size="${SFT_BATCH_SIZE:-16}"
updates="${RL_UPDATES:-500}"
eval_per_family="${EVAL_PER_FAMILY:-24}"
eval_every="${EVAL_EVERY:-100}"
save_batches="${SAVE_BATCHES:-25}"
read -r -a seeds <<< "${SEEDS:-73109}"
read -r -a arms <<< "${ARMS:-adamw gram cache_async}"

if [[ "$stage" == smoke ]]; then
  out="$out/smoke"
  epochs=1
  batch_size=8
  per_family=8
  updates=6
  eval_per_family=2
  eval_every=2
  save_batches=2
  seeds=(73109)
  arms=(adamw gram cache_async)
fi

if [[ "$stage" != report ]]; then
  "$py" "$assets/prepare_model.py" "$model"
  if [[ "$stage" == prepare ]]; then
    exit 0
  fi
fi
if ! [[ "$updates" =~ ^[1-9][0-9]*$ ]] || (( updates % 2 )); then
  echo "RL_UPDATES must be a positive even number (two optimizer steps per rollout batch)." >&2
  exit 2
fi

mkdir -p "$out"
out="$(cd "$out" && pwd)"
exec 9>"$out/.lock"
if ! flock -n 9; then
  echo "Another process owns $out. Use a separate RUN_DIR." >&2
  exit 1
fi
shopt -s inherit_errexit
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
if [[ "$stage" != report ]]; then
  "$py" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "A BF16-capable NVIDIA GPU is required"; print(torch.cuda.get_device_name())'
fi

sft="${SFT_DIR:-$out/sft}"
if [[ "$stage" == smoke ]]; then
  sft="$out/sft"
fi
data="$assets/scaling_src"
panels="$assets/panels"
extra="${RL_PANEL:-$panels/rl-extra.jsonl}"

if [[ "$stage" == sft || "$stage" == all || "$stage" == smoke ]]; then
  "$py" "$root/verifierfarm_sft.py" --repo "$data" --panels "$panels" --model "$model" --out "$sft" \
    --seed "${SFT_SEED:-92817}" --epochs "$epochs" --per-family "$per_family" --batch-size "$batch_size" --resume \
    2>&1 | tee -a "$out/sft.log"
  if [[ "$stage" == sft ]]; then
    exit 0
  fi
fi

if [[ "$stage" != report ]]; then
  for index in "${!seeds[@]}"; do
    seed="${seeds[$index]}"
    # Rotate the first optimizer across seeds.
    order=()
    for offset in "${!arms[@]}"; do
      arm_index=$(( (index + offset) % ${#arms[@]} ))
      order+=("${arms[$arm_index]}")
    done
    "$py" "$root/verifierfarm_grpo.py" --scaling-repo "$data" --confirmation "$panels/confirmation.jsonl" \
      --discovery "$panels/discovery.jsonl" --extra-rl-panel "$extra" --pretrained-gpt2 "$model" --sft-gpt2 "$sft" \
      --out "$out/seed-$seed" --rollout-seed "$seed" --batches "$((updates / 2))" --test-per-family "$eval_per_family" \
      --arms "${arms[@]}" --arm-order "${order[@]}" --eval-every "$eval_every" --checkpoint-batches "$save_batches" \
      --save-final 2>&1 | tee -a "$out/seed-$seed.log"
  done
fi

"$py" "$root/audit_verifierfarm_rewards.py" --repo "$data" --panel "$panels/confirmation.jsonl" \
  --extra-rl-panel "$extra" --root "$out" > "$out/reward-audit.log"
"$py" "$assets/report.py" "$out" "${seeds[@]}"
