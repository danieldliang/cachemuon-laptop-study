# GPT-2 Small on VerifierFarm with one H100

Run full-parameter supervised fine-tuning (SFT) on verified demonstrations, then compare GRPO optimizers from the same saved model. This branch includes the experiment code, verifier and frozen data. Setup installs the Python environment. The prepare step downloads the public, revision-pinned GPT-2 Small weights. One NVIDIA H100 on Linux, Python 3.11 or 3.12, Bash, `flock`, a C compiler, a CUDA 12.6-compatible NVIDIA driver and a writable filesystem are required. Allow about 40 GB for the default campaign and its environment. Additional seeds or separate runs increase storage use.

## Launch

```bash
git clone --branch verifierfarm-grpo --single-branch https://github.com/danieldliang/cachemuon-laptop-study.git
cd cachemuon-laptop-study
bash scripts/verifierfarm_h100.sh setup
bash scripts/verifierfarm_h100.sh prepare
bash scripts/verifierfarm_h100.sh smoke
bash scripts/verifierfarm_h100.sh all
```

Run setup and prepare on a machine with internet access. Run training inside a one-GPU allocation. The smoke run exercises SFT and all three GRPO arms and writes to a separate `smoke/` directory. The full run uses the same launcher. Both can use the downloaded assets offline. GramMuon and CacheMuon use `cachemuon/optimizers.py` unchanged from the `async-gate` H100 runs (commit `11a1b99`): full solves run on the `gram-newton-schulz` package's CUDA kernels, and setup installs the same PyTorch 2.7.1 (CUDA 12.6) build those runs used. The kernels need an H100, so optimizer timings are not comparable with the laptop pilot, which used the package's plain PyTorch solver. Triton compiles the cache gate on the target GPU.

## Default experiment

| Stage | Settings |
|---|---|
| SFT | All 124,439,808 parameters of pretrained GPT-2 Small. AdamW, 1,280 verified demonstrations across arithmetic, graph navigation, program synthesis and scheduling, batch size 16, six epochs and 480 updates. Answer tokens and EOS contribute to the loss. The discovery panel measures answer-token loss before and after SFT. |
| GRPO | 500 optimizer updates per arm. Each of 250 rollout batches has four distinct prompts, one from each family. Draw four answers per prompt and take two clipped policy updates against the frozen SFT reference. Evaluate the 96 fixed held-out prompts at 0, 100, 200, 300, 400 and 500 updates. |
| Arms | `adamw`, `gram`, `cache_async`. CacheMuon uses gamma 5. Add `cache_sync` for the synchronous implementation. |
| Repeats | One rollout seed, 73109, so three GRPO runs in total. Set `SEEDS` for more; arm order then rotates by seed. One common SFT seed and fixed evaluation draws. |

The first 16 training batches reproduce the pilot prompt order. Subsequent batches draw unique examples from a frozen extension with 384 prompts per family. The SFT, RL and evaluation prompts are disjoint by ID and text. Arithmetic scoring follows precedence in the displayed expression. The bundled bank supports up to 800 optimizer updates per arm without recycling prompts. Changing the SFT seed or budget creates a different initialization. These are proposed extended runs. The earlier 32-update optimizer comparisons used three SFT epochs.

## Change the budget or run stages separately

```bash
export RUN_DIR="$PWD/runs/extended-01"
export SFT_EPOCHS=6 RL_UPDATES=500
export ARMS="adamw gram cache_async"
export SEEDS="73109"
bash scripts/verifierfarm_h100.sh sft
bash scripts/verifierfarm_h100.sh rl
```

Use `SFT_EPOCHS=3` for the pilot's 240-update SFT recipe. `RL_UPDATES` and `EVAL_EVERY` are measured in optimizer updates and must be even. `SAVE_BATCHES=25` checkpoints every 50 RL updates. Use a fresh `RUN_DIR` for a different design. To reuse a completed SFT checkpoint for another RL budget, set `SFT_DIR=/absolute/path/to/sft` and run the `rl` stage in a new output directory. Set `MODEL_DIR` to an existing pinned pretrained snapshot or `PYTHON` to an existing compatible interpreter. Setup uses `SYSTEM_PYTHON` to create its environment.

## Recovery and results

Rerun the same command with the same settings and output directory after an interruption. SFT resumes at a completed epoch and GRPO at a completed rollout-batch checkpoint. Work after the last checkpoint is replayed. Each GRPO snapshot contains the model and both applicable optimizer states, including cached transforms. Every rollout has its own deterministic sampling seed. The launcher locks the run directory while writing.

- `sft/` contains the loadable SFT model and tokenizer, provenance, training log and rolling checkpoint.
- `seed-*/<arm>/` contains the final loadable policy, rolling checkpoint, per-update metrics, sampled training completions and held-out completions. Intermediate evaluations are named `eval-000100.json`, etc. The final evaluation is `heldout.json`.
- `RESULTS.md` gives the comparison. `aggregate.json` includes per-seed evaluation curves. `verifier-audit.json` records the independent reward replay. Send these three files and the per-seed `design.json` files back for review.

The proposed sketch screen, subspace repair and GRPO-epoch gate are separate research ideas. The runnable arms are the implementations listed in the table.
