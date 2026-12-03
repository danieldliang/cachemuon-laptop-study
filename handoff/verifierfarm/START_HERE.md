# GPT-2 Small on VerifierFarm with one H100

Run full-parameter supervised fine-tuning (SFT) on verified demonstrations, then compare GRPO optimizers from the same saved model. This branch includes the experiment code, verifier and frozen data. Setup installs the Python environment. The prepare step downloads the public, revision-pinned GPT-2 Small weights. One Linux NVIDIA GPU with BF16, Python 3.11 or 3.12, Bash, `flock`, a CUDA 12.8-compatible NVIDIA driver and a writable filesystem are required. Allow about 40 GB for the default campaign and its environment. Additional seeds or separate runs increase storage use.

## Launch

```bash
git clone --branch verifierfarm-grpo --single-branch https://github.com/danieldliang/cachemuon-laptop-study.git
cd cachemuon-laptop-study
bash scripts/verifierfarm_h100.sh setup
bash scripts/verifierfarm_h100.sh prepare
bash scripts/verifierfarm_h100.sh smoke
bash scripts/verifierfarm_h100.sh all
```

Run setup and prepare on a machine with internet access. Run training inside a one-GPU allocation. The smoke run exercises SFT and all four GRPO arms and writes to a separate `smoke/` directory. The full run uses the same launcher. Both can use the downloaded assets offline. The launcher selects the PyTorch CUDA GEMM backend for all optimizers so the H100 comparison uses the same algorithm as the laptop pilot. Triton compiles the cache gate on the target GPU. The optional Quack backend requires the upstream kernel dependencies and changes the timing comparison.

## Default experiment

| Stage | Settings |
|---|---|
| SFT | All 124,439,808 parameters of pretrained GPT-2 Small. AdamW, 1,280 verified demonstrations across arithmetic, graph navigation, program synthesis and scheduling, batch size 16, six epochs and 480 updates. Answer tokens and EOS contribute to the loss. The discovery panel measures answer-token loss before and after SFT. |
| GRPO | 400 optimizer updates per arm and seed. Each of 200 rollout batches has four distinct prompts, one from each family. Draw four answers per prompt and take two clipped policy updates against the frozen SFT reference. Evaluate the 96 fixed held-out prompts at 0, 100, 200, 300 and 400 updates. |
| Arms | `adamw`, `gram`, `cache_async`, `cache_tiled`. The tiled arm blends one 128-row repair at weight 0.5. Both caching arms use gamma 5. Add `cache_sync` for the synchronous implementation. |
| Repeats | Rollout seeds 73109, 73110 and 73111. Arm order rotates by seed. One common SFT seed and fixed evaluation draws. |

The first 16 training batches reproduce the pilot prompt order. Subsequent batches draw unique examples from a frozen extension with 384 prompts per family. The SFT, RL and evaluation prompts are disjoint by ID and text. Arithmetic scoring follows precedence in the displayed expression. The bundled bank supports up to 800 optimizer updates per arm without recycling prompts. Changing the SFT seed or budget creates a different initialization. These are proposed extended runs. The earlier 32-update optimizer comparisons used three SFT epochs.

## Change the budget or run stages separately

```bash
export RUN_DIR="$PWD/runs/extended-01"
export SFT_EPOCHS=6 RL_UPDATES=400
export ARMS="adamw gram cache_async cache_tiled"
export SEEDS="73109 73110 73111"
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
