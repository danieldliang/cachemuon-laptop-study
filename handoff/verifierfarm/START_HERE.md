# GPT-2 Small on VerifierFarm with one H100

The first stage uses supervised fine-tuning (SFT) to train GPT-2 Small on verified demonstrations. The second runs group relative policy optimization (GRPO) with AdamW, GramMuon and CacheMuon, each starting from the same SFT checkpoint. The branch includes the verifier and the frozen prompt panels.

Use a Linux machine with one NVIDIA H100, a CUDA 12.6-compatible driver, Python 3.11 or 3.12, Bash, `flock` and a C compiler. Allow about 40 GB of writable storage for the default run and its environment. Additional seeds and runs need more space.

## Launch

```bash
git clone --branch verifierfarm-grpo --single-branch https://github.com/danieldliang/cachemuon-laptop-study.git
cd cachemuon-laptop-study
bash scripts/verifierfarm_h100.sh setup
bash scripts/verifierfarm_h100.sh prepare
bash scripts/verifierfarm_h100.sh smoke
bash scripts/verifierfarm_h100.sh all
```

`setup` installs the Python environment. `prepare` downloads the pinned GPT-2 Small snapshot and checks the weights. Both commands need internet access on a fresh machine. Run `smoke` and `all` inside a one-GPU allocation. They can run offline after preparation. The smoke test runs SFT and all three GRPO optimizers under `smoke/`.

GramMuon and CacheMuon use the optimizer code from the `async-gate` H100 runs (commit `11a1b99`). Setup installs the same PyTorch 2.7.1 build for CUDA 12.6. Full solves use the H100 kernels from `gram-newton-schulz`, and Triton compiles the cache gate on the GPU. The laptop pilot used the package's plain PyTorch solver, so compare optimizer timings within each hardware setup.

## Default experiment

| Stage | Settings |
|---|---|
| SFT | All 124,439,808 parameters of pretrained GPT-2 Small. AdamW, 1,280 verified demonstrations across arithmetic, graph navigation, program synthesis and scheduling, batch size 16, six epochs and 480 updates. Answer tokens and EOS contribute to the loss. The discovery panel measures answer-token loss before and after SFT. |
| GRPO | 500 optimizer updates per arm. Each of 250 rollout batches has four distinct prompts, one from each family. Draw four answers per prompt and take two clipped policy updates against the frozen SFT reference. Evaluate the 96 fixed held-out prompts at 0, 100, 200, 300, 400 and 500 updates. |
| Arms | `adamw`, `gram`, `cache_async`. CacheMuon uses gamma 5. Add `cache_sync` for the synchronous implementation. |
| Seeds | The default rollout seed is 73109. With multiple rollout seeds, arm order rotates. The SFT seed and evaluation draws stay fixed. |

The first 16 GRPO batches use the pilot prompt order. Later batches draw from a frozen extension with 384 prompts per family, enough for 800 total updates per arm without reusing prompts. The SFT, RL and evaluation sets are disjoint by both ID and prompt text. The arithmetic verifier follows operator precedence in the displayed expression.

The table describes the planned extended runs. The earlier pilot used three SFT epochs and 32 GRPO updates per arm. Changing the SFT seed or budget changes the starting checkpoint.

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

To resume an interrupted run, use the original code revision, settings and output directory. SFT resumes after the last saved epoch. GRPO resumes after the last saved rollout batch, restoring the model and optimizer states, including CacheMuon's cached transforms. The launcher locks the run directory while writing. Each rollout has a fixed sampling seed so it can be replayed after an interruption.

- `sft/` contains the loadable SFT model and tokenizer, provenance, training log and rolling checkpoint.
- `seed-*/<arm>/` contains the final loadable policy, rolling checkpoint, per-update metrics, sampled training completions and held-out completions. Intermediate evaluations are named `eval-000100.json`, etc. The final evaluation is `heldout.json`.
- `RESULTS.md` compares the optimizers. `aggregate.json` contains the evaluation curves for each seed, and `verifier-audit.json` records the independent reward replay. For review, share these three files along with each seed's `design.json`.
