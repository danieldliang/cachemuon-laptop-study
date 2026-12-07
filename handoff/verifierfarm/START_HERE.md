# GPT-2 Small on VerifierFarm

We compare AdamW, GramMuon and CacheMuon on arithmetic, graph navigation, program synthesis and scheduling. Each task has a verifier that scores the generated answers. We first fine-tune GPT-2 Small on verified demonstrations, then start each optimizer's group relative policy optimization (GRPO) run from that same model. The verifier and prompt panels are included in this directory.

The earlier pilot used three epochs of supervised fine-tuning (SFT) and 32 GRPO updates per optimizer. The launcher defaults below are for the planned longer runs.

## Run on one H100

Use Linux with one NVIDIA H100, a CUDA 12.6-compatible driver, Python 3.11 or 3.12, Bash, `flock` and a C compiler. Allow about 40 GB of writable storage for the environment and default run. More seeds or separate runs need more space.

Run these commands from the project root with internet access on the first setup. `setup` creates `.venv` and installs PyTorch 2.7.1's CUDA 12.6 build. The solver package separately lists CUDA 12.9 or newer for its kernels. `prepare` downloads the pinned GPT-2 Small snapshot and checks the weights.

```bash
bash scripts/verifierfarm_h100.sh setup
bash scripts/verifierfarm_h100.sh prepare
```

Inside your one-GPU allocation, run the smoke test first. It exercises SFT and all three GRPO optimizers under `runs/verifierfarm-h100/smoke/`. The full run writes alongside that directory. Both stages can run offline after setup and preparation.

```bash
bash scripts/verifierfarm_h100.sh smoke
bash scripts/verifierfarm_h100.sh all
```

For H100 timings we use the same optimizer implementation and PyTorch build as the earlier asynchronous cache runs. Full solves use the CUDA kernels from `gram-newton-schulz`. Triton compiles the CacheMuon cache check on the GPU. The laptop pilot used the package's plain PyTorch solver, so timing differences across those experiments include both hardware and solver differences. [Pinned revisions](source.json)

## What the default run measures

**SFT.** AdamW updates all 124,439,808 parameters on 1,280 verified demonstrations, 320 from each task. Six passes at a batch size of 16 give 480 updates. The loss covers the answer tokens and the end-of-sequence token. We measure that same loss on the discovery panel before and after fine-tuning.

**GRPO.** Each rollout batch has four distinct prompts, one per task. We draw four answers per prompt and take two clipped policy updates per batch using the frozen SFT model as the reference. The default budget is 250 batches, or 500 updates per optimizer. We score the same 96 held-out prompts at 0, 100, 200, 300, 400 and 500 updates.

The default optimizers are `adamw`, `gram` and `cache_async`. CacheMuon uses gamma 5. Add `cache_sync` to run its synchronous version. The default rollout seed is 73109. With multiple seeds, the launcher rotates optimizer order. It keeps the SFT seed and the evaluation draws fixed.

The first 16 GRPO batches follow the pilot prompt order. The extension adds 384 prompts per task. Together they cover 800 updates per optimizer before you would have to reuse a prompt. The SFT, RL training and evaluation sets are disjoint by both ID and prompt text. Arithmetic answers follow operator precedence in the displayed expression.

## Change the run

To run the two stages separately with the default budget, choose a run directory and use the same settings for both commands.

```bash
export RUN_DIR="$PWD/runs/extended-01"
export SFT_EPOCHS=6 RL_UPDATES=500
export ARMS="adamw gram cache_async"
export SEEDS="73109"
bash scripts/verifierfarm_h100.sh sft
bash scripts/verifierfarm_h100.sh rl
```

- For the pilot's 240 SFT updates, set `SFT_EPOCHS=3`. Changing the SFT seed or training budget changes the checkpoint that every GRPO run starts from.
- `RL_UPDATES` and `EVAL_EVERY` count optimizer updates and must be even. `SAVE_BATCHES` counts rollout batches, so the default of 25 saves a checkpoint every 50 updates.
- Use a fresh `RUN_DIR` when you change the design. To try another RL budget with the same SFT model, set `SFT_DIR` to the completed SFT directory and run the `rl` stage in the new `RUN_DIR`.
- Set `SYSTEM_PYTHON` to select the interpreter that creates `.venv` during setup. For the later stages, `PYTHON` selects an existing compatible interpreter and `MODEL_DIR` selects a local copy of the pinned snapshot.

## Restart and read the results

After an interruption, rerun the same command with the original code revision, settings and output directory. SFT restarts after the last saved epoch. GRPO restarts after the last saved rollout batch and restores the model and optimizer states, including CacheMuon's cached transforms. Each rollout has its own sampling seed, so a batch after the checkpoint can be replayed. The launcher holds a lock on the run directory while writing.

The launcher writes these files under `RUN_DIR` (default `runs/verifierfarm-h100/`).

| Path | Contents |
| --- | --- |
| `sft/` | Loadable model and tokenizer, checkpoint provenance, training log and rolling checkpoint |
| `seed-*/<arm>/` | Final loadable policy, rolling checkpoint, per-update metrics, sampled training answers and held-out answers. Intermediate evaluations use names such as `eval-000100.json`. The final evaluation is `heldout.json`. |
| `RESULTS.md` | Side-by-side optimizer comparison |
| `aggregate.json` | Evaluation curves for each seed |
| `verifier-audit.json` | Independent replay of the recorded rewards |

When sharing the comparison, include the aggregate curves, reward audit and each seed's `design.json` alongside `RESULTS.md`. The design files record the settings used for each run.
