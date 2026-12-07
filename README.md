# GramMuon and CacheMuon on one H100

Aiden Zhang and Daniel Liang

We use GPT-2 Small to study when it's worth reusing a matrix transform. In pretraining, we compare GramMuon with two versions of CacheMuon on OpenWebText. Both CacheMuon versions use the same rule for reusing a transform. They differ in how often the CPU waits for the GPU. In post-training, we compare optimizers by how often the model produces an answer that passes a verifier.

## VerifierFarm post-training

We fine-tune pretrained GPT-2 Small on verified demonstrations, then start AdamW, GramMuon and CacheMuon from that same checkpoint for group relative policy optimization (GRPO). The default is 480 supervised updates followed by 500 GRPO updates per optimizer with one rollout seed. The run guide covers setup, a short smoke test, checkpoint recovery and scoring. [Run VerifierFarm](handoff/verifierfarm/START_HERE.md)

## OpenWebText pretraining

Each full configuration calls for a 124M-parameter model and 30,520 steps. A step uses one batch of 32 sequences of 1,024 tokens, giving **1,000,079,360 tokens per run**. There are no completed H100 pretraining logs in this repository. The BF16 solver kernels still need verification with PyTorch 2.7.1 for these runs.

| Configuration | Update on the 36 rectangular matrices | When the CPU waits for cache checks |
| --- | --- | --- |
| [GramMuon](configs/h100/gram_bf16.json) | Run Gram Newton-Schulz at every step. | No cache checks. |
| [CacheMuon](configs/h100/cache_bf16.json) | Reuse the cached transform when its residual is at most 5. Otherwise solve again. | Once after queuing the checks and the work that can proceed without them. |
| [CacheMuon, synchronous](configs/h100/cache_sync_bf16.json) | Same update as CacheMuon. | Once per check. |

All three use standard Newton-Schulz on the 12 square matrices, without caching. That accounts for all 48 attention and MLP weight matrices. AdamW updates the embeddings, biases and layer norms.

We use five solver iterations, epsilon 1e-7 and PolarExpress coefficients with a 1.05 safety factor. On rectangular matrices we restart once, after iteration 2. We normalize momentum in FP32 before casting to BF16. Muon uses a learning rate of 0.001 and EMA momentum of 0.95. AdamW uses 0.002 and betas of (0.9, 0.999). Both have weight decay 1e-4. Following Table 5 of the CacheMuon paper, the learning rates stay flat for the first 40% of training, then decay linearly toward 5% of their starting values.

Seed 42, zero dropout and a full batch per update are common to all three configs. The forward pass and loss use BF16 autocast, which keeps some operations in FP32. Backpropagation follows those forward dtypes. Parameters, gradients, momentum and AdamW state are FP32. The solver and cached transforms are BF16. For the residual, CacheMuon computes the Gram product in BF16 and its norm in FP32. We disable TF32. See the [trainer](cachemuon/train_long.py) and [optimizer](cachemuon/optimizers.py).

### Run pretraining

1. On Linux, install PyTorch 2.7.1 with a CUDA build compatible with your driver. From the repository root, run `python -m pip install -r requirements.txt --no-build-isolation`. The solver package lists CUDA 12.9 or newer and an H100, B200 or B300. Check the GPU model, available disk space and whether another job is using the GPU. The launcher leaves those checks to you.
2. Run `python -m cachemuon.prepare_openwebtext`. It uses `curl` to download about 18 GB of tokens and verifies both files against their SHA-256 hashes. You can do this on CPU before your GPU allocation. Rerun the command to resume an interrupted download or verify files after copying them. The trainer reads local files and checks their sizes only.
3. Run the preflight below. It moves earlier smoke-run directories aside, trains each config for 20 steps and checks that all three have identical step-0 validation loss and step-1 training loss. It reports peak GPU memory and estimates the full runs' wall time from the last ten steps and validation overhead. CacheMuon's hit rate can change during training, so leave room in the allocation.

   ```sh
   scripts/preflight_h100.sh
   ```

4. Launch the full configs in order. The script stops at the first failure.

   ```sh
   scripts/run_h100.sh configs/h100/gram_bf16.json configs/h100/cache_bf16.json configs/h100/cache_sync_bf16.json
   ```

Allow **40 GB of free disk space** for the data, nine snapshots (about 12 GB budgeted), logs and headroom. A local SSD helps with random reads. The trainer memory-maps the token files, so the full 18 GB stays on disk and only the needed pages enter RAM. The OS can reclaim cached pages. This adds no GPU memory requirement. Slow storage shows up in wall time, outside the timed training step.

### Data and validation

Each training batch draws 32 independent contiguous windows from the full 9.0B-token OpenWebText training file, uniformly and with replacement. The windows overlap. For the configured steps we count about 946.5M distinct input positions, or 5.4% repeats. The paper describes this sampling method but doesn't specify its sampling seed, exact split or training-set size. Our batches therefore won't reproduce its exact data. [Data revision and checksums](data/openwebtext_manifest.json)

Batches depend on the fixed data seed and step number. To check your NumPy sampler, compare the output of the following command with `sampling_sha256` in the manifest. It covers the starting positions for all 30,520 batches.

```sh
python -c "from cachemuon.data import sampling_sha256; print(sampling_sha256())"
```

The trainer builds the model before the optimizers. Compare starting losses on the same hardware and software. A mismatch can flag a difference in the data or initialization. Equal losses alone can't prove every weight and input matches. The code doesn't force deterministic GPU kernels, so investigate even small differences.

At each evaluation we reuse 25 batches of 8 sequences from the first million validation tokens, for 204,800 tokens per evaluation. The paper also uses 25 batches, but gives no batch size and uses a different split. Our comparison notes list **3.230** as a reference loss. We couldn't locate it in the paper's text or tables. Confirm its source and whether it refers to best or final loss before citing it. Small differences across splits are hard to interpret. For our runs, both `best.val_loss` and `final_val_loss` are in `summary.json`.

### Snapshots and restarts

A stopped pretraining run starts over. The trainer won't start in a directory containing `metrics.jsonl`. Move the interrupted run aside and relaunch just that config. The same guard applies to smoke runs. VerifierFarm has its own restart support.

A pretraining snapshot records the step, config, model, AdamW state and Muon state, including momentum and BF16 cached transforms. GramMuon saves only step 30,520. Both CacheMuon configs save steps 3,000, 15,000, 27,500 and 30,520. Smoke runs save none. Only the steps listed in `snapshot_steps` produce weights, so the best-validation weights are saved only if that step is listed. Use step numbers from 1 through `steps`, inclusive. The trainer silently ignores out-of-range values. Each snapshot is about 1.1 GiB. Copy the ones you need off a rented machine before releasing it.

We save snapshots for follow-up timing experiments with asynchronous decisions, fused kernels and branch prediction. There's no runner here to launch those experiments from a snapshot. For a separate script, load the training state with `torch.load(path, map_location="cpu", weights_only=True)` and restore `model`, `muon` and `adamw` with `load_state_dict`. After the saved update, the next windows come from `batch_starts(step)`. Hit and FLOP totals start over because the snapshot omits those counters. Saving counts toward wall time.

### Reading a run directory

| File | What to look for |
| --- | --- |
| `metrics.jsonl` | One row per update. `loss` is the batch loss before the update. `step_seconds` covers forward, backward and both optimizers, with GPU synchronization at both ends. GPU events give `muon_ms`, `adamw_ms` and the combined `optimizer_interval_ms`. |
| `matrix_metrics.jsonl`, `matrices.json` | One row per step with 48 matrix entries in matching order. The matrix list gives names and shapes. Group by shape and `result` when comparing timings. |
| `validation.json` | Step 0, then every 100 steps (10 in smoke runs), and the final step. |
| `summary.json` | Written on completion. Includes config, best and final validation loss, hit and FLOP totals, peak memory, total times, GPU model and PyTorch/CUDA versions. |
| `console.log` | The same progress printed to the terminal every ten steps, plus final times. |

`hit_rate` is the fraction of checks that hit on that step. `hits`, `probes` and `cumulative_hit_rate` are totals and rate to date. A step with no checks has a null hit rate (`None` in the console). This includes all GramMuon steps and CacheMuon's first step. CacheMuon then checks 36 rectangular matrices per step. `total_training_seconds` sums the timed steps. `total_wall_seconds` also includes setup, data reads, validation and snapshot writes. Training stops on nonfinite training or validation loss. There is no separate gradient check in this trainer.

Matrix results are `standard` for square matrices, `gram` for a GramMuon solve, and `fresh` for CacheMuon's initial solve before it has a transform. A `hit` reuses the transform. A `miss` includes the failed check, solve and new transform. Matrix `ms` covers the check and solve work that applies to that result. It excludes momentum, the weight update and the explicit wait for residuals. That wait is included in `muon_ms`. GPU events can include idle time while the host queues work. Compare like shapes after warm-up, keeping in mind that all `fresh` timings come from step 1 and a run with no misses has no miss timing to report.

The logged `residual` is null if there was no check. NaN and positive infinity count as misses. Python's JSON reader accepts the resulting `NaN` and `Infinity` literals, but strict JSON readers reject them.

### Limits of the comparison

- **Precision and solver.** The Gram Newton-Schulz blog and package use FP16. The CacheMuon paper specifies BF16 for GPT-2 without giving the Newton-Schulz or cached-transform dtype separately. We use BF16 for both. Since version 0.1.6 has no precision switch, we substitute BF16 for the solver module's `torch.float16` in memory. Its installed files stay intact. We also wrap its private matrix multiply to capture the two Q factors and multiply them to recover the cached transform. Keep the package version pinned. The paper's main text (§3.1) and the blog implementation restart after iteration 2. The paper's appendix pseudocode restarts before it. We follow the main text. Our standard solve on square matrices follows the blog and differs from the CacheMuon paper.
- **Hit rate and loss.** The paper reports a 45% hit rate for GPT-2 Small. It gives no square-matrix exception, so its denominator may differ from our 36 rectangular checks. If our rate comes out lower, inspect `residual` by shape. One hypothesis is that rounding a cached Q to BF16 raises its residual when Q has large gain along near-zero directions. That would affect CacheMuon alone. We compare caching at this precision, with only one training seed per method. Small loss gaps may be noise.
- **Timing.** Full solves use the package's CUDA kernels. Recovering the transform and checking the cache use PyTorch, which can make caching look less favorable. The package solver runs without `torch.compile`. On CUDA we compile just the normalization, `Q @ X` and residual check, without CUDA graphs. First use includes compilation time. Rounding near the threshold can change a hit into a miss or vice versa. To disable it, set `COMPILE = False` in `cachemuon/optimizers.py`. To measure just the cost of waiting, compare the two CacheMuon configs with the same compile setting. Earlier synchronous timings also used an uncompiled check and can't isolate the effect of waiting. The GramMuon baseline uses the blog's solver and kernels but omits cross-layer batching, full optimizer compilation, separate Q/K/V updates and learning-rate scaling. Its time doesn't represent the blog's optimized implementation.
- **FLOP counts.** These are formula estimates. They count identity products the package skips and give no credit for symmetric kernels. Using standard Newton-Schulz on square matrices gives about **35.52 PFLOPs** for the full GramMuon run and **0.02328 PFLOPs** for the 20-step smoke run. The paper's **37.18 PFLOPs** matches using Gram Newton-Schulz on all 48 matrices. If the full-run total matches that number, check how square matrices were counted and look for `standard` in their logs. The total alone can't identify which kernels actually ran. [FLOP formulas](cachemuon/flops.py)

## Plotting and sources

The plotting scripts use NumPy and Matplotlib and read the run logs. For pretraining, `python scripts/plot_hero.py` reads the three configs' outputs under `runs/h100/`. For GRPO it reads the first seed directory by name under `runs/verifierfarm-hero/`. Its labels assume the default 500 updates and 96 held-out prompts. To use that layout, export `RUN_DIR="$PWD/runs/verifierfarm-hero"` before launching the default VerifierFarm run. The figures go to `figures/hero/`.

The separate learning-rate sweep uses graph navigation and scheduling. It selects rates on the discovery panel and reports performance on the held-out panel. After the sweep writes `aggregate.json`, run `python scripts/plot_sweep.py` to plot the results from `runs/verifierfarm-sweep/`. [Sweep launcher](scripts/verifierfarm_sweep.sh)

- [Muon](https://kellerjordan.github.io/posts/muon/)
- [Gram Newton-Schulz](https://dao-lab.ai/blog/2026/gram-newton-schulz/) and [the solver package](https://github.com/Dao-AILab/gram-newton-schulz)
- [CacheMuon](https://arxiv.org/html/2606.16371v1) and [The Polar Express](https://arxiv.org/abs/2505.16932)
- [OpenWebText tokens](https://huggingface.co/datasets/alexkstern/owt-gpt2bpe-9B)
- [Third-party code and licenses](THIRD_PARTY.md)
