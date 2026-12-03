# GramMuon vs CacheMuon: GPT-2 Small on an H100

Two GPT-2 Small (124M) runs on OpenWebText, each with 30,520 steps of 32 × 1,024 tokens (**1,000,079,360 tokens**). **Neither run has been started, and this code has not yet been run on CUDA or an H100.**

Authors: Aiden Zhang and Daniel Liang. The earlier RTX 4070 laptop study, including its code, results and midterm report, is at commit [`6ee15f5`](https://github.com/danieldliang/cachemuon-laptop-study/tree/6ee15f5).

## VerifierFarm SFT and GRPO on one H100

The handoff trains GPT-2 Small on verifier-accepted demonstrations, then compares AdamW, GramMuon, CacheMuon and tiled CacheMuon from the same SFT checkpoint. The default is 480 SFT updates followed by 400 GRPO updates per optimizer for each of three rollout seeds. [Setup, launch and restart instructions](handoff/verifierfarm/START_HERE.md)

## Tiled interpolation on a cache miss

Select `method="cache_tiled"` in the optimizer or trainer configuration. The defaults are `tile_rows=128`, `tile_blend=0.5`, and `gamma=5`.

For a rectangular matrix, orient the momentum so that it has at most as many rows as columns. Let `C` be the usual cached update and `E = C Cᵀ − I`. A passing whole-matrix residual accepts `C` directly. On a miss, rank contiguous row tiles by the sum of squared entries in the corresponding rows of `E`, including columns outside the tile. Run Gram Newton–Schulz on the current momentum for the highest-error tile. Interpolate its update with the cached rows using the configured blend, and accept it only if the full matrix now passes the original residual threshold. Otherwise run the usual full solve and refresh the cache. A successful tile repair applies for one step. The next step probes the last full transform again. Square matrices follow the original square solver.

Replacing a tile can change only the corresponding rows and columns of the Gram error. If the remaining error already exceeds the threshold, a lower bound skips the local solve and goes directly to a full refresh. The logs distinguish direct hits (`hit`), accepted repairs (`interpolated`) and full refreshes after a failed check (`miss`). The async implementation batches the initial checks and waits on each attempted repair. Use measured optimizer time to judge whether the extra work pays off.

## The two runs

Muon updates the 48 attention and MLP matrices. AdamW updates the remaining parameters (embeddings and layer norms).

| | GramMuon (`gram_bf16`) | CacheMuon (`cache_bf16`) |
| --- | --- | --- |
| Follows | [Gram Newton-Schulz blog](https://dao-lab.ai/blog/2026/gram-newton-schulz/) | [CacheMuon paper](https://arxiv.org/html/2606.16371v1) |
| Newton-Schulz precision | **BF16** | **BF16**, including cached transforms |
| 36 rectangular matrices | Gram Newton-Schulz at every step | Cached transform, refreshed with the same solver when the residual exceeds gamma = 5 |
| 12 square matrices | Standard Newton-Schulz | Standard Newton-Schulz, no cache |

Both runs use:

- **Solver:** the official [`gram-newton-schulz`](https://github.com/Dao-AILab/gram-newton-schulz) package, version 0.1.6, with its CUDA kernels and `torch.compile` turned off. It uses five iterations, epsilon = 1e-7, and PolarExpress coefficients with a 1.05 safety factor on every matrix. Rectangular solves restart once, after iteration 2. Momentum is normalized in FP32 before the cast.
- **Optimizer settings (CacheMuon paper, Table 5):** Muon lr 0.001, EMA momentum 0.95 and weight decay 1e-4; AdamW lr 0.002, betas (0.9, 0.999) and weight decay 1e-4. Learning rates stay constant for 40% of steps, then decay linearly to 5%.
- **Training:** seed 42, full batches of 32 (no gradient accumulation), BF16 autocast for forward and backward passes, TF32 disabled, and `torch.compile` only for CacheMuon's cache check on CUDA (see Timing). Autocast keeps some operations in FP32. Weights, gradients, momentum and AdamW state are FP32. CacheMuon computes its residual's Gram product in BF16 and the norm in FP32. The `_bf16` in the config names covers both autocast and Newton-Schulz.

### Interpreting the comparison

- **The configured algorithms differ only in caching.** CacheMuon with every cache check forced to miss gives updates identical to GramMuon's (`tests/test_optimizers.py`). Each method has one seed, so small loss differences may still be noise.
- **Newton-Schulz uses BF16, which is a deviation from the blog.** The blog's final algorithm and the package use FP16. The CacheMuon paper says its GPT-2 runs use BF16, but does not separately give the precision of Newton-Schulz or its cached transforms. The package has no precision option, so `cachemuon/optimizers.py` replaces `torch` inside the package's solver module with a stand-in whose `float16` is BF16. The installed package files are not changed. **The package's CUDA kernels have not been run in BF16 here.**
- **The package does not return CacheMuon's transform.** `cachemuon/optimizers.py` wraps the package's `mm` function to save the two Q matrices it multiplies into X, then multiplies them together. This uses private parts of the package, so keep the version pinned. The multiplication and the cache checks use plain PyTorch, not the package's kernels. **This can make caching look less useful**, because only the full solves use the faster kernels.
- **The paper is inconsistent about the restart.** Its main text (Section 3.1) restarts after iteration 2, as the blog and its released code do. Its appendix pseudocode, with S = {2}, restarts before iteration 2. This code follows the main text.
- **Standard Newton-Schulz without caching on square matrices is a deviation from the CacheMuon paper.** The blog also uses standard Newton-Schulz on square matrices.
- **GramMuon uses the blog's solver and GPU kernels, not its full training and performance setup.** It does not use batching across layers, `torch.compile`, separate Q/K/V updates, or learning-rate scaling. Its timings do not represent the blog's optimized implementation.
- `hits` and `probes` count rectangular matrices only. `flops` uses the paper's formula, which counts identity products that the solver skips; it is not a hardware measurement.
- **Data sampling follows the paper's description:** each batch has 32 independent, uniformly random, contiguous 1,024-token windows from the full 9.0B-token OpenWebText training file. Windows can overlap, so the 1B training tokens are not all unique (946.5M distinct positions; 5.4% repeats). The paper does not give its sampling seed, exact train/validation split or training-data size, so this matches its method, not its exact data.

## Running

Run all commands from the repository root.

> **This setup needs more storage than the laptop study.** The dataset is now about **18 GB on disk**, up from 2 GB. Have at least **30 GB of free disk space** before downloading it: 18 GB for data, about 4 GB for the snapshots, plus logs and some spare. Use a local SSD or NVMe drive if possible, because random reads can be slow on network storage. That would add to wall time, not `step_seconds`.
>
> **This does not require 18 GB more RAM, and GPU memory use does not change.** The file is memory-mapped, so only the parts being read are loaded. The operating system may use spare RAM to cache the file, and can free that memory when needed.

1. **Install:** on Linux, install PyTorch first, then run `pip install -r requirements.txt --no-build-isolation`. Check that the PyTorch build supports the NVIDIA driver. The package also lists **CUDA 12.9 or newer** and an H100, B200 or B300 as requirements; **this has not been tested with PyTorch 2.7.1 here**. On an H100, `tests.test_optimizers` (step 3) runs full-size solves with the CUDA kernels.

   To run only the optimizer tests on a Mac, use Python 3.12, because the package cannot be imported on 3.14 with PyTorch 2.9.1. Install PyTorch and NumPy at the versions in `requirements.txt`, then run `pip install --no-deps gram-newton-schulz==0.1.6`. This skips the CUDA kernel packages, so the tests use the package's plain PyTorch version.
2. **Prepare the data:** `python -m cachemuon.prepare_openwebtext`. This downloads the full tokenized dataset (**about 18 GB**) with `curl` and verifies its SHA-256. It needs no GPU, so run it before paying for GPU time if possible. Run the same command again to resume an interrupted download.
3. **Test:**

   ```sh
   python -m tests.test_data
   python -m tests.test_optimizers
   ```

4. **Run 20-step smoke tests for both methods.** Check step times in `metrics.jsonl` and peak memory in `summary.json` under each `runs/h100/smoke_*` directory:

   ```sh
   scripts/run_h100.sh configs/h100/smoke_gram_bf16.json configs/h100/smoke_cache_bf16.json
   ```

5. **Start the two full runs, one after the other:**

   ```sh
   scripts/run_h100.sh configs/h100/gram_bf16.json configs/h100/cache_bf16.json
   ```

The launcher runs the configs in order and stops at the first failure. **It does not check the GPU model, whether other jobs are using the GPU, or disk space, so check these first.** The trainer checks only the size of both data files. The download step verifies their SHA-256; run that command again to recheck them, for example after copying the data to another machine. Training never downloads data.

**There is no pause, resume or crash recovery. If a run stops, it must start over.** To protect earlier results, the trainer refuses to start if the run directory already has a `metrics.jsonl`. Move or delete that directory before running the config again, including smoke tests. If the first of two runs finished and the second stopped, launch only the second config again.

### Snapshots

List the steps to save in a config's `snapshot_steps`. A snapshot is saved after that step's update, so step numbers must be between 1 and `steps`. **No other model weights are saved**, including the best or final ones, unless you list that step (30,520 for the final weights).

The full CacheMuon run saves snapshots at **steps 3,000, 15,000 and 27,500**, for example `runs/h100/cache_bf16/snapshots/step_003000.pt`. GramMuon and the smoke tests save none by default.

Each snapshot has the model weights, Muon state (momentum, **BF16 cached transforms**), AdamW state, step and config. It does not include hit or FLOP totals, so a later run starts those from zero. Batches depend only on the step, so this is enough for a later script to continue training from that point. Wall time includes saving them; `total_training_seconds` does not.

Snapshots are starting points for later async, fused-kernel and branch-prediction timing runs. Those scripts do not exist yet, and the trainer cannot start from a snapshot. Load one with `torch.load(path, map_location='cpu', weights_only=True)`, then load `model`, `muon` and `adamw` with `load_state_dict`. The next batch is `batch_starts(step)`.

Each snapshot is about 1.1 GiB. Make sure there is enough disk space for them, and that every step in `snapshot_steps` is between 1 and `steps`. Other values are ignored without a warning. Copy `snapshots/` off a rented machine before deleting it.

### Logs

Each run directory has a `metrics.jsonl` with one row per training step, including:

| Field | Meaning |
| --- | --- |
| `step_seconds` | Time for the forward and backward passes and both optimizers, with the GPU synchronized before and after |
| `loss` | Training loss for the batch, before that step's update |
| `muon_ms`, `adamw_ms`, `optimizer_interval_ms` | Muon, AdamW and combined time within that step, from GPU events |
| `hit_rate` | Cache hits divided by cache checks in this step |
| `cumulative_hit_rate`, `hits`, `probes` | Hit rate, cache hits and cache checks for the run so far |
| `total_training_seconds` | Sum of `step_seconds` so far, excluding data loading, validation and snapshots |
| `total_wall_seconds` | Elapsed time so far, including setup, data loading, validation and snapshots |

A hit rate is `null` (`None` on the console) when no cache was checked: every GramMuon step and CacheMuon's first step. After that, CacheMuon checks 36 matrices per step.

`matrix_metrics.jsonl` also has one row per step, with a list entry for each of the 48 matrices. `matrices.json` gives their names and shapes.

| Field | Meaning |
| --- | --- |
| `result` | `hit`, `miss`, `fresh` (CacheMuon's first solve), `gram` (GramMuon's solve) or `standard` (square matrices) |
| `ms` | Time for the cache check (if any) plus the solve. Excludes momentum, weight updates and CacheMuon's wait for the residuals. |
| `residual` | Cache-check residual, or `null` when there was no check. NaN and infinite residuals count as misses and are written as `NaN` and `Infinity`. Python can read these, but strict JSON parsers cannot. |

A `miss` includes the failed check, the solve and the new transform, but not the wait for the residuals. A `fresh` solve has no check, and a `gram` solve has neither a check nor a transform. GPU event times include any idle time while the GPU waits for the host. Compare results within the same shape, and exclude warm-up steps; every `fresh` solve is in step 1. If CacheMuon never misses, there is no miss time to report.

Validation loss is in `validation.json`, every 100 steps (every 10 in smoke tests) and at step 0. `summary.json` is written when a run finishes. It has the config, total times, hits, probes, FLOPs, peak memory, final and best validation loss, and the GPU, PyTorch and CUDA versions. To get times per result or shape, group the entries in `matrix_metrics.jsonl`. The trainer stops if the training or validation loss is NaN or infinite. It does not check gradients separately.

The console and `console.log` show progress every 10 steps, plus the total times when a run finishes.

### Checking the results

- **Validation loss:** each validation uses **25 batches** of 8 sequences × 1,024 tokens (204,800 tokens), with the same samples every time and in both runs. The paper also uses 25 batches, but does not give their batch size, and its validation split differs. The reference loss for comparison is **3.230**. This value is not in the paper's text or tables as checked here, so confirm its source and whether it is a best or final loss before citing it. Compare it with the matching value: `best.val_loss` or `final_val_loss` in `summary.json`. Because the splits differ, small gaps from 3.230 are not meaningful.
- **Same data and initialization:** both runs use seed 42, build the model before the optimizer, and use no dropout. Training batches depend only on the fixed data seed, the step and the verified data files. `tests.test_data` also checks a hash of all 30,520 batches' starting positions, so a NumPy version that samples differently is caught. Before comparing results, check that both runs have **exactly the same step-0 validation loss** (first entry in `validation.json`) and **step-1 training loss** (`loss` in the first row of `metrics.jsonl`, measured before any update). The smoke tests can check this first. Use the same machine and software. The code does not force deterministic GPU kernels, so a tiny difference could come from the GPU, but investigate any mismatch before comparing the runs. Matching losses are a check, not proof that all the data and weights match.
- **Hit rate:** the paper reports **45%** for GPT-2 Small. It does not describe an exception for square matrices, so its rate may include them; ours covers only the 36 rectangular matrices. The two rates may not be directly comparable. If ours is far below 45%, **check BF16 cached transforms first**: the transform Q can have a large gain on near-zero directions, so rounding it to BF16 may raise residuals. This is a hypothesis. It directly affects only CacheMuon, because GramMuon has no cache, so it is **not** a shared effect that cancels out. The comparison is still valid for CacheMuon with BF16 caching. Check `residual` in `matrix_metrics.jsonl`.
- **Timing:** these are not best-case times. Full solves use the package's CUDA kernels, but cache checks use plain PyTorch. Kernels may be compiled the first time they are used, so leave out warm-up steps. On CUDA, CacheMuon's cache check (normalize, `Q @ X` and the residual) is compiled with `torch.compile`, without CUDA graphs, to cut kernel launches. Nothing else is compiled, and its first steps include compile time. Compiled rounding can differ slightly from the uncompiled check, so a residual very close to gamma could switch between hit and miss. Set `COMPILE = False` in `cachemuon/optimizers.py` to turn it off. Both runs record GPU events for each matrix, and synchronize the GPU at the start and end of each step's timed section. **Only CacheMuon waits for the residuals.** It queues all its cache checks, then the square-matrix and other updates that need no decision, and waits once per step before handling hits and misses. That wait is part of `muon_ms`, not per-matrix `ms`. To time it without this async gate, set `"async_gate": false` in the config (as in `configs/h100/smoke_cache_sync_bf16.json`): it then waits at each check, like the H100 results from `8566e59`, and gives the same updates. Don't compare `8566e59`'s timings with either setting, since it also ran without `torch.compile`; for a fair comparison, run both settings on the same code.
- **FLOPs:** for the full GramMuon run, the last row's `flops` in `metrics.jsonl` (also in `summary.json`) should be about **35.52 PFLOPs** (3.552e16). This uses the paper's formulas with standard Newton-Schulz on square matrices. The paper reports **37.18 PFLOPs**, which matches using Gram Newton-Schulz on all 48 matrices. **If our total is 37.18, square matrices are being counted as Gram.** A 20-step GramMuon smoke test should total about 0.02328 PFLOPs (2.328e13). The formulas do not count savings from the symmetric kernels. This checks the FLOP accounting, not which kernels ran; also check that square matrices have `standard` results in `matrix_metrics.jsonl`.

## Layout

| Path | Purpose |
| --- | --- |
| `cachemuon/optimizers.py` | GramMuon and CacheMuon, built on the package |
| `cachemuon/flops.py` | FLOP formulas for the logs |
| `cachemuon/residual.cu`, `cachemuon/residual_kernel.py` | One-kernel residual (`C Cᵀ` on the Tensor Cores with WMMA, BF16 inputs and FP32 sums, then subtract `I`, square and add up), **off by default** (`RESIDUAL_KERNEL` in `optimizers.py`). Needs sm_80 or newer. It may still be slower than the compiled PyTorch check; `python -m tests.test_residual_kernel` checks it and compares their times on CUDA. Needs `nvcc`, a C++ compiler and `pip install ninja`. |
| `cachemuon/train_long.py` | Trainer, including snapshots |
| `cachemuon/model.py` | GPT-2 model built from `nn.TransformerEncoderLayer` |
| `cachemuon/data.py`, `data/openwebtext_manifest.json` | Random-window sampling and expected file and sampling hashes |
| `cachemuon/prepare_openwebtext.py` | Dataset download and verification |
| `scripts/run_h100.sh` | Launcher |
| `configs/h100/` | Two full-run and three smoke-test configurations (`smoke_cache_sync_bf16` turns off the async gate) |
| `tests/` | Data and optimizer tests |
| `runs/` | Training output, created when a run starts |

## Sources

- [Muon, Jordan et al.](https://kellerjordan.github.io/posts/muon/)
- [Gram Newton-Schulz, Zhang et al.](https://dao-lab.ai/blog/2026/gram-newton-schulz/) and its [released code](https://github.com/Dao-AILab/gram-newton-schulz)
- [CacheMuon, Dev et al., arXiv:2606.16371v1](https://arxiv.org/html/2606.16371v1)
- [The Polar Express, Amsel et al.](https://arxiv.org/abs/2505.16932)
- [nanoGPT](https://github.com/karpathy/nanoGPT) (the previous model, still in git history)
- [OpenWebText tokens](https://huggingface.co/datasets/alexkstern/owt-gpt2bpe-9B), revision `83e92a4ee6b760eba605a1410b2b373fab89883a`

See [THIRD_PARTY.md](THIRD_PARTY.md) and the nanoGPT MIT license in [NANOGPT_LICENSE](NANOGPT_LICENSE).
