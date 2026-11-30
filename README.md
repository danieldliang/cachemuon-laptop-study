# GramMuon vs CacheMuon: GPT-2 Small on an H100

Two GPT-2 Small (124M) runs on OpenWebText, each with 30,520 steps of 32 × 1,024 tokens (**1,000,079,360 tokens**). **Neither run has been started, and this code has not yet been run on CUDA or an H100.**

Authors: Aiden Zhang and Daniel Liang. The earlier RTX 4070 laptop study, including its code, results and midterm report, is at commit [`6ee15f5`](https://github.com/danieldliang/cachemuon-laptop-study/tree/6ee15f5).

## The two runs

Muon updates the 48 attention and MLP matrices. AdamW updates the remaining parameters (embeddings and layer norms).

| | GramMuon (`gram_bf16`) | CacheMuon (`cache_bf16`) |
| --- | --- | --- |
| Follows | [Gram Newton-Schulz blog](https://dao-lab.ai/blog/2026/gram-newton-schulz/) | [CacheMuon paper](https://arxiv.org/html/2606.16371v1) |
| Newton-Schulz precision | **BF16** | **BF16**, including cached transforms |
| 36 rectangular matrices | Gram Newton-Schulz at every step | Cached transform, refreshed with the same solver when the residual exceeds gamma = 5 |
| 12 square matrices | Standard Newton-Schulz | Standard Newton-Schulz, no cache |

Both runs use:

- **Solver:** five iterations, epsilon = 1e-7, and PolarExpress coefficients with a 1.05 safety factor on every matrix. Rectangular solves restart once, after iteration 2. Momentum is normalized in FP32 before the cast.
- **Optimizer settings (CacheMuon paper, Table 5):** Muon lr 0.001, EMA momentum 0.95 and weight decay 1e-4; AdamW lr 0.002, betas (0.9, 0.999) and weight decay 1e-4. Learning rates stay constant for 40% of steps, then decay linearly to 5%.
- **Training:** seed 42, microbatch 32, BF16 autocast for forward and backward passes, TF32 disabled, and no `torch.compile`. Autocast keeps some operations in FP32. Weights, gradients, momentum and AdamW state are FP32. CacheMuon computes its residual's Gram product in BF16 and the norm in FP32.

### Interpreting the comparison

- **The configured algorithms differ only in caching.** CacheMuon with every cache check forced to miss gives updates identical to GramMuon's (`tests/test_optimizers.py`). Each method has one seed, so small loss differences may still be noise.
- **BF16 for GramMuon is a deviation from the blog's final algorithm.** The blog studies half-precision instability in BF16 and stabilizes the solver by restarting, but defaults to FP16, which was more accurate on some test matrices. It reports no meaningful difference in pretraining loss between the two.
- **The paper is inconsistent about the restart.** Its main text (Section 3.1) restarts after iteration 2, as the blog and its released code do. Its appendix pseudocode, with S = {2}, restarts before iteration 2. This code follows the main text.
- **Standard Newton-Schulz without caching on square matrices is a deviation from the CacheMuon paper.** The blog also uses standard Newton-Schulz on square matrices.
- **Apart from precision, GramMuon follows the blog's solver, not its full training and performance setup.** It does not use custom GPU kernels, batching across layers, `torch.compile`, separate Q/K/V updates, or learning-rate scaling. Its timings do not represent the blog's optimized implementation.
- `hits` and `probes` count rectangular matrices only. `calls` counts all 48. `flops` uses the paper's formula, which counts identity products that the solver skips; it is not a hardware measurement.
- **Data sampling follows the paper's description:** each batch has 32 independent, uniformly random, contiguous 1,024-token windows from the full 9.0B-token OpenWebText training file. Windows can overlap, so the 1B training tokens are not all unique (946.5M distinct positions; 5.4% repeats). The paper does not give its sampling seed, exact train/validation split or training-data size, so this matches its method, not its exact data.

## Running

Run all commands from the repository root.

> **This setup needs more storage than the laptop study.** The dataset is now about **18 GB on disk**, up from 2 GB. Have at least **40 GB of free disk space** before downloading it: 18 GB for data, about 13 GB for both full runs and their permanent checkpoints, plus some spare. Use a local SSD or NVMe drive if possible, because random reads can be slow on network storage. That would add to wall time, not `step_seconds`.
>
> **This does not require 18 GB more RAM, and GPU memory use does not change.** The file is memory-mapped, so only the parts being read are loaded. The operating system may use spare RAM to cache the file, and can free that memory when needed.

1. **Install:** `pip install -r requirements.txt` on Linux. Check that the PyTorch build supports the NVIDIA driver.
2. **Prepare the data:** `python -m cachemuon.prepare_openwebtext`. This downloads the full tokenized dataset (**about 18 GB**) with `curl` and verifies its SHA-256. It needs no GPU, so run it before paying for GPU time if possible. Run the same command again to resume an interrupted download.
3. **Test:**

   ```sh
   python -m tests.test_data
   python -m tests.test_optimizers
   python -m tests.test_recovery
   python -m tests.test_cuda_serialization
   ```

4. **Run 20-step smoke tests for both methods.** Check step times in `metrics.jsonl` and peak memory in `summary.json` under each `runs/h100/smoke_*` directory:

   ```sh
   scripts/run_h100.sh configs/h100/smoke_gram_bf16.json configs/h100/smoke_cache_bf16.json
   ```

5. **Start the two full runs, one after the other:**

   ```sh
   scripts/run_h100.sh configs/h100/gram_bf16.json configs/h100/cache_bf16.json
   ```

The launcher runs preflight checks first and stops if any fail. Preflight reads and hashes the full 18 GB dataset on every launch or resume, which can take from under a minute to several minutes depending on the CPU and disk. This is not counted in the training or wall times. Running `train_long.py` directly skips this check. Training never downloads data. Run the same command again to resume. To pause after the current step, use `touch runs/h100/STOP`; remove that file before resuming.

Each run validates every 100 steps and saves a checkpoint every 500. It keeps the latest two checksummed checkpoints and the best validation weights. A crash can lose up to 500 steps. Resuming requires the same configuration. `python -m cachemuon.select_checkpoint --help` shows how to select a checkpoint.

### Permanent checkpoints

The full CacheMuon run also keeps checkpoints from **steps 3,000, 15,000 and 27,500** (`keep_checkpoints` in its config). They are saved as `runs/h100/cache_bf16/permanent/step_003000.pt`, `step_015000.pt` and `step_027500.pt`. Later saves never overwrite them. GramMuon and the smoke tests do not keep permanent copies.

Each file is a verified copy of the full checkpoint: weights, momentum, **BF16 cached transforms and their ages**, AdamW state, counters, random states and data position. A `.json` file beside it records its SHA-256. If a run stops after saving the regular checkpoint but before finishing the copy, resuming from that checkpoint finishes it. Copying is not included in `step_seconds`, but is included in wall and checkpoint time.

These checkpoints are starting points for later async, fused-kernel and branch-prediction timing runs. Those scripts do not exist yet. They should check the SHA-256, load the file with `torch.load(path, map_location='cpu', weights_only=False)`, and write to a **different run directory** so they cannot change the original results. The trainer's `--resume` only accepts the two regular checkpoints. Only load checkpoint files you trust.

Each checkpoint is about 1.1 GiB, so the three copies add about 3.4 GiB. After preparing the data, have at least **8 GiB free for CacheMuon or 12 GiB for both full runs**. Preflight only checks for 5 GiB per run and does not count these copies. Copy `permanent/` off a rented machine before deleting it.

### Logs

Each run directory has a `metrics.jsonl` with one row per training step, including:

| Field | Meaning |
| --- | --- |
| `step_seconds` | Time for the forward and backward passes and both optimizers, with the GPU synchronized before and after |
| `loss` | Training loss for the batch, before that step's update |
| `muon_ms`, `adamw_ms`, `optimizer_interval_ms` | Muon, AdamW and combined time within that step, from GPU events |
| `matrix_times` | Count, total and mean time per matrix for each result (`hit`, `miss`, `fresh`, `gram`, `standard`), also split by shape |
| `step_nonfinite_residuals` | Cache checks whose residual was NaN or infinite (counted as misses) |
| `hit_rate`, `step_hits`, `step_probes` | Cache hits divided by cache checks in this step |
| `cumulative_hit_rate`, `hits`, `probes` | The same for the run so far |
| `total_training_seconds` | Sum of `step_seconds` so far, excluding data loading, validation and checkpoints |
| `total_wall_seconds` | Elapsed time so far, including setup, data loading, validation and checkpoints, but not time between attempts |

A hit rate is `null` (`n/a` on the console) when no cache was checked: every GramMuon step and CacheMuon's first step. After that, CacheMuon checks 36 matrices per step.

`matrix_metrics.jsonl` also has one row per step, with a list entry for each of the 48 matrices. `matrices.json` gives their names and shapes.

| Field | Meaning |
| --- | --- |
| `result` | `hit`, `miss`, `fresh` (CacheMuon's first solve), `gram` (GramMuon's solve) or `standard` (square matrices) |
| `ms` | Time for normalization, the cast and orthogonalization. Excludes momentum and weight updates. |
| `residual`, `residual_status` | Cache-check residual, and `ok`, `nan` or `inf`. A nonfinite residual is `null`; both are `null` when there was no check. |
| `cache_age` | Steps since the checked transform was computed. On a miss, this is the age of the transform being replaced. |

A `miss` includes the failed check, its host read, the solve and the new transform. A `fresh` solve has no check, and a `gram` solve has neither a check nor a transform. GPU event times include any idle time while the GPU waits for the host. Compare results within the same shape, and exclude warm-up steps; every `fresh` solve is in step 1. If CacheMuon never misses, there is no miss time to report.

Validation loss is in `validation.json`, every 100 steps (every 10 in smoke tests) and at step 0. `system.jsonl` has one row per attempt with the GPU, driver, power limit, maximum clocks, CUDA, cuDNN, PyTorch, Python, OS, CPU and RAM details. `summary.json` includes the last attempt's system details, time per result, total Muon and AdamW time (under `totals`), and peak memory across attempts. Like the other totals, peak memory only includes work up to the checkpoint used to resume.

`totals.data_wait_seconds` in `summary.json` is the time spent reading batches and starting their copies to the GPU.

Both totals continue after a resume and are also in `summary.json`; `run_elapsed_seconds` covers only the last attempt. Resuming restores the totals from the checkpoint. Work lost in a crash is not counted, and wall time also omits the time spent writing that checkpoint and exiting. Rerunning a finished config can slightly change its wall time, but not its training time. Steps repeated after a crash appear twice in `metrics.jsonl`; use the last row for each step.

The console and `console.log` show progress every 10 steps, plus the total times when a run finishes or pauses.

### Checking the results

- **Validation loss:** each validation uses **25 batches** of 8 sequences × 1,024 tokens (204,800 tokens), with the same samples every time and in both runs. The paper also uses 25 batches, but does not give their batch size, and its validation split differs. The reference loss for comparison is **3.230**. This value is not in the paper's text or tables as checked here, so confirm its source and whether it is a best or final loss before citing it. Compare it with the matching value: `best.val_loss` or `final_val_loss` in `summary.json`. Because the splits differ, small gaps from 3.230 are not meaningful.
- **Same data and initialization:** both runs use seed 42, build the model before the optimizer, and use no dropout. Training batches depend only on the fixed data seed, the step and the verified data files. Preflight and `tests.test_data` also check a hash of all 30,520 batches' starting positions, so a NumPy version that samples differently is caught. Before comparing results, check that both runs have **exactly the same step-0 validation loss** (first entry in `validation.json`) and **step-1 training loss** (`loss` in the first row of `metrics.jsonl`, measured before any update). The smoke tests can check this first. Use the same machine and software. The code does not force deterministic GPU kernels, so a tiny difference could come from the GPU, but investigate any mismatch before comparing the runs. Matching losses are a check, not proof that all the data and weights match.
- **Hit rate:** the paper reports **45%** for GPT-2 Small. It does not describe an exception for square matrices, so its rate may include them; ours covers only the 36 rectangular matrices. The two rates may not be directly comparable. If ours is far below 45%, **check BF16 cached transforms first**: the transform Q can have a large gain on near-zero directions, so rounding it to BF16 may raise residuals. This is a hypothesis. It directly affects only CacheMuon, because GramMuon has no cache, so it is **not** a shared effect that cancels out. The comparison is still valid for CacheMuon with BF16 caching. The paper says its GPT-2 runs use BF16 but does not specify the precision of its cached transforms, so BF16 may not be a difference from the paper. Check `residual` and `residual_status` in `matrix_metrics.jsonl`.
- **Timing:** these are naive-baseline times, not best-case times. Both runs have no `torch.compile`, record GPU events for each matrix, and synchronize the GPU at the start and end of each step's timed section. **Only CacheMuon waits for a host read at each cache check**, so that cost is part of the measured difference. The per-step synchronization must be removed or changed when measuring async overlap later.
- **FLOPs:** for the full GramMuon run, the last row's `flops` in `metrics.jsonl` (also `counters.flops` in `summary.json`) should be about **35.52 PFLOPs** (3.552e16). This uses the paper's formulas with standard Newton-Schulz on square matrices. The paper reports **37.18 PFLOPs**, which matches using Gram Newton-Schulz on all 48 matrices. **If our total is 37.18, square matrices are being counted as Gram.** A 20-step GramMuon smoke test should total about 0.02328 PFLOPs (2.328e13). This checks the FLOP accounting, not which kernels ran; also check that square matrices have `standard` results in `matrix_metrics.jsonl`.

## Layout

| Path | Purpose |
| --- | --- |
| `cachemuon/optimizers.py` | Newton-Schulz solvers and the GramMuon/CacheMuon optimizer |
| `cachemuon/train_long.py` | Trainer |
| `cachemuon/model.py` | GPT-2 model (nanoGPT) |
| `cachemuon/data.py`, `data/openwebtext_manifest.json` | Random-window sampling and expected file and sampling hashes |
| `cachemuon/prepare_openwebtext.py` | Dataset download and verification |
| `cachemuon/checkpointing.py`, `cachemuon/select_checkpoint.py` | Checkpoint recovery and selection |
| `cachemuon/preflight.py`, `scripts/run_h100.sh` | Pre-run checks and launcher |
| `configs/h100/` | Two full-run and two smoke-test configurations |
| `tests/` | Data, optimizer, recovery and CUDA serialization tests |
| `runs/` | Training output, created when a run starts |

## Sources

- [Muon, Jordan et al.](https://kellerjordan.github.io/posts/muon/)
- [Gram Newton-Schulz, Zhang et al.](https://dao-lab.ai/blog/2026/gram-newton-schulz/) and its [released code](https://github.com/Dao-AILab/gram-newton-schulz)
- [CacheMuon, Dev et al., arXiv:2606.16371v1](https://arxiv.org/html/2606.16371v1)
- [The Polar Express, Amsel et al.](https://arxiv.org/abs/2505.16932)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- [OpenWebText tokens](https://huggingface.co/datasets/alexkstern/owt-gpt2bpe-9B), revision `83e92a4ee6b760eba605a1410b2b373fab89883a`

See [THIRD_PARTY.md](THIRD_PARTY.md) and the nanoGPT MIT license in [NANOGPT_LICENSE](NANOGPT_LICENSE).
