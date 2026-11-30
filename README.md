# CacheMuon on a Native Laptop GPU

A PyTorch implementation and experimental study of naive CacheMuon, GramMuon, standard Muon, and PolarExpress, with a fused CUDA residual check, grouped asynchronous cache decisions, and crash-safe checkpoint recovery.

**Status: paused and unfinished.** The 15 short Tiny Shakespeare pilot runs and controlled optimizer benchmarks finished. The longer OpenWebText GramMuon baseline reached **336,920,576 tokens (step 10,282)**; its latest validation is **3.770437 NLL at 334,233,600 tokens (step 10,200)**. No required billion-token run is complete, and the other five planned cases have not started. This is not an exact reproduction of the paper or evidence of a reliable end-to-end training speedup.

Authors: Aiden Zhang and Daniel Liang. Measurements were collected in October-November 2026. Publication snapshot: November 29, 2026.

## Report and figures

- [Humanized mid-term report (PDF)](reports/midterm_report.pdf)
- [Editable report (Word)](reports/midterm_report.docx)
- [Standalone plotting code and data](plots/)
- [Measured results](results/) and [partial OpenWebText history](study/runs/gram_mixed/validation.json)

![Tiny Shakespeare pilot validation](figures/validation.png)

The pilot uses seeds 17, 29, and 43. Lines show means; shading shows one sample standard deviation. Only steps 0, 50, and 100 were evaluated.

![Partial OpenWebText baseline](figures/openwebtext_progress.png)

The second figure is one unfinished baseline; it is not a completed optimizer comparison.

## Generate the plots yourself

Python 3.10 or newer is sufficient. No GPU or training framework is needed for plotting.

```sh
python -m pip install -r plots/requirements.txt
python plots/plot_report.py
```

PNG, PDF, and editable SVG files are written to `plots/generated/`. The CSV inputs are frozen observations from the report. GitHub Actions also regenerates these plots and uploads them as a workflow artifact.

## Experiment environment

The original local experiments used Windows 11, Python 3.13.7, PyTorch 2.7.1+cu118, an NVIDIA RTX 4070 Laptop GPU (8188 MiB), and an Intel Core i9-13900H. TF32 was disabled. The GPT-2 Small model has 124,337,664 parameters, 12 layers, 12 heads, and width 768.

Use a CUDA-enabled PyTorch build appropriate to your GPU and platform before running GPU experiments. `requirements.txt` records the Python dependency versions; the exact original CUDA-local version is retained in `requirements-experiment-host.txt`. Plotting has its own lighter requirements file. Run commands from the repository root. The supervisor uses Windows APIs; individual trainers and checkpoint code contain platform-specific paths/fallbacks and are not claimed to be verified on every platform.

## Implementation

| File | Purpose |
| --- | --- |
| `optimizers.py` | Naive eager Muon, PolarExpress, GramNS, and residual-gated CacheMuon |
| `stable_optim.py` | Fused recurrences, guarded mixed precision, grouped asynchronous gates |
| `native_probe.py` | Two NVRTC-compiled CUDA kernels for residual reduction and decisions |
| `benchmark.py`, `benchmark_systems.py` | Repeated orthogonalization and optimizer timing workloads |
| `train.py`, `run_bf16_suite.py` | Matched short Tiny Shakespeare pilots |
| `prepare_openwebtext.py`, `train_long.py` | Deterministic sampled data preparation and checkpointed longer training |
| `checkpointing.py`, `select_checkpoint.py` | Two-slot SHA-256-verified recovery and best-validation selection |
| `test_recovery.py`, `test_study_optim.py` | Recovery and optimizer correctness checks |

The naive implementation retains the scalar `.item()` gate decision. The asynchronous implementation reduces host gate waits; it still has a final host decision. A speculative alternative computes both branches and was slower in the measured forced-hit workload.

## Reproduce the pilot and timing experiments

These commands run new GPU workloads and can take substantial time. The published observations are already included; running them is optional.

Download Tiny Shakespeare separately (it is not bundled):

```sh
python -c "import urllib.request; from pathlib import Path; Path('data').mkdir(exist_ok=True); urllib.request.urlretrieve('https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt', 'data/input.txt')"
python validate.py
python benchmark.py
python run_bf16_suite.py
python diagnose_precision.py
python benchmark_systems.py
```

`benchmark.py` measures FP32 by default; `run_bf16_suite.py` includes BF16 timing and the 15 matched 100-step BF16 training cases. Run sequentially without concurrent GPU workloads. Re-running experiments overwrites corresponding result files; use a separate clone if you want to preserve this measurement snapshot. `python audit.py` checks the original pilot consistency using the retained CSV/JSON evidence without training.

## Longer study and recovery

The intended scope is four 1,000,079,360-token runs and two 100,007,936-token precision-sensitivity prefixes, context 1024 and effective batch 32. The local configuration uses microbatch 4 with eight accumulation passes.

The published checkout includes a `study/STOP` marker and paused policy. No training starts automatically. Model/optimizer checkpoints and the approximately 2 GB sampled corpus remain outside this repository. Published status/history files describe the original paused run; a clone cannot resume its weights. Configurations have portable relative paths and are templates for a separate fresh run, not identities compatible with the unpublished checkpoints.

For a new study, first prepare data with `python prepare_openwebtext.py --steps 30520`, verify `data/openwebtext/data_manifest.json`, and check each configuration's data fingerprint. Preserve the archived histories in a separate clone or run directory. Intentionally remove `study/STOP` and set `paused_all_by_user` to `false` in `study/resource_policy.json` only when you choose to run training. Then an individual case can be launched with `python train_long.py --config study/configs/gram_mixed.json`; on Windows the sequential supervisor is `python supervise_study.py`. These are instructions for a new local run; publication did not resume the original study.

Recovery uses two full checkpoints, separately retained best-validation weights, committed SHA-256 sidecars, corruption fallback, and configuration/data identity checks. `python select_checkpoint.py --help` shows explicit selection options. Full checkpoints are distinct from evaluation-only best weights.

## Interpreting the results

- The original BF16 pilot exposed substantial square-Gram numerical error. The later guarded policy uses FP32 square Gram recurrences and fused BF16 rectangular work, while model forward/backward uses BF16 autocast with FP32 master weights. These experiments must not be pooled as one identical-precision reproduction.
- The longer loader uses a deterministic disk-bounded block-shuffle sample across the public 9B-token OpenWebText source, not fully IID global windows or the paper's exact validation split.
- Forced cache hits and misses measure controlled path costs. Their speed ratios are not observed training hit rates or end-to-end training speedups.
- Three short-pilot seeds and one incomplete longer baseline do not establish convergence equivalence. GPU stage events do not constitute a complete CUPTI/Nsight activity trace.

## Sources and attribution

- [Muon, Jordan et al.](https://kellerjordan.github.io/posts/muon/)
- [CacheMuon, Dev et al., arXiv:2606.16371v1](https://arxiv.org/html/2606.16371v1)
- [Gram Newton-Schulz, Zhang et al.](https://dao-lab.ai/blog/2026/gram-newton-schulz/)
- [The Polar Express, Amsel et al.](https://arxiv.org/abs/2505.16932)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- [OpenWebText token source](https://huggingface.co/datasets/alexkstern/owt-gpt2bpe-9B), pinned revision `83e92a4ee6b760eba605a1410b2b373fab89883a`

See [THIRD_PARTY.md](THIRD_PARTY.md) and the retained nanoGPT MIT license. `publication_manifest.json` records source/published hashes and packaging adaptations. Private account operations, credentials, cloud addresses, source datasets, and multi-gigabyte checkpoints are excluded.
