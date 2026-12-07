# CacheMuon on a laptop GPU

Aiden Zhang and Daniel Liang · October–November 2026

We wanted to know whether reusing a matrix transform would make Muon cheaper to run on an RTX 4070 Laptop GPU. CacheMuon checks whether the previous transform still works for the current update. A cache hit saves a fresh solve, but we pay for the check either way.

**The study is paused.** We finished the Tiny Shakespeare pilot and the optimizer benchmarks. On OpenWebText, we paused the GramMuon baseline at step **10,282** (336,920,576 tokens). Our last validation was at step **10,200**, with **3.770437 NLL**. We hadn't started the other five runs.

[Mid-term report](reports/midterm_report.pdf) · [Word version](reports/midterm_report.docx) · [Results](results/)

## What we found

We trained GPT-2 Small for 100 steps on Tiny Shakespeare with five optimizer settings and seeds 17, 29, and 43. CacheMuon barely reused its transform. At γ = 2 it had zero hits across all three seeds. At γ = 5 it had 21 hits in 14,256 checks, all on seed 43. [Pilot results](results/)

![Tiny Shakespeare validation loss by optimizer at steps 0, 50, and 100](figures/validation.png)

We measured validation loss at steps 0, 50, and 100. Each line is the mean across the three seeds. The shaded band is one sample standard deviation.

The simplest cache check calls `.item()`, so the CPU waits for the GPU at each decision. Grouping the checks reduces those waits, but the CPU still makes the final decision. We also tried letting the GPU choose between two updates it had already computed. On 12 matrices with a hit on every check, that version took 97.7 ms per optimizer step. Waiting for the decision and skipping the fresh solve took 28.5 ms. Both numbers are medians. [Benchmark results](results/speculative_ablation.json)

![OpenWebText validation loss during the GramMuon baseline](figures/openwebtext_progress.png)

The last point is at 334,233,600 tokens. We ran another 82 training steps before pausing. [Validation history](study/runs/gram_mixed/validation.json)

## Limitations

- Three seeds and 100 steps tell us about early training. On OpenWebText we have one partial baseline and no completed billion-token run. We can't yet say whether the optimizers converge to the same loss.
- Forced cache hits and misses let us time each path. They tell us neither how often the cache hits during training nor how much wall time it saves. We haven't demonstrated a reliable end-to-end speedup. We timed individual stages with CUDA events. CUPTI failed to initialize on our driver, so we lack a full GPU activity trace. [Profiler status](results/profiler_status.json)
- In the BF16 pilot we saw large errors in the Gram recurrence on square matrices. For the longer baseline we switched those recurrences to FP32 and used fused BF16 operations on rectangular matrices. The model still used BF16 autocast for the forward and backward passes and kept its master weights in FP32. We report the two sets of results separately because their precision differs.
- To fit OpenWebText on the laptop, we took a repeatable sample of about 2 GB from the 9-billion-token source. We drew blocks of tokens and shuffled windows within each block. This differs from drawing every window independently across the full corpus. We also used a different validation split, so our run is only a partial reproduction of the paper's setup.

## Rebuild the figures

From the repository root, run these commands with Python 3.10 or newer. The plotting script only needs Matplotlib and the two CSVs in `plots/data/`. It runs on CPU and writes PNG, PDF, and editable SVG files to `plots/generated/`. GitHub Actions also makes these files available as a workflow artifact.

```sh
python -m pip install -r plots/requirements.txt
python plots/plot_report.py
```

## Run the pilot

We ran GPT-2 Small (12 layers, 12 heads, width 768) on Windows 11 with an i9-13900H and an RTX 4070 Laptop GPU (8,188 MiB). We used Python 3.13.7, PyTorch 2.7.1 with CUDA 11.8, and disabled TF32. Install a CUDA build of PyTorch for your GPU, then install the remaining packages with `python -m pip install -r requirements.txt`. The supervisor uses Windows APIs. Some trainer and checkpoint paths have fallbacks for other platforms, but we tested this setup on Windows. [Our environment](requirements-experiment-host.txt)

To check the saved measurements without training, run `python audit.py`. To rerun the experiments, download Tiny Shakespeare with the first command below, then run each GPU job in order. Allow time for all 15 runs and leave the GPU free. Use a separate clone if you want to keep the results in `results/`, since the scripts overwrite those files.

```sh
python -c "from urllib.request import urlretrieve; urlretrieve('https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt', 'data/input.txt')"
python validate.py
python benchmark.py
python run_bf16_suite.py
python diagnose_precision.py
python benchmark_systems.py
```

`benchmark.py` times orthogonalization in FP32 by default. `run_bf16_suite.py` runs the BF16 benchmark and the 15 training runs.

## Run the OpenWebText baseline

We planned four runs of 1,000,079,360 tokens and two shorter precision checks of 100,007,936 tokens. Each update used eight microbatches of four sequences, with 1,024 tokens per sequence. We kept the logs here. The original model and optimizer checkpoints and the sampled corpus were too large to include. The configs use relative paths and have different checkpoint identifiers from the originals, so a fresh clone starts at step zero. [Run plan](study/study_plan.json)

1. Run `python prepare_openwebtext.py --steps 30520` to download the sample. Check that the fingerprint in `data/openwebtext/data_manifest.json` matches `data_fingerprint` in the config you plan to use. The trainer checks this too.
2. In `study/configs/gram_mixed.json`, set `run_dir` to a new directory such as `study/runs/gram_mixed_local`. The default directory holds our original logs.
3. The checkout is paused. When you're ready to train, remove `study/STOP` and run `python train_long.py --config study/configs/gram_mixed.json`. To pause, put the STOP file back. To resume your own run, remove it and run the same command again.

The trainer alternates between two full checkpoints. On restart it checks their SHA-256 hashes and config and data identifiers, and falls back to the previous valid checkpoint if the newest is corrupt. It also saves the weights with the lowest validation loss for evaluation. Resuming training requires one of the full checkpoints. To inspect the available choices, run `python select_checkpoint.py --help`.

For the full sequence of runs on Windows, the supervisor also reads `study/resource_policy.json`. Set `paused_all_by_user` to `false`, remove the STOP file, and run `python supervise_study.py` to launch the cases in the study plan.

## Code and sources

- [Pilot optimizers](optimizers.py) and [long-run optimizers](stable_optim.py)
- [CUDA residual check](native_probe.py) and [optimizer timings](benchmark_systems.py)
- [Checkpoint recovery](checkpointing.py) and [checkpoint selection](select_checkpoint.py)
- [Muon](https://kellerjordan.github.io/posts/muon/), [CacheMuon](https://arxiv.org/html/2606.16371v1), [Gram Newton-Schulz](https://dao-lab.ai/blog/2026/gram-newton-schulz/), and [The Polar Express](https://arxiv.org/abs/2505.16932)
- [nanoGPT](https://github.com/karpathy/nanoGPT) and [model attribution](THIRD_PARTY.md)
- [OpenWebText tokens](https://huggingface.co/datasets/alexkstern/owt-gpt2bpe-9B) and [the data revision we used](data/openwebtext_manifest.json)
