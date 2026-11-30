# Regenerate the mid-term report plots

This standalone package contains the plotting code and the measured data for both figures in the humanized mid-term report. It needs Python 3.10 or newer and Matplotlib. It does not need PyTorch, a GPU, checkpoints, or the training dataset, and it never resumes training.

## Run

Extract the ZIP, open a terminal in this folder, and run:

```powershell
python -m pip install -r requirements.txt
python plot_report.py
```

On Windows, `py` can replace `python` if that is your Python launcher.

The `generated` folder receives each figure as PNG (200 dpi), PDF, and editable SVG. To choose a different destination:

```powershell
python plot_report.py --output-dir my_plots
```

The script also accepts `--data-dir PATH` for compatible CSV inputs. Paths passed on the command line are relative to the terminal's current folder; the default data/output paths are relative to the script.

## What each figure shows

- **Figure 1:** The original BF16 Tiny Shakespeare pilot. Five methods, seeds 17/29/43, and only three measured validation points per run: steps 0, 50, and 100. Curves show the mean and shading shows plus/minus one sample standard deviation (ddof=1) across seeds. Lines connect measurements; they do not imply intermediate evaluations or completed convergence.
- **Figure 2:** The partial OpenWebText GramMuon baseline. Validation ends at step 10,200 (334,233,600 tokens), NLL 3.770437002. Training was paused at checkpoint step 10,282 (336,920,576 tokens); that checkpoint has no additional validation point. This is one unfinished baseline, not a comparison of methods or a completed billion-token run.

The data are the same observations used in the Word report. Figure 1 follows the original Matplotlib styling. Figure 2 uses Matplotlib here instead of the ReportLab renderer used in the Word report, so its typography may differ while the values and axis limits match. The experiments use different precision policies and datasets and should be interpreted separately.

`data/pilot_validation.csv` has one row per method/seed/evaluation. `data/openwebtext_validation.csv` has one row per measured baseline evaluation. Full-precision numeric values are retained. `data/provenance.json` records source paths and SHA-256 hashes for the source files and exported CSVs. These are frozen snapshots of existing measurements, not newly run experiments.

Edit `METHODS`, colors, figure sizes, labels, and axis limits in `plot_report.py` to customize the appearance. Matplotlib is pinned to the version used to check this package; exact font rendering can vary across operating systems.
