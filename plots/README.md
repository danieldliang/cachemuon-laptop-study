# Mid-term report plots

The two figures use the same recorded validation losses as the Word report. Python 3.10 or newer, Matplotlib and the included CSVs are enough to redraw them on a CPU. The script reads those measurements without starting or resuming training, so you can run it without PyTorch, a GPU, checkpoints or the training dataset.

## Run

Open a terminal in this folder. If you downloaded the ZIP, extract it first.

```sh
python -m pip install -r requirements.txt
python plot_report.py
```

On Windows, you can use `py` in place of `python`. The script reads `data/` and writes each figure to `generated/` as a 200 dpi PNG, a PDF and an editable SVG. Both folders are relative to the script. Use `--output-dir my_plots` to write elsewhere or `--data-dir PATH` to read another set of CSVs with the same columns. Relative paths in those flags start from your terminal's current folder.

## Reading the figures

- **Tiny Shakespeare.** In the BF16 pilot, we evaluated five optimizer settings at steps 0, 50 and 100. Each point is the mean validation loss across seeds 17, 29 and 43. The shading spans one sample standard deviation above and below the mean. The lines join the three measured points. We skipped validation between them, and 100 steps is too short to assess convergence. The CSV has one row per optimizer setting, seed and evaluation. [Pilot measurements](data/pilot_validation.csv)
- **OpenWebText.** The last GramMuon validation loss was 3.770437002 at step 10,200 (334,233,600 tokens). We trained for another 82 steps before pausing at step 10,282 (336,920,576 tokens), so the curve ends before the last checkpoint. The CSV contains one row per evaluation from this single, unfinished baseline. A billion-token optimizer comparison still requires completed runs for the baseline and the other methods. [Baseline measurements](data/openwebtext_validation.csv)

Read the figures separately because the datasets and precision policies differ. Both CSVs retain the full precision of the recorded losses. The data record lists the source files and SHA-256 checksums for the sources and the exported CSVs. [Data record](data/provenance.json)

## Figure appearance

The pilot figure follows the report's Matplotlib styling. We used ReportLab for the OpenWebText figure in the Word report. The Matplotlib version uses the same values and axis limits, though the typography can differ. The requirements file pins the Matplotlib version we used. Fonts can still render differently across operating systems.

To change the appearance, edit the `METHODS` list, colors, figure sizes, labels or axis limits in `plot_report.py`.
