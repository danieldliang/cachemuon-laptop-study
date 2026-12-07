"""Plot the two CacheMuon mid-term report figures from the validation CSVs.

Run with python plot_report.py. The script works offline on a CPU and only
reads recorded measurements. It does not start or resume training.
"""

import argparse
import csv
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
METHODS = [
    ("Standard Muon", "#536d88"),
    ("PolarExpMuon", "#9576a4"),
    ("GramMuon", "#173f5f"),
    ("CacheMuon g=2", "#159a8c"),
    ("CacheMuon g=5", "#e69b35"),
]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save_figure(fig, directory, name):
    for extension in ("png", "pdf", "svg"):
        path = directory / f"{name}.{extension}"
        fig.savefig(path, dpi=200, facecolor="white")
        print(path.resolve())
    plt.close(fig)


def plot_pilot(data_dir, output_dir):
    rows = read_csv(data_dir / "pilot_validation.csv")
    observations = {}
    for row in rows:
        key = (row["method"], int(row["seed"]), int(row["step"]))
        value = float(row["val_loss"])
        if key in observations or not math.isfinite(value):
            raise ValueError(f"Duplicate or nonfinite pilot observation: {key}")
        observations[key] = value
    expected = {
        (method, seed, step)
        for method, _ in METHODS
        for seed in (17, 29, 43)
        for step in (0, 50, 100)
    }
    if set(observations) != expected:
        raise ValueError("Expected five methods, three seeds, and steps 0, 50, 100.")

    steps = [0, 50, 100]
    fig, ax = plt.subplots(figsize=(10.7, 3.3), layout="constrained")
    for method, color in METHODS:
        values = [
            [observations[(method, seed, step)] for seed in (17, 29, 43)]
            for step in steps
        ]
        means = [statistics.mean(v) for v in values]
        # Sample SD across three seeds (ddof=1), not a confidence interval.
        deviations = [statistics.stdev(v) for v in values]
        ax.plot(steps, means, marker="o", label=method, color=color)
        ax.fill_between(
            steps,
            [m - s for m, s in zip(means, deviations)],
            [m + s for m, s in zip(means, deviations)],
            color=color,
            alpha=0.12,
        )
    ax.set_xlabel("Training step (256 tokens per step)")
    ax.set_ylabel("Heldout token NLL (nats)")
    ax.set_title("GPT-2 Small / Tiny Shakespeare: early training only")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, ncol=3)
    save_figure(fig, output_dir, "figure_1_pilot_validation")


def plot_openwebtext(data_dir, output_dir):
    rows = read_csv(data_dir / "openwebtext_validation.csv")
    steps = [int(row["step"]) for row in rows]
    tokens = [int(row["tokens"]) for row in rows]
    losses = [float(row["val_loss"]) for row in rows]
    if not rows or any(not math.isfinite(v) for v in losses):
        raise ValueError("OpenWebText validation observations must be finite and nonempty.")
    if steps != sorted(set(steps)) or any(t != s * 32768 for s, t in zip(steps, tokens)):
        raise ValueError("OpenWebText steps must be unique, increasing, and match token counts.")

    fig, ax = plt.subplots(figsize=(9.2, 4.0), layout="constrained")
    # Connect only measured validation points; no smoothing or extrapolation.
    ax.plot([t / 1e6 for t in tokens], losses, color="#1f4e78", linewidth=1.8)
    ax.set_title("OpenWebText GramMuon baseline so far", fontweight="bold")
    ax.set_xlabel("Training tokens (millions)")
    ax.set_ylabel("Heldout NLL (nats per token)")
    ax.set_xlim(0, 350)
    ax.set_ylim(3.5, 11.5)
    ax.set_xticks(range(0, 351, 50))
    ax.set_yticks([4, 6, 8, 10])
    ax.grid(axis="y", alpha=0.2)
    save_figure(fig, output_dir, "figure_2_openwebtext_progress")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--output-dir", type=Path, default=HERE / "generated")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",  # Keep SVG labels editable.
        "pdf.fonttype": 42,
    })
    plot_pilot(args.data_dir, args.output_dir)
    plot_openwebtext(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
