"""Summarize completed GRPO seeds and held-out learning curves."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import mean, median


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def accuracy(panel):
    scores = [score for row in panel for score in row["gold"]]
    return 100 * sum(scores) / len(scores)


def summarize_arm(path, design, starting_accuracy, audited_passes):
    metrics = read(path / "metrics.json")
    heldout = read(path / "heldout.json")
    batches = len(design["train_ids"]) // 4
    updates = batches * design["epochs"]
    assert [row["update"] for row in metrics] == list(range(1, updates + 1))
    assert [row["id"] for row in heldout] == design["test_ids"]
    assert sum(sum(row["gold"]) for row in heldout) == audited_passes

    gate_counts = Counter()
    for row in metrics:
        if row["grad_norm"] > 0:
            gate_counts.update(row["outcomes"])

    curve = {0: starting_accuracy}
    for snapshot in sorted(path.glob("eval-*.json")):
        step = int(re.fullmatch(r"eval-(\d+)\.json", snapshot.name).group(1))
        panel = read(snapshot)
        assert [row["id"] for row in panel] == design["test_ids"]
        curve[step] = accuracy(panel)
    curve[len(metrics)] = accuracy(heldout)

    # Skip the first four updates when the run is long enough.
    timed = metrics[4:] or metrics
    batch_times = [row["rollout_batch_seconds"] for row in timed if "rollout_batch_seconds" in row]
    return {
        "seed": design["seed"],
        "curve": curve,
        "active_gate_counts": dict(gate_counts),
        "optimizer_ms": median(row["optimizer_ms"] for row in timed),
        "batch_seconds": median(batch_times),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("seeds", nargs="+", type=int)
    args = cli.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        cli.error("duplicate rollout seeds")

    runs = [args.root / f"seed-{seed}" for seed in args.seeds]
    base = read(runs[0] / "design.json")
    common = read(runs[0] / "common-start.json")
    audit = read(args.root / "verifier-audit.json")
    arms = sorted(base["arms"])
    starting_accuracy = accuracy(common)
    per_arm = {arm: [] for arm in arms}
    for run in runs:
        design = read(run / "design.json")
        for key in ("checkpoint_sha256", "train_ids", "test_ids", "test_sha256", "rl_extension_sha256",
                    "runner_sha256", "optimizer_sha256", "eval_every", "gpu", "draws"):
            if design[key] != base[key]:
                raise ValueError(f"{run.name} differs on {key}")
        assert sorted(design["arms"]) == arms
        assert read(run / "common-start.json") == common
        for arm in arms:
            passes = audit[run.name][arm]["heldout"]["passes"]
            result = summarize_arm(run / arm, design, starting_accuracy, passes)
            per_arm[arm].append(result)

    seed_list = ", ".join(map(str, args.seeds))
    lines = [
        "# VerifierFarm GRPO",
        "",
        f"Starting held-out accuracy was {starting_accuracy:.2f}% on {len(common)} fixed prompts, "
        f"with {base['draws']} draws per prompt. Each optimizer started from the same SFT checkpoint. "
        f"Rollout seeds: {seed_list}.",
        "",
        "| Optimizer | Endpoint accuracy per seed | Mean accuracy | Cache hits¹ | Median ms/update |",
        "|---|---|---:|---:|---:|",
    ]
    for arm, results in per_arm.items():
        endpoints = [run["curve"][max(run["curve"])] for run in results]
        counts = sum((Counter(run["active_gate_counts"]) for run in results), Counter())
        checks = counts["hit"] + counts["miss"]
        hit_rate = f"{100 * counts['hit'] / checks:.1f}%" if checks else "—"
        optimizer_ms = median(run["optimizer_ms"] for run in results)
        seed_scores = ", ".join(f"{value:.2f}%" for value in endpoints)
        lines.append(f"| {arm} | {seed_scores} | {mean(endpoints):.2f}% | {hit_rate} | {optimizer_ms:.2f} |")

    lines.extend([
        "",
        "¹ Eligible rectangular-matrix checks on updates with nonzero total gradient. "
        "The JSON includes per-seed accuracy at every evaluation horizon and rollout-batch timing.",
    ])
    report = "\n".join(lines)
    (args.root / "RESULTS.md").write_text(report + "\n", encoding="utf8")
    (args.root / "aggregate.json").write_text(json.dumps(per_arm, indent=2, allow_nan=False), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
