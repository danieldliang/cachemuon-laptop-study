"""Summarize a GRPO learning-rate sweep: one directory per optimizer and rate, one run per seed.

  python sweep_report.py ROOT            write ROOT/RESULTS.md and ROOT/aggregate.json
  python sweep_report.py ROOT --best ARM print ARM's best learning rate on the discovery panel
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median, stdev


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def accuracy(panel, family=None):
    if family is not None:
        panel = (row for row in panel if row["family"] == family)
    scores = [score for row in panel for score in row["gold"]]
    return 100 * sum(scores) / len(scores)


def load_run(run, arm):
    arm_dir = run / arm
    design = read(run / "design.json")
    metrics = read(arm_dir / "metrics.json")
    heldout = read(arm_dir / "heldout.json")
    start_accuracy = accuracy(read(run / "common-start.json"))
    heldout_accuracy = accuracy(heldout)

    curve = {0: start_accuracy}
    for snapshot in sorted(arm_dir.glob("eval-*.json")):
        step = int(snapshot.stem.split("-")[1])
        curve[step] = accuracy(read(snapshot))
    curve[len(metrics)] = heldout_accuracy

    gates = Counter()
    for row in metrics:
        if row["grad_norm"] > 0:
            gates += Counter(row["outcomes"])
    checks = gates["hit"] + gates["miss"]
    timed = metrics[4:]
    return {
        "seed": design["seed"],
        "start": start_accuracy,
        "heldout": heldout_accuracy,
        "selection": accuracy(read(arm_dir / "selection.json")),
        "curve": curve,
        "families": {family: accuracy(heldout, family) for family in design["families"]},
        "kl": mean(row["sampled_kl"] for row in metrics[-100:]),
        "hit_pct": 100 * gates["hit"] / checks if checks else None,
        "optimizer_ms": median(row["optimizer_ms"] for row in timed),
        "batch_seconds": median(row["rollout_batch_seconds"] for row in timed if "rollout_batch_seconds" in row),
        "train_ids": design["train_ids"],
        "test_ids": design["test_ids"],
        "checkpoint": design["checkpoint_sha256"],
    }


def load(root):
    configs = []
    for path in sorted(root.glob("*-lr*")):
        arm, rate = path.name.rsplit("-lr", 1)
        runs = [load_run(run, arm) for run in sorted(path.glob("seed-*")) if (run / "summary.json").exists()]
        if runs:
            configs.append(dict(arm=arm, rate=rate, runs=runs))
    return configs


def spread(values):
    return f"{mean(values):.2f} ± {stdev(values):.2f}" if len(values) > 1 else f"{values[0]:.2f}"


def best_rate(configs, arm):
    """Highest mean discovery-panel accuracy; the lower rate wins a tie."""
    options = [c for c in configs if c["arm"] == arm]
    if not options:
        raise SystemExit(f"no finished {arm} runs")
    return max(options, key=lambda c: (mean(r["selection"] for r in c["runs"]), -float(c["rate"])))["rate"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--best")
    args = cli.parse_args()
    configs = load(args.root)
    if args.best:
        print(best_rate(configs, args.best))
        return
    first = configs[0]["runs"][0]
    for c in configs:
        for r in c["runs"]:
            # every run must share the prompts, held-out panel and starting checkpoint
            assert (r["train_ids"], r["test_ids"], r["checkpoint"], r["start"]) == \
                (first["train_ids"], first["test_ids"], first["checkpoint"], first["start"]), (c["arm"], c["rate"], r["seed"])
    families = list(first["families"])
    best = {arm: best_rate(configs, arm) for arm in {c["arm"] for c in configs}}
    lines = ["# VerifierFarm GRPO learning-rate sweep", "",
             f"Families: {', '.join(families)}. Every run starts from the same SFT checkpoint ({first['start']:.2f}% held-out accuracy) "
             f"and uses the same {len(first['train_ids'])} training prompts. Values are mean ± sample standard deviation over rollout seeds. "
             "The best rate for each optimizer (★) is chosen on the discovery panel; held-out accuracy is the reported result.", "",
             "| Optimizer | Learning rate | Seeds | Held-out accuracy (%) | " + " | ".join(f"{f} (%)" for f in families) +
             " | Discovery accuracy (%) | Final KL | Cache hits (%) | Median ms/update | Median s/batch |",
             "|---|---|---:|---:|" + "---:|" * (len(families) + 5)]
    for c in configs:
        runs = c["runs"]
        hits = [r["hit_pct"] for r in runs if r["hit_pct"] is not None]
        cells = [c["arm"], c["rate"] + (" ★" if best[c["arm"]] == c["rate"] else ""), str(len(runs)),
                 spread([r["heldout"] for r in runs]), *[spread([r["families"][f] for r in runs]) for f in families],
                 spread([r["selection"] for r in runs]), f"{mean(r['kl'] for r in runs):.3f}",
                 f"{mean(hits):.1f}" if hits else "—", f"{median(r['optimizer_ms'] for r in runs):.2f}",
                 f"{median(r['batch_seconds'] for r in runs):.3f}"]
        lines.append("| " + " | ".join(cells) + " |")
    for c in configs:
        for r in c["runs"]:
            del r["train_ids"], r["test_ids"]
    (args.root/"RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (args.root/"aggregate.json").write_text(json.dumps(dict(best=best, configs=configs), indent=2, allow_nan=False), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
