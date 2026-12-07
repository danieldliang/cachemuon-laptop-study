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
    scores = [g for row in panel if family in (None, row["family"]) for g in row["gold"]]
    return 100 * sum(scores) / len(scores)


def load(root):
    configs = []
    for path in sorted(root.glob("*-lr*")):
        arm, rate = path.name.rsplit("-lr", 1)
        runs = []
        for run in sorted(path.glob("seed-*")):
            if not (run/"summary.json").exists():
                continue
            design, metrics = read(run/"design.json"), read(run/arm/"metrics.json")
            end, start = read(run/arm/"heldout.json"), read(run/"common-start.json")
            curve = {0: accuracy(start)}
            for f in sorted((run/arm).glob("eval-*.json")):
                curve[int(f.stem.split("-")[1])] = accuracy(read(f))
            curve[len(metrics)] = accuracy(end)
            gates = sum((Counter(m["outcomes"]) for m in metrics if m["grad_norm"] > 0), Counter())
            checks = gates["hit"] + gates["miss"]
            warm = metrics[4:]
            runs.append(dict(
                seed=design["seed"], start=accuracy(start), heldout=accuracy(end),
                selection=accuracy(read(run/arm/"selection.json")), curve=curve,
                families={f: accuracy(end, f) for f in design["families"]},
                kl=mean(m["sampled_kl"] for m in metrics[-100:]),
                hit_pct=100 * gates["hit"] / checks if checks else None,
                optimizer_ms=median(m["optimizer_ms"] for m in warm),
                batch_seconds=median(m["rollout_batch_seconds"] for m in warm if "rollout_batch_seconds" in m),
                train_ids=design["train_ids"], test_ids=design["test_ids"], checkpoint=design["checkpoint_sha256"]))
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
