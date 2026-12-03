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
    scores = [g for row in panel for g in row["gold"]]
    return 100 * sum(scores) / len(scores)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("seeds", nargs="+", type=int)
    args = cli.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        cli.error("duplicate rollout seeds")
    runs = [args.root/f"seed-{seed}" for seed in args.seeds]
    base = read(runs[0]/"design.json")
    common = read(runs[0]/"common-start.json")
    audit = read(args.root/"verifier-audit.json")
    arms = sorted(base["arms"])
    per_arm = {arm: [] for arm in arms}
    for run in runs:
        design = read(run/"design.json")
        for key in ("checkpoint_sha256", "train_ids", "test_ids", "test_sha256", "rl_extension_sha256",
                    "runner_sha256", "optimizer_sha256", "eval_every", "custom_kernels", "gpu", "draws"):
            if design[key] != base[key]:
                raise ValueError(f"{run.name} differs on {key}")
        assert sorted(design["arms"]) == arms and read(run/"common-start.json") == common
        for arm in arms:
            path = run/arm
            metrics = read(path/"metrics.json")
            end = read(path/"heldout.json")
            assert [m["update"] for m in metrics] == list(range(1, len(design["train_ids"]) // 4 * design["epochs"] + 1))
            assert [row["id"] for row in end] == design["test_ids"]
            assert audit[run.name][arm]["heldout"]["passes"] == sum(sum(r["gold"]) for r in end)
            active = Counter()
            for m in metrics:
                if m["grad_norm"] > 0:
                    active.update(m["outcomes"])
            warm = metrics[4:] or metrics
            curve = {0: accuracy(common)}
            for f in sorted(path.glob("eval-*.json")):
                step = int(re.fullmatch(r"eval-(\d+)\.json", f.name).group(1))
                panel = read(f)
                assert [r["id"] for r in panel] == design["test_ids"]
                curve[step] = accuracy(panel)
            curve[len(metrics)] = accuracy(end)
            per_arm[arm].append(dict(seed=design["seed"], curve=curve, active_gate_counts=dict(active),
                optimizer_ms=median(m["optimizer_ms"] for m in warm),
                batch_seconds=median(m["rollout_batch_seconds"] for m in warm if "rollout_batch_seconds" in m)))
    lines = ["# VerifierFarm GRPO", "", f"Starting held-out accuracy was {accuracy(common):.2f}% on {len(common)} fixed prompts, with {base['draws']} draws per prompt. Each optimizer started from the same SFT checkpoint. Rollout seeds: {', '.join(map(str,args.seeds))}.", "",
             "| Optimizer | Endpoint accuracy per seed | Mean accuracy | Direct hits¹ | Full solves avoided¹ | Median ms/update |",
             "|---|---|---:|---:|---:|---:|"]
    for arm, results in per_arm.items():
        endpoints = [r["curve"][max(r["curve"])] for r in results]
        counts = sum((Counter(r["active_gate_counts"]) for r in results), Counter())
        n = sum(counts[k] for k in ("hit", "interpolated", "miss"))
        def pct(count):
            return f"{100*count/n:.1f}%" if n else "—"
        lines.append(f"| {arm} | {', '.join(f'{v:.2f}%' for v in endpoints)} | {mean(endpoints):.2f}% | {pct(counts['hit'])} | {pct(counts['hit']+counts['interpolated'])} | {median(r['optimizer_ms'] for r in results):.2f} |")
    lines += ["", "¹ Eligible rectangular-matrix checks on updates with nonzero total gradient. An accepted tile repair avoids a full solve. The JSON includes per-seed accuracy at every evaluation horizon and rollout-batch timing."]
    (args.root/"RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (args.root/"aggregate.json").write_text(json.dumps(per_arm, indent=2, allow_nan=False), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
