"""Replay VerifierFarm rewards and check the arithmetic answer keys."""
import argparse
import ast
from collections import Counter
import json
import operator
from pathlib import Path
import sys


OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def arithmetic_value(expression):
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            return OPERATIONS[type(node.op)](value(node.left), value(node.right))
        raise ValueError(f"Unexpected arithmetic expression: {expression}")

    return value(ast.parse(expression, mode="eval").body)


def corrected(row):
    if row["family"] != "arithmetic":
        return row
    expression = row["metadata"]["expression"]
    assert row["prompt"] == "Compute exactly: " + expression
    metadata = {**row["metadata"], "answer": arithmetic_value(expression)}
    return {**row, "metadata": metadata}


def audit_keys(rows):
    arithmetic = [row for row in rows if row["family"] == "arithmetic"]
    wrong = []
    for row in arithmetic:
        stored = row["metadata"]["answer"]
        correct = corrected(row)["metadata"]["answer"]
        if stored != correct:
            wrong.append({"prompt": row["prompt"], "stored": stored, "correct": correct})
    return {
        "arithmetic_count": len(arithmetic),
        "incorrect_arithmetic_keys": len(wrong),
        "example": wrong[:1],
    }


def rescore(records, source, uses_corrected_keys):
    from experiments.rl_posttraining_proxy_research.verifier_farm import ALL_FAMILIES, VerifierInstance
    from tasks.verifier_farm import clean_completion

    counts = Counter()
    for record in records:
        row = source[record["id"]]
        original = VerifierInstance(**row)
        fixed = VerifierInstance(**corrected(row))
        family = ALL_FAMILIES[original.family]
        rewards = set()
        for text, reward, passed in zip(record["texts"], record["rewards"], record["gold"], strict=True):
            answer = clean_completion(text)
            original_score = family.gold(original, answer)
            fixed_score = family.gold(fixed, answer)
            score = fixed_score if uses_corrected_keys else original_score
            assert score.passed == passed and abs(score.reward - reward) < 1e-10
            counts["draws"] += 1
            counts["changed_after_correcting_arithmetic"] += original_score.reward != fixed_score.reward
            counts["passes"] += score.passed
            rewards.add(score.reward)
        counts["varying_groups"] += len(rewards) > 1
    return dict(counts)


def audit_seed(path, source):
    from experiments.rl_posttraining_proxy_research.verifier_farm import ALL_FAMILIES, VerifierInstance

    design = json.loads((path / "design.json").read_text())
    # Older runs used the answers stored in the original panel.
    uses_corrected_keys = "arithmetic_keys_changed" in design
    ids = design["test_ids"] + design["train_ids"]
    oracle_passes = empty_rejections = 0
    for instance_id in ids:
        row = source[instance_id]
        example = VerifierInstance(**(corrected(row) if uses_corrected_keys else row))
        family = ALL_FAMILIES[example.family]
        oracle_passes += family.gold(example, family.reference_solution(example)).passed
        empty_rejections += not family.gold(example, "").passed
    assert oracle_passes == empty_rejections == len(ids)

    train_rows = (source[instance_id] for instance_id in design["train_ids"])
    common = json.loads((path / "common-start.json").read_text())
    report = {
        "canonical_controls_passed": oracle_passes,
        "empty_controls_rejected": empty_rejections,
        "canonical_controls": len(ids),
        "train_wrong_keys": sum(corrected(row) != row for row in train_rows),
        "common_start": rescore(common, source, uses_corrected_keys),
    }
    for arm in design["arms"]:
        arm_dir = path / arm
        with (arm_dir / "rollouts.jsonl").open() as batches:
            records = (record for line in batches for record in json.loads(line))
            train = rescore(records, source, uses_corrected_keys)
        heldout = json.loads((arm_dir / "heldout.json").read_text())
        report[arm] = {"train": train, "heldout": rescore(heldout, source, uses_corrected_keys)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--extra-rl-panel", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo))

    train = args.repo / "experiments/rl_posttraining_proxy_research/protocol_v0/train.jsonl"
    panels = [("train", train), ("confirmation", args.panel)]
    if args.extra_rl_panel:
        panels.append(("rl_extension", args.extra_rl_panel))
    source = {}
    report = {}
    for name, path in panels:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        source.update((row["instance_id"], row) for row in rows)
        report[name] = audit_keys(rows)

    console = report.copy()
    console_fields = ("canonical_controls_passed", "canonical_controls", "train_wrong_keys", "common_start", "cache_async")
    for path in sorted(args.root.glob("seed-*")):
        if path.is_dir() and (path / "summary.json").exists():
            seed = audit_seed(path, source)
            report[path.name] = seed
            console[path.name] = {name: seed[name] for name in console_fields if name in seed}

    (args.root / "verifier-audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(console, indent=2))


if __name__ == "__main__":
    main()
