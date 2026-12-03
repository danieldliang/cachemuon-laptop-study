"""Independently replay archived VerifierFarm scores and audit arithmetic keys."""
import argparse
import ast
from collections import Counter
import json
import operator
from pathlib import Path
import sys


def arithmetic_value(expression):
    operations = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul}
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](value(node.left), value(node.right))
        raise ValueError(f"Unexpected arithmetic expression: {expression}")
    return value(ast.parse(expression, mode="eval").body)


def corrected(row):
    if row["family"] != "arithmetic":
        return row
    expression = row["metadata"]["expression"]
    assert row["prompt"] == "Compute exactly: " + expression
    return dict(row, metadata=dict(row["metadata"], answer=arithmetic_value(expression)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--extra-rl-panel", type=Path)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0,str(a.repo))
    from experiments.rl_posttraining_proxy_research.verifier_farm import ALL_FAMILIES, VerifierInstance
    from tasks.verifier_farm import clean_completion
    train = a.repo/"experiments/rl_posttraining_proxy_research/protocol_v0/train.jsonl"
    source = {}
    report = {}
    panels = [("train",train),("confirmation",a.panel)]
    if a.extra_rl_panel:
        panels.append(("rl_extension", a.extra_rl_panel))
    for name, path in panels:
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        source.update({r["instance_id"]:r for r in rows})
        errors = [r for r in rows if corrected(r) != r]
        arith = [r for r in rows if r["family"]=="arithmetic"]
        report[name] = {"arithmetic_count":len(arith),"incorrect_arithmetic_keys":len(errors),
                        "example":[{"prompt":r["prompt"],"stored":r["metadata"]["answer"],
                                    "correct":corrected(r)["metadata"]["answer"]} for r in errors[:1]]}
    for path in sorted(a.root.glob("seed-*")):
        if not path.is_dir() or not (path/"summary.json").exists():
            continue
        d=json.loads((path/"design.json").read_text())
        uses_corrected_keys = "arithmetic_keys_changed" in d
        ids=d["test_ids"]+d["train_ids"]
        oracle_passes = 0
        empty_rejections = 0
        for k in ids:
            ex=VerifierInstance(**(corrected(source[k]) if uses_corrected_keys else source[k]))
            oracle_passes += ALL_FAMILIES[ex.family].gold(ex,ALL_FAMILIES[ex.family].reference_solution(ex)).passed
            empty_rejections += not ALL_FAMILIES[ex.family].gold(ex,"").passed
        assert oracle_passes == empty_rejections == len(ids)
        def rescore(batches):
            counts=Counter()
            for r in batches:
                row=source[r["id"]]
                raw=VerifierInstance(**row)
                fixed=VerifierInstance(**corrected(row))
                family=ALL_FAMILIES[raw.family]
                rewards=[]
                for txt,gr,passed in zip(r["texts"],r["rewards"],r["gold"],strict=True):
                    raw_score=family.gold(raw,clean_completion(txt))
                    alt_score=family.gold(fixed,clean_completion(txt))
                    recorded_score = alt_score if uses_corrected_keys else raw_score
                    assert recorded_score.passed==passed and abs(recorded_score.reward-gr)<1.e-10
                    counts["draws"]+=1
                    counts["changed_after_correcting_arithmetic"]+=int(raw_score.reward!=alt_score.reward)
                    counts["passes"]+=recorded_score.passed
                    rewards.append(recorded_score.reward)
                counts["varying_groups"]+=len(set(rewards))>1
            return dict(counts)
        seed_report={"canonical_controls_passed":oracle_passes,"empty_controls_rejected":empty_rejections,"canonical_controls":len(ids),
                     "train_wrong_keys":sum(corrected(source[k])!=source[k] for k in d["train_ids"]),
                     "common_start":rescore(json.loads((path/"common-start.json").read_text()))}
        for name in d["arms"]:
            seed_report[name]={"train":rescore(r for line in (path/name/"rollouts.jsonl").read_text().splitlines() for r in json.loads(line)),
                               "heldout":rescore(json.loads((path/name/"heldout.json").read_text()))}
        report[path.name]=seed_report
    (a.root/"verifier-audit.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:(v if not k.startswith("seed-") else
                         {f:v[f] for f in ("canonical_controls_passed","canonical_controls","train_wrong_keys","common_start","cache_async") if f in v})
                      for k,v in report.items()},indent=2))


if __name__=="__main__":
    main()
