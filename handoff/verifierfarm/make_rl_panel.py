"""Generate balanced, fresh RL examples disjoint from every original panel."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/"scaling_src"))
from experiments.rl_posttraining_proxy_research.verifier_farm import FAMILIES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-difficulty", type=int, default=128)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.per_difficulty < 1:
        p.error("select a new output path and a positive count")
    train = HERE/"scaling_src/experiments/rl_posttraining_proxy_research/protocol_v0/train.jsonl"
    reserved = [json.loads(line) for f in (train, HERE/"panels/discovery.jsonl", HERE/"panels/confirmation.jsonl")
                for line in f.read_text().splitlines()]
    ids = {r["instance_id"] for r in reserved}
    prompts = {r["prompt"] for r in reserved}
    output = []
    for family in FAMILIES.values():
        for difficulty in (1, 2, 3):
            accepted = 0
            for candidate in range(max(15000, args.per_difficulty * 100)):
                ex = family.generate(candidate, 12022026, difficulty)
                if ex.instance_id in ids or ex.prompt in prompts:
                    continue
                assert family.gold(ex, family.reference_solution(ex)).passed
                ids.add(ex.instance_id)
                prompts.add(ex.prompt)
                output.append(asdict(ex))
                accepted += 1
                if accepted == args.per_difficulty:
                    break
            else:
                raise ValueError(f"Exhausted distinct {family.name} examples at difficulty {difficulty}")
    with args.out.open("x", encoding="utf8", newline="\n") as stream:
        for row in output:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"Wrote {12 * args.per_difficulty} RL-only examples to {args.out}")


if __name__ == "__main__":
    main()
