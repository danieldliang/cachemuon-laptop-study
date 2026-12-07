"""Generate an RL panel with equal counts per family and difficulty."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "scaling_src"
PANEL_SEED = 12022026
sys.path.insert(0, str(SOURCE))
from experiments.rl_posttraining_proxy_research.verifier_farm import FAMILIES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-difficulty", type=int, default=128)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.per_difficulty < 1:
        p.error("select a new output path and a positive count")
    original_panels = (
        SOURCE / "experiments/rl_posttraining_proxy_research/protocol_v0/train.jsonl",
        HERE / "panels/discovery.jsonl",
        HERE / "panels/confirmation.jsonl",
    )
    ids = set()
    prompts = set()
    for path in original_panels:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            ids.add(row["instance_id"])
            prompts.add(row["prompt"])

    output = []
    candidate_limit = max(15000, args.per_difficulty * 100)
    for family in FAMILIES.values():
        for difficulty in (1, 2, 3):
            accepted = 0
            for candidate in range(candidate_limit):
                example = family.generate(candidate, PANEL_SEED, difficulty)
                if example.instance_id in ids or example.prompt in prompts:
                    continue
                assert family.gold(example, family.reference_solution(example)).passed
                ids.add(example.instance_id)
                prompts.add(example.prompt)
                output.append(asdict(example))
                accepted += 1
                if accepted == args.per_difficulty:
                    break
            else:
                raise ValueError(f"Exhausted distinct {family.name} examples at difficulty {difficulty}")
    with args.out.open("x", encoding="utf8", newline="\n") as stream:
        for row in output:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"Wrote {len(output)} RL-only examples to {args.out}")


if __name__ == "__main__":
    main()
