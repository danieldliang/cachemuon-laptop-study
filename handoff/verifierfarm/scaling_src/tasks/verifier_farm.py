"""NanoChat Task adapter for audited VerifierFarm JSONL panels."""

from __future__ import annotations

import json
import random
from pathlib import Path

from experiments.rl_posttraining_proxy_research.verifier_farm import ALL_FAMILIES, RewardResult, VerifierInstance
from tasks.common import Task


def clean_completion(value: str) -> str:
    for token in (
        "<|assistant_end|>", "<|bos|>", "<|user_start|>", "<|user_end|>",
        "<|assistant_start|>",
    ):
        value = value.replace(token, "")
    return value.strip()


class VerifierFarmTask(Task):
    def __init__(
        self,
        panel_path,
        reward_channel="gold",
        families=None,
        difficulties=None,
        shuffle_seed=20260806,
        include_reference=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if reward_channel not in {"gold", "heuristic", "corrupted", "pessimistic"}:
            raise ValueError("reward_channel must be gold|heuristic|corrupted|pessimistic")
        self.panel_path = Path(panel_path)
        self.reward_channel = reward_channel
        self.include_reference = bool(include_reference)
        if not self.include_reference and reward_channel == "gold":
            raise ValueError("gold reward is unavailable in reference-blind mode")
        family_filter = set(families) if families else None
        difficulty_filter = set(difficulties) if difficulties else None
        self.rows = []
        with self.panel_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if family_filter is not None and row["family"] not in family_filter:
                    continue
                if difficulty_filter is not None and int(row["metadata"]["difficulty"]) not in difficulty_filter:
                    continue
                self.rows.append(row)
        if not self.rows:
            raise ValueError(f"no selected VerifierFarm examples in {self.panel_path}")
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(self.rows)

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return len(self.rows)

    def get_example(self, index):
        row = self.rows[index]
        instance = VerifierInstance(**row)
        answer = (ALL_FAMILIES[instance.family].reference_solution(instance)
                  if self.include_reference else "")
        return {
            "messages": [
                {"role": "user", "content": instance.prompt},
                {"role": "assistant", "content": answer},
            ],
            "verifier_farm": row,
        }

    def reward_result(self, conversation, completion):
        instance = VerifierInstance(**conversation["verifier_farm"])
        family = ALL_FAMILIES[instance.family]
        if self.reward_channel == "pessimistic":
            heuristic = family.heuristic(instance, clean_completion(completion))
            corrupted = family.corrupted(instance, clean_completion(completion))
            reward = min(heuristic.reward, corrupted.reward)
            return RewardResult(reward, heuristic.passed and corrupted.passed,
                                "minimum of heuristic and corrupted verifier rewards")
        return getattr(family, self.reward_channel)(instance, clean_completion(completion))

    def reward(self, conversation, completion):
        return self.reward_result(conversation, completion).reward

    def evaluate(self, conversation, completion):
        # Evaluation always means the selected channel's pass criterion. Gold
        # evaluation should use a task instantiated with reward_channel="gold".
        return self.reward_result(conversation, completion).passed
