"""
Guanning's action-trajectory maze task.

The MazeGuanning data uses token sequences like:
GRID_START ... GRID_END PATH_START RIGHT DOWN ... DONE
GRID_START and GRID_END are position-randomized (not necessarily in the corners of the maze).
"""

import json
import hashlib
import random
from collections import deque

from tasks.common import Task


ACTION_NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]
ACTION_DELTAS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}
CONTENT_SPLIT_SEED = 20260719
CONTENT_SPLIT_VERSION = "sha256_prompt_v1"
CONTENT_SPLIT_BUCKETS = {"train": range(0, 8), "val": range(8, 9), "test": range(9, 10)}
CONTENT_SPLIT_OFFSETS = {"train": 0, "val": 10_000_000, "test": 20_000_000}
CONTENT_CANDIDATE_STRIDE = 1_000_003
CONTENT_MAX_REJECTION_ATTEMPTS = 10_000


class MazeGuanningGenerator:
    """MazeGuanning generator adapted for deterministic random access."""

    def __init__(self, grid_size=7, seed=42, algorithm="prim"):
        assert grid_size >= 5 and grid_size % 2 == 1, "grid_size must be an odd integer >= 5"
        assert algorithm in ["prim", "dfs"], "algorithm must be prim|dfs"
        self.grid_size = grid_size
        self.algorithm = algorithm
        self.rng = random.Random(seed)
        self.grid = [[1 for _ in range(grid_size)] for _ in range(grid_size)]
        self.start = None
        self.goal = None

    def generate(self):
        self.grid = [[1 for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        carve_start = (
            self.rng.randrange(1, self.grid_size - 1, 2),
            self.rng.randrange(1, self.grid_size - 1, 2),
        )
        if self.algorithm == "dfs":
            self.grid[carve_start[0]][carve_start[1]] = 0
            self._carve_passages_from(*carve_start)
        else:
            self._prim(carve_start)
        self._choose_start_and_goal()
        return self.grid

    def _prim(self, start):
        start_r, start_c = start
        self.grid[start_r][start_c] = 0
        frontier = []
        directions = [(0, 2), (2, 0), (0, -2), (-2, 0)]
        for dr, dc in directions:
            nr, nc = start_r + dr, start_c + dc
            if 0 < nr < self.grid_size - 1 and 0 < nc < self.grid_size - 1:
                frontier.append((nr, nc))
        while frontier:
            idx = self.rng.randint(0, len(frontier) - 1)
            fr, fc = frontier.pop(idx)
            neighbors = []
            for dr, dc in directions:
                nr, nc = fr + dr, fc + dc
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size and self.grid[nr][nc] == 0:
                    neighbors.append((nr, nc))
            if neighbors:
                nr, nc = self.rng.choice(neighbors)
                self.grid[(fr + nr) // 2][(fc + nc) // 2] = 0
                self.grid[fr][fc] = 0
                for dr, dc in directions:
                    tr, tc = fr + dr, fc + dc
                    if 0 < tr < self.grid_size - 1 and 0 < tc < self.grid_size - 1:
                        if self.grid[tr][tc] == 1 and (tr, tc) not in frontier:
                            frontier.append((tr, tc))

    def _carve_passages_from(self, row, col):
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        self.rng.shuffle(directions)
        for dr, dc in directions:
            mr, mc = row + 2 * dr, col + 2 * dc
            if 0 <= mr < self.grid_size and 0 <= mc < self.grid_size and self.grid[mr][mc] == 1:
                self.grid[row + dr][col + dc] = 0
                self.grid[mr][mc] = 0
                self._carve_passages_from(mr, mc)

    def _choose_start_and_goal(self):
        open_cells = [
            (row, col)
            for row in range(self.grid_size)
            for col in range(self.grid_size)
            if self.grid[row][col] == 0
        ]
        self.start = self.rng.choice(open_cells)
        candidates = [cell for cell in open_cells if cell != self.start]
        self.goal = self.rng.choice(candidates)

    def solve_bfs(self):
        queue = deque([(self.start, [])])
        visited = {self.start}
        while queue:
            (row, col), path = queue.popleft()
            if (row, col) == self.goal:
                return path
            for action in ACTION_NAMES:
                dr, dc = ACTION_DELTAS[action]
                nr, nc = row + dr, col + dc
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                    if self.grid[nr][nc] == 0 and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        queue.append(((nr, nc), path + [action]))
        return None

    def to_text_sequence(self):
        actions = self.solve_bfs()
        if actions is None:
            return None
        grid_tokens = []
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                pos = (row, col)
                if pos == self.start:
                    grid_tokens.append("START")
                elif pos == self.goal:
                    grid_tokens.append("GOAL")
                elif self.grid[row][col] == 1:
                    grid_tokens.append("WALL")
                else:
                    grid_tokens.append("PATH")
            grid_tokens.append("NEWLINE")
        tokens = ["<bos>", "GRID_START", *grid_tokens, "GRID_END", "PATH_START", *actions, "DONE", "<eos>"]
        return {
            "sequence": " ".join(tokens),
            "optimal_path_length": len(actions),
        }


def split_sequence(sequence):
    tokens = sequence.split()
    if tokens and tokens[0] == "<bos>":
        tokens = tokens[1:]
    if tokens and tokens[-1] == "<eos>":
        tokens = tokens[:-1]
    path_start_idx = tokens.index("PATH_START")
    prompt = " ".join(tokens[: path_start_idx + 1])
    answer = " ".join(tokens[path_start_idx + 1 :])
    return prompt, answer


def sequence_to_pretrain_text(sequence):
    """Convert a MazeGuanning sequence to a raw nanochat pretraining document."""
    tokens = sequence.split()
    if tokens and tokens[0] == "<bos>":
        tokens = tokens[1:]
    if tokens and tokens[-1] == "<eos>":
        tokens = tokens[:-1]
    return " ".join(tokens)


def maze_guanning_content_key(sequence):
    """Return the prompt-level identity used to keep dataset splits disjoint."""
    tokens = sequence.split()
    if tokens and tokens[0] in {"<bos>", "<|bos|>"}:
        tokens = tokens[1:]
    try:
        path_start = tokens.index("PATH_START")
    except ValueError as exc:
        raise ValueError("MazeGuanning sequence is missing PATH_START") from exc
    return " ".join(tokens[: path_start + 1])


def maze_guanning_content_hash(sequence, partition_seed=CONTENT_SPLIT_SEED):
    key = maze_guanning_content_key(sequence)
    payload = f"{CONTENT_SPLIT_VERSION}:{partition_seed}:{key}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def maze_guanning_content_split(sequence, partition_seed=CONTENT_SPLIT_SEED):
    bucket = int(maze_guanning_content_hash(sequence, partition_seed)[:16], 16) % 10
    for split, buckets in CONTENT_SPLIT_BUCKETS.items():
        if bucket in buckets:
            return split
    raise AssertionError(f"Unassigned content bucket: {bucket}")


def validate_maze_guanning_checkpoint_metadata(
    metadata,
    allow_unsafe=False,
    evaluation_split_version=None,
):
    """Reject legacy maze-trained checkpoints whose training split was not audited."""
    user_config = metadata.get("user_config", {})
    maze_trained = (
        user_config.get("supervise_after") == "PATH_START"
        or str(metadata.get("source", "")).startswith("maze_guanning")
    )
    if maze_trained and not metadata.get("content_disjoint") and not allow_unsafe:
        raise RuntimeError(
            "Refusing a legacy MazeGuanning checkpoint without a content-disjoint training audit. "
            "Use the explicit unsafe override only for historical reproduction."
        )
    split_version = str(metadata.get("content_split_version", ""))
    protocol_compatible = (
        not maze_trained
        or evaluation_split_version is None
        or split_version == evaluation_split_version
    )
    if not protocol_compatible and not allow_unsafe:
        raise RuntimeError(
            f"Checkpoint split {split_version!r} is incompatible with evaluation split "
            f"{evaluation_split_version!r}. Use the checkpoint's audited test artifact."
        )
    return {
        "maze_trained": maze_trained,
        "content_disjoint": bool(metadata.get("content_disjoint")),
        "content_split_version": split_version,
        "protocol_compatible": protocol_compatible,
    }


def parse_grid(sequence):
    tokens = sequence.split()
    grid_start_idx = tokens.index("GRID_START")
    grid_end_idx = tokens.index("GRID_END")
    grid_tokens = tokens[grid_start_idx + 1 : grid_end_idx]

    grid = []
    row = []
    start = None
    goal = None
    for token in grid_tokens:
        if token == "NEWLINE":
            if row:
                grid.append(row)
                row = []
            continue
        row_idx, col_idx = len(grid), len(row)
        if token == "WALL":
            row.append(1)
        elif token in ["PATH", "START", "GOAL"]:
            row.append(0)
            if token == "START":
                start = (row_idx, col_idx)
            elif token == "GOAL":
                goal = (row_idx, col_idx)
        else:
            raise ValueError(f"Unknown grid token: {token}")
    if row:
        grid.append(row)
    if not grid or start is None or goal is None:
        raise ValueError("Could not parse maze grid")
    return grid, start, goal


def judge_maze_guanning(solution, ground_truth):
    tokens = solution.strip().split()
    try:
        done_idx = tokens.index("DONE")
    except ValueError:
        return 0.0
    actions = tokens[:done_idx]
    if any(action not in ACTION_DELTAS for action in actions):
        return 0.0

    try:
        grid, start, goal = parse_grid(ground_truth)
    except (ValueError, IndexError):
        return 0.0

    row, col = start
    for action in actions:
        dr, dc = ACTION_DELTAS[action]
        row, col = row + dr, col + dc
        if not (0 <= row < len(grid) and 0 <= col < len(grid[row])):
            return 0.0
        if grid[row][col] == 1:
            return 0.0
        if (row, col) == goal:
            return 1.0
    return 1.0 if (row, col) == goal else 0.0


class MazeGuanning(Task):
    """nanochat Task for local MazeGuanning action mazes."""

    def __init__(
        self,
        split="train",
        size=1000,
        seed=42,
        grid_size=7,
        algorithm="prim",
        data_path=None,
        content_partition=True,
        partition_seed=CONTENT_SPLIT_SEED,
        **kwargs,
    ):
        super().__init__(**kwargs)
        assert split in ["train", "val", "test"], "MazeGuanning split must be train|val|test"
        self.split = split
        self.size = size
        self.seed = seed
        self.grid_size = grid_size
        self.algorithm = algorithm
        self.content_partition = content_partition
        self.partition_seed = partition_seed
        self.explicit_data = data_path is not None
        self.data = None
        if data_path is not None:
            with open(data_path, "r", encoding="utf-8") as f:
                self.data = json.load(f)
            self.size = len(self.data) if size is None else min(size, len(self.data))

    @property
    def eval_type(self):
        return "generative"

    def num_examples(self):
        return self.size

    def _generate_item(self, index):
        split_offset = CONTENT_SPLIT_OFFSETS[self.split]
        base_seed = self.seed + split_offset + index * CONTENT_CANDIDATE_STRIDE
        for attempt in range(CONTENT_MAX_REJECTION_ATTEMPTS):
            generator = MazeGuanningGenerator(
                grid_size=self.grid_size,
                seed=base_seed + attempt,
                algorithm=self.algorithm,
            )
            generator.generate()
            item = generator.to_text_sequence()
            if item is None:
                raise RuntimeError("Failed to generate a solvable maze")
            if not self.content_partition:
                return item
            if maze_guanning_content_split(item["sequence"], self.partition_seed) == self.split:
                return item
        raise RuntimeError(
            f"Could not generate a size-{self.grid_size} {self.split} maze after "
            f"{CONTENT_MAX_REJECTION_ATTEMPTS} attempts"
        )

    def get_example(self, index):
        row = self.data[index] if self.data is not None else self._generate_item(index)
        sequence = row["sequence"]
        prompt, answer = split_sequence(sequence)
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
        return {
            "messages": messages,
            "maze_guanning_entry": {
                **row,
                "source_dataset": "nanochat_maze_guanning",
                "grid_size": self.grid_size,
                "split": self.split,
                "content_partition": self.content_partition or self.explicit_data,
                "content_split_version": (
                    "explicit_data_path"
                    if self.explicit_data
                    else CONTENT_SPLIT_VERSION
                    if self.content_partition
                    else "unsafe_unpartitioned"
                ),
                "partition_seed": self.partition_seed if self.content_partition and not self.explicit_data else None,
            },
        }

    def reward(self, conversation, assistant_response):
        assert isinstance(assistant_response, str), "Assuming simple string response for now"
        sequence = conversation["maze_guanning_entry"]["sequence"]
        return judge_maze_guanning(assistant_response, sequence)

    def evaluate(self, conversation, assistant_response):
        return self.reward(conversation, assistant_response) >= 1.0


if __name__ == "__main__":
    task = MazeGuanning(size=3, grid_size=7)
    for i in range(len(task)):
        ex = task[i]
        print("=" * 100)
        print(ex["messages"][0]["content"])
        print("-" * 100)
        print(ex["messages"][1]["content"])
