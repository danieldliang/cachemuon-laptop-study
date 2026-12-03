"""Atomic training snapshots and exact restart of batch-boundary logs."""
import json
from pathlib import Path

import torch


def save_snapshot(path, **state):
    pending = path.with_name(path.name + ".tmp")
    torch.save(state, pending)
    pending.replace(path)


def restore_log(path, length):
    if not path.exists() and length == 0:
        return
    if path.stat().st_size < length:
        raise RuntimeError(f"Training log is shorter than its checkpoint: {path}")
    with path.open("r+b") as stream:
        stream.truncate(length)


def check_design(path, design):
    if path.exists():
        if json.loads(path.read_text()) != design:
            raise ValueError(f"Run settings changed. Use a new output directory: {path.parent}")
        return
    if any(path.parent.iterdir()):
        raise ValueError(f"Unrecognized run directory: {path.parent}")
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(design, indent=2))
    pending.replace(path)
