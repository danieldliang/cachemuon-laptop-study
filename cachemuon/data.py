"""Pinned OpenWebText tokens and the paper's random-window sampling.

Each training batch is 32 independent, uniformly random, contiguous windows
from the full token stream. A batch depends only on DATA_SEED and the step, so
both runs get the same batches, and a run started from a snapshot can match them.
"""
import hashlib, json
from pathlib import Path
import numpy as np

REPO = 'alexkstern/owt-gpt2bpe-9B'
REVISION = '83e92a4ee6b760eba605a1410b2b373fab89883a'
DATA_SEED = 20261031
BATCH, SEQUENCE = 32, 1024
VAL_TOKENS = 1_000_000          # validation uses the first 1M tokens of val.bin
FILES = {                       # sizes and SHA-256 from the pinned revision
    'train.bin': dict(bytes=18031740416,
                      sha256='7f2939befd4c531c191bd087e5e30dac19ef814459005aa13073374007544af9'),
    'val.bin': dict(bytes=40000000,
                    sha256='048289b50f718b33ee68653e851d6c86efdd6c23e49d7666dcd1ec04a929903e'),
}
TRAIN_TOKENS = FILES['train.bin']['bytes'] // 2
PLAN = dict(repo=REPO, revision=REVISION, files=FILES, seed=DATA_SEED, batch=BATCH,
            sequence_length=SEQUENCE, validation_tokens=VAL_TOKENS,
            sampling='independent uniform windows with replacement; default_rng([seed, step])')
FINGERPRINT = hashlib.sha256(json.dumps(PLAN, sort_keys=True).encode()).hexdigest()

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): digest.update(chunk)
    return digest.hexdigest()

def batch_starts(step, tokens=TRAIN_TOKENS):
    """Start of each window. Targets need one extra token, so start + 1024 < tokens."""
    return np.random.default_rng([DATA_SEED, step]).integers(
        0, tokens - SEQUENCE, size=BATCH, dtype=np.int64)

def read_windows(tokens, starts):
    """Read inputs and shifted targets together: SEQUENCE + 1 tokens per window."""
    return np.array(tokens[starts[:, None] + np.arange(SEQUENCE + 1)], dtype=np.int64)

def sampling_sha256(steps=30520):
    """Hash every batch's starts; detects a NumPy version that samples differently."""
    digest = hashlib.sha256()
    for step in range(steps): digest.update(batch_starts(step).astype('<i8').tobytes())
    return digest.hexdigest()
