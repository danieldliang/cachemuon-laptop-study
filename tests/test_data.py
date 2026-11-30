"""Check the random-window sampling. Needs no GPU or data:  python -m tests.test_data"""
import json
from pathlib import Path
import numpy as np
from cachemuon.data import (BATCH, FINGERPRINT, PLAN, SEQUENCE, TRAIN_TOKENS,
                            batch_starts, read_windows, sampling_sha256)

ROOT = Path(__file__).resolve().parents[1]

def main():
    published = json.loads((ROOT / 'data/openwebtext_manifest.json').read_text())
    assert published == dict(PLAN, fingerprint=FINGERPRINT, sampling_sha256=sampling_sha256())
    for path in (ROOT / 'configs/h100').glob('*.json'):
        assert json.loads(path.read_text())['data_fingerprint'] == FINGERPRINT, path
    # A batch depends only on its step: order, repeats and global NumPy state do not matter.
    forward = [batch_starts(s) for s in range(100)]
    np.random.seed(0)
    assert all(np.array_equal(batch_starts(s), forward[s]) for s in reversed(range(100)))
    assert not any(np.array_equal(a, b) for a, b in zip(forward, forward[1:]))
    # Starts stay in range and cover the whole file evenly.
    starts = np.concatenate([batch_starts(s) for s in range(3000)])
    assert starts.min() >= 0 and starts.max() + SEQUENCE < TRAIN_TOKENS
    counts = np.histogram(starts, bins=10, range=(0, TRAIN_TOKENS))[0]
    assert abs(counts / counts.mean() - 1).max() < .05, counts
    # The smallest valid file has two starts, and both must be reachable.
    edge = {int(v) for s in range(20) for v in batch_starts(s, SEQUENCE + 2)}
    assert edge == {0, 1}
    tokens = np.arange(5000, dtype='<u2')
    windows = read_windows(tokens, batch_starts(7, len(tokens)))
    assert windows.shape == (BATCH, SEQUENCE + 1) and windows.dtype == np.int64
    assert np.array_equal(windows[:, 0], batch_starts(7, len(tokens)))
    assert (np.diff(windows, axis=1) == 1).all()    # contiguous, so targets are shifted by one
    print(json.dumps(dict(passed=True, fingerprint=FINGERPRINT)))

if __name__ == '__main__': main()
