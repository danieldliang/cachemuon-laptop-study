"""Download and verify the full tokenized OpenWebText files (about 18 GB).

    python -m cachemuon.prepare_openwebtext

Needs curl but no GPU. Run the same command again to resume.
"""
import argparse, os, shutil, subprocess, time
from pathlib import Path
from cachemuon.checkpointing import atomic_json, durable_replace, ProcessLock, sha256
from cachemuon.data import FILES, FINGERPRINT, PLAN, REPO, REVISION

def download(url, target, size, digest, failures=6):
    """Resume into <name>.part; publish only after the size and SHA-256 match."""
    if target.exists():
        print(f'Verifying {target}', flush=True)
        if target.stat().st_size == size and sha256(target) == digest: return
        print(f'{target} is damaged; downloading it again', flush=True)
        target.unlink()
    part = target.with_name(target.name + '.part')
    have = lambda: part.stat().st_size if part.exists() else 0
    if have() > size: part.unlink()
    if shutil.disk_usage(target.parent).free < size - have() + 4 * 1024**3:
        raise RuntimeError(f'Not enough disk space to download {target.name}')
    failed = 0
    while have() < size:
        before = have()
        code = subprocess.run(
            ['curl', '-L', '--fail', '--show-error', '--connect-timeout', '20',
             '--speed-limit', '1024', '--speed-time', '60', '-C', '-', '-o', str(part), url]).returncode
        if have() == size: break
        failed = 0 if have() > before else failed + 1
        if failed >= failures:
            raise RuntimeError(f'Download stopped (curl exit {code}); run the same command to resume')
        time.sleep(min(2**failed, 30))
    print(f'Verifying {part}', flush=True)
    if have() != size or sha256(part) != digest:
        part.unlink()
        raise RuntimeError(f'{target.name} failed verification and was removed; run again to download it')
    with part.open('rb+') as f: os.fsync(f.fileno())
    durable_replace(part, target)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/openwebtext')
    root = Path(ap.parse_args().root)
    root.mkdir(parents=True, exist_ok=True)
    lock = ProcessLock(root / '.preparation.lock')   # held until exit
    for name in ('val.bin', 'train.bin'):
        download(f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}',
                 root / name, FILES[name]['bytes'], FILES[name]['sha256'])
    atomic_json(root / 'data_manifest.json', dict(PLAN, fingerprint=FINGERPRINT, complete=True))
    print('OPENWEBTEXT DATA READY', FINGERPRINT, flush=True)

if __name__ == '__main__': main()
