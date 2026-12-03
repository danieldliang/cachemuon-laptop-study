"""Download and verify the OpenWebText tokens (about 18 GB).

    python -m cachemuon.prepare_openwebtext

If the download stops, run the same command again to resume it.
"""
import subprocess
from pathlib import Path
from cachemuon.data import FILES, REPO, REVISION, sha256

ROOT = Path('data/openwebtext')
URL = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}'

def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, info in FILES.items():
        path = ROOT / name
        if not path.exists() or path.stat().st_size != info['bytes']:
            subprocess.run(['curl', '-L', '--fail', '-C', '-', '-o', path, f'{URL}/{name}'], check=True)
        print(f'Verifying {path}', flush=True)
        if sha256(path) != info['sha256']:
            raise SystemExit(f'{path} is damaged. Delete it and run this again.')
    print('Data ready')

if __name__ == '__main__': main()
