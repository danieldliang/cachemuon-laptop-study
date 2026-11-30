"""Fail fast before an H100 run. Never trains; prints one line per check.

    python -m cachemuon.preflight configs/h100/gram_bf16.json
    python -m cachemuon.preflight --configs-only configs/h100/*.json   # no GPU/data
"""
import argparse, json, shutil
from pathlib import Path
import torch
from cachemuon.checkpointing import sha256
from cachemuon.data import FILES, FINGERPRINT, PLAN, sampling_sha256
from cachemuon.optimizers import DTYPE, METHODS

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = {'name', 'method', 'steps', 'schedule_steps', 'data_dir',
            'data_fingerprint', 'run_dir', 'study_root'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('configs', nargs='+')
    ap.add_argument('--configs-only', action='store_true')
    args = ap.parse_args()
    failed = []
    def check(name, ok, detail=''):
        print(f'{"ok  " if ok else "FAIL"} {name} {detail}', flush=True)
        if not ok: failed.append(name)

    published = json.loads((ROOT / 'data/openwebtext_manifest.json').read_text())
    check('data plan and sampling', published == dict(
        PLAN, fingerprint=FINGERPRINT, sampling_sha256=sampling_sha256()))
    configs, run_dirs = [], set()
    for path in args.configs:
        c = json.loads(Path(path).read_text())
        configs.append(c)
        missing = REQUIRED - c.keys()
        check(f'{path}: required keys', not missing, str(sorted(missing) or ''))
        if missing: continue
        micro = c.get('microbatch', 4)
        check(f'{path}: method', c['method'] in METHODS,
              f"{c['method']} ({DTYPE})")
        check(f'{path}: cache has gamma', c['method'] != 'cache' or c.get('gamma', 0) > 0)
        check(f'{path}: microbatch divides 32', 1 <= micro <= 32 and 32 % micro == 0, str(micro))
        check(f'{path}: run_dir unique', c['run_dir'] not in run_dirs, c['run_dir'])
        run_dirs.add(c['run_dir'])
        check(f'{path}: published data fingerprint', c['data_fingerprint'] == published['fingerprint'])

    if not args.configs_only and not failed:
        cuda = torch.cuda.is_available()
        check('CUDA', cuda, f'torch={torch.__version__} cuda={torch.version.cuda}')
        if cuda:
            name = torch.cuda.get_device_name()
            check('H100', 'H100' in name, name)
            check('BF16', torch.cuda.is_bf16_supported())
            free, total = torch.cuda.mem_get_info()
            check('GPU idle (>90% memory free)', free / total > .9, f'{free/2**30:.1f}/{total/2**30:.1f} GiB')
        for data in {c['data_dir'] for c in configs}:
            root = Path(data)
            try:
                meta = json.loads((root / 'data_manifest.json').read_text())
                check(f'{data}: download complete', meta.get('complete'))
                check(f'{data}: fingerprint', meta['fingerprint'] == FINGERPRINT)
                for name, info in FILES.items():
                    size = (root / name).stat().st_size
                    check(f'{data}: {name} size', size == info['bytes'], str(size))
                    if size != info['bytes']: continue
                    print(f'     hashing {name} ({size / 1e9:.1f} GB)...', flush=True)
                    check(f'{data}: {name} hash', sha256(root / name) == info['sha256'])
            except (OSError, ValueError, KeyError) as exc:
                check(f'{data}: prepared', False, repr(exc))
        for study in {c['study_root'] for c in configs}:
            check(f'{study}: no STOP marker', not (Path(study) / 'STOP').exists())
        # Per run: two full slots, best weights and one temporary file (~5 GiB).
        need = 5 * len(configs)
        free = shutil.disk_usage(ROOT).free / 2**30
        check('disk space', free > need, f'{free:.0f} GiB free, {need} GiB needed')

    if failed:
        raise SystemExit(f'PREFLIGHT FAILED: {len(failed)} check(s)')
    print('PREFLIGHT PASSED')

if __name__ == '__main__': main()
