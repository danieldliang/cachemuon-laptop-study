"""Compare finished smoke runs and estimate the full runs' time.

  python scripts/preflight_check.py --smoke SMOKE_CONFIG... --full FULL_CONFIG...
The full configs are matched to the smoke configs in order.
"""
import argparse, json, statistics, sys
from pathlib import Path

WARMUP = 10   # steps left out of the timing: kernels and the cache check compile on first use

def read(path):
    return json.loads(Path(path).read_text())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', nargs='+', required=True)
    parser.add_argument('--full', nargs='+', required=True)
    args = parser.parse_args()
    if len(args.smoke) != len(args.full):
        parser.error('give one full config for each smoke config')
    starts, total_hours = {}, 0.
    for smoke_path, full_path in zip(args.smoke, args.full):
        smoke, full = read(smoke_path), read(full_path)
        if any(smoke.get(k) != full.get(k) for k in ('method', 'gamma', 'async_gate', 'seed', 'schedule_steps')):
            sys.exit(f'{smoke_path} does not match {full_path}')
        run_dir = Path(smoke['run_dir'])
        rows = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text().splitlines()]
        validation, summary = read(run_dir / 'validation.json'), read(run_dir / 'summary.json')
        if len(rows) != smoke['steps'] or len(rows) <= WARMUP:
            sys.exit(f'{run_dir} has {len(rows)} steps; expected {smoke["steps"]}, more than {WARMUP}')
        starts[smoke['name']] = (validation[0]['val_loss'], rows[0]['loss'])
        step = statistics.median(r['step_seconds'] for r in rows[WARMUP:])
        # each validation pass after step 0 costs about the same as the smoke run's
        evals = [v for v in validation if v['step'] > 0]
        per_eval = max(0., summary['total_wall_seconds'] - summary['total_training_seconds']) / (len(evals) + 1)
        hours = (step * full['steps'] + per_eval * (full['steps'] // full['eval_every'] + 1)) / 3600
        total_hours += hours
        print(f'{full["name"]}: {step:.3f} s/step after warm-up, hit rate {summary["cumulative_hit_rate"]}, '
              f'peak {summary["peak_allocated_gib"]:.1f} GiB on {summary["gpu"]} -> about {hours:.1f} h '
              f'for {full["steps"]} steps')
    print(f'All {len(args.full)} full runs, one after the other: about {total_hours:.1f} h. This comes from '
          f'{smoke["steps"] - WARMUP} early steps, and CacheMuon\'s hit rate changes during training, so allow a margin.')
    for name, (val_loss, loss) in starts.items():
        print(f'{name}: step-0 val_loss={val_loss!r} step-1 loss={loss!r}')
    if len(set(starts.values())) != 1:
        sys.exit('FAILED: the runs do not start from the same losses. Do not start the full runs.')
    print('Same step-0 validation loss and step-1 training loss in every run.')

if __name__ == '__main__': main()
