"""Train GPT-2 Small on OpenWebText with one CUDA GPU.

Muon updates the attention and MLP matrices; AdamW updates everything else.
"""
import argparse, json, math, os, time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from cachemuon.data import FILES, VAL_TOKENS, batch_starts, read_windows
from cachemuon.flops import costs
from cachemuon.model import GPT, GPTConfig
from cachemuon.optimizers import Muon

MUON_LR, ADAMW_LR = 1e-3, 2e-3

def lr_factor(step, steps):
    """taken from cachemuon appendix"""
    fraction = step / steps
    return 1. if fraction <= .4 else max(.05, 1. - .95 * (fraction - .4) / .6)

def load_tokens(path):
    if not path.exists() or path.stat().st_size != FILES[path.name]['bytes']:
        raise RuntimeError(f'{path} is missing or incomplete; run python -m cachemuon.prepare_openwebtext')
    return np.memmap(path, dtype='<u2', mode='r')

def load_batch(tokens, starts):
    return torch.from_numpy(read_windows(tokens, starts)).cuda()

def compute_loss(model, batch):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        _, loss = model(batch[:, :-1], batch[:, 1:])
    return loss

@torch.no_grad()
def evaluate(model, tokens, all_starts):
    model.eval()
    losses = [compute_loss(model, load_batch(tokens, starts)) for starts in all_starts]
    model.train()
    return torch.stack(losses).mean().item()

def hit_rate(hits, probes):
    """None when no cache was checked."""
    return hits / probes if probes else None

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))

def save_snapshot(path, step, model, muon, adamw, cfg):
    """Save everything a later run needs to continue from this step. """
    path.parent.mkdir(exist_ok=True)
    torch.save(dict(step=step, config=cfg, model=model.state_dict(), muon=muon.state_dict(),
                    adamw=adamw.state_dict()), path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    cfg = json.loads(Path(parser.parse_args().config).read_text())
    run_dir = Path(cfg['run_dir'])
    if (run_dir / 'metrics.jsonl').exists():
        raise SystemExit(f'{run_dir} already has results. Move or delete it to run again.')
    run_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(cfg['seed'])

    # data: validation always uses the same 25 batches of 8 windows
    data_dir = Path(cfg['data_dir'])
    train_tokens = load_tokens(data_dir / 'train.bin')
    val_tokens = load_tokens(data_dir / 'val.bin')[:VAL_TOKENS]
    val_starts = np.random.default_rng(778).integers(0, VAL_TOKENS - 1025, size=(25, 8))

    # model and optimizers
    model = GPT(GPTConfig()).cuda()
    matrices, others = [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and '.h.' in name:
            matrices.append((name, p))
        else:
            others.append(p)
    muon = Muon([p for _, p in matrices], cfg['method'], gamma=cfg.get('gamma', 5.), lr=MUON_LR,
                async_gate=cfg.get('async_gate', True), tile_rows=cfg.get('tile_rows', 128),
                tile_blend=cfg.get('tile_blend', .5))
    adamw = torch.optim.AdamW(others, lr=ADAMW_LR, betas=(.9, .999), weight_decay=1e-4, fused=True)
    write_json(run_dir / 'matrices.json', [dict(matrix=i, name=name, shape=list(p.shape))
                                           for i, (name, p) in enumerate(matrices)])

    history, training_seconds = [], 0.
    hits = probes = interpolations = 0
    # The existing paper FLOP model covers only the original solver paths.
    flops = None if cfg['method'] == 'cache_tiled' else 0
    def validate(step):
        loss = evaluate(model, val_tokens, val_starts)
        if not math.isfinite(loss): raise RuntimeError('Nonfinite validation loss')
        history.append(dict(step=step, val_loss=loss))
        write_json(run_dir / 'validation.json', history)
        print(f'{cfg["name"]} step={step} val_loss={loss:.5f}', flush=True)

    validate(0)
    with (run_dir / 'metrics.jsonl').open('x') as metrics_log, \
         (run_dir / 'matrix_metrics.jsonl').open('w') as matrix_log:
        for step in range(1, cfg['steps'] + 1):
            batch = load_batch(train_tokens, batch_starts(step - 1))
            factor = lr_factor(step - 1, cfg['schedule_steps'])
            for group in muon.param_groups: group['lr'] = MUON_LR * factor
            for group in adamw.param_groups: group['lr'] = ADAMW_LR * factor

            # forward and backward
            torch.cuda.synchronize()
            begin = time.perf_counter()
            model.zero_grad(set_to_none=True)
            loss = compute_loss(model, batch)
            loss.backward()
            loss = loss.item()   # also waits for backward, so it is not in the optimizer times
            if not math.isfinite(loss): raise RuntimeError(f'Nonfinite loss at step {step}')

            # optimizers
            opt_start, muon_end, opt_end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            opt_start.record()
            muon.step()
            muon_end.record()
            adamw.step()
            opt_end.record()
            torch.cuda.synchronize()
            step_seconds = time.perf_counter() - begin
            training_seconds += step_seconds

            # logs
            rows = muon.matrix_log()
            results = [r['result'] for r in rows]
            step_hits = results.count('hit')
            step_interpolated = results.count('interpolated')
            step_probes = step_hits + step_interpolated + results.count('miss')
            interpolations += step_interpolated
            hits += step_hits
            probes += step_probes
            if flops is not None:
                flops += sum(costs(r['shape'])[r['result']] for r in rows)
            row = dict(
                step=step, loss=loss, step_seconds=step_seconds,
                muon_ms=opt_start.elapsed_time(muon_end),
                adamw_ms=muon_end.elapsed_time(opt_end),
                optimizer_interval_ms=opt_start.elapsed_time(opt_end),
                hit_rate=hit_rate(step_hits, step_probes),
                cumulative_hit_rate=hit_rate(hits, probes),
                hits=hits, probes=probes, flops=flops,
                total_training_seconds=training_seconds,
                total_wall_seconds=time.time() - start_time)
            if cfg['method'] == 'cache_tiled':
                row.update(step_interpolated=step_interpolated, interpolated=interpolations,
                           tile_bound_skips=muon.tile_skips)
            metrics_log.write(json.dumps(row) + '\n')
            metrics_log.flush()
            # one list per field, in matrices.json order
            columns = {key: [r[key] for r in rows] for key in rows[0]}
            matrix_log.write(json.dumps(dict(step=step, **columns)) + '\n')
            matrix_log.flush()

            if step % 10 == 0:
                print(f'{cfg["name"]} step={step}/{cfg["steps"]} loss={loss:.5f} '
                      f'seconds={step_seconds:.3f} hit_rate={row["hit_rate"]}', flush=True)
            if step % cfg['eval_every'] == 0 or step == cfg['steps']:
                validate(step)
            if step in cfg.get('snapshot_steps', []):
                save_snapshot(run_dir / 'snapshots' / f'step_{step:06d}.pt', step, model, muon, adamw, cfg)

    summary = dict(
        config=cfg, final_val_loss=history[-1]['val_loss'],
        best=min(history, key=lambda v: v['val_loss']),
        hits=hits, probes=probes, flops=flops, cumulative_hit_rate=hit_rate(hits, probes),
        total_training_seconds=training_seconds, total_wall_seconds=time.time() - start_time,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda)
    if cfg['method'] == 'cache_tiled':
        summary['interpolated'] = interpolations
    write_json(run_dir / 'summary.json', summary)
    print(f'{cfg["name"]} complete: training={training_seconds / 3600:.3f}h '
          f'wall={summary["total_wall_seconds"] / 3600:.3f}h '
          f'hit_rate={summary["cumulative_hit_rate"]}', flush=True)

if __name__ == '__main__': main()
