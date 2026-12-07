"""Plot the three H100 pretraining runs and the default VerifierFarm comparison.

  python scripts/plot_hero.py [--runs runs] [--out figures/hero] [--dpi 170]
Requires Matplotlib and NumPy. Reads JSON logs under h100/ and verifierfarm-hero/
in the runs directory. For GRPO, the plots use the first seed directory by name.
"""
import argparse, json, textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE, INK, INK2, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9'
# One fixed colour per optimizer in every figure.
RUNS = {'gram': ('GramMuon', '#2a78d6'), 'cache': ('CacheMuon async', '#eb6834'),
        'cache_sync': ('CacheMuon sync', '#1baf7a')}
ARMS = {'adamw': ('AdamW', '#eda100'), 'gram': RUNS['gram'], 'cache_async': RUNS['cache']}
KINDS = {'attention in_proj (768×2304)': '#e87ba4', 'MLP linear1 (768×3072)': '#008300',
         'MLP linear2 (768×3072)': '#6250d6'}
BLUES = LinearSegmentedColormap.from_list('blues', ['#cde2fb', '#5598e7', '#0d366b'])
FAMILIES = ('arithmetic', 'graph_navigation', 'program_synthesis', 'scheduling')
DECAY_STEP = 12208   # learning rates are constant for 40% of 30,520 steps, then decay

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK2, 'axes.edgecolor': GRID,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .8, 'axes.axisbelow': True,
    'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 2,
    'lines.solid_capstyle': 'round', 'legend.frameon': False, 'axes.titlesize': 12,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'figure.dpi': 110, 'savefig.dpi': 170})


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

def rolling(values, window):
    """Centred moving average; the ends use the points that exist."""
    values = np.asarray(values, float)
    kernel = np.ones(window)
    return np.convolve(values, kernel, 'same') / np.convolve(np.ones(len(values)), kernel, 'same')

def blocks(values, window):
    values = np.asarray(values, float)
    usable = len(values) // window * window
    return values[:usable].reshape(-1, window)

def figure(title, subtitle, size=(8.4, 4.8), **kwargs):
    fig, ax = plt.subplots(figsize=size, **kwargs)
    fig.suptitle(title, x=.012, y=.985, ha='left', fontsize=13, fontweight='bold')
    fig.text(.012, .925, textwrap.fill(subtitle, int(size[0] * 12.5)), ha='left', va='top', fontsize=9.5, color=INK2, linespacing=1.35)
    return fig, ax

def save(fig, out, name, top=.84):
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out / f'{name}.png')
    plt.close(fig)
    print('wrote', out / f'{name}.png')

def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords='offset points', va='center', fontsize=9, color=INK)

def decay_marker(ax):
    ax.axvline(DECAY_STEP, color=MUTED, linewidth=1)
    ax.annotate('learning-rate decay starts', (DECAY_STEP, 1), xycoords=('data', 'axes fraction'), xytext=(4, -4),
                textcoords='offset points', va='top', fontsize=8.5, color=INK2)

def thousands(ax):
    ax.xaxis.set_major_formatter(lambda v, _: f'{v/1000:g}K' if v else '0')


def pretraining(root, out):
    runs = {}
    for key in RUNS:
        d = root / 'h100' / f'{key}_bf16'
        if not (d / 'summary.json').exists():
            print('skipping', d); continue
        rows = jsonl(d / 'metrics.jsonl')
        runs[key] = dict(metrics={k: np.array([r[k] if r[k] is not None else np.nan for r in rows], float) for k in rows[0]},
                         validation=json.loads((d / 'validation.json').read_text()),
                         summary=json.loads((d / 'summary.json').read_text()), dir=d)
    if not runs: return
    steps = runs['gram']['metrics']['step']
    val = {k: (np.array([v['step'] for v in r['validation']]), np.array([v['val_loss'] for v in r['validation']]))
           for k, r in runs.items()}

    # Validation loss
    fig, ax = figure('Validation loss', 'GPT-2 Small on OpenWebText, 30,520 steps (1.0B tokens), one seed per optimizer. Log scale.')
    for k, (x, y) in val.items():
        ax.plot(x[1:], y[1:], color=RUNS[k][1], label=f'{RUNS[k][0]} (final {y[-1]:.3f})')
    ax.set_yscale('log'); ax.set_yticks([3.5, 4, 5, 6, 8]); ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}')
    ax.yaxis.set_minor_formatter(lambda v, _: ''); thousands(ax); decay_marker(ax)
    ax.set_xlabel('training step'); ax.set_ylabel('validation loss'); ax.legend(loc='upper right')
    save(fig, out, 'pretrain_val_loss')

    fig, ax = figure('Validation loss, last 60% of training', 'Same curves from the step where the learning rates start to decay.')
    for k, (x, y) in val.items():
        keep = x >= DECAY_STEP
        ax.plot(x[keep], y[keep], color=RUNS[k][1], label=RUNS[k][0])
    thousands(ax); ax.set_xlabel('training step'); ax.set_ylabel('validation loss'); ax.legend(loc='upper right')
    save(fig, out, 'pretrain_val_loss_late')

    fig, ax = figure('Validation loss against training time', 'Time spent in training steps on one H100, excluding validation and snapshots. Log scale.')
    for k, r in runs.items():
        x, y = val[k]
        hours = np.concatenate([[0], r['metrics']['total_training_seconds']])[x] / 3600
        ax.plot(hours[1:], y[1:], color=RUNS[k][1], label=f'{RUNS[k][0]} ({hours[-1]:.2f} h)')
    ax.set_yscale('log'); ax.set_yticks([3.5, 4, 5, 6, 8]); ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}')
    ax.yaxis.set_minor_formatter(lambda v, _: '')
    ax.set_xlabel('training hours'); ax.set_ylabel('validation loss'); ax.legend(loc='upper right')
    save(fig, out, 'pretrain_val_loss_vs_time')

    fig, ax = figure('Validation loss relative to GramMuon', 'CacheMuon minus GramMuon at each validation step. Below zero means CacheMuon is lower. '
                     'Run-to-run GPU noise is not measured here.')
    ax.axhline(0, color=MUTED, linewidth=1)
    for k in ('cache', 'cache_sync'):
        if k in val:
            ax.plot(val[k][0][1:], rolling(val[k][1] - val['gram'][1], 5)[1:], color=RUNS[k][1], label=RUNS[k][0])
    thousands(ax); decay_marker(ax); ax.set_ylim(-.06, .06)
    ax.set_xlabel('training step'); ax.set_ylabel('loss difference (5-point average)'); ax.legend(loc='lower right')
    save(fig, out, 'pretrain_val_loss_gap')

    fig, ax = figure('Training loss', 'Loss on each training batch, averaged over 200 steps. Log scale.')
    for k, r in runs.items():
        ax.plot(steps[100:-100], rolling(r['metrics']['loss'], 200)[100:-100], color=RUNS[k][1], label=RUNS[k][0])
    ax.set_yscale('log'); ax.set_yticks([3.5, 4, 5, 6, 8]); ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}')
    ax.yaxis.set_minor_formatter(lambda v, _: ''); thousands(ax)
    ax.set_xlabel('training step'); ax.set_ylabel('training loss'); ax.legend(loc='upper right')
    save(fig, out, 'pretrain_train_loss')

    # Cache behaviour
    cached = [k for k in ('cache', 'cache_sync') if k in runs]
    fig, ax = figure('Cache hit rate during training', 'Share of the 36 rectangular matrices whose cached transform passed the residual check, '
                     'averaged over 200 steps.')
    for k in cached:
        y = rolling(np.nan_to_num(runs[k]['metrics']['hit_rate']), 200) * 100
        ax.plot(steps[100:-100], y[100:-100], color=RUNS[k][1],
                label=f'{RUNS[k][0]} (overall {100*runs[k]["summary"]["cumulative_hit_rate"]:.1f}%)')
    thousands(ax); ax.set_ylim(0, 100)
    ax.set_xlabel('training step'); ax.set_ylabel('hit rate (%)'); ax.legend(loc='lower right')
    save(fig, out, 'pretrain_hit_rate')

    fig, ax = figure('Cumulative cache hit rate', 'Hits divided by checks since the start of training.')
    for k in cached:
        y = runs[k]['metrics']['cumulative_hit_rate'] * 100
        ax.plot(steps[1:], y[1:], color=RUNS[k][1], label=RUNS[k][0])
        end_label(ax, steps[-1], y[-1], f'{y[-1]:.1f}%', dy=6 if k == 'cache' else -6)
    thousands(ax); ax.set_ylim(0, 100); ax.set_xlim(0, steps[-1] * 1.07)
    ax.set_xlabel('training step'); ax.set_ylabel('cumulative hit rate (%)'); ax.legend(loc='lower right')
    save(fig, out, 'pretrain_cumulative_hit_rate')

    # Timing
    fig, ax = figure('Muon step time', 'Time for the whole Muon update each step (all 48 matrices), median of each 100 steps.')
    for k, r in runs.items():
        y = np.median(blocks(r['metrics']['muon_ms'], 100), 1)
        ax.plot(np.arange(len(y)) * 100 + 50, y, color=RUNS[k][1], label=f'{RUNS[k][0]} (median {np.median(r["metrics"]["muon_ms"][100:]):.1f} ms)')
    thousands(ax); decay_marker(ax); ax.set_ylim(0, 85)
    ax.set_xlabel('training step'); ax.set_ylabel('Muon step (ms)'); ax.legend(loc='lower left')
    save(fig, out, 'pretrain_muon_ms')

    fig, ax = figure('Full training step time', 'Forward pass, backward pass and both optimizers; median of each 100 steps.')
    for k, r in runs.items():
        y = np.median(blocks(r['metrics']['step_seconds'], 100), 1) * 1000
        ax.plot(np.arange(len(y)) * 100 + 50, y, color=RUNS[k][1], label=f'{RUNS[k][0]} (median {np.median(r["metrics"]["step_seconds"][100:])*1000:.0f} ms)')
    thousands(ax); ax.set_ylim(0)
    ax.set_xlabel('training step'); ax.set_ylabel('step time (ms)'); ax.legend(loc='lower left')
    save(fig, out, 'pretrain_step_time')

    fig, ax = figure('Timing breakdown of a training step', 'Median milliseconds per step after the first 100 steps',
                     size=(8.4, 3.6))
    parts = (('forward and backward', '#898781'), ('Muon', '#2a78d6'), ('AdamW', '#0d366b'))
    for i, (k, r) in enumerate(runs.items()):
        m = r['metrics']
        muon, adam = np.median(m['muon_ms'][100:]), np.median(m['adamw_ms'][100:])
        model = np.median(m['step_seconds'][100:]) * 1000 - muon - adam
        left = 0
        for (name, color), value in zip(parts, (model, muon, adam)):
            ax.barh(i, max(value - 1.2, .4), left=left, height=.5, color=color, label=name if i == 0 else None)
            if value > 18: ax.text(left + value / 2, i, f'{value:.0f}', ha='center', va='center', color='white', fontsize=9)
            left += value
        ax.text(left + 3, i, f'{left:.0f} ms', va='center', fontsize=9, color=INK)
    ax.set_yticks(range(len(runs)), [RUNS[k][0] for k in runs]); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
    ax.set_xlabel('milliseconds per step'); ax.set_xlim(0, 350)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.28), ncol=3)
    save(fig, out, 'pretrain_step_breakdown', top=.84)

    fig, ax = figure('Total training time', 'Hours in training steps for 30,520 steps on one H100.', size=(8.4, 3.2))
    for i, (k, r) in enumerate(runs.items()):
        hours = r['summary']['total_training_seconds'] / 3600
        ax.barh(i, hours, height=.5, color=RUNS[k][1])
        ax.text(hours + .03, i, f'{hours:.2f} h', va='center', fontsize=9.5, color=INK)
    ax.set_yticks(range(len(runs)), [RUNS[k][0] for k in runs]); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
    ax.set_xlabel('training hours'); ax.set_xlim(0, 3.1)
    save(fig, out, 'pretrain_total_time', top=.8)

    fig, ax = figure('Orthogonalization cost by the paper\'s FLOP formula', 'Cumulative floating-point operations for Newton-Schulz and cache checks. A formula, not a hardware measurement.')
    for k, r in runs.items():
        y = r['metrics']['flops'] / 1e16
        ax.plot(steps, y, color=RUNS[k][1], label=RUNS[k][0])
        end_label(ax, steps[-1], y[-1], f'{y[-1]:.2f}', dy=5 if k != 'cache_sync' else -5)
    thousands(ax); ax.set_xlim(0, steps[-1] * 1.07); ax.set_ylim(0)
    ax.set_xlabel('training step'); ax.set_ylabel('cumulative FLOPs (×10¹⁶)'); ax.legend(loc='upper left')
    save(fig, out, 'pretrain_flops')

    for k in cached:
        per_matrix(runs[k], k, out)
    if 'cache' in runs and 'gram' in runs:
        solve_cost(runs, out)


def per_matrix(run, key, out):
    """Figures from matrix_metrics.jsonl for one CacheMuon run."""
    names = json.loads((run['dir'] / 'matrices.json').read_text())
    rect = [m['matrix'] for m in names if m['shape'][0] != m['shape'][1]]
    result, residual = [], []
    with (run['dir'] / 'matrix_metrics.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            result.append([row['result'][i] == 'hit' for i in rect])
            residual.append([row['residual'][i] if row['residual'][i] is not None else np.nan for i in rect])
    hit, residual = np.array(result, float), np.array(residual, float)
    hit[np.isnan(residual)] = np.nan            # no check on that step
    kind = np.array([i % 3 for i in range(len(rect))])   # in_proj, linear1, linear2 in each layer
    label, tag = RUNS[key][0], key

    fig, ax = figure(f'Hit rate by layer and matrix, {label}', 'Share of checks that hit over the whole run, for each of the 36 rectangular matrices.',
                     size=(8.4, 4.2))
    grid = np.nanmean(hit, 0).reshape(12, 3).T * 100
    image = ax.imshow(grid, cmap=BLUES, vmin=0, vmax=100, aspect='auto')
    for (r, c), v in np.ndenumerate(grid):
        ax.text(c, r, f'{v:.0f}', ha='center', va='center', fontsize=9, color='white' if v > 55 else INK)
    ax.set_xticks(range(12), range(12)); ax.set_yticks(range(3), [n.split(' (')[0] for n in KINDS]); ax.grid(False)
    ax.set_xlabel('transformer layer'); fig.colorbar(image, ax=ax, label='hit rate (%)', pad=.02)
    save(fig, out, f'{tag}_hit_rate_by_matrix')

    fig, ax = figure(f'Hit rate by matrix type, {label}', 'Average over the 12 layers, then over 200 steps.')
    steps = np.arange(1, len(hit) + 1)
    for j, (name, color) in enumerate(KINDS.items()):
        y = rolling(np.nan_to_num(np.nanmean(hit[:, kind == j], 1)), 200) * 100
        ax.plot(steps[100:-100], y[100:-100], color=color, label=name)
    thousands(ax); decay_marker(ax); ax.set_ylim(0, 100)
    ax.set_xlabel('training step'); ax.set_ylabel('hit rate (%)'); ax.legend(loc='lower right')
    save(fig, out, f'{tag}_hit_rate_by_type')

    fig, ax = figure(f'Hit rate by layer over training, {label}', 'Each cell averages a layer\'s three rectangular matrices over 500 steps.',
                     size=(8.4, 4.4))
    by_layer = np.nanmean(hit.reshape(len(hit), 12, 3), 2)
    usable = len(by_layer) // 500 * 500
    cells = np.nanmean(by_layer[:usable].reshape(-1, 500, 12), 1).T * 100
    image = ax.imshow(cells, cmap=BLUES, vmin=0, vmax=100, aspect='auto', extent=(0, usable, 11.5, -.5))
    ax.set_yticks(range(12)); ax.grid(False); thousands(ax)
    ax.set_xlabel('training step'); ax.set_ylabel('transformer layer'); fig.colorbar(image, ax=ax, label='hit rate (%)', pad=.02)
    save(fig, out, f'{tag}_hit_rate_layer_time')

    fig, ax = figure(f'Residuals at the cache check, {label}', 'All checks in the run. A check hits when the residual is at most gamma = 5. Log scale on x.')
    values = residual[np.isfinite(residual) & (residual > 0)]
    bins = np.logspace(-1.5, 3, 90)
    counts, edges = np.histogram(values, bins)
    ax.stairs(counts / counts.sum() * 100, edges, fill=True, color=RUNS[key][1], alpha=.85)
    ax.axvline(5, color=INK, linewidth=1)
    ax.annotate(f'gamma = 5\n{100*np.mean(values <= 5):.1f}% of checks at or below', (5, 1), xycoords=('data', 'axes fraction'),
                xytext=(6, -6), textcoords='offset points', va='top', fontsize=9, color=INK)
    ax.set_xscale('log'); ax.set_xlabel('residual'); ax.set_ylabel('share of checks (%)')
    save(fig, out, f'{tag}_residual_histogram')

    fig, ax = figure(f'Residual quantiles over training, {label}', 'Across all 36 matrices in each 250-step window. Log scale.')
    usable = len(residual) // 250 * 250
    windows = residual[:usable].reshape(-1, 250 * residual.shape[1])
    x = np.arange(len(windows)) * 250 + 125
    for q, shade in ((90, '#0d366b'), (50, '#2a78d6'), (10, '#86b6ef')):
        y = np.nanpercentile(windows, q, 1)
        ax.plot(x, y, color=shade, label=f'{q}th percentile')
    ax.axhline(5, color=INK, linewidth=1)
    ax.annotate('gamma = 5', (0, 5), xycoords=('axes fraction', 'data'), xytext=(250, 4), textcoords='offset points', fontsize=9, color=INK)
    ax.set_yscale('log'); thousands(ax); ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}')
    ax.yaxis.set_minor_formatter(lambda v, _: '')
    ax.set_xlabel('training step'); ax.set_ylabel('residual'); ax.legend(loc='upper right', ncol=3)
    save(fig, out, f'{tag}_residual_quantiles')


def solve_cost(runs, out):
    """Per-matrix time for a hit, a miss and a plain Gram solve."""
    def collect(run, wanted):
        times = {w: [] for w in wanted}
        with (run['dir'] / 'matrix_metrics.jsonl').open() as stream:
            for n, line in enumerate(stream):
                if n < 100 or n % 20: continue
                row = json.loads(line)
                for result, ms in zip(row['result'], row['ms']):
                    if result in times and ms is not None: times[result].append(ms)
        return {k: np.median(v) for k, v in times.items() if v}
    bars = [('GramMuon: full solve', collect(runs['gram'], ['gram'])['gram'], RUNS['gram'][1])]
    for key in ('cache', 'cache_sync'):
        if key in runs:
            t = collect(runs[key], ['hit', 'miss'])
            bars += [(f'{RUNS[key][0]}: hit', t['hit'], RUNS[key][1]), (f'{RUNS[key][0]}: miss (check + solve)', t['miss'], RUNS[key][1])]
    fig, ax = figure('Time per rectangular matrix', 'Median GPU time for one matrix, sampled every 20 steps. Excludes the wait for residuals and the weight update.',
                     size=(8.4, 3.6))
    for i, (name, value, color) in enumerate(bars):
        ax.barh(i, value, height=.5, color=color)
        ax.text(value + .03, i, f'{value:.2f} ms', va='center', fontsize=9.5, color=INK)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars]); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
    ax.set_xlabel('milliseconds per matrix'); ax.set_xlim(0, max(b[1] for b in bars) * 1.2)
    save(fig, out, 'pretrain_ms_per_matrix', top=.82)


def grpo(root, out):
    base = root / 'verifierfarm-hero'
    seeds = sorted(base.glob('seed-*'))
    if not seeds:
        print('skipping', base); return
    run = seeds[0]
    note = f'GPT-2 Small after SFT, 500 GRPO updates, rollout seed {run.name.split("-")[1]}.'
    metrics = {a: json.loads((run / a / 'metrics.json').read_text()) for a in ARMS if (run / a).exists()}
    start = json.loads((run / 'common-start.json').read_text())
    def accuracy(panel, family=None):
        golds = [g for row in panel if family in (None, row['family']) for g in row['gold']]
        return 100 * np.mean(golds)
    curves, final = {}, {}
    for a in metrics:
        points = {0: start}
        for f in sorted((run / a).glob('eval-*.json')): points[int(f.stem.split('-')[1])] = json.loads(f.read_text())
        final[a] = points[len(metrics[a])] = json.loads((run / a / 'heldout.json').read_text())
        curves[a] = points

    fig, ax = figure('Held-out accuracy during GRPO', note + ' 96 fixed prompts, 4 sampled answers each.')
    offsets = {'adamw': 0, 'gram': 7, 'cache_async': -7}
    for a, points in curves.items():
        x = sorted(points); y = [accuracy(points[s]) for s in x]
        ax.plot(x, y, color=ARMS[a][1], marker='o', markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, label=ARMS[a][0])
        end_label(ax, x[-1], y[-1], f'{y[-1]:.1f}%', dy=offsets[a])
    ax.set_xlim(-10, 545); ax.set_ylim(15, 40)
    ax.set_xlabel('GRPO updates'); ax.set_ylabel('held-out accuracy (%)'); ax.legend(loc='upper left')
    save(fig, out, 'grpo_heldout_accuracy')

    fig, axes = figure('Held-out accuracy by task family', note + ' Each family has 24 prompts.', size=(9.6, 4.6), ncols=4, sharey=True)
    for ax, family in zip(axes, FAMILIES):
        for a, points in curves.items():
            x = sorted(points)
            ax.plot(x, [accuracy(points[s], family) for s in x], color=ARMS[a][1], marker='o', markersize=5,
                    markeredgecolor=SURFACE, markeredgewidth=1, label=ARMS[a][0])
        ax.set_title(family.replace('_', ' '), fontsize=10, fontweight='normal'); ax.set_xlabel('GRPO updates'); ax.set_ylim(0, 100)
    axes[0].set_ylabel('held-out accuracy (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(.99, 1.0), ncol=3)
    save(fig, out, 'grpo_heldout_by_family', top=.84)

    fig, ax = figure('Final held-out accuracy by task family', note + ' "Start" is the SFT checkpoint every optimizer began from.', size=(8.8, 4.4))
    series = [('Start (after SFT)', '#898781', start)] + [(ARMS[a][0], ARMS[a][1], final[a]) for a in final]
    width = .8 / len(series)
    groups = FAMILIES + ('all',)
    for j, (name, color, panel) in enumerate(series):
        values = [accuracy(panel, None if g == 'all' else g) for g in groups]
        x = np.arange(len(groups)) + (j - (len(series) - 1) / 2) * width
        ax.bar(x, values, width * .86, color=color, label=name)
        for xi, v in zip(x, values): ax.text(xi, v + 1.2, f'{v:.0f}', ha='center', fontsize=8, color=INK2)
    ax.set_xticks(range(len(groups)), [g.replace('_', ' ') for g in groups]); ax.grid(axis='x', visible=False); ax.set_ylim(0, 90)
    ax.set_ylabel('held-out accuracy (%)'); ax.legend(loc='upper left', ncol=2)
    save(fig, out, 'grpo_final_by_family')

    fig, ax = figure('Held-out accuracy against wall time', note + ' Time is the sum of rollout-batch times: sampling plus both updates.')
    for a, points in curves.items():
        seconds = np.cumsum([m.get('rollout_batch_seconds', 0) for m in metrics[a]])
        x = sorted(points)
        ax.plot([0 if s == 0 else seconds[s - 1] for s in x], [accuracy(points[s]) for s in x], color=ARMS[a][1], marker='o',
                markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, label=f'{ARMS[a][0]} ({seconds[-1]:.0f} s)')
    ax.set_ylim(15, 40); ax.set_xlabel('seconds of rollout batches'); ax.set_ylabel('held-out accuracy (%)'); ax.legend(loc='upper left')
    save(fig, out, 'grpo_accuracy_vs_time')

    def curve(field, title, subtitle, ylabel, name, window=50, scale=1, median=False):
        fig, ax = figure(title, note + ' ' + subtitle)
        for a, rows in metrics.items():
            values = np.array([r[field] * scale for r in rows])
            if median:   # single-update spikes would smear into a 50-update plateau in a mean
                y = np.array([np.median(values[max(0, i - window // 2):i + window // 2]) for i in range(len(values))])
            else:
                y = rolling(values, window)
            ax.plot(np.arange(1, len(rows) + 1)[window // 2:-window // 2], y[window // 2:-window // 2], color=ARMS[a][1], label=ARMS[a][0])
        ax.set_xlabel('GRPO updates'); ax.set_ylabel(ylabel); ax.legend(loc='best')
        save(fig, out, name)
    curve('reward', 'Training reward', 'Mean verifier reward of sampled answers, averaged over 50 updates.', 'mean reward', 'grpo_train_reward')
    curve('sampled_kl', 'Drift from the SFT reference', 'KL penalty term on sampled answers, median over 50 updates.', 'sampled KL', 'grpo_kl', median=True)
    curve('clip_fraction', 'Clipped policy ratios', 'Share of tokens whose ratio left the 0.8-1.2 clip range, averaged over 50 updates.',
          'clipped tokens (%)', 'grpo_clip_fraction', scale=100)
    curve('grad_norm', 'Gradient norm before clipping', 'Median over 50 updates.', 'gradient norm', 'grpo_grad_norm', median=True)

    fig, ax = figure('Optimizer time per GRPO update', note + ' Median of each 20 updates. Log scale.')
    for a, rows in metrics.items():
        y = np.median(blocks([r['optimizer_ms'] for r in rows], 20), 1)
        ax.plot(np.arange(len(y)) * 20 + 10, y, color=ARMS[a][1], label=f'{ARMS[a][0]} (median {np.median([r["optimizer_ms"] for r in rows[4:]]):.1f} ms)')
    ax.set_yscale('log'); ax.set_yticks([1, 2, 5, 10, 20, 50, 100]); ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}')
    ax.yaxis.set_minor_formatter(lambda v, _: '')
    ax.set_xlabel('GRPO updates'); ax.set_ylabel('optimizer step (ms)'); ax.legend(loc='center right')
    save(fig, out, 'grpo_optimizer_ms')

    if 'cache_async' in metrics:
        fig, ax = figure('CacheMuon hit rate during GRPO', note + ' Share of the 36 rectangular-matrix checks that hit, averaged over 20 updates.')
        rates = [100 * r['outcomes'].get('hit', 0) / max(1, r['outcomes'].get('hit', 0) + r['outcomes'].get('miss', 0)) for r in metrics['cache_async']]
        y = rolling(rates, 20)
        ax.plot(np.arange(1, len(y) + 1)[10:-10], y[10:-10], color=ARMS['cache_async'][1])
        ax.set_ylim(0, 100); ax.set_xlabel('GRPO updates'); ax.set_ylabel('hit rate (%)')
        save(fig, out, 'grpo_hit_rate')

    fig, ax = figure('Median time per rollout batch', note + ' Sampling four answers for four prompts plus two policy updates.', size=(8.4, 3.2))
    for i, (a, rows) in enumerate(metrics.items()):
        value = np.median([r['rollout_batch_seconds'] for r in rows[4:] if 'rollout_batch_seconds' in r]) * 1000
        ax.barh(i, value, height=.5, color=ARMS[a][1])
        ax.text(value + 4, i, f'{value:.0f} ms', va='center', fontsize=9.5, color=INK)
    ax.set_yticks(range(len(metrics)), [ARMS[a][0] for a in metrics]); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
    ax.set_xlabel('milliseconds per rollout batch'); ax.set_xlim(0, 400)
    save(fig, out, 'grpo_batch_time', top=.8)

    sft = base / 'sft' / 'training.jsonl'
    if sft.exists():
        rows = jsonl(sft)
        fig, ax = figure('Supervised fine-tuning loss', 'GPT-2 Small on 1,280 verified demonstrations, 480 AdamW updates. Answer-token loss, averaged over 20 updates.')
        y = rolling([r['token_nll'] for r in rows], 20)
        ax.plot([r['step'] for r in rows][10:-10], y[10:-10], color=INK2)
        ax.set_ylim(0); ax.set_xlabel('SFT updates'); ax.set_ylabel('answer-token loss')
        save(fig, out, 'sft_loss')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--out', type=Path, default=Path('figures/hero'))
    parser.add_argument('--dpi', type=int, default=170, help='Use 400 for print.')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams['savefig.dpi'] = args.dpi
    grpo(args.runs, args.out)
    pretraining(args.runs, args.out)

if __name__ == '__main__': main()
