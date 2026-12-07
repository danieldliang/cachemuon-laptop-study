"""Plot the GRPO learning-rate sweep on graph navigation and scheduling.

  python scripts/plot_sweep.py [--root runs/verifierfarm-sweep] [--out figures/sweep] [--dpi 300]
The default sweep uses four seeds per setting. The figures use Matplotlib and
NumPy and read aggregate.json from sweep_report.py plus each run's metrics.json.
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from plot_hero import ARMS, GRID, RUNS, INK, INK2, MUTED, SURFACE, blocks, figure, rolling, save

LABEL = {arm: name for arm, (name, _) in ARMS.items()}
COLOR = {arm: color for arm, (_, color) in ARMS.items()}
ORDER = ('adamw', 'gram', 'cache_async')
RATE_SHADES = ('#86b6ef', '#3987e5', '#104281')   # low to high learning rate
START = '#898781'


def mean_sd(values):
    values = np.asarray(values, float)
    return values.mean(), values.std(ddof=1) if len(values) > 1 else 0.

def rate_label(rate):
    mantissa, exponent = f'{float(rate):.0e}'.split('e')
    return f'{mantissa}e{int(exponent)}'

def mean_line(ax, x, rows, color, label, **kwargs):
    """Mean over seeds."""
    ax.plot(x, np.asarray(rows, float).mean(0), color=color, label=label, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs/verifierfarm-sweep'))
    parser.add_argument('--out', type=Path, default=Path('figures/sweep'))
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams['savefig.dpi'] = args.dpi
    data = json.loads((args.root / 'aggregate.json').read_text())
    best = data['best']
    # CacheMuon sync appears only in the hit-rate figure
    sync = next((c for c in data['configs'] if c['arm'] == 'cache_sync'), None)
    configs = sorted((c for c in data['configs'] if c['arm'] in ORDER), key=lambda c: (ORDER.index(c['arm']), float(c['rate'])))
    for c in configs + ([sync] if sync else []):
        c['metrics'] = [json.loads((args.root / f'{c["arm"]}-lr{c["rate"]}' / f'seed-{r["seed"]}' / c['arm'] / 'metrics.json').read_text())
                        for r in c['runs']]
    seeds = len(configs[0]['runs'])
    start = configs[0]['runs'][0]['start']
    families = list(configs[0]['runs'][0]['families'])
    chosen = [next(c for c in configs if c['arm'] == arm and c['rate'] == best[arm]) for arm in ORDER if arm in best]
    note = f'GPT-2 Small post SFT, 400 GRPO updates on graph navigation and scheduling, {seeds} rollout seeds.'
    tuned = 'Each optimizer at its chosen learning rate: ' + ', '.join(f'{LABEL[c["arm"]]} {rate_label(c["rate"])}' for c in chosen) + '.'

    # Every setting: seeds as dots, mean and spread as a bar
    fig, ax = figure('Final held-out accuracy for every setting', note + ' Dots are seeds; the bar is the mean, the whisker ±1 standard deviation. '
                     '★ marks the rate chosen on the discovery panel.', size=(9.2, 5))
    ax.axhline(start, color=START, linewidth=1)
    ax.annotate(f'start (after SFT) {start:.1f}%', (0, start), xycoords=('axes fraction', 'data'), xytext=(4, 4),
                textcoords='offset points', fontsize=9, color=INK2)
    position, ticks = 0, []
    for arm in ORDER:
        for c in (c for c in configs if c['arm'] == arm):
            values = [r['heldout'] for r in c['runs']]
            mean, sd = mean_sd(values)
            ax.bar(position, mean, width=.5, color=COLOR[arm], label=LABEL[arm] if c['rate'] == min((x['rate'] for x in configs if x['arm'] == arm), key=float) else None)
            ax.errorbar(position, mean, yerr=sd, color=INK, linewidth=1.2, capsize=4)
            ax.scatter(np.linspace(position - .14, position + .14, len(values)), values, s=26, color=SURFACE, edgecolor=INK, linewidth=1, zorder=3)
            ax.text(position, 41.2, f'{mean:.1f}', ha='center', fontsize=9, color='white' if arm != 'adamw' else INK)
            ticks.append((position, rate_label(c['rate']) + (' ★' if c['rate'] == best[arm] else '')))
            position += 1
        position += .6
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks]); ax.grid(axis='x', visible=False); ax.set_ylim(40, 78)
    ax.set_xlabel('learning rate'); ax.set_ylabel('held-out accuracy (%)'); ax.legend(loc='upper right', ncol=3)
    save(fig, args.out, 'final_accuracy_all_settings', top=.82)

    # Learning-rate sensitivity
    fig, axes = figure('Learning-rate sensitivity', note + ' Mean ±1 standard deviation over seeds. The two optimizers use different learning-rate scales.',
                       size=(9.2, 4.6), ncols=2, sharey=True)
    for ax, arm in zip(axes, ('adamw', 'gram')):
        rows = [c for c in configs if c['arm'] == arm]
        means, sds = zip(*[mean_sd([r['heldout'] for r in c['runs']]) for c in rows])
        x = [float(c['rate']) for c in rows]
        ax.axhline(start, color=START, linewidth=1)
        ax.errorbar(x, means, yerr=sds, color=COLOR[arm], marker='o', markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=4)
        for xi, m in zip(x, means): ax.annotate(f'{m:.1f}', (xi, m), xytext=(8, 8), textcoords='offset points', fontsize=9, color=INK)
        ax.set_xscale('log'); ax.set_xticks(x, [rate_label(c['rate']) for c in rows]); ax.xaxis.set_minor_formatter(lambda v, _: '')
        ax.set_xlim(x[0] / 1.8, x[-1] * 1.8); ax.set_ylim(45, 75)
        ax.set_title(LABEL[arm], fontsize=10, fontweight='normal'); ax.set_xlabel('learning rate')
    axes[0].set_ylabel('final held-out accuracy (%)')
    axes[0].annotate('start', (0, start), xycoords=('axes fraction', 'data'), xytext=(4, 4), textcoords='offset points', fontsize=9, color=INK2)
    save(fig, args.out, 'learning_rate_sensitivity', top=.8)

    # Accuracy during training
    fig, ax = figure('Held-out accuracy during GRPO', note + ' ' + tuned + ' average over seeds.', size=(9.2, 5))
    for c in chosen:
        steps = sorted(int(k) for k in c['runs'][0]['curve'])
        mean_line(ax, steps, [[r['curve'][str(s)] for s in steps] for r in c['runs']], COLOR[c['arm']], LABEL[c['arm']],
             marker='o', markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_ylim(40, 78); ax.set_xlabel('GRPO updates'); ax.set_ylabel('held-out accuracy (%)'); ax.legend(loc='lower right')
    save(fig, args.out, 'accuracy_curve_tuned', top=.82)

    fig, axes = figure('Held-out accuracy during GRPO at each learning rate', note + ' Mean over seeds; darker lines are higher learning rates.',
                       size=(9.2, 4.6), ncols=2, sharey=True)
    for ax, arm in zip(axes, ('adamw', 'gram')):
        for c, shade in zip((c for c in configs if c['arm'] == arm), RATE_SHADES):
            steps = sorted(int(k) for k in c['runs'][0]['curve'])
            ax.plot(steps, np.mean([[r['curve'][str(s)] for s in steps] for r in c['runs']], 0), color=shade, marker='o', markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=rate_label(c['rate']))
        ax.set_title(LABEL[arm], fontsize=10, fontweight='normal'); ax.set_xlabel('GRPO updates'); ax.set_ylim(45, 72)
        ax.legend(loc='lower right', title='learning rate')
    axes[0].set_ylabel('held-out accuracy (%)')
    save(fig, args.out, 'accuracy_curve_by_rate', top=.82)

    # By family
    fig, ax = figure('Final held-out accuracy by task family, tuned optimizers', note + ' ' + tuned + ' Whiskers are ±1 standard deviation over seeds.',
                     size=(9.2, 4.8))
    groups = families + ['all']
    start_panel = json.loads((args.root / f'{chosen[0]["arm"]}-lr{chosen[0]["rate"]}' / f'seed-{chosen[0]["runs"][0]["seed"]}' / 'common-start.json').read_text())
    start_by = {f: 100 * np.mean([g for row in start_panel if row['family'] == f for g in row['gold']]) for f in families}
    start_by['all'] = start
    series = [('Start (after SFT)', START, [(start_by[g], 0.) for g in groups])]
    for c in chosen:
        series.append((LABEL[c['arm']], COLOR[c['arm']],
                       [mean_sd([r['families'][g] if g != 'all' else r['heldout'] for r in c['runs']]) for g in groups]))
    width = .8 / len(series)
    for j, (name, color, values) in enumerate(series):
        x = np.arange(len(groups)) + (j - (len(series) - 1) / 2) * width
        ax.bar(x, [v[0] for v in values], width * .86, color=color, label=name)
        if j: ax.errorbar(x, [v[0] for v in values], yerr=[v[1] for v in values], fmt='none', color=INK, linewidth=1.1, capsize=3)
        for xi, (m, sd) in zip(x, values): ax.text(xi, m + sd + 1.5, f'{m:.0f}', ha='center', fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(groups)), [g.replace('_', ' ') for g in groups]); ax.grid(axis='x', visible=False); ax.set_ylim(0, 95)
    ax.set_ylabel('held-out accuracy (%)'); ax.legend(loc='upper left', ncol=4)
    save(fig, args.out, 'final_accuracy_by_family', top=.82)

    # Stability: drift against accuracy for every run
    fig, ax = figure('Drift from the SFT model against final accuracy', note + ' One dot per run (all 28). Drift is the mean KL penalty over the last 100 updates.',
                     size=(9.2, 5))
    for arm in ORDER:
        runs = [r for c in configs if c['arm'] == arm for r in c['runs']]
        ax.scatter([r['kl'] for r in runs], [r['heldout'] for r in runs], s=64, color=COLOR[arm], edgecolor=SURFACE, linewidth=1.5, label=LABEL[arm])
    ax.set_xlabel('drift from SFT reference (KL)'); ax.set_ylabel('final held-out accuracy (%)'); ax.legend(loc='lower left')
    save(fig, args.out, 'drift_vs_accuracy', top=.84)

    def training_curve(field, title, subtitle, ylabel, name, scale=1, window=40, median=False):
        fig, ax = figure(title, note + ' ' + tuned + ' ' + subtitle, size=(9.2, 5))
        for c in chosen:
            raw = np.array([[m[field] * scale for m in run] for run in c['metrics']])
            if median:   # a single spiking update would smear into a plateau in a mean
                rows = np.array([[np.median(run[max(0, i - window // 2):i + window // 2]) for i in range(len(run))] for run in raw])
            else:
                rows = np.array([rolling(run, window) for run in raw])
            x = np.arange(1, rows.shape[1] + 1)
            keep = slice(window // 2, -window // 2)
            mean_line(ax, x[keep], rows[:, keep], COLOR[c['arm']], LABEL[c['arm']])
        ax.set_xlabel('GRPO updates'); ax.set_ylabel(ylabel); ax.legend(loc='best')
        save(fig, args.out, name, top=.82)
    training_curve('reward', 'Training reward, tuned optimizers', 'Mean verifier reward of sampled answers, averaged over 40 updates, then over seeds.',
                   'mean reward', 'train_reward_tuned')
    training_curve('sampled_kl', 'Drift from the SFT reference, tuned optimizers', 'KL penalty on sampled answers, median over 40 updates, then mean over seeds.',
                   'sampled KL', 'kl_tuned', median=True)

    fig, axes = figure('Drift from the SFT reference at each learning rate', note + ' Median over seeds of the KL penalty, averaged over 40 updates; darker lines are higher rates.',
                       size=(9.2, 4.6), ncols=2, sharey=True)
    for ax, arm in zip(axes, ('adamw', 'gram')):
        for c, shade in zip((c for c in configs if c['arm'] == arm), RATE_SHADES):
            rows = np.median([rolling([m['sampled_kl'] for m in run], 40) for run in c['metrics']], 0)
            ax.plot(np.arange(1, len(rows) + 1)[20:-20], rows[20:-20], color=shade, label=rate_label(c['rate']))
        ax.set_title(LABEL[arm], fontsize=10, fontweight='normal'); ax.set_xlabel('GRPO updates'); ax.legend(loc='upper left', title='learning rate')
    axes[0].set_ylabel('sampled KL')
    save(fig, args.out, 'kl_by_rate', top=.82)

    # Cost
    fig, ax = figure('Held-out accuracy against wall time, tuned optimizers', note + ' ' + tuned + ' Time is the summed rollout-batch time, averaged over seeds.',
                     size=(9.2, 5))
    for c in chosen:
        steps = sorted(int(k) for k in c['runs'][0]['curve'])
        seconds = np.mean([np.cumsum([m.get('rollout_batch_seconds', 0) for m in run]) for run in c['metrics']], 0)
        x = [0 if s == 0 else seconds[s - 1] for s in steps]
        mean_line(ax, x, [[r['curve'][str(s)] for s in steps] for r in c['runs']], COLOR[c['arm']], f'{LABEL[c["arm"]]} ({seconds[-1]:.0f} s)',
             marker='o', markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_ylim(40, 78); ax.set_xlabel('seconds of rollout batches'); ax.set_ylabel('held-out accuracy (%)'); ax.legend(loc='lower right')
    save(fig, args.out, 'accuracy_vs_time_tuned', top=.82)

    fig, axes = figure('Cost per update and per rollout batch, tuned optimizers', note + ' Median over updates, then over seeds.', size=(9.2, 3.8), ncols=2)
    for ax, key, unit, scale in ((axes[0], 'optimizer_ms', 'optimizer step (ms)', 1), (axes[1], 'batch_seconds', 'rollout batch (ms)', 1000)):
        for i, c in enumerate(chosen):
            value = np.median([r[key] for r in c['runs']]) * scale
            ax.barh(i, value, height=.5, color=COLOR[c['arm']])
            ax.text(value, i, f'  {value:.1f}' if value < 100 else f'  {value:.0f}', va='center', fontsize=9.5, color=INK)
        ax.set_yticks(range(len(chosen)), [LABEL[c['arm']] for c in chosen] if ax is axes[0] else [''] * len(chosen))
        ax.invert_yaxis(); ax.grid(axis='y', visible=False); ax.set_xlabel(unit); ax.set_xlim(0, ax.get_xlim()[1] * 1.18)
    save(fig, args.out, 'cost_tuned', top=.8)

    cache = next((c for c in chosen if c['arm'] == 'cache_async'), None)
    if cache:
        fig, ax = figure('CacheMuon hit rate during GRPO', note + f' Learning rate {rate_label(cache["rate"])}\n'
                         'averaged over 20 updates, then over seeds.', size=(9.2, 5))
        for c, (name, color) in [(cache, RUNS['cache']), (sync, RUNS['cache_sync'])]:
            if not c: continue
            rows = np.array([rolling([100 * m['outcomes'].get('hit', 0) / max(1, m['outcomes'].get('hit', 0) + m['outcomes'].get('miss', 0)) for m in run], 20)
                             for run in c['metrics']])
            hits = sum(m['outcomes'].get('hit', 0) for run in c['metrics'] for m in run)
            checks = sum(m['outcomes'].get('hit', 0) + m['outcomes'].get('miss', 0) for run in c['metrics'] for m in run)
            mean_line(ax, np.arange(1, rows.shape[1] + 1)[10:-10], rows[:, 10:-10], color, f'{name} (overall {100 * hits / checks:.1f}%)')
        ax.set_ylim(0, 100); ax.set_xlabel('GRPO updates'); ax.set_ylabel('hit rate (%)')
        if sync: ax.legend(loc='lower right', frameon=False)
        save(fig, args.out, 'cache_hit_rate', top=.82)

        fig, ax = figure('CacheMuon hit rate at every GRPO update', note + f' Learning rate {rate_label(cache["rate"])}. Share of the 36 rectangular-matrix '
                         'checks that hit at each update, averaged over seeds only (no smoothing over updates).', size=(9.2, 5))
        raw = np.array([[100 * m['outcomes'].get('hit', 0) / (m['outcomes'].get('hit', 0) + m['outcomes'].get('miss', 0))
                         if m['outcomes'].get('hit', 0) + m['outcomes'].get('miss', 0) else np.nan for m in run] for run in cache['metrics']])
        ax.plot(np.arange(1, raw.shape[1] + 1), np.nanmean(raw, 0), color=COLOR['cache_async'], linewidth=1.2)
        ax.set_ylim(0, 100); ax.set_xlabel('GRPO updates'); ax.set_ylabel('hit rate (%)')
        save(fig, args.out, 'cache_hit_rate_per_update', top=.82)

    # Does the selection panel agree with the held-out panel?
    fig, ax = figure('Discovery panel against held-out panel', note + ' One dot per setting (mean over seeds). The discovery panel chose the learning rates; '
                     'the held-out panel is the reported result.', size=(9.2, 5))
    for c in configs:
        x, y = np.mean([r['selection'] for r in c['runs']]), np.mean([r['heldout'] for r in c['runs']])
        ax.scatter(x, y, s=80, color=COLOR[c['arm']], edgecolor=SURFACE, linewidth=1.5, label=LABEL[c['arm']] if c['rate'] == best[c['arm']] else None)
        ax.annotate(rate_label(c['rate']) + (' ★' if c['rate'] == best[c['arm']] else ''), (x, y), xytext=(7, 5), textcoords='offset points', fontsize=8.5, color=INK2)
    low, high = 55, 70
    ax.plot([low, high], [low, high], color=MUTED, linewidth=1); ax.set_xlim(low, high); ax.set_ylim(low, high)
    ax.set_xlabel('discovery-panel accuracy (%)'); ax.set_ylabel('held-out accuracy (%)'); ax.legend(loc='lower right')
    save(fig, args.out, 'discovery_vs_heldout', top=.82)

if __name__ == '__main__': main()
