"""Build an auditable mid-term report only after the measured suite is complete."""
import csv, hashlib, json, math, statistics as st
from pathlib import Path
from xml.sax.saxutils import escape
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports'
OUT.mkdir(exist_ok=True)
R=ROOT/'results'
FIG=ROOT/'figures'
ARMS=[('standard',2,'Standard Muon'),('polar',2,'PolarExpMuon'),
      ('gram',2,'GramMuon'),('cache',2,'CacheMuon g=2'),('cache',5,'CacheMuon g=5')]
SEEDS=[17,29,43]

def load():
    runs={}
    for method,gamma,name in ARMS:
        runs[name]=[json.loads((R/f'bf16_{method}_g{gamma}_s{s}.json').read_text()) for s in SEEDS]
    for i,seed in enumerate(SEEDS):
        hashes={rr[i]['initial_matrix_sha256'] for rr in runs.values()}
        assert len(hashes)==1, f'Unmatched initialization at seed {seed}'
    for rr in runs.values():
        for d in rr:
            assert d['args']['steps']==100 and d['args']['orth_dtype']=='bfloat16'
            assert all(math.isfinite(e['val_loss']) for e in d['evals'])
            rows=list(csv.DictReader((R/(d['args']['tag']+'.csv')).open()))
            assert len(rows)==100 and all(math.isfinite(float(row['loss'])) for row in rows)
    return runs

def stats(values, decimals=2):
    return f'{st.mean(values):.{decimals}f} +/- {st.stdev(values):.{decimals}f}'

def main():
    runs=load()
    ref=runs['GramMuon']
    v=json.loads((R/'validation.json').read_text())
    precision=json.loads((R/'precision_diagnostics.json').read_text())
    micro=json.loads((R/'microbench_summary_bf16.json').read_text())
    micro32=json.loads((R/'microbench_summary.json').read_text())
    bm={(r['shape'],r['mode']):r for r in micro['rows']}
    bm32={(r['shape'],r['mode']):r for r in micro32['rows']}
    shapes=['768x768','2304x768','3072x768','768x3072']
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    palette=['#536d88','#9576a4','#173f5f','#159a8c','#e69b35']
    fig,axes=plt.subplots(1,2,figsize=(11.6,3.5),layout='constrained')
    for ax,lookup,title in zip(axes,[bm32,bm],['FP32 orthogonalization','BF16 orthogonalization']):
        x=np.arange(4)
        for i,(mode,label,color) in enumerate(zip(['standard','gram','cache_hit','cache_miss'],
                   ['Standard Muon','GramMuon','Forced hit','Forced miss'],palette)):
            vals=[lookup[(s,mode)]['median_wall_ms'] for s in shapes]
            mins=[lookup[(s,mode)]['min_wall_ms'] for s in shapes]
            maxs=[lookup[(s,mode)]['max_wall_ms'] for s in shapes]
            ax.bar(x+(i-1.5)*.2,vals,.19,label=label,color=color,
                   yerr=[np.array(vals)-mins,np.array(maxs)-vals],capsize=2,linewidth=.7)
        ax.set_xticks(x,['768x768','2304x768','3072x768','768x3072'],rotation=20)
        ax.set_ylabel('Wall time per call (ms)');ax.set_title(title)
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(fontsize=8,loc='upper left')
    fig.savefig(FIG/'microbench.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.7,3.3),layout='constrained')
    for (_,_,name),color in zip(ARMS,palette):
        values=np.array([[e['val_loss'] for e in d['evals']] for d in runs[name]])
        mean=values.mean(0);sd=values.std(0,ddof=1)
        ax.plot([0,50,100],mean,marker='o',label=name,color=color)
        ax.fill_between([0,50,100],mean-sd,mean+sd,color=color,alpha=.12)
    ax.set_xlabel('Training step (256 tokens per step)')
    ax.set_ylabel('Heldout token NLL (nats)')
    ax.set_title('GPT-2 Small / Tiny Shakespeare: early training only')
    ax.grid(alpha=.2);ax.legend(fontsize=8,ncol=3)
    fig.savefig(FIG/'validation.png',dpi=200);plt.close(fig)

    # Markdown and PDF share the same authored text and tables.
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ReportTitle',fontName='Helvetica-Bold',fontSize=24,
        leading=28,textColor=colors.HexColor('#173f5f'),spaceAfter=12))
    styles['BodyText'].fontName='Helvetica'
    styles['BodyText'].fontSize=9.5
    styles['BodyText'].leading=13.2
    styles['BodyText'].spaceAfter=7
    styles['Heading1'].fontSize=16;styles['Heading1'].leading=20
    styles['Heading1'].textColor=colors.HexColor('#173f5f')
    styles['Heading1'].spaceAfter=12
    styles['Heading2'].fontSize=11.5;styles['Heading2'].leading=15
    styles['Heading2'].spaceBefore=8;styles['Heading2'].spaceAfter=6
    styles.add(ParagraphStyle(name='Cell',fontName='Helvetica',fontSize=8.1,leading=10.5))
    styles.add(ParagraphStyle(name='Caption',fontName='Helvetica',fontSize=8.5,leading=11,
                             textColor=colors.HexColor('#465667'),spaceAfter=9))
    story=[];md=[]
    def p(text,style='BodyText'):
        story.append(Paragraph(escape(text),styles[style]));md.append(text+'\n')
    def h(text,level=1):
        story.append(Paragraph(escape(text),styles[f'Heading{level}']));md.append('#'*(level+1)+' '+text+'\n')
    def table(headers,rows,widths):
        cells=[[Paragraph(escape(str(c)),styles['Cell']) for c in row] for row in [headers]+rows]
        t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4edf3')),
             ('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),7),
             ('TOPPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#9aafbf')),
             ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f8fa')]),
             ('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#c4d0d8'))]))
        story.extend([t,Spacer(1,9)])
        md.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |')
        md.extend('| '+' | '.join(map(str,row))+' |' for row in rows);md.append('')
    def picture(file,caption,height=2.2):
        story.append(Image(str(FIG/file),width=7*inch,height=height*inch))
        p(caption,'Caption');md.append(f'![{caption}](cachemuon_project/figures/{file})\n')
    def page(): story.append(PageBreak());md.append('\n---\n')

    story.append(Paragraph('CacheMuon on a Native Laptop GPU',styles['ReportTitle']))
    md.append('# CacheMuon on a Native Laptop GPU\n')
    p('Mid-term report | Aiden Zhang and Daniel Liang | October 31, 2026','Caption')
    cache5=runs['CacheMuon g=5']
    paired=[r['steady_ms_per_step']/c['steady_ms_per_step'] for r,c in zip(ref,cache5)]
    savings=[100*d['orth_flop_savings_vs_gram'] for d in cache5]
    arithmetic=(f'{stats(savings,1)}% analytical orthogonalization-FLOP savings'
                if st.mean(savings)>=0 else
                f'{stats([-s for s in savings],1)}% more analytical orthogonalization FLOPs')
    p('This report presents an executable naive CacheMuon reimplementation, numerical checks, repeated CUDA microbenchmarks and 15 short GPT-2 Small training trials on the available native GPU. '
      f'For threshold g=5, the local training trials have a paired GramMuon/cache wall-time ratio of {stats(paired)}x and '
      f'{arithmetic}. '
      'The measurements concern early training on Tiny Shakespeare. A BF16 stability issue prevents claiming numerical reproduction of the paper; resolving it, full OpenWebText pretraining and fused/device-side execution remain work for the final project.')
    h('1. Introduction and motivation')
    p('The project asks when reducing the arithmetic of a matrix optimizer actually reduces training time. Muon transforms momentum matrices into approximate polar directions using Newton-Schulz iterations [1]. Those iterations perform several dense matrix multiplications for every attention and MLP weight at every update. At small training batches, repeated orthogonalization and launch overhead can occupy a substantial share of an iteration.')
    p('Our problem is to reduce this repeated work while retaining useful descent directions. CacheMuon is the closest starting point: it reuses a previously constructed left transform and checks whether the current candidate is sufficiently orthogonal [2]. A high-level implementation must read the residual decision on the host before choosing the next GPU work. Our systems question is whether arithmetic savings survive that control dependency.')
    p('The completed mid-term contributions are an independently implemented baseline, auditable numerical validation, shape- and precision-specific timing data, and matched early-training comparisons. The expected final contribution is a measured implementation that reduces probe/control overhead while preserving the residual-gated behavior, accompanied by a longer quality-efficiency evaluation. No fused kernel or synchronization-free optimizer is claimed here.')
    h('2. Related work and background')
    p('Standard Muon [1] is the direct baseline: it recomputes a fixed five-step polynomial on the current momentum. Gram Newton-Schulz [3] instead evolves the smaller square Gram matrix and uses restarts for stability. That reformulation changes work within a solve; it does not reuse a transform across optimization steps. We include GramMuon as the matched fresh-solver control.')
    p('PolarExpress [4] changes the polynomial coefficients while still computing a fresh direction each step. Its coefficient schedule is represented by the PolarExpMuon arm. CacheMuon [2] adds temporal reuse to a fresh Gram solve. Our implementation follows its published algorithms rather than introducing a new reuse rule; the research contribution sought next is execution efficiency. Comparing CacheMuon primarily with GramMuon keeps the fresh solver and coefficients matched, while the other two arms supply broader context.')

    page();h('3. Methodology')
    h('Research questions',2)
    p('RQ1: Does the reimplementation preserve the fresh solver and its cumulative transform? RQ2: At which matrix shapes, precisions and hit rates do cache savings improve wall time? RQ3: How much of the cost is associated with host-visible residual decisions? RQ4: Does reuse change early heldout loss under a matched training budget? RQ1 is addressed numerically, RQ2 by microbenchmarks and training, RQ3 by a controlled probe comparison, and RQ4 by three-seed pilots.')
    h('Naive implementation',2)
    p('All arms maintain EMA momentum M_t = 0.95 M_(t-1) + 0.05 G_t. Tall matrices are transposed so that the working matrix has n <= m. We normalize X = M / (||M||_F + 1e-7). The standard and PolarExpress arms run five direct polynomial iterations. GramMuon uses the paper-specific coefficient sequence, with a restart before one-based iteration 2. The original Gram source discusses a different restart convention; this implementation deliberately follows CacheMuon Appendix A/B.5 [2].')
    p('For FreshGNS, local factors are accumulated across restart segments into Q_total, so its product with the original normalized input reconstructs the fresh direction. Each hidden weight has its own cache. On later calls, the candidate is C = Q_cache X and the gate is r = ||C C^T - I||_F / sqrt(n). If r <= g, C is used; otherwise the fresh solve replaces both the candidate and cache. The Python condition uses residual.item(), intentionally retaining the host-device synchronization of a naive implementation.')
    p('Five published Gram/CacheMuon coefficient triplets are used, with K=5 and S={2}. The code includes all digits from Appendix B.5. No Nesterov term or aspect-ratio update scaling is added to the paper-style EMA update. All arms use the same optimizer settings. Forward/backward uses BF16 autocast, while master parameters and momentum remain FP32; primary orthogonalization and caches use BF16. FP32 orthogonalization provides a reference precision. TF32 is disabled.')
    accounting=['The analytical cost model counts scalar arithmetic in the orthogonalization routines [2], including normalization, residual probes, cumulative-transform work and cache initialization. With F_fresh the GramMuon cost, D_probe the probe cost and D_cache the extra refresh-transform cost, an initialized hit costs F_norm + D_probe; a miss costs F_fresh + D_probe + D_cache. A miss therefore cannot be treated as a free fallback. Total counts use the actual per-weight hit/miss decisions.',
      'These counts exclude training forward/backward, parameter/momentum updates, dtype conversion, launch latency and memory traffic. They are not hardware FLOP-counter measurements. The empirical break-even condition is measured independently: a lower arithmetic count does not imply a lower iteration time. The residual is a practical gate, not a certificate that the cached direction equals the exact polar factor.']
    h('Correctness checks',2)
    maxerr=max(c['gram_vs_standard_relative_error'] for c in v['cases'])
    p(f'CUDA double-precision tests cover square, wide and tall matrices. The maximum relative difference between the Gram solver and a direct solver using the same coefficients is {maxerr:.2e}; the reconstructed cached transform also agrees to numerical precision. A four-step forced-refresh optimizer matches GramMuon bit for bit, including momentum and decay. Zero input remains finite. For a 768x3072 FP32 input, transform reconstruction error is {v["full_size_fp32_cache_transform_relative_error"]:.2e}. These checks validate the equations and orientation logic; they do not establish long-run BF16 training equivalence.')
    p('A separate BF16 forced-refresh trajectory check also passes bit for bit. '
      f'On four full-size random matrices, BF16 transform-reconstruction relative errors range from {min(r["bf16_transform_reconstruction_relative_error"] for r in precision["cases"]):.3g} to '
      f'{max(r["bf16_transform_reconstruction_relative_error"] for r in precision["cases"]):.3g}. '
      'These post-timing diagnostics are stored separately and are not training-gradient statistics.')
    sq=precision['cases'][0]
    p(f'Precision caveat: on the square random test, literal-pseudocode BF16 FreshGNS differs from its FP32 result by {sq["fresh_bf16_vs_fp32_relative_error"]:.3f} relative norm. '
      f'A diagnostic restart before iteration 3 (after two updates, as in the Gram source [3]) reduces that error to {sq["restart_before_3_bf16_vs_fp32_relative_error"]:.3f}; '
      f'direct BF16 NS gives {sq["direct_ns_bf16_vs_fp32_relative_error"]:.3f}. '
      'Both Gram variants remain distant from FP32 on this square test. The training results characterize the literal published pseudocode, not a numerically verified reproduction of the authors\' BF16 implementation. Resolving restart semantics and stability is the first remaining task.')
    pilot=json.loads((R/'pilot_cache_g5.json').read_text())
    pilot_ref=json.loads((R/'pilot_gram.json').read_text())
    p(f'A supplemental 20-step FP32-orthogonalization pilot verifies training with the reference precision: CacheMuon g=5 accepts {pilot["hits"]}/{pilot["probes"]} probes and reaches '
      f'{pilot["evals"][-1]["val_loss"]:.4f} heldout NLL, versus {pilot_ref["evals"][-1]["val_loss"]:.4f} for matched GramMuon. '
      'These single-seed pilots are excluded from the primary BF16 table and do not establish convergence equivalence.')

    page();h('4. Experiments: timing the orthogonalization')
    p('The local host has an NVIDIA GeForce RTX 4070 Laptop GPU with 8188 MiB reported memory and an Intel Core i9-13900H CPU. Experiments use Windows 11, Python 3.13.7, PyTorch 2.7.1+cu118 and CUDA runtime 11.8. The installed driver reports version 610.60. All matrix and training computations execute on native CUDA, and experiment arms run sequentially to avoid competing for the GPU.')
    p('For each precision and shape, we generate the same synthetic AR(1) matrix stream with correlation 0.995. Five trials each contain five warmup calls and twenty timed calls. Method order is randomized within each trial. Timing uses perf_counter with CUDA synchronization at the boundaries; CUDA event intervals are also retained. The table reports median wall milliseconds per call. Forced hits and forced misses bound path costs; they are not training hit rates.')
    headers=['Shape','Standard','PolarExp','Gram','Forced hit','Forced miss']
    rows=[]
    for s in shapes:
        rows.append([s]+[f'{bm[(s,m)]["median_wall_ms"]:.3f}' for m in ['standard','polar','gram','cache_hit','cache_miss']])
    table(headers,rows,[86,80,80,80,88,90])
    p('Table 1. BF16 orthogonalization, median wall milliseconds/call across five trials. Raw CSV files retain every trial, CUDA interval and observed cache hit count.','Caption')
    picture('microbench.png','Figure 1. Precision and shape affect path cost. Bars are five-trial wall-time medians; whiskers show trial minimum/maximum. Forced-path arms do not establish accuracy.',2.35)
    square2=bm[('768x768','cache_g2')]['hit_rate']*100
    p(f'The BF16 square stream accepts {square2:.0f}% of g=2 probes; rectangular streams accept '+
      ', '.join(f'{100*bm[(s,"cache_g2")]["hit_rate"]:.0f}%' for s in shapes[1:])+'. '
      'This is evidence that neither temporal correlation nor a cheap hit path guarantees realized savings for every weight. The square-matrix behavior also warrants precision and residual-distribution diagnostics before larger runs.')
    gate=[bm[(s,'probe_host')]['median_wall_ms']-bm[(s,'probe_device')]['median_wall_ms'] for s in shapes]
    p(f'The controlled probe-only comparison adds an immediate scalar read after exactly the same candidate/residual work. Median host-minus-device differences range from {min(gate):.3f} to {max(gate):.3f} ms/call in BF16. The small/mixed differences do not demonstrate that synchronization dominates total optimizer time. This experiment measures queueing and scalar-read effects together; a profiler is still required to attribute kernel execution, launch gaps and transfers separately.')

    page();h('5. Experiments: GPT-2 Small training')
    p('The model is the unchanged nanoGPT implementation [5], configured with 12 blocks, 12 attention heads, width 768, vocabulary 50257 and a 1024-position table, with biases/dropout disabled. It contains 124,337,664 parameters. All 48 attention/MLP weight matrices use the selected Muon-family method; tied token embedding/output weights, position embeddings and norms use auxiliary AdamW. Training starts from random initialization, with no pretrained checkpoint.')
    p('The local pilot uses Tiny Shakespeare [6], split 90/10 by character position before GPT-2 BPE tokenization: 301,966 training tokens and 36,059 heldout tokens. Every arm receives 100 steps of two length-128 sequences, or 25,600 processed training tokens. Three seeds (17,29,43) share matched initialization and batch indices across methods. Validation uses the same eight fixed minibatches (2048 predictions) at steps 0,50,100. These losses are in nats/token and are not OpenWebText results.')
    p('Muon-family learning rate is 0.001 with momentum 0.95 and decay 0.0001. Auxiliary fused AdamW uses learning rate 0.002, betas (0.9,0.999) and decay 0.0001. Rates stay constant over this short pilot. Timed ten-step blocks include batching, forward/backward, gradient reset, both optimizers, host decisions and instrumentation. Initialization, tokenization and validation are excluded. Steady wall summaries omit the first ten steps. CUDA optimizer intervals include AdamW and any idle gaps between recorded events.')
    rows=[]
    for _,_,name in ARMS:
        rr=runs[name]
        rows.append([name,stats([d['steady_ms_per_step'] for d in rr],1),
            stats([d['steady_optimizer_ms'] for d in rr],1),
            stats([d['evals'][-1]['val_loss'] for d in rr],3),
            stats([100*d['hit_rate'] for d in rr],1) if name.startswith('Cache') else '-',
            stats([100*d['orth_flop_savings_vs_gram'] for d in rr],1)])
    table(['Method','Wall ms/step','Opt. interval ms','Final val NLL','Probe hit %','Orth. saved %'],rows,
          [99,83,82,85,73,82])
    p('Table 2. Mean +/- sample SD across three seeds. Wall time averages steps 11-100; each per-run optimizer figure is the median CUDA interval over those steps. FLOP savings include all 100 steps and cache initialization, relative to matched GramMuon. Negative savings indicate more arithmetic.','Caption')
    p(f'The mean initial heldout loss is {st.mean(d["evals"][0]["val_loss"] for d in ref):.3f}. '
      f'Peak allocated CUDA memory across the BF16 trials ranges from {min(d["peak_allocated_gib"] for rr in runs.values() for d in rr):.2f} to '
      f'{max(d["peak_allocated_gib"] for rr in runs.values() for d in rr):.2f} GiB. '
      f'The 15 timed training windows total {sum(d["total_training_wall_seconds"] for rr in runs.values() for d in rr)/60:.1f} minutes, excluding initialization, validation and microbenchmarks. '
      'Raw per-step measurements and full run configurations are included with this report.')
    if all(d['hits']==0 for name,rr in runs.items() if name.startswith('Cache') for d in rr):
        p('Both cache thresholds reject every training probe in all three seeds. Their validation curves coincide with GramMuon because every candidate is replaced by the same fresh solve. For this short pilot, cache reuse yields no arithmetic savings. Any apparent wall-time advantage cannot be credited to temporal reuse; the same-path timing variation requires further controlled repetition and profiling.')
    else:
        for name in ['CacheMuon g=2','CacheMuon g=5']:
            rr=runs[name]
            hits=sum(d['hits'] for d in rr);probes=sum(d['probes'] for d in rr)
            p(f'{name} accepts {hits:,} of {probes:,} pooled probes ({100*hits/probes:.3f}%). '
              'This early-training regime provides too little reuse to amortize the naive probe and refresh work.')

    page();h('6. Interpretation and limitations')
    picture('validation.png','Figure 2. Mean heldout NLL with +/- one sample SD across three seeds. Only three evaluation points were collected; these curves describe early training.',2.2)
    for name in ['CacheMuon g=2','CacheMuon g=5']:
        rr=runs[name]
        ratios=[a['steady_ms_per_step']/b['steady_ms_per_step'] for a,b in zip(ref,rr)]
        delta=[b['evals'][-1]['val_loss']-a['evals'][-1]['val_loss'] for a,b in zip(ref,rr)]
        p(f'{name}: the paired GramMuon/cache wall-time ratio is {stats(ratios)}x; values above one mean faster cache training. '
          f'The paired final-loss difference (cache minus GramMuon) is {stats(delta,3)} nats/token. '
          f'The probe hit rate is {stats([100*d["hit_rate"] for d in rr],1)}%. '
          'These paired comparisons control initialization and examples, but three short runs do not establish a convergence or non-inferiority result.')
    worst=max(zip(ref,cache5),key=lambda pair:pair[1]['evals'][-1]['val_loss']-pair[0]['evals'][-1]['val_loss'])
    if worst[1]['evals'][-1]['val_loss']-worst[0]['evals'][-1]['val_loss']>.1:
        p(f'In seed {worst[1]["args"]["seed"]}, g=5 accepts {worst[1]["hits"]} probes and ends at '
          f'{worst[1]["evals"][-1]["val_loss"]:.4f} NLL versus {worst[0]["evals"][-1]["val_loss"]:.4f} for GramMuon. '
          'This paired pilot is a warning against treating the residual gate as an accuracy guarantee; per-layer residual and direction-agreement diagnostics are needed.')
    p('RQ1 passes the numerical checks. RQ2 is measured for this local pilot. RQ3 remains partial: scalar-read timings do not attribute all optimizer overhead to synchronization. RQ4 establishes early heldout behavior only. Full profiling, device-gated execution and longer quality comparisons are still required.')
    h('Limits of the current evidence',2)
    p('The pilot substitutes Tiny Shakespeare and short windows for OpenWebText. Each run processes only 25,600 tokens, below one pass through this small split; tiny batches amplify optimizer overhead. Laptop power/clock behavior and WDDM scheduling differ from the proposed V100 and the paper\'s A100 setup. Full-budget quality reproduction, context-1024 throughput, time-to-target-loss, fusion and asynchronous refresh remain untested. Microbenchmark hit rates are synthetic, and training SD reflects three seeds rather than independent timing reruns of a converged checkpoint.')
    p('Training arm order is rotated, not fully counterbalanced, and GPU clocks are not locked. Thresholds with identical decisions execute identical arithmetic; their timing differences reflect execution variability. Randomized repeated microbenchmarks provide stronger evidence for path costs.')
    page();h('7. Remaining work and timeline')
    table(['Dates (2026)','Deliverable and acceptance criterion','Lead'],[
        ['Nov 1-7','Resolve restart-index/BF16 stability first; then profile launches and scalar reads, per-layer residuals, cache age and cosine agreement.','Aiden: baselines; Daniel: profiling'],
        ['Nov 8-14','Fuse normalization/candidate/residual work; compare matched outputs, cache decisions, launches and elapsed time.','Daniel; Aiden validates'],
        ['Nov 15-21','Prototype device-side conditional refresh or amortized gate handling. Verify which design preserves the exact gate; quantify any approximation.','Daniel; joint review'],
        ['Nov 22-28','Run longer GPT-2 Small/OpenWebText comparisons with larger batch/context, matched hyperparameters and multiple seeds. Track loss vs tokens, time and FLOPs.','Aiden; Daniel supports'],
        ['Nov 29-Dec 5','Repeat timing and precision ablations, analyze time-to-target-loss and memory, document failures and uncertainty.','Both'],
        ['Dec 6-10','Finalize reproducible artifacts, report and presentation; retain December 10 as the final deadline from the proposal.','Both'],
    ],[73,343,88])
    p('The proposal estimated 50-100 GPU-hours for the broader study; that remains a planning estimate, not compute already consumed. Longer runs should proceed after profiling and numerical diagnostics identify a stable, worthwhile configuration. A failed optimization is still a useful result if its cost and accuracy tradeoff are measured.')

    h('Reproduction and audit trail',2)
    p('The accompanying cachemuon_project folder contains optimizers.py, validate.py, benchmark.py, train.py, the unchanged nanoGPT model and license, public text/tokenizer data, requirements, results, figures and this report builder. From that directory, run python -u run_suite.py and then python make_report.py. README.md defines all timing and counting boundaries. The manifest contains SHA-256 hashes and download URLs; no training checkpoints are included. Supplemental FP32 training results are excluded from the primary comparison.')
    h('References',2)
    references=[
        ('1','Jordan, K., et al. (2024). Muon: An optimizer for hidden layers in neural networks.','https://kellerjordan.github.io/posts/muon/'),
        ('2','Dev, B., Bohara, S., Takac, M., and Horvath, S. (2026). CacheMuon: Using Temporal Preconditioning To Approximate Polar Factor. arXiv:2606.16371v1.','https://arxiv.org/html/2606.16371v1'),
        ('3','Zhang, J., Amsel, N., Chen, B., and Dao, T. (2026). Gram Newton-Schulz. Dao AI Lab.','https://dao-lab.ai/blog/2026/gram-newton-schulz/'),
        ('4','Amsel, N., Persson, D., Musco, C., and Gower, R. M. (2026). The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm. ICLR.','https://proceedings.iclr.cc/paper_files/paper/2026/hash/df88b275bef31ac96c85f0c4013734fc-Abstract-Conference.html'),
        ('5','Karpathy, A. nanoGPT: GPT model implementation. Source snapshot SHA-256 7c01703240dbec5d554527dc666e35b3df8391d0b117fddc07afcf325a21d11c.','https://github.com/karpathy/nanoGPT/blob/master/model.py'),
        ('6','Karpathy, A. char-rnn Tiny Shakespeare corpus. Text snapshot SHA-256 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed.','https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare'),
    ]
    for number,title,url in references:
        story.append(Paragraph(f'[{number}] {escape(title)} <link href="{url}" color="#176b93">Source</link>',styles['Caption']))
        md.append(f'[{number}] {title} [Source]({url})\n')
    page();h('Appendix: individual training runs')
    rows=[]
    for _,_,name in ARMS:
        for d in runs[name]:
            rows.append([name,d['args']['seed'],f'{d["steady_ms_per_step"]:.2f}',
                f'{d["evals"][-1]["val_loss"]:.4f}',f'{100*d["hit_rate"]:.1f}' if name.startswith('Cache') else '-',
                f'{100*d["orth_flop_savings_vs_gram"]:.1f}'])
    table(['Method','Seed','Wall ms/step','Final val NLL','Probe hit %','Orth. saved %'],rows,
          [125,39,85,85,85,85])
    p('Table A1. Individual native-CUDA BF16 runs used in Table 2. Raw files include training loss, phase intervals, cumulative probe counts and analytical orthogonalization FLOPs at every step.','Caption')
    h('FLOP accounting and interpretation',2)
    for text in accounting: p(text)
    pdf=OUT/'cachemuon_midterm_report.pdf'
    def decorate(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#c4d0d8'))
        canvas.line(54,40,558,40)
        canvas.setFont('Helvetica',8)
        canvas.setFillColor(colors.HexColor('#5a6c7c'))
        canvas.drawString(54,27,'CACHEMUON | MID-TERM REPORT | OCTOBER 31, 2026')
        canvas.drawRightString(558,27,str(doc.page))
    SimpleDocTemplate(str(pdf),pagesize=(612,792),rightMargin=54,leftMargin=54,
                      topMargin=45,bottomMargin=52,title='CacheMuon: Mid-term Report',
                      author='Aiden Zhang and Daniel Liang').build(story,onFirstPage=decorate,onLaterPages=decorate)
    (OUT/'cachemuon_midterm_report.md').write_text('\n'.join(md),encoding='utf-8')
    summary={name:dict(wall_ms_mean=st.mean(d['steady_ms_per_step'] for d in rr),
                       wall_ms_sd=st.stdev(d['steady_ms_per_step'] for d in rr),
                       validation_loss_mean=st.mean(d['evals'][-1]['val_loss'] for d in rr),
                       hit_rate_mean=st.mean(d['hit_rate'] for d in rr),
                       orth_flop_savings_mean=st.mean(d['orth_flop_savings_vs_gram'] for d in rr))
             for name,rr in runs.items()}
    (R/'training_aggregate.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    print('Created',pdf)

if __name__=='__main__':main()
