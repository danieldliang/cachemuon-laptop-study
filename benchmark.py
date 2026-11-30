"""Randomized repeated CUDA timings at GPT-2 matrix dimensions."""
import argparse, csv, json, math, random, statistics, time
from pathlib import Path
import torch
from optimizers import *

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dtype',choices=['float32','bfloat16'],default='float32')
    args=ap.parse_args()
    suffix='' if args.dtype=='float32' else '_bf16'
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(123)
    random.seed(123)
    shapes=[(768,768),(2304,768),(3072,768),(768,3072)]
    modes=['standard','polar','gram','fresh','cache_hit','cache_miss',
           'cache_g2','cache_g5','probe_device','probe_host']
    rows=[]
    for shape in shapes:
        # Controlled AR(1) stream. Synthetic, not claimed to match training gradients.
        m=torch.randn(shape,device='cuda')
        stream=[]
        for _ in range(25):
            m=.995*m+math.sqrt(1-.995**2)*torch.randn_like(m)
            stream.append(m.to(getattr(torch,args.dtype)))
        for trial in range(5):
            order=modes.copy();random.shuffle(order)
            for mode in order:
                _,q=gram_ns(stream[0],True)
                hits=0
                def call(m):
                    nonlocal q,hits
                    if mode=='standard': return standard_ns(m)
                    if mode=='polar': return standard_ns(m,POLAR_COEFFS)
                    if mode=='gram': return gram_ns(m)[0]
                    if mode=='fresh': return gram_ns(m,True)[0]
                    if mode.startswith('probe_'):
                        x,_=normalize(m)
                        cand=q@x
                        residual=(cand@cand.T-torch.eye(x.shape[0],device='cuda',dtype=x.dtype)).norm()/math.sqrt(x.shape[0])
                        return residual.item() if mode=='probe_host' else residual
                    gamma={'cache_hit':float('inf'),'cache_miss':-1.,'cache_g2':2.,'cache_g5':5.}[mode]
                    out,q,hit=cache_ns(m,q,gamma); hits+=int(hit)
                    return out
                for m in stream[:5]: call(m)
                hits=0
                torch.cuda.synchronize()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                t=time.perf_counter(); start.record()
                for m in stream[5:]: result=call(m)
                end.record();torch.cuda.synchronize()
                elapsed=(time.perf_counter()-t)*1000/20
                rows.append(dict(shape='x'.join(map(str,shape)),mode=mode,trial=trial,
                                 wall_ms=elapsed,cuda_ms=start.elapsed_time(end)/20,
                                 hits=hits,calls=20))
            print(f'benchmark {shape} trial {trial+1}/5 complete',flush=True)
        with Path(f'results/microbench_raw{suffix}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    summary=[]
    for shape in shapes:
        label='x'.join(map(str,shape))
        c=costs(shape)
        for mode in modes:
            rr=[r for r in rows if r['shape']==label and r['mode']==mode]
            ms=[r['wall_ms'] for r in rr]
            summary.append(dict(shape=label,mode=mode,median_wall_ms=statistics.median(ms),
                min_wall_ms=min(ms),max_wall_ms=max(ms),stdev_wall_ms=statistics.stdev(ms),
                median_cuda_ms=statistics.median(r['cuda_ms'] for r in rr),
                hit_rate=sum(r['hits'] for r in rr)/sum(r['calls'] for r in rr),
                theoretical_costs=c))
    Path(f'results/microbench_summary{suffix}.json').write_text(json.dumps(dict(
        device=torch.cuda.get_device_name(),torch=torch.__version__,
        dtype=args.dtype+', TF32 disabled',warmup_calls=5,calls_per_trial=20,trials=5,
        sequence='AR(1), rho=0.995, seed=123',randomized_order=True,rows=summary),indent=2))
    print('microbenchmarks complete',flush=True)

if __name__=='__main__': main()
