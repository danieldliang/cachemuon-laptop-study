"""Repeated optimizer timing and profiler evidence for sync/fusion ablations."""
import csv,json,random,statistics,time,traceback
from pathlib import Path
import torch
from stable_optim import StudyMuon
from native_probe import get_probe

@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    get_probe()
    shapes=[(768,768),(2304,768),(3072,768),(768,3072)]*3
    modes=[('naive','naive',False),('async_eager','async',False),('async_native','async',True)]
    rows=[];random.seed(73)
    for gamma in [-1.,5.]:
        for trial in range(5):
            order=modes.copy();random.shuffle(order)
            for name,backend,native in order:
                torch.manual_seed(817)
                params=[torch.nn.Parameter(torch.randn(s,device='cuda')*.02) for s in shapes]
                for p in params:p.grad=torch.randn_like(p)*.001
                opt=StudyMuon(params,'cache',gamma=gamma,backend=backend,native=native)
                for _ in range(3):opt.step()
                before=opt.counters();torch.cuda.synchronize();begin=time.perf_counter()
                for _ in range(10):opt.step()
                torch.cuda.synchronize();elapsed=(time.perf_counter()-begin)*1000/10
                row=dict(mode=name,gamma=gamma,trial=trial,wall_ms=elapsed,
                    host_gate_waits=opt.host_gate_waits-before['host_gate_waits'],
                    hits=opt.hits-before['hits'],probes=opt.probes-before['probes'],
                    native_probe=opt.native is not None)
                rows.append(row);print(row,flush=True)
                del opt,params;torch.cuda.empty_cache()
    with Path('results/systems_benchmark.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary=[]
    for gamma in [-1.,5.]:
        for mode,_,_ in modes:
            rr=[r for r in rows if r['gamma']==gamma and r['mode']==mode]
            summary.append(dict(mode=mode,gamma=gamma,median_ms=statistics.median(r['wall_ms'] for r in rr),
                min_ms=min(r['wall_ms'] for r in rr),max_ms=max(r['wall_ms'] for r in rr),
                measured_probes=sum(r['probes'] for r in rr),measured_hits=sum(r['hits'] for r in rr),
                host_gate_waits=sum(r['host_gate_waits'] for r in rr)))
    Path('results/systems_benchmark.json').write_text(json.dumps(dict(rows=summary,
        protocol='12 GPT-2-shape matrices, frozen gradients, 3 warmup +10 measured steps, 5 randomized trials',
        precision='FP32 square / fused BF16 rectangular',device=torch.cuda.get_device_name()),indent=2))
    # Retain an actual activity trace; record failures explicitly rather than claiming a profile.
    params=[torch.nn.Parameter(torch.randn(768,768,device='cuda')) for _ in range(2)]
    for p in params:p.grad=torch.randn_like(p)
    opt=StudyMuon(params,'cache',gamma=5.,backend='async');opt.step()
    profiler=dict(gpu_trace=False)
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                   torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as prof:
            for _ in range(3):
                with torch.profiler.record_function('cachemuon_async_step'):opt.step()
                prof.step()
            torch.cuda.synchronize()
        prof.export_chrome_trace('results/async_cuda_trace.json')
        Path('results/async_profile_table.txt').write_text(prof.key_averages().table(
            sort_by='self_cuda_time_total',row_limit=40))
        cuda_events=sum('CUDA' in str(event.device_type) for event in prof.events())
        profiler=dict(gpu_trace=cuda_events>0,path='results/async_cuda_trace.json',
                      events=len(prof.events()),cuda_activity_events=cuda_events,
                      native_probe=opt.native is not None,
                      limitation=None if cuda_events else 'CUPTI initialization failed on this driver/runtime; trace contains CPU activity only')
    except Exception as exc:
        profiler=dict(gpu_trace=False,error=str(exc),traceback=traceback.format_exc())
    Path('results/profiler_status.json').write_text(json.dumps(profiler,indent=2))

if __name__=='__main__':main()
