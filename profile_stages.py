"""CUDA-event stage timings available without CUPTI/administrator privileges."""
import json,time
from pathlib import Path
import torch
from native_probe import get_probe
from stable_optim import normalized,fresh,work_dtype

@torch.no_grad()
def main():
    torch.manual_seed(944);torch.backends.cuda.matmul.allow_tf32=False
    native=get_probe();rows=[]
    for shape in [(768,768),(768,2304),(768,3072)]:
        dtype=work_dtype(shape,'mixed')
        m=torch.randn(shape,device='cuda')
        x=normalized(m,dtype);_,q=fresh(x,True)
        xs=torch.stack([x]*12);qs=torch.stack([q]*12)
        for trial in range(5):
            events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
            errors=torch.empty(12,device='cuda');flags=torch.empty(12,device='cuda',dtype=torch.uint8)
            host=torch.empty(12,dtype=torch.uint8,pin_memory=True)
            events[0].record();candidate=qs@xs;events[1].record()
            gram=(candidate@candidate.mT).contiguous();events[2].record()
            partial=native.residual(gram,errors,flags,0,5.);events[3].record()
            host.copy_(flags,non_blocking=True);events[4].record()
            start=time.perf_counter();events[4].synchronize();wait=(time.perf_counter()-start)*1000
            rows.append(dict(shape=shape,matrices=12,trial=trial,
                candidate_interval_ms=events[0].elapsed_time(events[1]),
                gram_interval_ms=events[1].elapsed_time(events[2]),
                fused_residual_interval_ms=events[2].elapsed_time(events[3]),
                d2h_interval_ms=events[3].elapsed_time(events[4]),host_wait_ms=wait))
    payload=dict(method='CUDA events; intervals include launch gaps, not active-kernel-only counters',
        cupti_available=False,nsight_limitation='Windows ReflexStats provider requires administrator privileges',
        rows=rows)
    Path('results/cuda_stage_profile.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))

if __name__=='__main__':main()
