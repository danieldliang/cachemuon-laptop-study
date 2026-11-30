"""Gate-synchronization-free ablation: compute both branches, select on device.

This preserves the gate but deliberately sacrifices refresh arithmetic savings.
It is an experiment, not the selected long-run optimization.
"""
import csv,json,random,statistics,time
from pathlib import Path
import torch
from stable_optim import StudyMuon,fresh,residual
from optimizers import costs

class SpeculativeMuon(StudyMuon):
    def __init__(self,params,**kwargs):
        super().__init__(params,**kwargs)
        self.device_hits=torch.zeros((),device='cuda',dtype=torch.int64)
    def counters(self):
        # Diagnostics are read only AFTER the measured optimizer interval.
        self.hits=int(self.device_hits.item())
        return super().counters()
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:continue
                x=self._input(p,group);state=self.state[p]
                if 'cache' in state:
                    candidate=state['cache']@x
                    error=residual(candidate)
                    accept=(error<=self.gamma)&torch.isfinite(error)
                    solved,q=fresh(x,True)
                    out=torch.where(accept,candidate,solved)
                    state['cache']=torch.where(accept,state['cache'],q)
                    self.device_hits.add_(accept.to(torch.int64));self.probes+=1
                    self.flops+=costs(p.shape)['miss']
                else:
                    out,state['cache']=fresh(x,True);self.flops+=costs(p.shape)['fresh']
                p.mul_(1-group['lr']*group['weight_decay']);self._update(p,out,group);self.calls+=1

@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    for gamma in [-1.,5.,1e6]:
        torch.manual_seed(51)
        a=[torch.nn.Parameter(torch.randn(64,128,device='cuda')) for _ in range(2)]
        b=[torch.nn.Parameter(p.clone()) for p in a]
        reference=StudyMuon(a,'cache',gamma=gamma,precision='fp32')
        device=SpeculativeMuon(b,method='cache',gamma=gamma,precision='fp32')
        for _ in range(4):
            for p,q in zip(a,b):
                grad=torch.randn_like(p);p.grad=grad;q.grad=grad.clone()
            reference.step();device.step()
            assert reference.hits==device.counters()['hits']
            assert all(torch.allclose(p,q,atol=2e-5,rtol=2e-5) for p,q in zip(a,b))
    rows=[];random.seed(32)
    for gamma in [-1.,5.]:
        for trial in range(5):
            order=['naive','speculative'];random.shuffle(order)
            for name in order:
                torch.manual_seed(817)
                shapes=[(768,768),(2304,768),(3072,768),(768,3072)]*3
                params=[torch.nn.Parameter(torch.randn(s,device='cuda')*.02) for s in shapes]
                for p in params:p.grad=torch.randn_like(p)*.001
                cls=StudyMuon if name=='naive' else SpeculativeMuon
                opt=cls(params,method='cache',gamma=gamma)
                for _ in range(3):opt.step()
                before=opt.counters();torch.cuda.synchronize();start=time.perf_counter()
                for _ in range(10):opt.step()
                torch.cuda.synchronize();ms=1000*(time.perf_counter()-start)/10
                counts=opt.counters()
                row=dict(mode=name,gamma=gamma,trial=trial,wall_ms=ms,
                    hits=counts['hits']-before['hits'],probes=counts['probes']-before['probes'],
                    host_gate_waits=counts['host_gate_waits']-before['host_gate_waits'])
                rows.append(row);print(row,flush=True)
                del opt,params;torch.cuda.empty_cache()
    summary=[]
    for gamma in [-1.,5.]:
        for mode in ['naive','speculative']:
            rr=[r for r in rows if r['mode']==mode and r['gamma']==gamma]
            summary.append(dict(mode=mode,gamma=gamma,median_ms=statistics.median(r['wall_ms'] for r in rr),
                min_ms=min(r['wall_ms'] for r in rr),max_ms=max(r['wall_ms'] for r in rr),
                host_gate_waits=sum(r['host_gate_waits'] for r in rr)))
    with Path('results/speculative_ablation.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    Path('results/speculative_ablation.json').write_text(json.dumps(dict(
        correctness_passed=True,host_gate_waits_eliminated=True,always_computes_fresh_branch=True,
        rows=summary,selected_for_full_training=False,
        interpretation='Removes gate wait by speculative arithmetic; does not implement a work-skipping conditional CUDA graph.'),indent=2))

if __name__=='__main__':main()
