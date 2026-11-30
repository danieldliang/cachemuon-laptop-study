import json
from pathlib import Path
import torch
from stable_optim import StudyMuon,fresh,normalized,work_dtype
from optimizers import standard_ns,GRAM_COEFFS

@torch.no_grad()
def main():
    torch.manual_seed(49);torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for shape in [(768,768),(2304,768),(3072,768),(768,3072)]:
        m=torch.randn(shape,device='cuda')
        x=normalized(m,work_dtype(shape,'mixed'))
        out,q=fresh(x,True)
        if shape[0]>shape[1]:out=out.T
        reference=standard_ns(m,GRAM_COEFFS)
        err=float((out.float()-reference).norm()/reference.norm())
        assert err<.05,(shape,err)
        rows.append(dict(shape=shape,precision=str(x.dtype),relative_error=err))
    # Compare naive and fused async paths across all-hit and all-miss trajectories.
    for gamma in [-1.,1e6,5.]:
        shapes=[(64,64),(64,128),(128,64)]*2
        a=[torch.nn.Parameter(torch.randn(s,device='cuda')) for s in shapes]
        b=[torch.nn.Parameter(p.clone()) for p in a]
        naive=StudyMuon(a,'cache',gamma=gamma,precision='fp32')
        optimized=StudyMuon(b,'cache',gamma=gamma,precision='fp32',backend='async')
        for step in range(5):
            for p,q in zip(a,b):
                grad=torch.randn_like(p);p.grad=grad;q.grad=grad.clone()
            naive.step();optimized.begin()
            # Exercise overlap with independent GPU work.
            independent=torch.arange(1024,device='cuda').square()
            optimized.finish()
            assert naive.hits==optimized.hits
            for p,q in zip(a,b):assert torch.allclose(p,q,atol=2e-5,rtol=2e-5)
        rows.append(dict(gamma=gamma,updates_close=True,hits_equal=True,
                         naive_waits=naive.host_gate_waits,async_waits=optimized.host_gate_waits))
    payload=dict(passed=True,precision='FP32 square Gram, fused BF16 rectangular Gram',cases=rows)
    Path('results/study_optimizer_validation.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))

if __name__=='__main__':main()
