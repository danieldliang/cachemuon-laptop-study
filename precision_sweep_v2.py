"""Diagnose scalar-rounding vs fused addmm, before selecting long-run arithmetic."""
import json
from pathlib import Path
import torch
from optimizers import GRAM_COEFFS, normalize, standard_ns

def solve(m, restart, fused):
    x,tr=normalize(m)
    r=x@x.T
    q=torch.eye(x.shape[0],device=x.device,dtype=x.dtype)
    total=None
    for k,(a,b,c) in enumerate(GRAM_COEFFS,1):
        if k in restart:
            x=q@x
            total=q if total is None else q@total
            r=x@x.T;q=torch.eye(x.shape[0],device=x.device,dtype=x.dtype)
        if fused:
            z=torch.addmm(r,r,r,beta=b,alpha=c)
            q=torch.addmm(q,q,z,beta=a)
            if k<5 and k+1 not in restart:
                rz=torch.addmm(r,r,z,beta=a)
                r=torch.addmm(rz,z,rz,beta=a)
        else:
            z=b*r+c*(r@r);q=q@z+a*q
            if k<5 and k+1 not in restart:
                rz=r@z+a*r;r=z@rz+a*rz
    out=q@x
    total=q if total is None else q@total
    return out.T if tr else out,total

@torch.no_grad()
def main():
    torch.set_num_threads(6);torch.manual_seed(991)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for shape in [(768,768),(768,3072)]:
        m=torch.randn(shape,device='cuda')
        ref=standard_ns(m,GRAM_COEFFS)
        for dtype in [torch.float32,torch.bfloat16,torch.float16]:
            for restart in [(2,),(3,),(2,3,4,5)]:
                for fused in [False,True]:
                    out,q=solve(m.to(dtype),restart,fused)
                    error=((out.float()-ref).norm()/ref.norm()).item()
                    row=dict(shape=shape,dtype=str(dtype),restart=restart,fused_addmm=fused,
                             relative_error=error,finite=bool(torch.isfinite(out).all()))
                    rows.append(row);print(row,flush=True)
    Path('results/precision_sweep_v2.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
