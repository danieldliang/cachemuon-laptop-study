"""Post-timing numerical diagnostics for BF16; excluded from measured training."""
import json, math
from pathlib import Path
import torch
from optimizers import *

@torch.no_grad()
def main():
    torch.manual_seed(991)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for shape in [(768,768),(2304,768),(3072,768),(768,3072)]:
        m=torch.randn(shape,device='cuda')
        fp32,_=gram_ns(m)
        mb=m.bfloat16()
        out,q=gram_ns(mb,True)
        x,_=normalize(mb)
        if m.shape[0]>m.shape[1]: oriented=out.T
        else: oriented=out
        cached=q@x
        eye=torch.eye(x.shape[0],device='cuda',dtype=x.dtype)
        residual=float((cached@cached.T-eye).norm()/math.sqrt(x.shape[0]))
        error=float((oriented.float()-cached.float()).norm()/oriented.float().norm())
        fresh_error=float((out.float()-fp32).norm()/fp32.norm())
        direct_bf16=standard_ns(mb,GRAM_COEFFS)
        direct_error=float((direct_bf16.float()-fp32).norm()/fp32.norm())
        alternative,_=gram_from_normalized(x,return_transform=True,restarts=(3,))
        if m.shape[0]>m.shape[1]: alternative=alternative.T
        alternative_error=float((alternative.float()-fp32).norm()/fp32.norm())
        finite=bool(torch.isfinite(out).all() and torch.isfinite(q).all())
        assert finite
        rows.append(dict(shape=shape,fresh_bf16_vs_fp32_relative_error=fresh_error,
                         bf16_transform_reconstruction_relative_error=error,
                         direct_ns_bf16_vs_fp32_relative_error=direct_error,
                         restart_before_3_bf16_vs_fp32_relative_error=alternative_error,
                         bf16_cached_reconstruction_residual=residual,finite=finite))
    # Ensure the entire optimizer has the correct forced-refresh reduction in BF16.
    p=torch.nn.Parameter(torch.randn(32,64,device='cuda'))
    q=torch.nn.Parameter(p.detach().clone())
    a=MatrixMuon([p],'gram',orth_dtype=torch.bfloat16)
    b=MatrixMuon([q],'cache',gamma=-1,orth_dtype=torch.bfloat16)
    for _ in range(4):
        grad=torch.randn_like(p)
        p.grad=grad;q.grad=grad.clone();a.step();b.step()
    equal=torch.equal(p,q)
    assert equal
    payload=dict(seed=991,device=torch.cuda.get_device_name(),
                 forced_refresh_bf16_bitwise_equal=equal,cases=rows,
                 note='Random matrices; diagnostic only, not training-gradient statistics.')
    Path('results/precision_diagnostics.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))

if __name__=='__main__': main()
