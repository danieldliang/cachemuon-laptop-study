"""Numerical validation independent of the training benchmark."""
import json
from pathlib import Path
import torch
from optimizers import *

def main():
    torch.manual_seed(91)
    torch.backends.cuda.matmul.allow_tf32 = False
    results = []
    for shape in [(8,8), (8,24), (24,8), (16,64)]:
        m = torch.randn(shape, device='cuda', dtype=torch.float64)
        ref = standard_ns(m, GRAM_COEFFS)
        out, q = gram_ns(m, True)
        x, tr = normalize(m)
        reconstructed = q @ x
        if tr: reconstructed = reconstructed.T
        err = float((out-ref).norm()/ref.norm())
        rec = float((out-reconstructed).norm()/out.norm())
        assert err < 1e-6 and rec < 1e-6, (shape, err, rec)
        repeated, q2, hit = cache_ns(m, q, 2.)
        assert hit and q2 is q
        forced, q3, hit = cache_ns(m, q, -1.)
        assert not hit and torch.allclose(forced, out, atol=1e-9)
        zero, _ = gram_ns(torch.zeros_like(m), True)
        assert torch.isfinite(zero).all() and zero.count_nonzero() == 0
        results.append(dict(shape=shape, gram_vs_standard_relative_error=err,
                            cached_transform_relative_error=rec))
    # Compare a 4-step forced-refresh optimizer to GramMuon; includes momentum/decay.
    p1 = torch.nn.Parameter(torch.randn(16,32,device='cuda'))
    p2 = torch.nn.Parameter(p1.detach().clone())
    a, b = MatrixMuon([p1], 'gram'), MatrixMuon([p2], 'cache', gamma=-1.)
    for _ in range(4):
        grad = torch.randn_like(p1)
        p1.grad, p2.grad = grad, grad.clone()
        a.step(); b.step()
    assert torch.equal(p1, p2)
    # Representative full-size FP32 transform consistency (fresh is computed in segments).
    m = torch.randn(768,3072,device='cuda')
    out,q = gram_ns(m, True)
    x,_ = normalize(m)
    fp32_err = float((out-q@x).norm()/out.norm())
    assert torch.isfinite(out).all() and fp32_err < .01
    payload = dict(passed=True, dtype='float64 reference / float32 optimizer',
                   cases=results, forced_refresh_optimizer_bitwise_equal=True,
                   full_size_fp32_cache_transform_relative_error=fp32_err,
                   torch=torch.__version__, gpu=torch.cuda.get_device_name())
    Path('results/validation.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload,indent=2))

if __name__ == '__main__': main()
