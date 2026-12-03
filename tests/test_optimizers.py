"""Check both optimizers against independent versions of the blog and paper algorithms.

Runs on CUDA, MPS or CPU:  python -m tests.test_optimizers
Restart placement does not change the result in exact arithmetic, so those
checks compare BF16 results bit for bit.
"""
import copy, json, math
import torch
import cachemuon.optimizers as opt_module
from gram_newton_schulz import POLAR_EXPRESS_COEFFICIENTS as COEFFS
from cachemuon.flops import costs
from cachemuon.optimizers import Muon, last_transform, newton_schulz, normalize

DEVICE = ('cuda' if torch.cuda.is_available() else
          'mps' if torch.backends.mps.is_available() else 'cpu')
SQUARE, RECT = [(64, 64)], [(192, 64), (256, 64), (64, 256)]   # GPT-2 Small shapes / 12
LR, WD, BETA = 1e-3, 1e-4, .95
BF16, FP32 = torch.bfloat16, torch.float32

# CacheMuon paper, Appendix B.5 (GramMuon and CacheMuon).
PAPER = ((7.892582874, -20.383013946, 13.555306149), (3.911484868, -2.546463593, .426898832),
         (3.760657956, -2.512819018, .432364735), (3.160399674, -2.149649519, .399636691),
         (2.191097162, -1.441662010, .328146488))

def prepare(m, dtype):
    x = m.T if m.shape[0] > m.shape[1] else m
    return (x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)).to(dtype)

def reference_gram(x, resets=(2,)):
    """Blog Algorithm 3, following the released code's ZERO-based reset index.

    Like the package, the references use batched operations. This keeps results
    identical bit for bit with its PyTorch version (the kernels start at 256).
    """
    x = x.unsqueeze(0)
    eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    R, Q, transforms = x @ x.mT, None, []
    for i, (a, b, c) in enumerate(COEFFS):
        if i in resets:
            transforms.append(Q)
            x = Q @ x
            R, Q = x @ x.mT, None
        Z = torch.baddbmm(R, R, R, beta=b, alpha=c)
        Q = Z + a * eye if Q is None else torch.baddbmm(Q, Q, Z, beta=a)
        if i < 4 and i + 1 not in resets:
            RZ = torch.baddbmm(R, R, Z, beta=a)
            R = torch.baddbmm(RZ, Z, RZ, beta=a)
    total = Q
    for t in reversed(transforms): total = total @ t
    return (Q @ x)[0], total[0]

def reference_square(x):
    x = x.unsqueeze(0)
    for a, b, c in COEFFS:
        A = x @ x.mT
        x = torch.baddbmm(x, torch.baddbmm(A, A, A, beta=b, alpha=c), x, beta=a)
    return x[0]

def make(shapes, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(s, generator=g).to(DEVICE)) for s in shapes]

def set_grads(params, g):
    for p in params: p.grad = torch.randn(p.shape, generator=g).to(DEVICE)

def solver_checks():
    for ours, paper in zip(COEFFS, PAPER):
        assert all(abs(u - v) < 1e-8 for u, v in zip(ours, paper)), (ours, paper)
    # The package takes unnormalized input and returns its dtype (FP32 here).
    m = make([(96, 384)])[0].detach()
    x = prepare(m, BF16)
    out = newton_schulz(m)
    q = last_transform()
    want, want_q = reference_gram(x)
    assert q.dtype == BF16 and torch.equal(out, want.float()) and torch.equal(q, want_q)
    assert torch.equal(normalize(m), x)
    assert not torch.equal(out, reference_gram(x, (1,))[0].float())     # restart before iteration 2
    assert not torch.equal(out, reference_gram(x, (3,))[0].float())
    # Exact-arithmetic check of the references: Gram NS equals the direct iteration.
    x = torch.randn(32, 96, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    x = x / x.norm()
    out, q = reference_gram(x)
    assert torch.allclose(out, reference_square(x), atol=1e-9)
    assert torch.allclose(q @ x, out, atol=1e-9)
    # GPT-2 Small's full GramMuon run should take 35.52 PFLOPs.
    layer = (costs((768, 768))['standard'] +
             sum(costs(s)['gram'] for s in [(2304, 768), (3072, 768), (768, 3072)]))
    assert round(layer * 12 * 30520 / 1e15, 2) == 35.52

@torch.no_grad()
def trajectory(method, gamma=5., steps=6):
    """Compare every update and cache check with a separate implementation."""
    params, refs = make(SQUARE + RECT), make(SQUARE + RECT)
    opt = Muon(params, method, gamma=gamma)
    momenta, caches = [torch.zeros_like(p) for p in refs], [None] * len(refs)
    g, hits, probes = torch.Generator().manual_seed(21), 0, 0
    for _ in range(steps):
        set_grads(params, g)
        expected = []
        for i, (p, ref) in enumerate(zip(params, refs)):
            value = None
            momenta[i].lerp_(p.grad, 1 - BETA)
            x = prepare(momenta[i], BF16)
            if p.shape[0] == p.shape[1]:
                out, key = reference_square(x), 'standard'
            elif method == 'gram':
                out, key = reference_gram(x)[0], 'gram'
            else:                                   # paper Algorithms A.4/A.5
                key, out = 'fresh', None
                if caches[i] is not None:
                    probes += 1
                    key, cand = 'miss', caches[i] @ x
                    eye = torch.eye(len(x), device=x.device)
                    value = float(((cand @ cand.T).float() - eye).norm() / math.sqrt(len(x)))
                    if value <= gamma:
                        key, out = 'hit', cand
                        hits += 1
                if out is None: out, caches[i] = reference_gram(x)
            expected.append((list(p.shape), key, value))
            if p.shape[0] > p.shape[1]: out = out.T
            ref.mul_(1 - LR * WD).add_(out, alpha=-LR)
        opt.step()
        if DEVICE == 'cuda': torch.cuda.synchronize()
        rows = opt.matrix_log()
        assert [(r['shape'], r['result'], r['residual']) for r in rows] == expected
        assert all((r['ms'] > 0) if DEVICE == 'cuda' else (r['ms'] is None) for r in rows)
        for p, ref in zip(params, refs): assert torch.equal(p, ref), (method, p.shape)
    for p, q in zip(params, caches):
        state = opt.state[p]
        assert p.dtype == state['momentum'].dtype == FP32
        assert ('cache' in state) == (q is not None)
        if q is not None: assert state['cache'].dtype == BF16 and torch.equal(state['cache'], q)
    return params, hits, probes

@torch.no_grad()
def reload():
    """Saving and loading keeps BF16 caches and the next update exact."""
    a = make(SQUARE + RECT)
    first = Muon(a, 'cache', gamma=1e6)
    g = torch.Generator().manual_seed(4)
    for _ in range(3):
        set_grads(a, g)
        first.step()
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    second = Muon(b, 'cache', gamma=1e6)
    second.load_state_dict(copy.deepcopy(first.state_dict()))
    assert all(second.state[p]['cache'].dtype == BF16 for p in b[1:])
    set_grads(a, g)
    for p, q in zip(a, b): q.grad = p.grad.clone()
    first.step()
    second.step()
    assert [entry[1] for entry in second.log] == ['standard'] + ['hit'] * len(RECT)
    assert all(torch.equal(p, q) for p, q in zip(a, b))

@torch.no_grad()
def nonfinite_residuals():
    """NaN and infinite residuals count as misses."""
    for bad in (math.nan, math.inf):
        for async_gate in (True, False):
            params, g = make(RECT[:1]), torch.Generator().manual_seed(9)
            opt, saved = Muon(params, 'cache', async_gate=async_gate), opt_module.residual
            set_grads(params, g)
            opt.step()
            try:
                opt_module.residual = lambda candidate: torch.tensor(bad, device=candidate.device)
                opt.step()
            finally:
                opt_module.residual = saved
            assert opt.log[0][1] == 'miss'

@torch.no_grad()
def sync_matches_async():
    """Without the async gate, the updates, results and residuals are the same."""
    for gamma in (.5, 5., 1e6):
        a, b = make(SQUARE + RECT), make(SQUARE + RECT)
        gated, sync = Muon(a, 'cache', gamma=gamma), Muon(b, 'cache', gamma=gamma, async_gate=False)
        g = torch.Generator().manual_seed(8)
        for _ in range(5):
            set_grads(a, g)
            for p, q in zip(a, b): q.grad = p.grad.clone()
            gated.step()
            sync.step()
            if DEVICE == 'cuda': torch.cuda.synchronize()
            strip = lambda rows: [(r['shape'], r['result'], r['residual']) for r in rows]
            assert strip(sync.matrix_log()) == strip(gated.matrix_log()), gamma
            assert all(torch.equal(p, q) for p, q in zip(a, b)), gamma
    gram_a, gram_b = make(SQUARE + RECT), make(SQUARE + RECT)
    gated, sync = Muon(gram_a, 'gram'), Muon(gram_b, 'gram', async_gate=False)
    set_grads(gram_a, torch.Generator().manual_seed(8))
    for p, q in zip(gram_a, gram_b): q.grad = p.grad.clone()
    gated.step()
    sync.step()
    assert all(torch.equal(p, q) for p, q in zip(gram_a, gram_b))

@torch.no_grad()
def full_size():
    """GPT-2 Small shapes against the same polynomial in FP64."""
    rows = []
    for shape in [(768, 768), (2304, 768), (3072, 768), (768, 3072)]:
        m = torch.randn(shape, generator=torch.Generator().manual_seed(49))
        if shape[0] > shape[1]: m = m.T
        ref = reference_square(prepare(m.double(), torch.float64))
        x = m.to(DEVICE)
        out = newton_schulz(x)
        err = float((out.cpu().double() - ref).norm() / ref.norm())
        assert out.dtype == FP32 and err < .05, (shape, err)
        rows.append(dict(shape=shape, relative_error=round(err, 5)))
        if shape[0] != shape[1]:   # on CUDA, this checks the Q saved from the kernels
            q = last_transform()
            err = float(((q @ normalize(x)).float() - out).norm() / out.norm())
            assert q.dtype == BF16 and err < .1, (shape, err)
            rows[-1]['transform_error'] = round(err, 5)
    return rows

@torch.no_grad()
def compiled_checks():
    """CUDA only: the compiled cache check matches the uncompiled one closely."""
    rows = []
    for n, m in [(768, 2304), (768, 3072)]:
        g = torch.Generator().manual_seed(n + m)
        x = torch.randn(n, m, generator=g).cuda()
        newton_schulz(x)
        q = last_transform()
        drift = x + .3 * torch.randn(n, m, generator=g).cuda()   # momentum that changed
        for mom in (x, drift, drift.T.contiguous().T):            # also a transposed view
            cand, r = opt_module.check(q, mom)
            ccand, cr = opt_module.compiled_check(q, mom)
            cand_err = float((ccand.float() - cand.float()).norm() / cand.float().norm())
            r_err = abs(cr.item() - r.item()) / max(r.item(), 1e-6)
            assert ccand.dtype == cand.dtype and cand_err < 1e-2 and r_err < 1e-2, (n, m, cand_err, r_err)
            rows.append(dict(shape=[n, m], residual=round(r.item(), 4), relative_error=round(r_err, 6)))
    # A few full CacheMuon steps with the compiled check, against the uncompiled one
    a, b = make(SQUARE + RECT), make(SQUARE + RECT)
    first, second = Muon(a, 'cache', gamma=1e6), Muon(b, 'cache', gamma=1e6)
    g = torch.Generator().manual_seed(5)
    for _ in range(4):
        set_grads(a, g)
        for p, q in zip(a, b): q.grad = p.grad.clone()
        opt_module.COMPILE = False
        first.step()
        opt_module.COMPILE = True
        second.step()
    assert [e[1] for e in second.log] == [e[1] for e in first.log]
    assert all(torch.allclose(p, q, rtol=1e-3, atol=1e-5) for p, q in zip(a, b))
    return rows

def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    solver_checks()
    # The bit-for-bit checks below use the uncompiled cache check; compiled_checks covers the other.
    opt_module.COMPILE = False
    gram = trajectory('gram')[0]
    gates = {}
    for gamma in (-1., .5, 5., 1e6):
        params, hits, probes = trajectory('cache', gamma)
        gates[str(gamma)] = f'{hits}/{probes}'
        if gamma == -1.:
            # CacheMuon with no hits is exactly GramMuon.
            assert hits == 0
            assert all(torch.equal(p, q) for p, q in zip(params, gram))
        if gamma == 1e6: assert hits == probes == 5 * len(RECT)
    reload()
    nonfinite_residuals()
    sync_matches_async()
    compiled = compiled_checks() if DEVICE == 'cuda' else 'skipped (CUDA only)'
    opt_module.COMPILE = True
    print(json.dumps(dict(passed=True, device=DEVICE, dtype='bfloat16', hits_by_gamma=gates,
                          full_size=full_size(), compiled_check=compiled), indent=1))

if __name__ == '__main__': main()
