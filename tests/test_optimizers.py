"""Check both optimizers against independent versions of the blog and paper algorithms.

Runs on CUDA, MPS or CPU:  python -m tests.test_optimizers
Restart placement does not change the result in exact arithmetic, so those
checks compare BF16 results bit for bit.
"""
import copy, json, math
import torch
import cachemuon.optimizers as opt_module
from cachemuon.optimizers import COEFFS, Muon, costs, gram_ns, normalized, standard_ns
from cachemuon.train_long import (add_times, cache_stats, matrix_columns, percent,
                                  summarize_times, system_info)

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
    return (x / (x.float().norm() + 1e-7)).to(dtype)

def reference_gram(x, resets=(2,)):
    """Blog Algorithm 3, following the released code's ZERO-based reset index."""
    eye = torch.eye(len(x), dtype=x.dtype, device=x.device)
    R, Q, transforms = x @ x.T, None, []
    for i, (a, b, c) in enumerate(COEFFS):
        if i in resets:
            transforms.append(Q)
            x = Q @ x
            R, Q = x @ x.T, None
        Z = torch.addmm(R, R, R, beta=b, alpha=c)
        Q = Z + a * eye if Q is None else torch.addmm(Q, Q, Z, beta=a)
        if i < 4 and i + 1 not in resets:
            RZ = torch.addmm(R, R, Z, beta=a)
            R = torch.addmm(RZ, Z, RZ, beta=a)
    total = Q
    for t in reversed(transforms): total = total @ t
    return Q @ x, total

def reference_square(x):
    for a, b, c in COEFFS:
        A = x @ x.T
        x = torch.addmm(x, torch.addmm(A, A, A, beta=b, alpha=c), x, beta=a)
    return x

def make(shapes, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(s, generator=g).to(DEVICE)) for s in shapes]

def set_grads(params, g):
    for p in params: p.grad = torch.randn(p.shape, generator=g).to(DEVICE)

def solver_checks():
    for ours, paper in zip(COEFFS, PAPER):
        assert all(abs(u - v) < 1e-8 for u, v in zip(ours, paper)), (ours, paper)
    x = prepare(make([(96, 384)])[0].detach(), BF16)
    out, q = gram_ns(x, return_transform=True)
    want, want_q = reference_gram(x)
    assert torch.equal(out, want) and torch.equal(q, want_q)
    assert torch.equal(gram_ns(x)[0], out) and gram_ns(x)[1] is None
    assert not torch.equal(out, reference_gram(x, (1,))[0])     # restart before iteration 2
    assert not torch.equal(out, reference_gram(x, (3,))[0])
    # Exact-arithmetic check: Gram NS equals the direct iteration.
    x = torch.randn(32, 96, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    x = x / x.norm()
    out, q = gram_ns(x, return_transform=True)
    assert torch.allclose(out, reference_square(x), atol=1e-9)
    assert torch.allclose(q @ x, out, atol=1e-9)

@torch.no_grad()
def trajectory(method, gamma=5., steps=6):
    """Compare every update, gate and FLOP count with a separate implementation."""
    params, refs = make(SQUARE + RECT), make(SQUARE + RECT)
    opt = Muon(params, method, gamma=gamma)
    assert opt.dtype == BF16
    seen, saved = [], {n: getattr(opt_module, n) for n in ('standard_ns', 'gram_ns')}
    def spy(name):
        def wrapped(x, *args, **kwargs):
            seen.append((name, x.shape[0] == x.shape[1], x.dtype))
            return saved[name](x, *args, **kwargs)
        return wrapped
    for name in saved: setattr(opt_module, name, spy(name))
    momenta, caches = [torch.zeros_like(p) for p in refs], [None] * len(refs)
    ages = [0] * len(refs)
    g, hits, probes, flops = torch.Generator().manual_seed(21), 0, 0, 0
    try:
        for _ in range(steps):
            set_grads(params, g)
            expected = []
            for i, (p, ref) in enumerate(zip(params, refs)):
                value = age = None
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
                        ages[i] += 1
                        age = ages[i]
                        value = float(((cand @ cand.T).float() - eye).norm() / math.sqrt(len(x)))
                        if value <= gamma:
                            key, out = 'hit', cand
                            hits += 1
                    if out is None: (out, caches[i]), ages[i] = reference_gram(x), 0
                flops += costs(p.shape)[key]
                expected.append((i, key, value, age))
                if p.shape[0] > p.shape[1]: out = out.T
                ref.mul_(1 - LR * WD).add_(out, alpha=-LR)
            opt.step()
            if DEVICE == 'cuda': torch.cuda.synchronize()
            rows = opt.matrix_log()
            assert [(r['matrix'], r['result'], r['residual'], r['cache_age']) for r in rows] == expected
            assert all((r['ms'] > 0) if DEVICE == 'cuda' else (r['ms'] is None) for r in rows)
            for p, ref in zip(params, refs): assert torch.equal(p, ref), (method, p.shape)
    finally:
        for name, f in saved.items(): setattr(opt_module, name, f)
    assert all(d == BF16 and square == (name == 'standard_ns') for name, square, d in seen), seen
    assert (opt.hits, opt.probes, opt.flops) == (hits, probes, flops)
    assert opt.calls == steps * len(params)
    for p, q in zip(params, caches):
        state = opt.state[p]
        assert p.dtype == state['momentum'].dtype == FP32
        assert ('cache' in state) == (q is not None)
        if q is not None: assert state['cache'].dtype == BF16 and torch.equal(state['cache'], q)
    return params, hits, probes

@torch.no_grad()
def resume():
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
    second.restore_counters(first.counters())
    assert all(second.state[p]['cache'].dtype == BF16 for p in b[1:])
    set_grads(a, g)
    for p, q in zip(a, b): q.grad = p.grad.clone()
    first.step()
    second.step()
    assert all(torch.equal(p, q) for p, q in zip(a, b))
    assert first.counters() == second.counters()
    if DEVICE == 'cuda': torch.cuda.synchronize()
    # Ages continue after loading: the transform from step 1 is 3 steps old.
    for opt in (first, second):
        assert [r['cache_age'] for r in opt.matrix_log()] == [None] + [3] * len(RECT)

@torch.no_grad()
def detailed_logs():
    """Nonfinite residuals are labeled misses, and every log is valid JSON."""
    for bad in (math.nan, math.inf):
        params, g = make(RECT[:1]), torch.Generator().manual_seed(9)
        opt, saved = Muon(params, 'cache'), opt_module.residual
        set_grads(params, g)
        opt.step()
        try:
            opt_module.residual = lambda candidate: torch.tensor(bad)
            set_grads(params, g)
            opt.step()
        finally:
            opt_module.residual = saved
        if DEVICE == 'cuda': torch.cuda.synchronize()
        row, = opt.matrix_log()
        assert (row['result'], row['residual'], row['cache_age']) == ('miss', None, 1)
        assert row['residual_status'] == ('nan' if math.isnan(bad) else 'inf')
        assert opt.state[params[0]]['cache_age'] == 0
        json.dumps(matrix_columns([row]), allow_nan=False)
    table = {}
    for result, shape, ms in (('hit', '4x2', 1.), ('hit', '4x2', 3.), ('hit', '2x4', 5.), ('miss', '4x2', 9.)):
        add_times(table, [dict(result=result, shape=shape, ms=ms)])
    times = summarize_times(table)
    assert (times['hit']['count'], times['hit']['total_ms'], times['hit']['mean_ms']) == (3, 9., 3.)
    assert times['hit']['by_shape']['4x2'] == dict(count=2, total_ms=4., mean_ms=2.)
    assert times['miss']['mean_ms'] == 9. and summarize_times({}) == {}
    json.dumps(dict(times=times, system=system_info()), allow_nan=False)

def logged_hit_rates():
    """Per-step and cumulative hit rates, including steps with no cache checks."""
    n = len(RECT)
    for method, expected in (
            ('gram', [(0, 0, None, None)] * 3),
            ('cache', [(0, 0, None, None), (n, n, 1., 1.), (0, n, 0., .5)])):
        params, g = make(SQUARE + RECT), torch.Generator().manual_seed(8)
        opt = Muon(params, method)
        for gamma, want in zip((1e6, 1e6, -1.), expected):   # fresh, all hit, all miss
            opt.gamma = gamma
            set_grads(params, g)
            before = opt.counters()
            opt.step()
            assert tuple(cache_stats(before, opt.counters()).values()) == want, (method, want)
    assert percent(None) == 'n/a' and percent(.5) == '50.0%'

@torch.no_grad()
def full_size():
    """GPT-2 Small shapes against the same polynomial in FP64."""
    rows = []
    for shape in [(768, 768), (2304, 768), (3072, 768), (768, 3072)]:
        m = torch.randn(shape, generator=torch.Generator().manual_seed(49))
        ref = reference_square(normalized(m, torch.float64))
        x = normalized(m.to(DEVICE), BF16)
        out = standard_ns(x) if shape[0] == shape[1] else gram_ns(x)[0]
        err = float((out.float().cpu().double() - ref).norm() / ref.norm())
        assert out.dtype == BF16 and err < .05, (shape, err)
        rows.append(dict(shape=shape, relative_error=round(err, 5)))
    return rows

def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    solver_checks()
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
    resume()
    logged_hit_rates()
    detailed_logs()
    print(json.dumps(dict(passed=True, device=DEVICE, dtype='bfloat16',
                          hits_by_gamma=gates, full_size=full_size()), indent=1))

if __name__ == '__main__': main()
