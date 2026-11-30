"""Naive eager CUDA implementations of CacheMuon paper Algorithms A.1--A.5.

Original implementation for this project; no author CacheMuon code is used.
Orthogonalization defaults to FP32; training forward/backward can use BF16 AMP.
"""
import math
import torch

GRAM_COEFFS = (
    (7.892582874, -20.383013946, 13.555306149),
    (3.911484868, -2.546463593, 0.426898832),
    (3.760657956, -2.512819018, 0.432364735),
    (3.160399674, -2.149649519, 0.399636691),
    (2.191097162, -1.441662010, 0.328146488),
)
STANDARD_COEFFS = ((3.4445, -4.7750, 2.0315),) * 5
POLAR_COEFFS = (
    (8.205160414, -22.901934987, 16.460724910),
    (4.066395160, -2.861154087, 0.518399523),
    (3.909594904, -2.823351735, 0.525036977),
    (3.285564017, -2.415301960, 0.485294066),
    (2.277873287, -1.619821765, 0.398480787),
)

def normalize(m, eps=1e-7):
    transposed = m.shape[0] > m.shape[1]
    x = m.T if transposed else m
    return x / (torch.linalg.vector_norm(x) + eps), transposed

def standard_ns(m, coeffs=STANDARD_COEFFS):
    x, tr = normalize(m)
    for a, b, c in coeffs:
        r = x @ x.T
        z = b * r + c * (r @ r)
        x = a * x + z @ x
    return x.T if tr else x

def gram_from_normalized(x, return_transform=False, coeffs=GRAM_COEFFS,
                         restarts=(2,)):
    """Algorithms A.2/A.3; restart indices are ONE-based, before iteration k."""
    eye = torch.eye(x.shape[0], dtype=x.dtype, device=x.device)
    r = x @ x.T
    q = eye
    total = None
    for k, (a, b, c) in enumerate(coeffs, start=1):
        if k in restarts:
            x = q @ x
            if return_transform:
                total = q if total is None else q @ total
            r = x @ x.T
            q = eye
        z = b * r + c * (r @ r)
        q = q @ z + a * q
        if k < len(coeffs) and k + 1 not in restarts:
            rz = r @ z + a * r
            r = z @ rz + a * rz
    out = q @ x
    if return_transform:
        total = q if total is None else q @ total
    return out, total

def gram_ns(m, return_transform=False):
    x, tr = normalize(m)
    out, q = gram_from_normalized(x, return_transform)
    return (out.T if tr else out), q

def costs(shape):
    """Paper Appendix B.1 scalar FLOP convention (not hardware counters)."""
    n, m = sorted(shape)
    k, s = 5, 1
    norm = 3*n*m + 1
    rem = ((s+1)*n*n*(2*m-1) + (s+1)*n*m*(2*n-1)
           + k*n*n*(2*n+2) + (3*k-2-2*s)*n*n*(2*n+1))
    probe = n*m*(2*n-1) + 2*n*n*m+n*n+n+1
    cache = s*n*n*(2*n-1)
    standard = norm + k*(n*n*(2*m-1)+n*n*(2*n+2)
                              +n*m*(2*n+1))
    return dict(gram=norm+rem, fresh=norm+rem+cache,
                hit=norm+probe, miss=norm+probe+rem+cache,
                standard=standard, probe=probe, cache=cache)

def cache_ns(m, cache, gamma):
    x, tr = normalize(m)
    if cache is not None:
        candidate = cache @ x
        eye = torch.eye(x.shape[0], dtype=x.dtype, device=x.device)
        residual = torch.linalg.vector_norm(candidate @ candidate.T-eye) / math.sqrt(x.shape[0])
        # Deliberately naive host gate: the scalar read synchronizes CUDA.
        if residual.item() <= gamma:
            return (candidate.T if tr else candidate), cache, True
    out, cache = gram_from_normalized(x, return_transform=True)
    return (out.T if tr else out), cache, False

class MatrixMuon(torch.optim.Optimizer):
    """Paper's EMA momentum, no Nesterov or aspect scaling, identical in all arms."""
    def __init__(self, params, method='gram', gamma=2., lr=.001,
                 momentum=.95, weight_decay=1e-4, orth_dtype=torch.float32):
        super().__init__(params, dict(lr=lr, momentum=momentum,
                                     weight_decay=weight_decay))
        self.method, self.gamma = method, gamma
        self.orth_dtype = orth_dtype
        self.hits = self.probes = self.calls = self.flops = 0

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                if 'momentum' not in st:
                    st['momentum'] = torch.zeros_like(p)
                st['momentum'].lerp_(p.grad, 1-group['momentum'])
                m = st['momentum'].to(self.orth_dtype)
                c = costs(m.shape)
                if self.method == 'cache':
                    old = st.get('cache')
                    out, st['cache'], hit = cache_ns(m, old, self.gamma)
                    self.probes += int(old is not None)
                    self.hits += int(hit)
                    self.flops += c['fresh'] if old is None else c['hit' if hit else 'miss']
                elif self.method == 'gram':
                    out, _ = gram_ns(m)
                    self.flops += c['gram']
                else:
                    coeffs = STANDARD_COEFFS if self.method == 'standard' else POLAR_COEFFS
                    out = standard_ns(m, coeffs)
                    self.flops += c['standard']
                self.calls += 1
                p.mul_(1-group['lr']*group['weight_decay'])
                p.add_(out, alpha=-group['lr'])
