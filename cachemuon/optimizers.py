"""GramMuon and CacheMuon for the two GPT-2 Small runs.

Both use BF16, PolarExpress coefficients with a 1.05 safety factor, five
iterations and one restart AFTER iteration 2. They differ only in caching:

  gram   Gram Newton-Schulz blog (Zhang, Amsel, Chen, Dao): fresh solve every
         step. BF16 is a deliberate deviation; the blog's final algorithm is FP16.
  cache  CacheMuon paper, with the restart from its main text (Section 3.1):
         cached transforms with a residual gate on rectangular matrices.

Both run standard Newton-Schulz on square matrices: no Gram recurrence or cache.
The blog does this too; for CacheMuon it is a deliberate deviation.
"""
import math
import torch

# Unmodified PolarExpress polynomials p(x) = a*x + b*x^3 + c*x^5 (arXiv:2505.16932).
_POLAR_EXPRESS = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
SAFETY = 1.05   # p(x / SAFETY): blog default; gives the CacheMuon paper's coefficients
COEFFS = tuple((a / SAFETY, b / SAFETY**3, c / SAFETY**5) for a, b, c in _POLAR_EXPRESS)
RESTART_AFTER = 2
EPS = 1e-7
METHODS = ('gram', 'cache')
DTYPE = torch.bfloat16

def is_square(p):
    return p.shape[0] == p.shape[1]

def normalized(m, dtype):
    """Wide orientation; normalize in the input precision (FP32), then cast."""
    x = m.T if m.shape[0] > m.shape[1] else m
    return (x / (torch.linalg.vector_norm(x) + EPS)).to(dtype)

def standard_ns(x):
    for a, b, c in COEFFS:
        r = x @ x.T
        z = torch.addmm(r, r, r, beta=b, alpha=c)
        x = torch.addmm(x, z, x, beta=a)
    return x

def gram_ns(x, return_transform=False):
    """Stabilized Gram Newton-Schulz on a normalized wide matrix.

    Returns (out, transform), where out is approximately transform @ x.
    The transform is None unless requested.
    """
    eye = torch.eye(x.shape[0], dtype=x.dtype, device=x.device)
    r, q, total = x @ x.T, None, None
    for done, (a, b, c) in enumerate(COEFFS):   # done = completed iterations
        if done == RESTART_AFTER:
            x, total = q @ x, q
            r, q = x @ x.T, None
        z = torch.addmm(r, r, r, beta=b, alpha=c)
        # q is the identity at the start of each segment, so skip that product.
        q = z + a * eye if q is None else torch.addmm(q, q, z, beta=a)
        if done + 1 < len(COEFFS) and done + 1 != RESTART_AFTER:
            rz = torch.addmm(r, r, z, beta=a)
            r = torch.addmm(rz, z, rz, beta=a)
    return q @ x, (q @ total if return_transform else None)

def residual(candidate):
    """||C C^T - I||_F / ||I||_F. The product uses C's precision, the norm FP32."""
    n = candidate.shape[0]
    gram = (candidate @ candidate.T).float()
    return (gram - torch.eye(n, device=gram.device)).norm() / math.sqrt(n)

def costs(shape):
    """Scalar FLOPs in the CacheMuon paper's convention (not hardware counters).

    The paper counts the products with the identity that gram_ns skips.
    """
    n, m = sorted(shape)
    k, s = len(COEFFS), 1
    norm = 3*n*m + 1
    solve = ((s+1)*n*n*(2*m-1) + (s+1)*n*m*(2*n-1)
             + k*n*n*(2*n+2) + (3*k-2-2*s)*n*n*(2*n+1))
    probe = n*m*(2*n-1) + 2*n*n*m + n*n + n + 1
    transform = s*n*n*(2*n-1)
    standard = k*(n*n*(2*m-1) + n*n*(2*n+2) + n*m*(2*n+1))
    return dict(standard=norm+standard, gram=norm+solve, fresh=norm+solve+transform,
                hit=norm+probe, miss=norm+probe+solve+transform)

class Muon(torch.optim.Optimizer):
    """EMA momentum and decoupled weight decay (CacheMuon paper settings).

    Newton-Schulz and cached transforms use DTYPE (BF16).
    """
    def __init__(self, params, method, gamma=5., lr=1e-3, momentum=.95,
                 weight_decay=1e-4):
        if method not in METHODS:
            raise ValueError(f'Unknown method {method!r}; choose from {METHODS}')
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))
        self.method, self.gamma = method, gamma
        self.dtype = DTYPE
        self.hits = self.probes = self.calls = self.flops = 0
        self._timers, self._last = {}, []

    def counters(self):
        return {k: getattr(self, k) for k in ('hits', 'probes', 'calls', 'flops')}

    def restore_counters(self, values):
        for k, v in values.items(): setattr(self, k, v)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # PyTorch casts floating-point state to the FP32 parameter dtype.
        for s in self.state.values():
            if 'cache' in s: s['cache'] = s['cache'].to(self.dtype)

    def _cached(self, x, state):
        """CacheMuon Algorithms A.4/A.5.

        Returns (output, FLOP cost key, residual, age of the checked transform).
        """
        value = age = None
        if 'cache' in state:
            self.probes += 1
            state['cache_age'] += 1
            age = state['cache_age']
            candidate = state['cache'] @ x
            # One scalar host read per matrix. A NaN residual counts as a miss.
            value = residual(candidate).item()
            if value <= self.gamma:
                self.hits += 1
                return candidate, 'hit', value, age
            key = 'miss'
        else:
            key = 'fresh'
        out, state['cache'] = gram_ns(x, return_transform=True)
        state['cache_age'] = 0
        return out, key, value, age

    def _timer(self, index, p):
        """Reusable CUDA events; None on other devices. Recording does not synchronize."""
        if not p.is_cuda: return None
        if index not in self._timers:
            self._timers[index] = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
        return self._timers[index]

    def matrix_log(self):
        """Details of the last step, one dict per updated matrix.

        On CUDA, synchronize first and call this before the next step. ms covers
        normalization, the cast and orthogonalization, including the cache check
        and its host read. It is None on other devices.
        """
        rows = []
        for index, shape, result, value, age in self._last:
            timer = self._timers.get(index)
            status = (None if value is None else 'nan' if math.isnan(value) else
                      'inf' if math.isinf(value) else 'ok')
            rows.append(dict(matrix=index, shape=shape, result=result,
                             residual=value if status == 'ok' else None,
                             residual_status=status, cache_age=age,
                             ms=timer[0].elapsed_time(timer[1]) if timer else None))
        return rows

    @torch.no_grad()
    def step(self):
        self._last = []
        params = [(group, p) for group in self.param_groups for p in group['params']]
        for index, (group, p) in enumerate(params):
            if p.grad is None: continue
            state = self.state[p]
            if 'momentum' not in state: state['momentum'] = torch.zeros_like(p)
            state['momentum'].lerp_(p.grad, 1 - group['momentum'])
            value = age = None
            timer = self._timer(index, p)
            if timer: timer[0].record()
            x = normalized(state['momentum'], self.dtype)
            if is_square(p): out, key = standard_ns(x), 'standard'
            elif self.method == 'gram': out, key = gram_ns(x)[0], 'gram'
            else: out, key, value, age = self._cached(x, state)
            if timer: timer[1].record()
            self._last.append((index, 'x'.join(map(str, p.shape)), key, value, age))
            self.calls += 1
            self.flops += costs(p.shape)[key]
            if p.shape[0] > p.shape[1]: out = out.T
            p.mul_(1 - group['lr'] * group['weight_decay'])
            p.add_(out, alpha=-group['lr'])
