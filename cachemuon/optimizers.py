import functools, math
from types import SimpleNamespace
import torch
import gram_newton_schulz.gram_newton_schulz as package   # uses private parts: keep the version pinned

DTYPE = torch.bfloat16

# The package hard-codes torch.float16 and has no precision option. Replace torch
# in its solver module only, so that its float16 means DTYPE. These are the only
# parts of torch its solvers use when torch.compile is off.
package.torch = SimpleNamespace(float16=DTYPE, float32=torch.float32,
                                eye=torch.eye, baddbmm=torch.baddbmm)

# The package returns Q_last @ Q_first @ X, but CacheMuon needs Q_last @ Q_first.
# For a wide X, the package calls mm(Q, X) once at the restart and once at the
# end, so wrap mm to save each Q. This needs torch.compile to be off.
saved_qs = []

def save_qs(backend):
    mm = backend.mm
    def mm_and_save(q, x):
        saved_qs.append(q)
        return mm(q, x)
    backend.mm = mm_and_save

save_qs(package._TORCH_BACKEND)

@functools.cache
def get_solver(use_kernels):
    """Defaults: PolarExpress coefficients, 5 iterations, restart after iteration 2."""
    solver = package.GramNewtonSchulz(ns_use_kernels=use_kernels, compile_kwargs=None)
    if use_kernels: save_qs(solver._kernel_backend)
    return solver

def newton_schulz(m):
    """Normalizes m, casts it to BF16 and orthogonalizes it."""
    saved_qs.clear()
    return get_solver(m.is_cuda)(m)

def last_transform():
    """The full Q from the last newton_schulz call, which must be on a wide matrix."""
    first, last = saved_qs   # works since we replaced mm with mm_and_save
    return (last @ first).squeeze(0) # remove batch dimension

def normalize(m):
    """Same normalization and cast as the package."""
    return (m / (m.norm(dim=(-2, -1), keepdim=True) + 1e-7)).to(DTYPE)

def residual(candidate):
    n = candidate.shape[0]
    gram = (candidate @ candidate.T).float()
    return (gram - torch.eye(n, device=gram.device)).norm() / math.sqrt(n)

def check(q, m):
    """The cached-Q candidate and its residual."""
    candidate = q @ normalize(m)
    return candidate, residual(candidate)

# On CUDA, compile the check so its small steps use fewer kernel launches. The
# package's solver stays uncompiled, so save_qs still works. No CUDA graphs
# ("reduce-overhead"): a replay can overwrite earlier outputs, and step() keeps
# every candidate until phase 3. Compiled rounding can differ slightly.
COMPILE = True
compiled_check = torch.compile(check, dynamic=False)

# On CUDA, use the one-kernel residual in residual.cu instead (not compiled).
# Off by default: run tests.test_residual_kernel on the GPU to see if it is faster.
RESIDUAL_KERNEL = False

def cache_candidate(m, state):
    """Queue the cached-Q candidate and its residual. No sync: residual stays on the GPU."""
    if RESIDUAL_KERNEL and m.is_cuda:
        from cachemuon.residual_kernel import residual as residual_cuda
        candidate = state['cache'] @ normalize(m)
        return candidate, residual_cuda(candidate)
    fn = compiled_check if COMPILE and m.is_cuda else check
    return fn(state['cache'], m)

def solve_and_cache(m, state):
    """Full Gram NS; refresh the cached Q."""
    out = newton_schulz(m)
    state['cache'] = last_transform()
    return out

class Muon(torch.optim.Optimizer):
    """Muon with EMA momentum and decoupled weight decay (CacheMuon paper settings).

    async_gate=True queues every cache check and waits once per step; False waits
    at each check, like the H100 runs from 8566e59. Both give the same updates.
    """
    def __init__(self, params, method, gamma=5., lr=1e-3, momentum=.95, weight_decay=1e-4,
                 async_gate=True):
        if method not in ('gram', 'cache'): raise ValueError(f'Unknown method: {method}')
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))
        self.method, self.gamma, self.async_gate = method, gamma, async_gate
        self.timers = {}   # CUDA start and end events for each matrix
        self.log = []      # (parameter, result, residual) for each matrix in the last step
        self.r_host = None      # pinned buffer for residuals
        self.r_ready = None     # CUDA event placeholder

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # PyTorch casts the cached Q to FP32 when loading, so cast it back.
        for state in self.state.values():
            if 'cache' in state: state['cache'] = state['cache'].to(DTYPE)

    @torch.no_grad()
    def step(self):
        if not self.async_gate: return self.step_sync()
        self.log = []
        cached, other = [], []

        # Phase 1: momentum and weight decay for all; queue residual checks
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                if 'momentum' not in state: state['momentum'] = torch.zeros_like(p)
                state['momentum'].lerp_(p.grad, 1 - group['momentum'])
                p.mul_(1 - group['lr'] * group['weight_decay'])

                if p.is_cuda and p not in self.timers:
                    self.timers[p] = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

                rows, cols = p.shape
                t = rows > cols
                m = state['momentum'].T if t else state['momentum']
                if rows != cols and self.method == 'cache' and 'cache' in state:
                    if p.is_cuda: self.timers[p][0].record()
                    cand, r = cache_candidate(m, state)
                    if p.is_cuda: self.timers[p][1].record()
                    cached.append((p, group, m, t, cand, r))
                else:
                    other.append((p, group, m, t))

        if cached:
            r_dev = torch.stack([c[5] for c in cached])
            if r_dev.is_cuda:
                if self.r_host is None or self.r_host.numel() != len(cached):
                    self.r_host = torch.empty(len(cached), pin_memory=True)
                if self.r_ready is None: self.r_ready = torch.cuda.Event()
                self.r_host.copy_(r_dev, non_blocking=True)
                self.r_ready.record()
            else:
                self.r_host = r_dev

        # Phase 2: work that doesn't depend on any decision
        for p, group, m, t in other:
            rows, cols = p.shape
            if p.is_cuda: self.timers[p][2].record()
            if rows == cols:
                out, result = newton_schulz(m), 'standard'
            elif self.method == 'gram':
                out, result = newton_schulz(m), 'gram'
            else:
                out, result = solve_and_cache(m, self.state[p]), 'fresh'   # no cache yet
            if p.is_cuda: self.timers[p][3].record()
            p.add_(out.T if t else out, alpha=-group['lr'])
            self.log.append((p, result, None, False))

        # Phase 3: decide on the CPU, solve only the misses
        if cached:
            if self.r_ready is not None and self.r_host.device.type == 'cpu':
                self.r_ready.synchronize()
            for (p, group, m, t, cand, _), v in zip(cached, self.r_host.tolist()):
                hit = v <= self.gamma                # NaN counts as a miss
                if p.is_cuda: self.timers[p][2].record()
                out = cand if hit else solve_and_cache(m, self.state[p])
                if p.is_cuda: self.timers[p][3].record()
                p.add_(out.T if t else out, alpha=-group['lr'])
                self.log.append((p, 'hit' if hit else 'miss', v, True))

        # Back to parameter order, which matrix_metrics.jsonl and matrices.json use
        order = {p: i for i, p in enumerate(p for g in self.param_groups for p in g['params'])}
        self.log.sort(key=lambda entry: order[entry[0]])

    @torch.no_grad()
    def step_sync(self):
        """No async gate: one matrix at a time, waiting for each residual."""
        self.log = []
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                if 'momentum' not in state: state['momentum'] = torch.zeros_like(p)
                state['momentum'].lerp_(p.grad, 1 - group['momentum'])
                p.mul_(1 - group['lr'] * group['weight_decay'])

                if p.is_cuda and p not in self.timers:
                    self.timers[p] = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

                rows, cols = p.shape
                t = rows > cols
                m = state['momentum'].T if t else state['momentum']
                value, checked = None, False
                if rows != cols and self.method == 'cache' and 'cache' in state:
                    if p.is_cuda: self.timers[p][0].record()
                    cand, r = cache_candidate(m, state)
                    if p.is_cuda: self.timers[p][1].record()
                    value, checked = r.item(), True     # waits for the GPU
                    hit = value <= self.gamma           # NaN counts as a miss
                if p.is_cuda: self.timers[p][2].record()
                if checked:
                    out = cand if hit else solve_and_cache(m, state)
                    result = 'hit' if hit else 'miss'
                elif rows == cols:
                    out, result = newton_schulz(m), 'standard'
                elif self.method == 'gram':
                    out, result = newton_schulz(m), 'gram'
                else:
                    out, result = solve_and_cache(m, state), 'fresh'   # no cache yet
                if p.is_cuda: self.timers[p][3].record()
                p.add_(out.T if t else out, alpha=-group['lr'])
                self.log.append((p, result, value, checked))

    def matrix_log(self):
        """Last step's shape, result, residual and time for each matrix.

        ms is the check (if any) plus the solve. It leaves out the wait for the
        residuals and the update.
        """
        rows = []
        for p, result, value, checked in self.log:
            ms = None
            if p.is_cuda:
                events = self.timers[p]
                ms = events[2].elapsed_time(events[3])
                if checked: ms += events[0].elapsed_time(events[1])
            rows.append(dict(shape=list(p.shape), result=result, residual=value, ms=ms))
        return rows
