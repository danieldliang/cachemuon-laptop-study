"""FLOP formulas, used only for logging."""

def costs(shape):
    """Scalar FLOPs in the CacheMuon paper's convention (not hardware counters).

    The paper counts products with the identity that the package skips. It also
    does not count savings from the symmetric kernels.
    """
    n, m = sorted(shape)
    k, s = 5, 1   # iterations, restarts
    norm = 3*n*m + 1
    solve = ((s+1)*n*n*(2*m-1) + (s+1)*n*m*(2*n-1)
             + k*n*n*(2*n+2) + (3*k-2-2*s)*n*n*(2*n+1))
    probe = n*m*(2*n-1) + 2*n*n*m + n*n + n + 1
    transform = s*n*n*(2*n-1)
    standard = k*(n*n*(2*m-1) + n*n*(2*n+2) + n*m*(2*n+1))
    return dict(standard=norm+standard, gram=norm+solve, fresh=norm+solve+transform,
                hit=norm+probe, miss=norm+probe+solve+transform)
