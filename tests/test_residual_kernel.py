"""Check and time the one-kernel residual. Needs CUDA:  python -m tests.test_residual_kernel"""
import math
import torch
from cachemuon.optimizers import DTYPE, residual as torch_residual
from cachemuon.residual_kernel import residual as kernel_residual

def check(name, C, expected=None):
    C = C.to('cuda', DTYPE)
    if expected is None: expected = torch_residual(C.double()).item()
    out = kernel_residual(C)
    assert out.is_cuda and out.dtype == torch.float32 and out.ndim == 0
    value = out.item()
    assert math.isclose(value, expected, rel_tol=.01, abs_tol=1e-5), (name, value, expected)

def time_ms(fn, C, repeats=200):
    for _ in range(10): fn(C)   # warm up, including compiling
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(repeats): fn(C)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats

def main():
    if not torch.cuda.is_available(): raise SystemExit('This test needs CUDA.')
    torch.manual_seed(0)
    for n, m in [(4, 8), (63, 130), (768, 2304), (768, 3072)]:
        check(f'{n}x{m} zeros', torch.zeros(n, m), 1.)
        check(f'{n}x{m} identity', torch.eye(n, m), 0.)
        check(f'{n}x{m} 2 * identity', 2 * torch.eye(n, m), 3.)
        ones = torch.zeros(n, m)
        ones[:, 0] = 1                                   # every entry of C C^T is 1
        check(f'{n}x{m} equal rows', ones, math.sqrt(n - 1))
        for scale in (1, 6, 100):
            check(f'{n}x{m} random, scale {scale}', torch.randn(n, m) * math.sqrt(scale / m))
        C = torch.zeros(n, m)
        C[-1, -1] = math.nan
        assert math.isnan(kernel_residual(C.to('cuda', DTYPE)).item())
    print('Correct')
    # GPU time per call, back to back. Launch overhead shows up when the GPU outruns the CPU.
    for n, m in [(768, 2304), (768, 3072)]:
        C = (torch.randn(n, m) / math.sqrt(m)).to('cuda', DTYPE)
        print(f'{n}x{m}: kernel {time_ms(kernel_residual, C):.3f} ms, PyTorch {time_ms(torch_residual, C):.3f} ms')

if __name__ == '__main__': main()
