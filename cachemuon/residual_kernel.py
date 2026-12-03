"""Build and load the one-kernel residual in residual.cu (off by default; see RESIDUAL_KERNEL).

Needs nvcc (from the CUDA version PyTorch was built with), a C++ compiler and ninja.
"""
import functools
from pathlib import Path
from torch.utils.cpp_extension import load

@functools.cache
def get_extension():
    """Compiles on first use, and again in a new process if residual.cu changed."""
    source = Path(__file__).with_name('residual.cu')
    return load('cachemuon_residual', [str(source)], extra_cuda_cflags=['-O3'], verbose=True)

def residual(candidate):
    return get_extension().residual(candidate)
