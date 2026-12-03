// One-kernel residual for CacheMuon: ||C C^T - I||_F / sqrt(n).
// Built and loaded by residual_kernel.py. Needs Tensor Cores with BF16 (sm_80 or newer).
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <mma.h>
using namespace nvcuda;

#define TILE 16   // WMMA's BF16 tile size

// Each block is one warp. It computes one TILE x TILE tile of C C^T on the Tensor
// Cores (BF16 inputs, FP32 sums, like cuBLAS), then adds the tile's squared
// entries of C C^T - I, divided by n, into *sum.
// C is row-major with m columns, a multiple of TILE; n is the number of real rows
// (rows past n are zero padding). Entry (row, col) of C C^T is rows `row` and `col` of C dotted.
__global__ void residual_kernel(const __nv_bfloat16 *C, int n, int m, float *sum)
{
  __shared__ float out[TILE * TILE];
  int row0 = blockIdx.y * TILE, col0 = blockIdx.x * TILE;

  // 1. Tile of C C^T: A is rows row0.. of C; B = C^T's columns col0.., which are
  //    C's rows col0.., so B reads C as a column-major matrix.
  wmma::fragment<wmma::matrix_a, TILE, TILE, TILE, __nv_bfloat16, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, TILE, TILE, TILE, __nv_bfloat16, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, TILE, TILE, TILE, float> acc;
  wmma::fill_fragment(acc, 0.f);
  for (int k = 0; k < m; k += TILE) {
    wmma::load_matrix_sync(a, C + row0 * m + k, m);
    wmma::load_matrix_sync(b, C + col0 * m + k, m);
    wmma::mma_sync(acc, a, b, acc);
  }
  wmma::store_matrix_sync(out, acc, TILE, wmma::mem_row_major);
  __syncwarp();

  // 2. Each of the 32 threads adds 8 squared entries of C C^T - I (padding left out; NaN stays NaN)
  float v = 0.f;
  for (int i = threadIdx.x; i < TILE * TILE; i += 32) {
    int row = row0 + i / TILE, col = col0 + i % TILE;
    if (row < n && col < n) {
      float d = out[i] - (row == col ? 1.f : 0.f);
      v += d * d;
    }
  }

  // 3. Add up across the warp, then one atomic per block
  for (int s = 16; s > 0; s /= 2) v += __shfl_down_sync(0xffffffff, v, s);
  if (threadIdx.x == 0) atomicAdd(sum, v / n);
}

// Returns a 0-D FP32 tensor on the GPU: one memset, one kernel and one sqrt
// (plus a pad if a side isn't a multiple of TILE). Does not wait.
at::Tensor residual(const at::Tensor &C) {
  TORCH_CHECK(C.is_cuda() && C.dim() == 2 && C.scalar_type() == at::kBFloat16 && C.is_contiguous(),
              "C must be a contiguous 2D BF16 CUDA tensor");
  c10::cuda::CUDAGuard guard(C.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const int n = C.size(0), m = C.size(1);

  // WMMA reads whole tiles, so pad with zeros (extra zero columns change no dot product)
  const int pn = (n + TILE - 1) / TILE * TILE, pm = (m + TILE - 1) / TILE * TILE;
  at::Tensor P = (pn == n && pm == m) ? C : at::constant_pad_nd(C, {0, pm - m, 0, pn - n});
  const auto *ptr = reinterpret_cast<const __nv_bfloat16 *>(P.const_data_ptr<at::BFloat16>());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr) % 32 == 0, "C must be 32-byte aligned for WMMA");

  at::Tensor sum = at::empty({}, C.options().dtype(at::kFloat));
  C10_CUDA_CHECK(cudaMemsetAsync(sum.mutable_data_ptr<float>(), 0, sizeof(float), stream));
  dim3 grid(pn / TILE, pn / TILE);
  residual_kernel<<<grid, 32, 0, stream>>>(ptr, n, pm, sum.mutable_data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return sum.sqrt_();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("residual", &residual);
}
