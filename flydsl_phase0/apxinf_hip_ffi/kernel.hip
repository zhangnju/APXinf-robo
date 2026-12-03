// Stand-in device kernel compiled by build.rs via hipcc for gfx1201, exposing a
// stable C ABI (like ApxInf's adapters/*.cu). The Rust FFI launches it on a hipStream.
#include <hip/hip_runtime.h>

__global__ void apx_vecadd_kernel(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

extern "C" void apx_vecadd(const float* a, const float* b, float* c, int n, hipStream_t s) {
  int block = 256;
  int grid = (n + block - 1) / block;
  apx_vecadd_kernel<<<dim3(grid), dim3(block), 0, s>>>(a, b, c, n);
}
