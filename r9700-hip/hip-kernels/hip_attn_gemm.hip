// GEMM-based attention adapters for apxinf-hip: replace the naive
// mqa_bf16_kernel / mha_bf16_kernel (serial over key_tokens, ~82% of L1 time)
// with hipBLAS WMMA GEMMs + a softmax kernel. Same C-ABI as static_bf16_adapter.
//   MQA: Q[Sq,H,D], K/V[Sk,D] (kv=1)     non-causal  (hipblasGemmEx)
//   MHA: Q/K/V[tok,H,D] per batch, full  non-causal  (strided-batched over heads)
//
// MHA needs a trailing hipStreamSynchronize: without it the engine faults
// intermittently (error 80) / deterministically (589824) downstream. Neither
// per-slot handles/buffers nor a rotating pool fixes it — only serialization
// does (HIP_LAUNCH_BLOCKING or this sync), i.e. rocBLAS strided-batched leaves
// async work the engine's next op races with. One sync per mha call is cheap
// relative to the ~117ms the naive kernel cost. MQA does not need it.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdlib>

namespace {
hipblasHandle_t g_ah = nullptr;
float*          g_scores = nullptr;   // fp32 scores workspace
__hip_bfloat16* g_probs  = nullptr;   // bf16 probs workspace
__half*         g_probs16 = nullptr;  // f16 probs workspace (fp8-path attention)
size_t          g_cap    = 0;         // elements

void ensure(size_t rows_cols, hipStream_t stream) {
  if (!g_ah) hipblasCreate(&g_ah);
  if (rows_cols <= g_cap) return;
  hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(stream, &st) == hipSuccess && st != hipStreamCaptureStatusNone) return;
  float* ns = nullptr; __hip_bfloat16* np = nullptr;
  if (hipMalloc(&ns, rows_cols * sizeof(float)) != hipSuccess) return;
  if (hipMalloc(&np, rows_cols * sizeof(__hip_bfloat16)) != hipSuccess) { hipFree(ns); return; }
  if (g_scores) hipFree(g_scores);
  if (g_probs)  hipFree(g_probs);
  g_scores = ns; g_probs = np; g_cap = rows_cols;
}

__global__ void softmax_scale(const float* scores, __hip_bfloat16* probs,
                              int rows, int cols, float scale) {
  int r = blockIdx.x; if (r >= rows) return; int tid = threadIdx.x;
  extern __shared__ float sh[]; const float* row = scores + (size_t)r * cols;
  float m = -1e30f; for (int c = tid; c < cols; c += blockDim.x) m = fmaxf(m, row[c] * scale);
  sh[tid] = m; __syncthreads();
  for (int s = blockDim.x/2; s > 0; s >>= 1) { if (tid < s) sh[tid] = fmaxf(sh[tid], sh[tid+s]); __syncthreads(); }
  m = sh[0]; __syncthreads();
  float sum = 0; for (int c = tid; c < cols; c += blockDim.x) sum += expf(row[c]*scale - m);
  sh[tid] = sum; __syncthreads();
  for (int s = blockDim.x/2; s > 0; s >>= 1) { if (tid < s) sh[tid] += sh[tid+s]; __syncthreads(); }
  sum = sh[0];
  for (int c = tid; c < cols; c += blockDim.x)
    probs[(size_t)r*cols + c] = __hip_bfloat16(expf(row[c]*scale - m) / sum);
}
__global__ void softmax_scale_f16(const float* scores, __half* probs,
                                  int rows, int cols, float scale) {
  int r = blockIdx.x; if (r >= rows) return; int tid = threadIdx.x;
  extern __shared__ float sh[]; const float* row = scores + (size_t)r * cols;
  float m = -1e30f; for (int c = tid; c < cols; c += blockDim.x) m = fmaxf(m, row[c] * scale);
  sh[tid] = m; __syncthreads();
  for (int s = blockDim.x/2; s > 0; s >>= 1) { if (tid < s) sh[tid] = fmaxf(sh[tid], sh[tid+s]); __syncthreads(); }
  m = sh[0]; __syncthreads();
  float sum = 0; for (int c = tid; c < cols; c += blockDim.x) sum += expf(row[c]*scale - m);
  sh[tid] = sum; __syncthreads();
  for (int s = blockDim.x/2; s > 0; s >>= 1) { if (tid < s) sh[tid] += sh[tid+s]; __syncthreads(); }
  sum = sh[0];
  for (int c = tid; c < cols; c += blockDim.x)
    probs[(size_t)r*cols + c] = __float2half(expf(row[c]*scale - m) / sum);
}
const hipblasGemmAlgo_t ALGO = (hipblasGemmAlgo_t)160;  // HIPBLAS_GEMM_DEFAULT
#define ACK(x,tag) do{ hipblasStatus_t s_=(x); if(s_){ fprintf(stderr,"[apxinf-hip-attn] %s FAILED status=%d\n",tag,(int)s_);} }while(0)
#define KCK(tag) do{ hipError_t e_=hipGetLastError(); if(e_){ fprintf(stderr,"[apxinf-hip-attn] %s kernel err=%d %s\n",tag,(int)e_,hipGetErrorString(e_));} }while(0)

// Pre-allocate a generous workspace at .so load (before the engine's graph
// capture) so attention never needs hipMalloc during stream capture.
__attribute__((constructor)) static void preinit() {
  const size_t PRE = 16ull * 1024 * 1024;
  if (hipMalloc(&g_scores, PRE * sizeof(float)) == hipSuccess &&
      hipMalloc(&g_probs,  PRE * sizeof(__hip_bfloat16)) == hipSuccess &&
      hipMalloc(&g_probs16, PRE * sizeof(__half)) == hipSuccess) {
    g_cap = PRE;
  }
  hipblasCreate(&g_ah);
}
}  // namespace

extern "C" void apxinf_static_mqa_bf16(const void* q, const void* k, const void* v, void* out,
                                       int query_tokens, int key_tokens, int heads, int head_dim,
                                       hipStream_t stream) {
  const __hip_bfloat16 *Q=(const __hip_bfloat16*)q, *K=(const __hip_bfloat16*)k, *V=(const __hip_bfloat16*)v;
  __hip_bfloat16* O=(__hip_bfloat16*)out;
  int M = query_tokens * heads, Sk = key_tokens, D = head_dim;
  ensure((size_t)M * Sk, stream);
  ACK(hipblasSetStream(g_ah, stream),"mqa setstream");
  float one=1.f, zero=0.f, scale=1.f/sqrtf((float)D);
  // scores[M,Sk] = Q[M,D] @ K[Sk,D]^T
  ACK(hipblasGemmEx(g_ah, HIPBLAS_OP_T, HIPBLAS_OP_N, Sk, M, D, &one,
                K, HIP_R_16BF, D, Q, HIP_R_16BF, D, &zero, g_scores, HIP_R_32F, Sk, HIPBLAS_COMPUTE_32F, ALGO),"mqa QK");
  softmax_scale<<<M, 256, 256*sizeof(float), stream>>>(g_scores, g_probs, M, Sk, scale);
  KCK("mqa softmax");
  // O[M,D] = probs[M,Sk] @ V[Sk,D]
  ACK(hipblasGemmEx(g_ah, HIPBLAS_OP_N, HIPBLAS_OP_N, D, M, Sk, &one,
                V, HIP_R_16BF, D, g_probs, HIP_R_16BF, Sk, &zero, O, HIP_R_16BF, D, HIPBLAS_COMPUTE_32F, ALGO),"mqa PV");
}

extern "C" void apxinf_static_mha_bf16(const void* q, const void* k, const void* v, void* out,
                                       int tokens_per_batch, int batches, int heads, int head_dim,
                                       hipStream_t stream) {
  const __hip_bfloat16 *Q=(const __hip_bfloat16*)q, *K=(const __hip_bfloat16*)k, *V=(const __hip_bfloat16*)v;
  __hip_bfloat16* O=(__hip_bfloat16*)out;
  int T = tokens_per_batch, H = heads, D = head_dim;
  ensure((size_t)H * T * T, stream);
  hipblasSetStream(g_ah, stream);
  float one=1.f, zero=0.f, scale=1.f/sqrtf((float)D);
  // Strided-batched over heads (uniform head stride D within a batch b), looped
  // over b. 6 launches per layer instead of 64 tiny GEMMs. Q[t,h,d] has row
  // stride lead=H*D; per-head matrices are [T,D] with lda=lead.
  int lead = H * D;
  long strideHead = D, strideS = (long)T * T;
  for (int b = 0; b < batches; ++b) {
    const __hip_bfloat16* Qb = Q + (size_t)b*T*H*D;
    const __hip_bfloat16* Kb = K + (size_t)b*T*H*D;
    const __hip_bfloat16* Vb = V + (size_t)b*T*H*D;
    __hip_bfloat16* Ob = O + (size_t)b*T*H*D;
    // scores[h][T,T] = Qb_h[T,D] @ Kb_h[T,D]^T  (batched over H)
    ACK(hipblasGemmStridedBatchedEx(g_ah, HIPBLAS_OP_T, HIPBLAS_OP_N, T, T, D, &one,
        Kb, HIP_R_16BF, lead, strideHead, Qb, HIP_R_16BF, lead, strideHead,
        &zero, g_scores, HIP_R_32F, T, strideS, H, HIPBLAS_COMPUTE_32F, ALGO),"mha QK");
    softmax_scale<<<H*T, 256, 256*sizeof(float), stream>>>(g_scores, g_probs, H*T, T, scale);
    KCK("mha softmax");
    // Ob_h[T,D] = probs_h[T,T] @ Vb_h[T,D]
    ACK(hipblasGemmStridedBatchedEx(g_ah, HIPBLAS_OP_N, HIPBLAS_OP_N, D, T, T, &one,
        Vb, HIP_R_16BF, lead, strideHead, g_probs, HIP_R_16BF, T, strideS,
        &zero, Ob, HIP_R_16BF, lead, strideHead, H, HIPBLAS_COMPUTE_32F, ALGO),"mha PV");
  }
  // Serialize mha's async rocBLAS work before the engine's next op. hipStreamSynchronize
  // is ILLEGAL during graph capture, so skip it there (the captured graph replays the
  // ops in stream order anyway, so the race window closes without an explicit sync).
  hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
  hipStreamIsCapturing(stream, &cst);
  if (cst == hipStreamCaptureStatusNone) hipStreamSynchronize(stream);
}

// f16 (fp8-path) vision MHA — was the naive mha_flash_f16_kernel = ~60% of fp8 L1.
// Same strided-batched GEMM structure as the bf16 mha, but HIP_R_16F + f16 probs.
extern "C" hipError_t apxinf_static_mha_flash_f16(const void* q, const void* k, const void* v, void* out,
                                                  int tokens_per_batch, int batches, int heads, int head_dim,
                                                  hipStream_t stream) {
  if (tokens_per_batch <= 0 || batches <= 0 || heads <= 0 || head_dim <= 0 || head_dim > 256)
    return hipErrorInvalidValue;
  const __half *Q=(const __half*)q, *K=(const __half*)k, *V=(const __half*)v;
  __half* O=(__half*)out;
  int T = tokens_per_batch, H = heads, D = head_dim;
  ensure((size_t)H * T * T, stream);
  hipblasSetStream(g_ah, stream);
  float one=1.f, zero=0.f, scale=1.f/sqrtf((float)D);
  int lead = H * D;
  long strideHead = D, strideS = (long)T * T;
  for (int b = 0; b < batches; ++b) {
    const __half* Qb = Q + (size_t)b*T*H*D;
    const __half* Kb = K + (size_t)b*T*H*D;
    const __half* Vb = V + (size_t)b*T*H*D;
    __half* Ob = O + (size_t)b*T*H*D;
    ACK(hipblasGemmStridedBatchedEx(g_ah, HIPBLAS_OP_T, HIPBLAS_OP_N, T, T, D, &one,
        Kb, HIP_R_16F, lead, strideHead, Qb, HIP_R_16F, lead, strideHead,
        &zero, g_scores, HIP_R_32F, T, strideS, H, HIPBLAS_COMPUTE_32F, ALGO),"mha_f16 QK");
    softmax_scale_f16<<<H*T, 256, 256*sizeof(float), stream>>>(g_scores, g_probs16, H*T, T, scale);
    KCK("mha_f16 softmax");
    ACK(hipblasGemmStridedBatchedEx(g_ah, HIPBLAS_OP_N, HIPBLAS_OP_N, D, T, T, &one,
        Vb, HIP_R_16F, lead, strideHead, g_probs16, HIP_R_16F, T, strideS,
        &zero, Ob, HIP_R_16F, lead, strideHead, H, HIPBLAS_COMPUTE_32F, ALGO),"mha_f16 PV");
  }
  hipStreamCaptureStatus cst = hipStreamCaptureStatusNone;
  hipStreamIsCapturing(stream, &cst);
  if (cst == hipStreamCaptureStatusNone) hipStreamSynchronize(stream);
  return hipSuccess;
}
