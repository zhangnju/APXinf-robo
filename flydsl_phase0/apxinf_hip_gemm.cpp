// apxinf-hip Phase-1: bf16 GEMM adapter backed by hipBLASLt (gfx1201 / R9700).
//
// Reproduces ApxInf's exact cuBLAS contract (src/cublas.rs::gemm):
//   row-major  C[m,n] = alpha * A[m,k] @ B[k,n] + beta * C   (bf16 in/out, fp32 accumulate)
// via the same column-major swap ApxInf uses for cublasGemmEx(N,N,n,m,k, B,n, A,k, C,n).
// This is the drop-in replacement for the bf16 branch of the cuBLAS GEMM adapter.
//
//   cublasGemmEx(N,N, n,m,k, &alpha, B,16BF,n, A,16BF,k, &beta, C,16BF,n, COMPUTE_32F)
//        becomes, in hipBLASLt column-major terms:
//   A-operand = B  (rows=n, cols=k, ld=n) ;  B-operand = A (rows=k, cols=m, ld=k)
//   C/D       = C  (rows=n, cols=m, ld=n) ;  opA=opB=N ;  computeType=32F, scaleType=32F

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#define HCK(x) do{ hipError_t e=(x); if(e){fprintf(stderr,"HIP %d %s L%d\n",e,hipGetErrorString(e),__LINE__); exit(1);} }while(0)
#define LCK(x) do{ hipblasStatus_t s=(x); if(s!=HIPBLAS_STATUS_SUCCESS){fprintf(stderr,"hipBLASLt status %d L%d\n",(int)s,__LINE__); exit(1);} }while(0)

// The adapter: identical arg meaning to ApxInf's CublasHandle::gemm bf16 path.
// A_dev:[m,k] B_dev:[k,n] C_dev:[m,n] all row-major bf16 (hip_bfloat16).
static void apxinf_hip_gemm_bf16(
    hipblasLtHandle_t lt, void* workspace, size_t wsBytes,
    int m, int n, int k, float alpha, float beta,
    const void* A_dev, const void* B_dev, void* C_dev, hipStream_t stream)
{
  hipblasLtMatmulDesc_t desc;
  LCK(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  hipblasOperation_t opN = HIPBLAS_OP_N;
  LCK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN)));
  LCK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

  // column-major-swapped layouts (see header comment)
  hipblasLtMatrixLayout_t Ad, Bd, Cd;
  LCK(hipblasLtMatrixLayoutCreate(&Ad, HIP_R_16BF, /*rows*/n, /*cols*/k, /*ld*/n)); // operand A = B buffer
  LCK(hipblasLtMatrixLayoutCreate(&Bd, HIP_R_16BF, /*rows*/k, /*cols*/m, /*ld*/k)); // operand B = A buffer
  LCK(hipblasLtMatrixLayoutCreate(&Cd, HIP_R_16BF, /*rows*/n, /*cols*/m, /*ld*/n)); // C/D

  hipblasLtMatmulPreference_t pref;
  LCK(hipblasLtMatmulPreferenceCreate(&pref));
  LCK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsBytes, sizeof(wsBytes)));

  hipblasLtMatmulHeuristicResult_t heur[1];
  int got = 0;
  LCK(hipblasLtMatmulAlgoGetHeuristic(lt, desc, Ad, Bd, Cd, Cd, pref, 1, heur, &got));
  if (got == 0){ fprintf(stderr,"no hipBLASLt algo for %dx%dx%d\n", m,n,k); exit(2); }

  // D = alpha*(A-operand @ B-operand) + beta*C  ==  row-major A@B
  LCK(hipblasLtMatmul(lt, desc, &alpha,
                      B_dev, Ad,      // A-operand = B buffer
                      A_dev, Bd,      // B-operand = A buffer
                      &beta,
                      C_dev, Cd,
                      C_dev, Cd,
                      &heur[0].algo, workspace, heur[0].workspaceSize, stream));

  hipblasLtMatrixLayoutDestroy(Ad); hipblasLtMatrixLayoutDestroy(Bd); hipblasLtMatrixLayoutDestroy(Cd);
  hipblasLtMatmulPreferenceDestroy(pref); hipblasLtMatmulDescDestroy(desc);
}

static unsigned rng=12345u;
static float frand(){ rng=rng*1664525u+1013904223u; return ((rng>>8)&0xFFFF)/65535.0f*2.0f-1.0f; }

static int run_shape(hipblasLtHandle_t lt, void* ws, size_t wsB, int m,int n,int k){
  std::vector<float> Af(m*k), Bf(k*n);
  for(auto&x:Af) x=frand()*0.1f;
  for(auto&x:Bf) x=frand()*0.1f;
  // round inputs to bf16 (what the GPU actually multiplies) for an honest reference
  std::vector<hip_bfloat16> Ah(m*k), Bh(k*n);
  for(int i=0;i<m*k;i++) Ah[i]=hip_bfloat16(Af[i]);
  for(int i=0;i<k*n;i++) Bh[i]=hip_bfloat16(Bf[i]);
  for(int i=0;i<m*k;i++) Af[i]=float(Ah[i]);
  for(int i=0;i<k*n;i++) Bf[i]=float(Bh[i]);

  hip_bfloat16 *dA,*dB,*dC;
  HCK(hipMalloc(&dA,m*k*2)); HCK(hipMalloc(&dB,k*n*2)); HCK(hipMalloc(&dC,m*n*2));
  HCK(hipMemcpy(dA,Ah.data(),m*k*2,hipMemcpyHostToDevice));
  HCK(hipMemcpy(dB,Bh.data(),k*n*2,hipMemcpyHostToDevice));

  apxinf_hip_gemm_bf16(lt, ws, wsB, m,n,k, 1.0f, 0.0f, dA, dB, dC, 0);
  HCK(hipDeviceSynchronize());

  std::vector<hip_bfloat16> Ch(m*n);
  HCK(hipMemcpy(Ch.data(),dC,m*n*2,hipMemcpyDeviceToHost));

  // fp32 reference over the bf16-rounded inputs
  double max_abs=0, ref_max=0;
  for(int i=0;i<m;i++) for(int j=0;j<n;j++){
    double acc=0; for(int t=0;t<k;t++) acc += (double)Af[i*k+t]*(double)Bf[t*n+j];
    double got=(double)float(Ch[i*n+j]);
    double a=fabs(got-acc); if(a>max_abs)max_abs=a;
    if(fabs(acc)>ref_max)ref_max=fabs(acc);
  }
  double rel = max_abs/(ref_max+1e-9);            // normalized by matrix magnitude
  bool pass = rel < 1e-2;                          // bf16 tolerance
  printf("  m=%-5d n=%-5d k=%-5d  max_abs=%.3e  rel(/|ref|max)=%.3e  -> %s\n",
         m,n,k,max_abs,rel, pass?"PASS":"FAIL");
  hipFree(dA);hipFree(dB);hipFree(dC);
  return pass?0:1;
}

int main(){
  int dev; HCK(hipGetDevice(&dev));
  hipDeviceProp_t p; HCK(hipGetDeviceProperties(&p,dev));
  printf("apxinf-hip bf16 GEMM adapter (hipBLASLt) on %s\n", p.gcnArchName);
  hipblasLtHandle_t lt; LCK(hipblasLtCreate(&lt));
  size_t wsB = 64ull<<20; void* ws; HCK(hipMalloc(&ws,wsB));
  // PI0.5 bf16 GEMM shapes (from the 4090 autotune log) + a square sanity shape
  int shapes[][3] = {{10,1024,2048},{10,8192,1024},{10,1024,4096},{10,32,1024},{256,256,256},{512,512,512}};
  int fails=0;
  for(auto&s:shapes) fails += run_shape(lt, ws, wsB, s[0],s[1],s[2]);
  printf("%s\n", fails?"SOME SHAPES FAILED":"ALL SHAPES PASS -- hipBLASLt bf16 GEMM matches fp32 ref within bf16 tolerance");
  hipFree(ws); hipblasLtDestroy(lt);
  return fails?1:0;
}
