// GEMM-based MQA attention for R9700: replaces the naive mqa_bf16_kernel (serial
// over key_tokens) with hipBLAS WMMA GEMMs + a softmax kernel.
//   Q:[Sq,H,D] -> [M=Sq*H, D];  K/V:[Sk,D] (kv_heads=1, shared across heads)
//   scores[M,Sk] = (Q @ K^T) * 1/sqrt(D)  -> row-softmax -> probs[M,Sk]
//   O[M,D] = probs @ V     (matches ApxInf mqa_bf16 contract, non-causal)
// Validated vs fp32 reference and timed vs the naive kernel's ~0.71ms.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define HCK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"HIP %d %s L%d\n",e,hipGetErrorString(e),__LINE__);exit(1);} }while(0)
#define BK(x) do{hipblasStatus_t s=(x); if(s){fprintf(stderr,"hipblas %d L%d\n",(int)s,__LINE__);exit(1);} }while(0)

// scores are fp32 (GEMM output); softmax with scale -> bf16 probs.
__global__ void softmax_scale(const float* scores, __hip_bfloat16* probs, int rows, int cols, float scale){
  int r = blockIdx.x; if (r>=rows) return; int tid=threadIdx.x;
  extern __shared__ float sh[]; const float* row=scores+(size_t)r*cols;
  float m=-1e30f; for(int c=tid;c<cols;c+=blockDim.x) m=fmaxf(m,row[c]*scale);
  sh[tid]=m; __syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) sh[tid]=fmaxf(sh[tid],sh[tid+s]); __syncthreads(); }
  m=sh[0]; __syncthreads();
  float sum=0; for(int c=tid;c<cols;c+=blockDim.x) sum+=expf(row[c]*scale-m);
  sh[tid]=sum; __syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) sh[tid]+=sh[tid+s]; __syncthreads(); }
  sum=sh[0];
  for(int c=tid;c<cols;c+=blockDim.x) probs[(size_t)r*cols+c]=__hip_bfloat16(expf(row[c]*scale-m)/sum);
}

static hipblasHandle_t g_h=nullptr;
// GEMM-based MQA (mirrors ApxInf's gemm_ex row-major contract via the col swap).
static void mqa_gemm(const __hip_bfloat16* Q,const __hip_bfloat16* K,const __hip_bfloat16* V,
                     __hip_bfloat16* O, float* scores, __hip_bfloat16* probs,
                     int Sq,int Sk,int H,int D,hipStream_t s){
  int M=Sq*H; float one=1.f, zero=0.f; float scale=1.f/sqrtf((float)D);
  BK(hipblasSetStream(g_h,s));
  // scores[M,Sk] = Q[M,D] @ K[Sk,D]^T  (row-major). gemm_ex(N,T): hipblasGemmEx(T,N,Sk,M,D, K,D, Q,D, scores,Sk)
  BK(hipblasGemmEx(g_h, HIPBLAS_OP_T, HIPBLAS_OP_N, Sk, M, D,
      &one, K, HIP_R_16BF, D, Q, HIP_R_16BF, D, &zero, scores, HIP_R_32F, Sk,
      HIPBLAS_COMPUTE_32F, (hipblasGemmAlgo_t)160));
  // softmax(scale*scores) -> probs (bf16)
  softmax_scale<<<M,256,256*sizeof(float),s>>>(scores,probs,M,Sk,scale);
  // O[M,D] = probs[M,Sk] @ V[Sk,D]  (row-major). gemm_ex(N,N): hipblasGemmEx(N,N,D,M,Sk, V,D, probs,Sk, O,D)
  BK(hipblasGemmEx(g_h, HIPBLAS_OP_N, HIPBLAS_OP_N, D, M, Sk,
      &one, V, HIP_R_16BF, D, probs, HIP_R_16BF, Sk, &zero, O, HIP_R_16BF, D,
      HIPBLAS_COMPUTE_32F, (hipblasGemmAlgo_t)160));
}
static unsigned rng=7u; static float fr(){rng=rng*1664525u+1013904223u; return ((rng>>8)&0xFFFF)/65535.f*2-1;}
int main(){
  int dev;HCK(hipGetDevice(&dev));hipDeviceProp_t p;HCK(hipGetDeviceProperties(&p,dev));
  printf("GEMM-based MQA on %s\n",p.gcnArchName); BK(hipblasCreate(&g_h));
  int Sq=10,Sk=522,H=8,D=256,M=Sq*H;
  std::vector<float> Qf(M*D),Kf(Sk*D),Vf(Sk*D);
  for(auto&x:Qf)x=fr()*0.3f; for(auto&x:Kf)x=fr()*0.3f; for(auto&x:Vf)x=fr()*0.3f;
  std::vector<__hip_bfloat16> Qh(M*D),Kh(Sk*D),Vh(Sk*D);
  for(int i=0;i<M*D;i++){Qh[i]=__hip_bfloat16(Qf[i]);Qf[i]=float(Qh[i]);}
  for(int i=0;i<Sk*D;i++){Kh[i]=__hip_bfloat16(Kf[i]);Kf[i]=float(Kh[i]);Vh[i]=__hip_bfloat16(Vf[i]);Vf[i]=float(Vh[i]);}
  __hip_bfloat16 *dQ,*dK,*dV,*dO,*dP; float* dS;
  HCK(hipMalloc(&dQ,M*D*2));HCK(hipMalloc(&dK,Sk*D*2));HCK(hipMalloc(&dV,Sk*D*2));
  HCK(hipMalloc(&dO,M*D*2));HCK(hipMalloc(&dP,M*Sk*2));HCK(hipMalloc(&dS,M*Sk*4));
  HCK(hipMemcpy(dQ,Qh.data(),M*D*2,hipMemcpyHostToDevice));
  HCK(hipMemcpy(dK,Kh.data(),Sk*D*2,hipMemcpyHostToDevice));
  HCK(hipMemcpy(dV,Vh.data(),Sk*D*2,hipMemcpyHostToDevice));
  mqa_gemm(dQ,dK,dV,dO,dS,dP,Sq,Sk,H,D,0); HCK(hipDeviceSynchronize());
  std::vector<__hip_bfloat16> Oh(M*D); HCK(hipMemcpy(Oh.data(),dO,M*D*2,hipMemcpyDeviceToHost));
  // fp32 reference
  float scale=1.f/sqrtf((float)D); double ma=0,rm=0; std::vector<float> sc(Sk);
  for(int r=0;r<M;r++){ double mx=-1e30; for(int j=0;j<Sk;j++){double d=0;for(int t=0;t<D;t++)d+=(double)Qf[r*D+t]*Kf[j*D+t]; sc[j]=d*scale; if(sc[j]>mx)mx=sc[j];}
    double sm=0; for(int j=0;j<Sk;j++){sc[j]=exp(sc[j]-mx);sm+=sc[j];}
    for(int t=0;t<D;t++){double o=0;for(int j=0;j<Sk;j++)o+=sc[j]*Vf[j*D+t]; o/=sm; double a=fabs(o-(double)float(Oh[r*D+t])); if(a>ma)ma=a; if(fabs(o)>rm)rm=fabs(o);} }
  double rel=ma/(rm+1e-9); printf("  numerics: max_abs=%.3e rel=%.3e -> %s\n",ma,rel,rel<2e-2?"PASS":"FAIL");
  // timing
  for(int i=0;i<20;i++) mqa_gemm(dQ,dK,dV,dO,dS,dP,Sq,Sk,H,D,0); HCK(hipDeviceSynchronize());
  hipEvent_t a,b; hipEventCreate(&a);hipEventCreate(&b); hipEventRecord(a);
  for(int i=0;i<200;i++) mqa_gemm(dQ,dK,dV,dO,dS,dP,Sq,Sk,H,D,0);
  hipEventRecord(b);hipEventSynchronize(b); float ms; hipEventElapsedTime(&ms,a,b);
  printf("  GEMM-MQA: %.3f ms/call  (naive kernel was ~0.71 ms/call)\n", ms/200);
  return rel<2e-2?0:1;
}
