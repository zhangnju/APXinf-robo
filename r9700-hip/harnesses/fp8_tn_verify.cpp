// Verify the TN rewrite is numerically identical to the engine's NN GEMM.
// Engine NN: weight W physically [N,K]-col-major (N-contig), TRANSA=N,
//   out[N,M] = W[N,K] @ act[K,M].
// TN rewrite: transpose W -> Wt physically [K,N]-col-major (K-contig), TRANSA=T,
//   out[N,M] = op(Wt)[N,K] @ act[K,M].
// Both must produce the same out. If they match, the TN engine change is correct.
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <vector>
#include <cmath>
#define HCK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"HIP %d L%d\n",e,__LINE__);exit(1);} }while(0)
#define BK(x) do{hipblasStatus_t s=(x); if(s){fprintf(stderr,"blas %d L%d\n",(int)s,__LINE__);exit(1);} }while(0)

static unsigned rng=1u; static float fr(){rng=rng*1664525u+1013904223u; return ((rng>>8)&0xFF)/255.f*2-1;}

// transpose [N,K] N-contig (src[n+k*N]) -> [K,N] K-contig (dst[k+n*K])
__global__ void transpose_fp8(const __hip_fp8_e4m3* src, __hip_fp8_e4m3* dst, int N, int K){
  int n=blockIdx.x*blockDim.x+threadIdx.x, k=blockIdx.y*blockDim.y+threadIdx.y;
  if(n<N&&k<K) dst[(size_t)k + (size_t)n*K] = src[(size_t)n + (size_t)k*N];
}
static float run(hipblasLtHandle_t lt,bool tn,int M,int N,int K,
                 const void*W,const void*A,void*C,void*ws,size_t wsz){
  hipblasLtMatmulDesc_t op; hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F);
  hipblasOperation_t N_=HIPBLAS_OP_N,T_=HIPBLAS_OP_T;
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,tn?&T_:&N_,sizeof(N_));
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&N_,sizeof(N_));
  hipblasLtMatrixLayout_t lw,la,lc;
  if(tn) hipblasLtMatrixLayoutCreate(&lw,HIP_R_8F_E4M3,K,N,K);
  else   hipblasLtMatrixLayoutCreate(&lw,HIP_R_8F_E4M3,N,K,N);
  hipblasLtMatrixLayoutCreate(&la,HIP_R_8F_E4M3,K,M,K);
  hipblasLtMatrixLayoutCreate(&lc,HIP_R_16F,N,M,N);
  hipblasLtMatmulPreference_t pref;hipblasLtMatmulPreferenceCreate(&pref);
  hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsz,sizeof(wsz));
  hipblasLtMatmulHeuristicResult_t res[4];int got=0;
  hipblasLtMatmulAlgoGetHeuristic(lt,op,lw,la,lc,lc,pref,4,res,&got);
  if(got<=0){printf("no algo (tn=%d)\n",tn);return -1;}
  float one=1,zero=0;
  BK(hipblasLtMatmul(lt,op,&one,W,lw,A,la,&zero,C,lc,C,lc,&res[0].algo,ws,wsz,0));
  HCK(hipDeviceSynchronize());
  return 0;
}
int main(){
  hipblasLtHandle_t lt;hipblasLtCreate(&lt);
  void* ws;size_t wsz=64*1024*1024;HCK(hipMalloc(&ws,wsz));
  int M=64,N=512,K=256;   // small enough to eyeball; representative shape
  std::vector<__hip_fp8_e4m3> Wh((size_t)N*K), Ah((size_t)K*M);
  for(auto&x:Wh)x=__hip_fp8_e4m3(fr()*0.5f);
  for(auto&x:Ah)x=__hip_fp8_e4m3(fr()*0.5f);
  __hip_fp8_e4m3 *W,*Wt,*A; __half *Cnn,*Ctn;
  HCK(hipMalloc(&W,(size_t)N*K));HCK(hipMalloc(&Wt,(size_t)N*K));HCK(hipMalloc(&A,(size_t)K*M));
  HCK(hipMalloc(&Cnn,(size_t)N*M*2));HCK(hipMalloc(&Ctn,(size_t)N*M*2));
  HCK(hipMemcpy(W,Wh.data(),(size_t)N*K,hipMemcpyHostToDevice));
  HCK(hipMemcpy(A,Ah.data(),(size_t)K*M,hipMemcpyHostToDevice));
  dim3 bs(16,16),gs((N+15)/16,(K+15)/16); transpose_fp8<<<gs,bs>>>(W,Wt,N,K); HCK(hipDeviceSynchronize());
  run(lt,false,M,N,K,W, A,Cnn,ws,wsz);   // NN engine layout
  run(lt,true, M,N,K,Wt,A,Ctn,ws,wsz);   // TN transposed
  std::vector<__half> cnn((size_t)N*M),ctn((size_t)N*M);
  HCK(hipMemcpy(cnn.data(),Cnn,(size_t)N*M*2,hipMemcpyDeviceToHost));
  HCK(hipMemcpy(ctn.data(),Ctn,(size_t)N*M*2,hipMemcpyDeviceToHost));
  double maxd=0,ref=0;
  for(size_t i=0;i<(size_t)N*M;i++){double a=__half2float(cnn[i]),b=__half2float(ctn[i]);
    maxd=fmax(maxd,fabs(a-b)); ref=fmax(ref,fabs(a));}
  printf("NN vs TN: max_abs_diff=%.3e (ref=%.3e) -> %s\n",maxd,ref, maxd<=1e-3*ref+1e-4?"MATCH":"MISMATCH");
  return 0;
}
