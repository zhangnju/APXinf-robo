// Does gfx1201 fp8 (OCP e4m3) GEMM actually beat bf16? This decides whether the
// whole fp8 path is worth it. Time hipBLASLt E4M3xE4M3->F16 vs BF16xBF16->BF16
// for the PI0.5 action-expert (M=10, bandwidth-bound) and prefix (M=512) shapes.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <vector>
#define HCK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"HIP %d L%d\n",e,__LINE__);exit(1);} }while(0)

static float bench(hipblasLtHandle_t lt,int M,int N,int K,hipDataType ab,hipDataType cd,
                   void*A,void*B,void*C,void*ws,size_t wsz,int iters){
  hipblasLtMatmulDesc_t op; hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F);
  hipblasOperation_t N_=HIPBLAS_OP_N;
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&N_,sizeof(N_));
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&N_,sizeof(N_));
  hipblasLtMatrixLayout_t lb,la,lc; // col-major swap D[N,M]=B[N,K]@A[K,M]
  hipblasLtMatrixLayoutCreate(&lb,ab,N,K,N);
  hipblasLtMatrixLayoutCreate(&la,ab,K,M,K);
  hipblasLtMatrixLayoutCreate(&lc,cd,N,M,N);
  hipblasLtMatmulPreference_t pref;hipblasLtMatmulPreferenceCreate(&pref);
  hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsz,sizeof(wsz));
  hipblasLtMatmulHeuristicResult_t res[8];int got=0;
  hipblasLtMatmulAlgoGetHeuristic(lt,op,lb,la,lc,lc,pref,8,res,&got);
  if(got<=0){return -1;}
  float one=1,zero=0;
  auto run=[&](){return hipblasLtMatmul(lt,op,&one,B,lb,A,la,&zero,C,lc,C,lc,&res[0].algo,ws,wsz,0);};
  for(int i=0;i<20;i++)run(); HCK(hipDeviceSynchronize());
  hipEvent_t a,b;hipEventCreate(&a);hipEventCreate(&b);hipEventRecord(a);
  for(int i=0;i<iters;i++)run();
  hipEventRecord(b);hipEventSynchronize(b);float ms;hipEventElapsedTime(&ms,a,b);return ms/iters;
}
int main(){
  hipblasLtHandle_t lt;hipblasLtCreate(&lt);
  void* ws;size_t wsz=64*1024*1024;HCK(hipMalloc(&ws,wsz));
  int shapes[][3]={{10,2048,2048},{10,4096,2048},{10,16384,2048},{10,2048,16384},
                   {512,4304,1152},{512,2048,2048},{512,16384,2048}};
  printf("  M x   N  x  K     bf16(ms)   fp8(ms)   fp8 speedup\n");
  for(auto&s:shapes){int M=s[0],N=s[1],K=s[2];
    void *Ab,*Bb,*Cb,*Af,*Bf,*Cf;
    HCK(hipMalloc(&Ab,(size_t)M*K*2));HCK(hipMalloc(&Bb,(size_t)N*K*2));HCK(hipMalloc(&Cb,(size_t)M*N*2));
    HCK(hipMalloc(&Af,(size_t)M*K));HCK(hipMalloc(&Bf,(size_t)N*K));HCK(hipMalloc(&Cf,(size_t)M*N*2));
    HCK(hipMemset(Ab,0,(size_t)M*K*2));HCK(hipMemset(Bb,0,(size_t)N*K*2));
    HCK(hipMemset(Af,0,(size_t)M*K));HCK(hipMemset(Bf,0,(size_t)N*K));
    float b=bench(lt,M,N,K,HIP_R_16BF,HIP_R_16BF,Ab,Bb,Cb,ws,wsz,300);
    float f=bench(lt,M,N,K,HIP_R_8F_E4M3,HIP_R_16F,Af,Bf,Cf,ws,wsz,300);
    printf("%4dx%6dx%-6d  %8.4f  %8.4f   %s%.2fx\n",M,N,K,b,f,
           f<0?"NO-FP8 ":"", f>0?b/f:0);
    hipFree(Ab);hipFree(Bb);hipFree(Cb);hipFree(Af);hipFree(Bf);hipFree(Cf);
  }
  return 0;
}
