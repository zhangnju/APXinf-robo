// Small-M GEMM headroom probe: the PI0.5 action expert runs M=10 bf16 GEMMs.
// Compare what the engine uses (hipblasGemmEx, algo 160 = rocBLAS default) vs
// hipBLASLt default matmul, for the dominant action-expert shapes. If Lt is
// materially faster, integrating it is worth it; if not, we're at the floor.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <vector>
#define HCK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"HIP %d L%d\n",e,__LINE__);exit(1);} }while(0)

static float time_rocblas(hipblasHandle_t h,int M,int N,int K,__hip_bfloat16*A,__hip_bfloat16*B,__hip_bfloat16*C,int iters){
  float one=1,zero=0; auto ALGO=(hipblasGemmAlgo_t)160;
  // C[N,M]=B[N,K]@A[K,M] col-major swap (engine's row-major C=A@B convention)
  for(int i=0;i<20;i++) hipblasGemmEx(h,HIPBLAS_OP_N,HIPBLAS_OP_N,N,M,K,&one,B,HIP_R_16BF,N,A,HIP_R_16BF,K,&zero,C,HIP_R_16BF,N,HIPBLAS_COMPUTE_32F,ALGO);
  HCK(hipDeviceSynchronize());
  hipEvent_t a,b;hipEventCreate(&a);hipEventCreate(&b);hipEventRecord(a);
  for(int i=0;i<iters;i++) hipblasGemmEx(h,HIPBLAS_OP_N,HIPBLAS_OP_N,N,M,K,&one,B,HIP_R_16BF,N,A,HIP_R_16BF,K,&zero,C,HIP_R_16BF,N,HIPBLAS_COMPUTE_32F,ALGO);
  hipEventRecord(b);hipEventSynchronize(b);float ms;hipEventElapsedTime(&ms,a,b);return ms/iters;
}
static float time_lt(hipblasLtHandle_t lt,int M,int N,int K,__hip_bfloat16*A,__hip_bfloat16*B,__hip_bfloat16*C,void*ws,size_t wsz,int iters){
  hipblasLtMatmulDesc_t op; hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F);
  hipblasOperation_t N_=HIPBLAS_OP_N;
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&N_,sizeof(N_));
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&N_,sizeof(N_));
  hipblasLtMatrixLayout_t lb,la,lc; // col-major swap: C[N,M]=B[N,K]@A[K,M]
  hipblasLtMatrixLayoutCreate(&lb,HIP_R_16BF,N,K,N);
  hipblasLtMatrixLayoutCreate(&la,HIP_R_16BF,K,M,K);
  hipblasLtMatrixLayoutCreate(&lc,HIP_R_16BF,N,M,N);
  hipblasLtMatmulPreference_t pref;hipblasLtMatmulPreferenceCreate(&pref);
  hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsz,sizeof(wsz));
  hipblasLtMatmulHeuristicResult_t res[8];int got=0;
  hipblasLtMatmulAlgoGetHeuristic(lt,op,lb,la,lc,lc,pref,8,res,&got);
  if(got<=0){printf("  [Lt no algo]\n");return -1;}
  float one=1,zero=0;
  auto run=[&](){hipblasLtMatmul(lt,op,&one,B,lb,A,la,&zero,C,lc,C,lc,&res[0].algo,ws,wsz,0);};
  for(int i=0;i<20;i++)run(); HCK(hipDeviceSynchronize());
  hipEvent_t a,b;hipEventCreate(&a);hipEventCreate(&b);hipEventRecord(a);
  for(int i=0;i<iters;i++)run();
  hipEventRecord(b);hipEventSynchronize(b);float ms;hipEventElapsedTime(&ms,a,b);return ms/iters;
}
int main(){
  hipblasHandle_t h;hipblasCreate(&h);
  hipblasLtHandle_t lt;hipblasLtCreate(&lt);
  void* ws;size_t wsz=32*1024*1024;HCK(hipMalloc(&ws,wsz));
  int shapes[][3]={{10,2048,2048},{10,4096,2048},{10,2048,4096},{10,1024,2048},{10,16384,2048},{10,2048,16384}};
  printf("M x N x K      rocBLAS(algo160)   hipBLASLt   speedup\n");
  for(auto&s:shapes){int M=s[0],N=s[1],K=s[2];
    std::vector<__hip_bfloat16> hz(1);
    __hip_bfloat16 *A,*B,*C;HCK(hipMalloc(&A,(size_t)M*K*2));HCK(hipMalloc(&B,(size_t)N*K*2));HCK(hipMalloc(&C,(size_t)M*N*2));
    HCK(hipMemset(A,0,(size_t)M*K*2));HCK(hipMemset(B,0,(size_t)N*K*2));
    float r=time_rocblas(h,M,N,K,A,B,C,300);
    float l=time_lt(lt,M,N,K,A,B,C,ws,wsz,300);
    printf("%2dx%6dx%-6d   %8.4f ms       %8.4f ms   %.2fx\n",M,N,K,r,l,l>0?r/l:0);
    hipFree(A);hipFree(B);hipFree(C);
  }
  return 0;
}
