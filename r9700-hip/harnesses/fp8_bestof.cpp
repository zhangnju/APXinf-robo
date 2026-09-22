// Is the engine's fp8 GEMM slowness an algo-surfacing problem? The engine autotunes
// 32 heuristic candidates and benchmarks each. Here: for the dominant PI0.5 fp8
// shapes, time heuristic res[0] (naive) vs best-of-32 (what the engine effectively
// does) vs bf16. If best-of-32 already matches torch's fast fp8, the engine SHOULD
// match torch -> slowness is elsewhere (config/overhead). If best-of-32 is still
// slow, hipBLASLt's heuristic doesn't surface the fast algo on 7.2.4.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <vector>
#define HCK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"HIP %d L%d\n",e,__LINE__);exit(1);} }while(0)

static float time_algo(hipblasLtHandle_t lt,hipblasLtMatmulDesc_t op,
                       hipblasLtMatrixLayout_t lb,hipblasLtMatrixLayout_t la,hipblasLtMatrixLayout_t lc,
                       hipblasLtMatmulAlgo_t* algo,void*B,void*A,void*C,void*ws,size_t wsz,int it){
  float one=1,zero=0;
  auto run=[&](){return hipblasLtMatmul(lt,op,&one,B,lb,A,la,&zero,C,lc,C,lc,algo,ws,wsz,0);};
  for(int i=0;i<15;i++){ if(run()!=HIPBLAS_STATUS_SUCCESS) return -1; }
  HCK(hipDeviceSynchronize());
  hipEvent_t a,b;hipEventCreate(&a);hipEventCreate(&b);hipEventRecord(a);
  for(int i=0;i<it;i++)run();
  hipEventRecord(b);hipEventSynchronize(b);float ms;hipEventElapsedTime(&ms,a,b);return ms/it;
}
// returns best_ms for fp8 E4M3xE4M3. tn=false: engine's NN (weight [N,K] N-contig).
// tn=true: weight K-contiguous [K,N] with TRANSA=T (torch's fp8-preferred layout).
static float bench_fp8(hipblasLtHandle_t lt,int M,int N,int K,hipDataType outdt,bool tn,
                       void*A,void*B,void*C,void*ws,size_t wsz){
  hipblasLtMatmulDesc_t op; hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F);
  hipblasOperation_t N_=HIPBLAS_OP_N, T_=HIPBLAS_OP_T;
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,tn?&T_:&N_,sizeof(N_));
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&N_,sizeof(N_));
  hipblasLtMatrixLayout_t lb,la,lc;
  if(tn) hipblasLtMatrixLayoutCreate(&lb,HIP_R_8F_E4M3,K,N,K);   // weight [K,N] K-contig, op=T
  else   hipblasLtMatrixLayoutCreate(&lb,HIP_R_8F_E4M3,N,K,N);   // weight [N,K] N-contig, op=N
  hipblasLtMatrixLayoutCreate(&la,HIP_R_8F_E4M3,K,M,K);
  hipblasLtMatrixLayoutCreate(&lc,outdt,N,M,N);
  hipblasLtMatmulPreference_t pref;hipblasLtMatmulPreferenceCreate(&pref);
  hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsz,sizeof(wsz));
  hipblasLtMatmulHeuristicResult_t res[32];int got=0;
  hipblasLtMatmulAlgoGetHeuristic(lt,op,lb,la,lc,lc,pref,32,res,&got);
  float best=1e9;
  for(int i=0;i<got;i++){
    float t=time_algo(lt,op,lb,la,lc,&res[i].algo,B,A,C,ws,wsz,200);
    if(t>0&&t<best)best=t;
  }
  return best>1e8?-1:best;
}
static float bench_bf16(hipblasLtHandle_t lt,int M,int N,int K,void*A,void*B,void*C,void*ws,size_t wsz){
  hipblasLtMatmulDesc_t op; hipblasLtMatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F);
  hipblasOperation_t N_=HIPBLAS_OP_N;
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&N_,sizeof(N_));
  hipblasLtMatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&N_,sizeof(N_));
  hipblasLtMatrixLayout_t lb,la,lc;
  hipblasLtMatrixLayoutCreate(&lb,HIP_R_16BF,N,K,N);
  hipblasLtMatrixLayoutCreate(&la,HIP_R_16BF,K,M,K);
  hipblasLtMatrixLayoutCreate(&lc,HIP_R_16BF,N,M,N);
  hipblasLtMatmulPreference_t pref;hipblasLtMatmulPreferenceCreate(&pref);
  hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsz,sizeof(wsz));
  hipblasLtMatmulHeuristicResult_t res[8];int got=0;
  hipblasLtMatmulAlgoGetHeuristic(lt,op,lb,la,lc,lc,pref,8,res,&got);
  if(got<=0)return -1;
  float best=1e9;
  for(int i=0;i<got;i++){float t=time_algo(lt,op,lb,la,lc,&res[i].algo,B,A,C,ws,wsz,200);if(t>0&&t<best)best=t;}
  return best;
}
int main(){
  hipblasLtHandle_t lt;hipblasLtCreate(&lt);
  void* ws;size_t wsz=64*1024*1024;HCK(hipMalloc(&ws,wsz));
  int shapes[][3]={{10,2048,2048},{10,16384,2048},{512,4304,1152},{512,2048,2048},{512,16384,2048}};
  printf("  M x N x K      bf16(best)  fp8-NN(engine)  fp8-TN(K-contig)  NN-vs-bf16  TN-vs-bf16\n");
  for(auto&s:shapes){int M=s[0],N=s[1],K=s[2];
    void *Ab,*Bb,*Cb,*Af,*Bf,*Cf;
    HCK(hipMalloc(&Ab,(size_t)M*K*2));HCK(hipMalloc(&Bb,(size_t)N*K*2));HCK(hipMalloc(&Cb,(size_t)M*N*2));
    HCK(hipMalloc(&Af,(size_t)M*K));HCK(hipMalloc(&Bf,(size_t)N*K));HCK(hipMalloc(&Cf,(size_t)M*N*2));
    HCK(hipMemset(Ab,0,(size_t)M*K*2));HCK(hipMemset(Bb,0,(size_t)N*K*2));
    HCK(hipMemset(Af,0,(size_t)M*K));HCK(hipMemset(Bf,0,(size_t)N*K));
    float b=bench_bf16(lt,M,N,K,Ab,Bb,Cb,ws,wsz);
    float nn=bench_fp8(lt,M,N,K,HIP_R_16BF,false,Af,Bf,Cf,ws,wsz);
    float tn=bench_fp8(lt,M,N,K,HIP_R_16BF,true, Af,Bf,Cf,ws,wsz);
    printf("%4dx%6dx%-6d  %8.4f     %8.4f       %8.4f      %6.2fx     %6.2fx\n",M,N,K,b,nn,tn,
           nn>0?b/nn:0, tn>0?b/tn:0);
    hipFree(Ab);hipFree(Bb);hipFree(Cb);hipFree(Af);hipFree(Bf);hipFree(Cf);
  }
  return 0;
}
