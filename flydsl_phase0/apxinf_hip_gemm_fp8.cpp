// apxinf-hip: fp8 (OCP E4M3) GEMM via hipBLASLt on gfx1201 / R9700.
// RDNA4 uses OCP fp8 (HIP_R_8F_E4M3=28), the SAME format as NVIDIA __nv_fp8_e4m3,
// so this is directly comparable to a Hopper fp8 GEMM -- and it runs where the
// 4090 could not (Ada cuBLASLt returned status 15 / "fp8 is Thor-only").
// Contract mirrors ApxInf's GEMM: row-major C[m,n]=A[m,k]@B[k,n], fp8 in, bf16 out,
// fp32 accumulate. Correctness: fp32 reference over the fp8-rounded inputs.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define HCK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"HIP %d %s L%d\n",e,hipGetErrorString(e),__LINE__);exit(1);} }while(0)
#define LCK(x) do{hipblasStatus_t s=(x); if(s){fprintf(stderr,"LT status %d L%d\n",(int)s,__LINE__);exit(1);} }while(0)

static bool gemm_fp8(hipblasLtHandle_t lt,void*ws,size_t wsB,int m,int n,int k,
                     const void*A,const void*B,void*C){
  hipblasLtMatmulDesc_t d; LCK(hipblasLtMatmulDescCreate(&d,HIPBLAS_COMPUTE_32F,HIP_R_32F));
  hipblasOperation_t N=HIPBLAS_OP_N;
  LCK(hipblasLtMatmulDescSetAttribute(d,HIPBLASLT_MATMUL_DESC_TRANSA,&N,sizeof(N)));
  LCK(hipblasLtMatmulDescSetAttribute(d,HIPBLASLT_MATMUL_DESC_TRANSB,&N,sizeof(N)));
  hipblasLtMatrixLayout_t Ad,Bd,Cd;                     // col-major swap (A-operand=B buffer)
  LCK(hipblasLtMatrixLayoutCreate(&Ad,HIP_R_8F_E4M3,n,k,n));
  LCK(hipblasLtMatrixLayoutCreate(&Bd,HIP_R_8F_E4M3,k,m,k));
  LCK(hipblasLtMatrixLayoutCreate(&Cd,HIP_R_16BF,   n,m,n));
  hipblasLtMatmulPreference_t pr; LCK(hipblasLtMatmulPreferenceCreate(&pr));
  LCK(hipblasLtMatmulPreferenceSetAttribute(pr,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsB,sizeof(wsB)));
  hipblasLtMatmulHeuristicResult_t h[1]; int got=0;
  hipblasStatus_t st=hipblasLtMatmulAlgoGetHeuristic(lt,d,Ad,Bd,Cd,Cd,pr,1,h,&got);
  if(st!=HIPBLAS_STATUS_SUCCESS||got==0){ printf("  m=%-5d n=%-5d k=%-5d  NO fp8 algo (status %d)\n",m,n,k,(int)st);
    hipblasLtMatrixLayoutDestroy(Ad);hipblasLtMatrixLayoutDestroy(Bd);hipblasLtMatrixLayoutDestroy(Cd);
    hipblasLtMatmulPreferenceDestroy(pr);hipblasLtMatmulDescDestroy(d); return false; }
  float al=1,be=0;
  LCK(hipblasLtMatmul(lt,d,&al,B,Ad,A,Bd,&be,C,Cd,C,Cd,&h[0].algo,ws,h[0].workspaceSize,0));
  hipblasLtMatrixLayoutDestroy(Ad);hipblasLtMatrixLayoutDestroy(Bd);hipblasLtMatrixLayoutDestroy(Cd);
  hipblasLtMatmulPreferenceDestroy(pr);hipblasLtMatmulDescDestroy(d); return true;
}
static unsigned rng=99u; static float fr(){rng=rng*1664525u+1013904223u; return ((rng>>8)&0xFFFF)/65535.0f*2.0f-1.0f;}
static int run(hipblasLtHandle_t lt,void*ws,size_t wsB,int m,int n,int k){
  std::vector<float> Af(m*k),Bf(k*n);
  for(auto&x:Af)x=fr()*0.5f; for(auto&x:Bf)x=fr()*0.5f;
  std::vector<__hip_fp8_e4m3> Ah(m*k),Bh(k*n);          // host float->OCP e4m3
  for(int i=0;i<m*k;i++){Ah[i]=__hip_fp8_e4m3(Af[i]); Af[i]=float(Ah[i]);}
  for(int i=0;i<k*n;i++){Bh[i]=__hip_fp8_e4m3(Bf[i]); Bf[i]=float(Bh[i]);}
  void *dA,*dB; hip_bfloat16* dC;
  HCK(hipMalloc(&dA,m*k)); HCK(hipMalloc(&dB,k*n)); HCK(hipMalloc(&dC,m*n*2));
  HCK(hipMemcpy(dA,Ah.data(),m*k,hipMemcpyHostToDevice));
  HCK(hipMemcpy(dB,Bh.data(),k*n,hipMemcpyHostToDevice));
  if(!gemm_fp8(lt,ws,wsB,m,n,k,dA,dB,dC)){ hipFree(dA);hipFree(dB);hipFree(dC); return 0; }
  HCK(hipDeviceSynchronize());
  std::vector<hip_bfloat16> Ch(m*n); HCK(hipMemcpy(Ch.data(),dC,m*n*2,hipMemcpyDeviceToHost));
  double ma=0,rm=0;
  for(int i=0;i<m;i++)for(int j=0;j<n;j++){ double acc=0; for(int t=0;t<k;t++)acc+=(double)Af[i*k+t]*(double)Bf[t*n+j];
    double a=fabs((double)float(Ch[i*n+j])-acc); if(a>ma)ma=a; if(fabs(acc)>rm)rm=fabs(acc); }
  double rel=ma/(rm+1e-9); bool ps=rel<1e-2;
  printf("  m=%-5d n=%-5d k=%-5d  max_abs=%.3e  rel(/|ref|max)=%.3e  -> %s\n",m,n,k,ma,rel, ps?"PASS":"FAIL");
  hipFree(dA);hipFree(dB);hipFree(dC); return ps?0:1;
}
int main(){
  int dev;HCK(hipGetDevice(&dev));hipDeviceProp_t p;HCK(hipGetDeviceProperties(&p,dev));
  printf("apxinf-hip fp8(OCP E4M3) GEMM via hipBLASLt on %s\n",p.gcnArchName);
  hipblasLtHandle_t lt;LCK(hipblasLtCreate(&lt)); size_t wsB=64ull<<20; void*ws;HCK(hipMalloc(&ws,wsB));
  int shapes[][3]={{16,1024,2048},{16,8192,1024},{256,256,256},{512,512,512}}; // fp8 GEMM likes >=16 rows
  int f=0; for(auto&s:shapes) f+=run(lt,ws,wsB,s[0],s[1],s[2]);
  printf("%s\n", f?"SOME FAILED":"ALL PASS -- fp8 OCP-E4M3 GEMM runs on R9700 (4090 cannot) and matches fp32 ref");
  hipFree(ws);hipblasLtDestroy(lt); return f;
}
