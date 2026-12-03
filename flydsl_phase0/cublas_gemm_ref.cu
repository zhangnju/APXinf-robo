// 4090 cross-check for the apxinf-hip GEMM: run ApxInf's EXACT cublasGemmEx bf16
// path (src/cublas.rs::gemm) with the SAME inputs/shapes/reference as the R9700
// hipBLASLt harness, so the per-shape bf16 errors can be compared directly.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

#define CK(x) do{cudaError_t e=(x); if(e){fprintf(stderr,"CUDA %d %s L%d\n",e,cudaGetErrorString(e),__LINE__);exit(1);} }while(0)
#define BK(x) do{cublasStatus_t s=(x); if(s){fprintf(stderr,"cublas %d L%d\n",(int)s,__LINE__);exit(1);} }while(0)

static uint16_t f2bf16(float f){ uint32_t u; memcpy(&u,&f,4); uint32_t lsb=(u>>16)&1u; u+=0x7fffu+lsb; return (uint16_t)(u>>16); }
static float bf162f(uint16_t h){ uint32_t u=((uint32_t)h)<<16; float f; memcpy(&f,&u,4); return f; }

static unsigned rng=12345u;
static float frand(){ rng=rng*1664525u+1013904223u; return ((rng>>8)&0xFFFF)/65535.0f*2.0f-1.0f; }

static int run_shape(cublasHandle_t h,int m,int n,int k){
  std::vector<float> Af(m*k),Bf(k*n);
  for(auto&x:Af)x=frand()*0.1f; for(auto&x:Bf)x=frand()*0.1f;
  std::vector<uint16_t> Ah(m*k),Bh(k*n);
  for(int i=0;i<m*k;i++){Ah[i]=f2bf16(Af[i]);Af[i]=bf162f(Ah[i]);}
  for(int i=0;i<k*n;i++){Bh[i]=f2bf16(Bf[i]);Bf[i]=bf162f(Bh[i]);}
  __nv_bfloat16 *dA,*dB,*dC;
  CK(cudaMalloc(&dA,m*k*2));CK(cudaMalloc(&dB,k*n*2));CK(cudaMalloc(&dC,m*n*2));
  CK(cudaMemcpy(dA,Ah.data(),m*k*2,cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dB,Bh.data(),k*n*2,cudaMemcpyHostToDevice));
  float alpha=1.f,beta=0.f;
  // exact ApxInf call: cublasGemmEx(N,N, n,m,k, B,16BF,n, A,16BF,k, C,16BF,n, COMPUTE_32F)
  BK(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N, n,m,k, &alpha,
                  dB,CUDA_R_16BF,n, dA,CUDA_R_16BF,k, &beta,
                  dC,CUDA_R_16BF,n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  CK(cudaDeviceSynchronize());
  std::vector<uint16_t> Ch(m*n); CK(cudaMemcpy(Ch.data(),dC,m*n*2,cudaMemcpyDeviceToHost));
  double max_abs=0,ref_max=0;
  for(int i=0;i<m;i++)for(int j=0;j<n;j++){
    double acc=0; for(int t=0;t<k;t++)acc+=(double)Af[i*k+t]*(double)Bf[t*n+j];
    double got=(double)bf162f(Ch[i*n+j]); double a=fabs(got-acc);
    if(a>max_abs)max_abs=a; if(fabs(acc)>ref_max)ref_max=fabs(acc);
  }
  double rel=max_abs/(ref_max+1e-9);
  printf("  m=%-5d n=%-5d k=%-5d  max_abs=%.3e  rel(/|ref|max)=%.3e  -> %s\n",m,n,k,max_abs,rel, rel<1e-2?"PASS":"FAIL");
  cudaFree(dA);cudaFree(dB);cudaFree(dC); return rel<1e-2?0:1;
}
int main(){
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
  printf("4090 cross-check: cublasGemmEx bf16 (ApxInf's path) on %s\n",p.name);
  cublasHandle_t h; BK(cublasCreate(&h));
  int shapes[][3]={{10,1024,2048},{10,8192,1024},{10,1024,4096},{10,32,1024},{256,256,256},{512,512,512}};
  int f=0; for(auto&s:shapes) f+=run_shape(h,s[0],s[1],s[2]);
  printf("%s\n", f?"FAIL":"cuBLAS bf16 errors -- compare to R9700 hipBLASLt table");
  cublasDestroy(h); return f;
}
