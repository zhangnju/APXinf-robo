// Strided-batched GEMM MHA at the exact PI0.5 vision shape (T=256,H=16,D=72,B=2).
// Batches over H heads (uniform stride D between heads within a batch b), loops b.
// Goal: 2 QK + 2 softmax + 2 PV per layer instead of 64 tiny GEMMs. Validate numerics.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#define HCK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"HIP %d %s L%d\n",e,hipGetErrorString(e),__LINE__);exit(1);} }while(0)
#define BK(x,tag) do{hipblasStatus_t s=(x); if(s){fprintf(stderr,"hipblas FAIL %d at %s L%d\n",(int)s,tag,__LINE__);exit(1);} else fprintf(stderr,"ok %s\n",tag);}while(0)
__global__ void softmax_scale(const float* sc,__hip_bfloat16* pr,int rows,int cols,float scale){
  int r=blockIdx.x;if(r>=rows)return;int tid=threadIdx.x;extern __shared__ float sh[];const float* row=sc+(size_t)r*cols;
  float m=-1e30f;for(int c=tid;c<cols;c+=blockDim.x)m=fmaxf(m,row[c]*scale);sh[tid]=m;__syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){if(tid<s)sh[tid]=fmaxf(sh[tid],sh[tid+s]);__syncthreads();}m=sh[0];__syncthreads();
  float sum=0;for(int c=tid;c<cols;c+=blockDim.x)sum+=expf(row[c]*scale-m);sh[tid]=sum;__syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){if(tid<s)sh[tid]+=sh[tid+s];__syncthreads();}sum=sh[0];
  for(int c=tid;c<cols;c+=blockDim.x)pr[(size_t)r*cols+c]=__hip_bfloat16(expf(row[c]*scale-m)/sum);}
static unsigned rng=3u;static float fr(){rng=rng*1664525u+1013904223u;return((rng>>8)&0xFFFF)/65535.f*2-1;}
int main(){
  hipDeviceProp_t p;HCK(hipGetDeviceProperties(&p,0));printf("strided MHA on %s\n",p.gcnArchName);
  hipblasHandle_t h;BK(hipblasCreate(&h),"create");
  int B=2,T=256,H=16,D=72; float scale=1.f/sqrtf((float)D),one=1,zero=0;
  int lead=H*D; long N=(long)B*T*H*D;
  std::vector<float> Qf(N),Kf(N),Vf(N);
  for(auto&x:Qf)x=fr()*0.3f;for(auto&x:Kf)x=fr()*0.3f;for(auto&x:Vf)x=fr()*0.3f;
  std::vector<__hip_bfloat16> Qh(N),Kh(N),Vh(N);
  for(long i=0;i<N;i++){Qh[i]=__hip_bfloat16(Qf[i]);Qf[i]=float(Qh[i]);Kh[i]=__hip_bfloat16(Kf[i]);Kf[i]=float(Kh[i]);Vh[i]=__hip_bfloat16(Vf[i]);Vf[i]=float(Vh[i]);}
  __hip_bfloat16 *dQ,*dK,*dV,*dO,*dP;float* dS;
  HCK(hipMalloc(&dQ,N*2));HCK(hipMalloc(&dK,N*2));HCK(hipMalloc(&dV,N*2));HCK(hipMalloc(&dO,N*2));
  HCK(hipMalloc(&dS,(size_t)H*T*T*4));HCK(hipMalloc(&dP,(size_t)H*T*T*2));
  HCK(hipMemcpy(dQ,Qh.data(),N*2,hipMemcpyHostToDevice));HCK(hipMemcpy(dK,Kh.data(),N*2,hipMemcpyHostToDevice));HCK(hipMemcpy(dV,Vh.data(),N*2,hipMemcpyHostToDevice));
  long strideHead=D, strideS=(long)T*T; auto ALGO=(hipblasGemmAlgo_t)160;
  for(int b=0;b<B;b++){
    const __hip_bfloat16* Qb=dQ+(size_t)b*T*H*D;
    const __hip_bfloat16* Kb=dK+(size_t)b*T*H*D;
    const __hip_bfloat16* Vb=dV+(size_t)b*T*H*D;
    __hip_bfloat16* Ob=dO+(size_t)b*T*H*D;
    // scores[h][T,T] = Qb_h[T,D] @ Kb_h[T,D]^T   (per head, batched over H)
    BK(hipblasGemmStridedBatchedEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,T,T,D,&one,
        Kb,HIP_R_16BF,lead,strideHead, Qb,HIP_R_16BF,lead,strideHead,
        &zero, dS,HIP_R_32F,T,strideS, H, HIPBLAS_COMPUTE_32F,ALGO),"QK");
    softmax_scale<<<H*T,256,256*sizeof(float)>>>(dS,dP,H*T,T,scale);HCK(hipGetLastError());
    // Ob_h[T,D] = probs_h[T,T] @ Vb_h[T,D]
    BK(hipblasGemmStridedBatchedEx(h,HIPBLAS_OP_N,HIPBLAS_OP_N,D,T,T,&one,
        Vb,HIP_R_16BF,lead,strideHead, dP,HIP_R_16BF,T,strideS,
        &zero, Ob,HIP_R_16BF,lead,strideHead, H, HIPBLAS_COMPUTE_32F,ALGO),"PV");
  }
  HCK(hipDeviceSynchronize());
  std::vector<__hip_bfloat16> Oh(N);HCK(hipMemcpy(Oh.data(),dO,N*2,hipMemcpyDeviceToHost));
  // fp32 ref
  double ma=0,rm=0;std::vector<float> sc(T);
  for(int b=0;b<B;b++)for(int hh=0;hh<H;hh++)for(int tq=0;tq<T;tq++){
    double mx=-1e30;for(int tk=0;tk<T;tk++){double d=0;for(int e=0;e<D;e++)d+=(double)Qf[((b*T+tq)*H+hh)*D+e]*Kf[((b*T+tk)*H+hh)*D+e];sc[tk]=d*scale;if(sc[tk]>mx)mx=sc[tk];}
    double sm=0;for(int tk=0;tk<T;tk++){sc[tk]=exp(sc[tk]-mx);sm+=sc[tk];}
    for(int e=0;e<D;e++){double o=0;for(int tk=0;tk<T;tk++)o+=sc[tk]*Vf[((b*T+tk)*H+hh)*D+e];o/=sm;double a=fabs(o-(double)float(Oh[((b*T+tq)*H+hh)*D+e]));if(a>ma)ma=a;if(fabs(o)>rm)rm=fabs(o);}}
  double rel=ma/(rm+1e-9);printf("strided MHA numerics: max_abs=%.3e rel=%.3e -> %s\n",ma,rel,rel<2e-2?"PASS":"FAIL");
  // timing (full B loop = one layer's MHA)
  for(int i=0;i<10;i++)for(int b=0;b<B;b++){const __hip_bfloat16*Qb=dQ+(size_t)b*T*H*D,*Kb=dK+(size_t)b*T*H*D,*Vb=dV+(size_t)b*T*H*D;__hip_bfloat16*Ob=dO+(size_t)b*T*H*D;
    hipblasGemmStridedBatchedEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,T,T,D,&one,Kb,HIP_R_16BF,lead,strideHead,Qb,HIP_R_16BF,lead,strideHead,&zero,dS,HIP_R_32F,T,strideS,H,HIPBLAS_COMPUTE_32F,ALGO);
    softmax_scale<<<H*T,256,256*sizeof(float)>>>(dS,dP,H*T,T,scale);
    hipblasGemmStridedBatchedEx(h,HIPBLAS_OP_N,HIPBLAS_OP_N,D,T,T,&one,Vb,HIP_R_16BF,lead,strideHead,dP,HIP_R_16BF,T,strideS,&zero,Ob,HIP_R_16BF,lead,strideHead,H,HIPBLAS_COMPUTE_32F,ALGO);}
  HCK(hipDeviceSynchronize());
  hipEvent_t a,bb;hipEventCreate(&a);hipEventCreate(&bb);hipEventRecord(a);
  for(int i=0;i<100;i++)for(int b=0;b<B;b++){const __hip_bfloat16*Qb=dQ+(size_t)b*T*H*D,*Kb=dK+(size_t)b*T*H*D,*Vb=dV+(size_t)b*T*H*D;__hip_bfloat16*Ob=dO+(size_t)b*T*H*D;
    hipblasGemmStridedBatchedEx(h,HIPBLAS_OP_T,HIPBLAS_OP_N,T,T,D,&one,Kb,HIP_R_16BF,lead,strideHead,Qb,HIP_R_16BF,lead,strideHead,&zero,dS,HIP_R_32F,T,strideS,H,HIPBLAS_COMPUTE_32F,ALGO);
    softmax_scale<<<H*T,256,256*sizeof(float)>>>(dS,dP,H*T,T,scale);
    hipblasGemmStridedBatchedEx(h,HIPBLAS_OP_N,HIPBLAS_OP_N,D,T,T,&one,Vb,HIP_R_16BF,lead,strideHead,dP,HIP_R_16BF,T,strideS,&zero,Ob,HIP_R_16BF,lead,strideHead,H,HIPBLAS_COMPUTE_32F,ALGO);}
  hipEventRecord(bb);hipEventSynchronize(bb);float ms;hipEventElapsedTime(&ms,a,bb);
  printf("  strided MHA: %.4f ms/layer (per-head loop was launch-bound ~naive)\n",ms/100);
  return rel<2e-2?0:1;
}
