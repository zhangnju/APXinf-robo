// apxinf-hip Phase-3: custom kernels (RMSNorm, GELU-tanh, GEGLU) + dual-GEGLU
// (hipBLASLt GEMM + geglu) on gfx1201 / R9700, using ApxInf's exact math
// (kernels/custom/{normalization,activation}.cuh), validated vs fp32 reference.
//   RMSNorm : out[r,c] = in[r,c]/sqrt(mean_c(in^2)+eps) * w[c]
//   GELU    : gelu_pytorch_tanh  0.5x(1+tanh(0.7978845608*(x+0.044715 x^3)))
//   GEGLU   : gate_up[r, 2*inner] (first inner = gate, next inner = up) -> gelu_tanh(gate)*up
//   dualGEGLU: act[m,k] @ W[k,2*inner] -> gate_up ; then GEGLU -> out[m,inner]
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define HCK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"HIP %d %s L%d\n",e,hipGetErrorString(e),__LINE__);exit(1);} }while(0)
#define LCK(x) do{hipblasStatus_t s=(x); if(s){fprintf(stderr,"LT %d L%d\n",(int)s,__LINE__);exit(1);} }while(0)

__device__ __forceinline__ float gelu_tanh(float x){
  const float b=0.7978845608028654f, a=0.044715f;
  return 0.5f*x*(1.0f+tanhf(b*(x+a*x*x*x)));
}
// ApxInf rms_norm_bf16_kernel (one block per row, block reduces sum of squares)
__global__ void rms_norm_bf16(const hip_bfloat16* in,const hip_bfloat16* w,hip_bfloat16* out,int cols,float eps){
  int row=blockIdx.x, tid=threadIdx.x; size_t off=(size_t)row*cols;
  extern __shared__ float red[];
  float local=0; for(int c=tid;c<cols;c+=blockDim.x){ float v=(float)in[off+c]; local+=v*v; }
  red[tid]=local; __syncthreads();
  for(int s=blockDim.x/2;s>0;s>>=1){ if(tid<s) red[tid]+=red[tid+s]; __syncthreads(); }
  float inv=rsqrtf(red[0]/cols+eps);
  for(int c=tid;c<cols;c+=blockDim.x) out[off+c]=hip_bfloat16(((float)in[off+c])*inv*(float)w[c]);
}
__global__ void geglu_bf16(const hip_bfloat16* gate_up,hip_bfloat16* out,int rows,int inner){
  int idx=blockIdx.x*blockDim.x+threadIdx.x, n=rows*inner;
  if(idx>=n) return; int r=idx/inner, c=idx-r*inner; size_t base=(size_t)r*2*inner;
  float g=(float)gate_up[base+c], u=(float)gate_up[base+inner+c];
  out[(size_t)r*inner+c]=hip_bfloat16(gelu_tanh(g)*u);
}
// hipBLASLt row-major bf16 GEMM C[m,n]=A[m,k]@B[k,n] (from Phase-1)
static void lt_gemm(hipblasLtHandle_t lt,void* ws,size_t wsB,int m,int n,int k,const void*A,const void*B,void*C){
  hipblasLtMatmulDesc_t d; LCK(hipblasLtMatmulDescCreate(&d,HIPBLAS_COMPUTE_32F,HIP_R_32F));
  hipblasOperation_t N=HIPBLAS_OP_N; LCK(hipblasLtMatmulDescSetAttribute(d,HIPBLASLT_MATMUL_DESC_TRANSA,&N,sizeof(N)));
  LCK(hipblasLtMatmulDescSetAttribute(d,HIPBLASLT_MATMUL_DESC_TRANSB,&N,sizeof(N)));
  hipblasLtMatrixLayout_t Ad,Bd,Cd;
  LCK(hipblasLtMatrixLayoutCreate(&Ad,HIP_R_16BF,n,k,n));
  LCK(hipblasLtMatrixLayoutCreate(&Bd,HIP_R_16BF,k,m,k));
  LCK(hipblasLtMatrixLayoutCreate(&Cd,HIP_R_16BF,n,m,n));
  hipblasLtMatmulPreference_t pr; LCK(hipblasLtMatmulPreferenceCreate(&pr));
  LCK(hipblasLtMatmulPreferenceSetAttribute(pr,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wsB,sizeof(wsB)));
  hipblasLtMatmulHeuristicResult_t h[1]; int got=0;
  LCK(hipblasLtMatmulAlgoGetHeuristic(lt,d,Ad,Bd,Cd,Cd,pr,1,h,&got)); if(!got){fprintf(stderr,"no algo\n");exit(2);}
  float al=1,be=0;
  LCK(hipblasLtMatmul(lt,d,&al,B,Ad,A,Bd,&be,C,Cd,C,Cd,&h[0].algo,ws,h[0].workspaceSize,0));
  hipblasLtMatrixLayoutDestroy(Ad);hipblasLtMatrixLayoutDestroy(Bd);hipblasLtMatrixLayoutDestroy(Cd);
  hipblasLtMatmulPreferenceDestroy(pr);hipblasLtMatmulDescDestroy(d);
}
static unsigned rng=555u; static float fr(){rng=rng*1664525u+1013904223u; return ((rng>>8)&0xFFFF)/65535.0f*2.0f-1.0f;}
static double check(const std::vector<hip_bfloat16>&got,const std::vector<double>&ref){
  double ma=0,rm=0; for(size_t i=0;i<ref.size();++i){double a=fabs((double)float(got[i])-ref[i]); if(a>ma)ma=a; if(fabs(ref[i])>rm)rm=fabs(ref[i]);} return ma/(rm+1e-9);
}
int main(){
  int dev;HCK(hipGetDevice(&dev));hipDeviceProp_t p;HCK(hipGetDeviceProperties(&p,dev));
  printf("apxinf-hip custom kernels (RMSNorm/GELU/GEGLU/dual-GEGLU) on %s\n",p.gcnArchName);
  int fails=0;
  // ---- RMSNorm: rows=10, cols=2048 ----
  {int R=10,C=2048; float eps=1e-6f; std::vector<float> in(R*C),w(C);
   for(auto&x:in)x=fr(); for(auto&x:w)x=1.0f+0.1f*fr();
   std::vector<hip_bfloat16> ih(R*C),wh(C),oh(R*C); for(int i=0;i<R*C;i++){ih[i]=hip_bfloat16(in[i]);in[i]=float(ih[i]);} for(int i=0;i<C;i++){wh[i]=hip_bfloat16(w[i]);w[i]=float(wh[i]);}
   hip_bfloat16*di,*dw,*doo;HCK(hipMalloc(&di,R*C*2));HCK(hipMalloc(&dw,C*2));HCK(hipMalloc(&doo,R*C*2));
   HCK(hipMemcpy(di,ih.data(),R*C*2,hipMemcpyHostToDevice));HCK(hipMemcpy(dw,wh.data(),C*2,hipMemcpyHostToDevice));
   rms_norm_bf16<<<R,256,256*sizeof(float)>>>(di,dw,doo,C,eps);HCK(hipDeviceSynchronize());
   HCK(hipMemcpy(oh.data(),doo,R*C*2,hipMemcpyDeviceToHost));
   std::vector<double> ref(R*C); for(int r=0;r<R;r++){double s=0;for(int c=0;c<C;c++)s+=(double)in[r*C+c]*in[r*C+c]; double inv=1.0/sqrt(s/C+eps); for(int c=0;c<C;c++)ref[r*C+c]=in[r*C+c]*inv*w[c];}
   double rel=check(oh,ref); bool ps=rel<1e-2; fails+=!ps; printf("  RMSNorm   rows=%d cols=%d       rel=%.3e -> %s\n",R,C,rel,ps?"PASS":"FAIL");
   hipFree(di);hipFree(dw);hipFree(doo);}
  // ---- GEGLU standalone: rows=10, inner=2048 ----
  {int R=10,inner=2048; std::vector<float> gu(R*2*inner);
   for(auto&x:gu)x=fr()*2.0f; std::vector<hip_bfloat16> gh(R*2*inner),oh(R*inner); for(size_t i=0;i<gu.size();++i){gh[i]=hip_bfloat16(gu[i]);gu[i]=float(gh[i]);}
   hip_bfloat16*dg,*doo;HCK(hipMalloc(&dg,gh.size()*2));HCK(hipMalloc(&doo,R*inner*2));
   HCK(hipMemcpy(dg,gh.data(),gh.size()*2,hipMemcpyHostToDevice));
   int n=R*inner; geglu_bf16<<<(n+255)/256,256>>>(dg,doo,R,inner);HCK(hipDeviceSynchronize());
   HCK(hipMemcpy(oh.data(),doo,R*inner*2,hipMemcpyDeviceToHost));
   std::vector<double> ref(R*inner); auto gt=[](double x){const double b=0.7978845608028654,a=0.044715;return 0.5*x*(1+tanh(b*(x+a*x*x*x)));};
   for(int r=0;r<R;r++)for(int c=0;c<inner;c++)ref[r*inner+c]=gt((double)gu[(size_t)r*2*inner+c])*(double)gu[(size_t)r*2*inner+inner+c];
   double rel=check(oh,ref); bool ps=rel<2e-2; fails+=!ps; printf("  GEGLU     rows=%d inner=%d      rel=%.3e -> %s\n",R,inner,rel,ps?"PASS":"FAIL");
   hipFree(dg);hipFree(doo);}
  // ---- dual-GEGLU: act[m,k] @ W[k,2*inner] -> gate_up -> GEGLU -> out[m,inner] ----
  {int m=10,k=2048,inner=1024,N=2*inner;
   hipblasLtHandle_t lt;LCK(hipblasLtCreate(&lt)); size_t wsB=64ull<<20; void*ws;HCK(hipMalloc(&ws,wsB));
   std::vector<float> A(m*k),W(k*N); for(auto&x:A)x=fr()*0.1f; for(auto&x:W)x=fr()*0.1f;
   std::vector<hip_bfloat16> Ah(m*k),Wh(k*N),GUh(m*N),Oh(m*inner);
   for(int i=0;i<m*k;i++){Ah[i]=hip_bfloat16(A[i]);A[i]=float(Ah[i]);} for(int i=0;i<k*N;i++){Wh[i]=hip_bfloat16(W[i]);W[i]=float(Wh[i]);}
   hip_bfloat16*dA,*dW,*dGU,*dO;HCK(hipMalloc(&dA,m*k*2));HCK(hipMalloc(&dW,k*N*2));HCK(hipMalloc(&dGU,m*N*2));HCK(hipMalloc(&dO,m*inner*2));
   HCK(hipMemcpy(dA,Ah.data(),m*k*2,hipMemcpyHostToDevice));HCK(hipMemcpy(dW,Wh.data(),k*N*2,hipMemcpyHostToDevice));
   lt_gemm(lt,ws,wsB,m,N,k,dA,dW,dGU); HCK(hipDeviceSynchronize());
   int n=m*inner; geglu_bf16<<<(n+255)/256,256>>>(dGU,dO,m,inner); HCK(hipDeviceSynchronize());
   HCK(hipMemcpy(Oh.data(),dO,m*inner*2,hipMemcpyDeviceToHost));
   std::vector<double> ref(m*inner); auto gt=[](double x){const double b=0.7978845608028654,a=0.044715;return 0.5*x*(1+tanh(b*(x+a*x*x*x)));};
   for(int i=0;i<m;i++)for(int c=0;c<inner;c++){ double g=0,u=0; for(int t=0;t<k;t++){g+=(double)A[i*k+t]*W[t*N+c]; u+=(double)A[i*k+t]*W[t*N+inner+c];} ref[i*inner+c]=gt(g)*u; }
   double rel=check(Oh,ref); bool ps=rel<3e-2; fails+=!ps; printf("  dualGEGLU m=%d k=%d inner=%d  rel=%.3e -> %s\n",m,k,inner,rel,ps?"PASS":"FAIL");
   hipFree(dA);hipFree(dW);hipFree(dGU);hipFree(dO);hipFree(ws);hipblasLtDestroy(lt);}
  printf("%s\n", fails?"SOME FAILED":"ALL PASS -- custom kernels + dual-GEGLU match fp32 ref within bf16 tolerance");
  return fails?1:0;
}
