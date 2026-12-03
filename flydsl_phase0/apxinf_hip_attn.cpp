// apxinf-hip Phase-2: MQA attention (action-stage) via a naive HIP kernel on
// gfx1201 / R9700. Reproduces ApxInf's mqa_bf16 contract (src/kernels/attention.rs):
//   Q:[Sq,H,D] bf16, K/V:[Sk,1,D] bf16 (kv_heads=1), non-causal,
//   scale = 1/sqrt(D), O[sq,h,:] = softmax(scale * Q[sq,h,:]·Kᵀ) · V , same layout as Q.
// This is the correctness baseline that replaces the split-KV FA2 path; CK fmha is the
// perf upgrade later. Validated against an fp32 reference over the bf16-rounded inputs.
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#define HCK(x) do{hipError_t e=(x); if(e){fprintf(stderr,"HIP %d %s L%d\n",e,hipGetErrorString(e),__LINE__);exit(1);} }while(0)

// One block per (h, sq); blockDim.x = D (256). thread d owns output dim d.
__global__ void mqa_kernel(const hip_bfloat16* Q, const hip_bfloat16* K, const hip_bfloat16* V,
                           hip_bfloat16* O, int Sq, int Sk, int H, int D, float scale)
{
  extern __shared__ float sh[];       // [D] q row, then [Sk] scores, then [D] reduction
  float* qsh    = sh;                 // D
  float* scores = sh + D;             // Sk
  float* red    = sh + D + Sk;        // D (block-reduce scratch)
  int h  = blockIdx.x % H;
  int sq = blockIdx.x / H;
  int d  = threadIdx.x;

  qsh[d] = (float)Q[(size_t)(sq*H + h)*D + d];
  __syncthreads();

  // scores[sk] = scale * dot(Q[sq,h,:], K[sk,:])
  for (int sk=0; sk<Sk; ++sk){
    red[d] = qsh[d] * (float)K[(size_t)sk*D + d];
    __syncthreads();
    for (int s=D/2; s>0; s>>=1){ if(d<s) red[d]+=red[d+s]; __syncthreads(); }
    if (d==0) scores[sk] = red[0]*scale;
    __syncthreads();
  }
  // softmax over scores (thread 0), write normalized probs back
  __shared__ float mx, sm;
  if (d==0){ float m=-1e30f; for(int sk=0;sk<Sk;++sk) m=fmaxf(m,scores[sk]);
             float s=0; for(int sk=0;sk<Sk;++sk){ float e=expf(scores[sk]-m); scores[sk]=e; s+=e; }
             mx=m; sm=s; }
  __syncthreads();
  // O[sq,h,d] = sum_sk (scores[sk]/sm) * V[sk,d]
  float acc=0;
  for (int sk=0; sk<Sk; ++sk) acc += scores[sk]*(float)V[(size_t)sk*D + d];
  O[(size_t)(sq*H + h)*D + d] = hip_bfloat16(acc / sm);
}

static unsigned rng=777u;
static float frand(){ rng=rng*1664525u+1013904223u; return ((rng>>8)&0xFFFF)/65535.0f*2.0f-1.0f; }

static int run_shape(int Sq,int Sk,int H,int D){
  float scale = 1.0f/sqrtf((float)D);
  std::vector<float> Qf(Sq*H*D), Kf(Sk*D), Vf(Sk*D);
  for(auto&x:Qf)x=frand()*0.3f; for(auto&x:Kf)x=frand()*0.3f; for(auto&x:Vf)x=frand()*0.3f;
  std::vector<hip_bfloat16> Qh(Sq*H*D),Kh(Sk*D),Vh(Sk*D);
  for(size_t i=0;i<Qf.size();++i){Qh[i]=hip_bfloat16(Qf[i]);Qf[i]=float(Qh[i]);}
  for(size_t i=0;i<Kf.size();++i){Kh[i]=hip_bfloat16(Kf[i]);Kf[i]=float(Kh[i]);}
  for(size_t i=0;i<Vf.size();++i){Vh[i]=hip_bfloat16(Vf[i]);Vf[i]=float(Vh[i]);}

  hip_bfloat16 *dQ,*dK,*dV,*dO;
  HCK(hipMalloc(&dQ,Qh.size()*2));HCK(hipMalloc(&dK,Kh.size()*2));HCK(hipMalloc(&dV,Vh.size()*2));HCK(hipMalloc(&dO,Qh.size()*2));
  HCK(hipMemcpy(dQ,Qh.data(),Qh.size()*2,hipMemcpyHostToDevice));
  HCK(hipMemcpy(dK,Kh.data(),Kh.size()*2,hipMemcpyHostToDevice));
  HCK(hipMemcpy(dV,Vh.data(),Vh.size()*2,hipMemcpyHostToDevice));
  size_t shbytes = (D + Sk + D)*sizeof(float);
  mqa_kernel<<<Sq*H, D, shbytes>>>(dQ,dK,dV,dO,Sq,Sk,H,D,scale);
  HCK(hipGetLastError()); HCK(hipDeviceSynchronize());
  std::vector<hip_bfloat16> Oh(Sq*H*D); HCK(hipMemcpy(Oh.data(),dO,Oh.size()*2,hipMemcpyDeviceToHost));

  // fp32 reference (same math, bf16-rounded inputs)
  double max_abs=0, ref_max=0;
  std::vector<float> s(Sk);
  for(int sq=0;sq<Sq;++sq) for(int h=0;h<H;++h){
    double m=-1e30; for(int sk=0;sk<Sk;++sk){ double dot=0; for(int d=0;d<D;++d) dot+=(double)Qf[(sq*H+h)*D+d]*(double)Kf[sk*D+d]; s[sk]=dot*scale; if(s[sk]>m)m=s[sk]; }
    double sum=0; for(int sk=0;sk<Sk;++sk){ s[sk]=expf(s[sk]-m); sum+=s[sk]; }
    for(int d=0;d<D;++d){ double acc=0; for(int sk=0;sk<Sk;++sk) acc+=s[sk]*(double)Vf[sk*D+d];
      acc/=sum; double got=(double)float(Oh[(sq*H+h)*D+d]);
      double a=fabs(got-acc); if(a>max_abs)max_abs=a; if(fabs(acc)>ref_max)ref_max=fabs(acc); }
  }
  double rel=max_abs/(ref_max+1e-9);
  bool pass=rel<2e-2;
  printf("  Sq=%-3d Sk=%-4d H=%d D=%d  max_abs=%.3e  rel(/|ref|max)=%.3e  -> %s\n",Sq,Sk,H,D,max_abs,rel, pass?"PASS":"FAIL");
  hipFree(dQ);hipFree(dK);hipFree(dV);hipFree(dO); return pass?0:1;
}
int main(){
  int dev; HCK(hipGetDevice(&dev)); hipDeviceProp_t p; HCK(hipGetDeviceProperties(&p,dev));
  printf("apxinf-hip MQA attention (naive HIP) on %s\n", p.gcnArchName);
  int f=0;
  f+=run_shape(10,522,8,256);   // PI0.5 2-view H10
  f+=run_shape(10,788,8,256);   // PI0.5 3-view H10
  f+=run_shape(10,64,8,256);    // short KV sanity
  f+=run_shape(1,522,8,256);    // single query
  printf("%s\n", f?"SOME SHAPES FAILED":"ALL SHAPES PASS -- naive HIP MQA matches fp32 ref within bf16 tolerance");
  return f?1:0;
}
