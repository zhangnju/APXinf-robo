// Phase-0 (GEMM): confirm a FlyDSL-generated bf16 WMMA GEMM code object loads
// and binds in pure HIP, and that the runtime's view matches the .amdhsa ABI
// (LDS = 16896 B, max block = 256). This is what an ApxInf GEMM adapter does
// before launch: hipModuleLoad -> hipModuleGetFunction -> (marshal 168B kernarg,
// grid=(N/128,M/128), block=256, sharedMem=16896) -> hipModuleLaunchKernel.
#include <hip/hip_runtime.h>
#include <cstdio>
#define CHECK(x) do{hipError_t e=(x);if(e){fprintf(stderr,"HIP %d %s L%d\n",e,hipGetErrorString(e),__LINE__);return 1;}}while(0)
int main(int argc,char**argv){
  const char* hsaco = argc>1?argv[1]:"/home/flydsl_gemm_obj/wmma_gemm_0.hsaco";
  hipModule_t m; hipFunction_t f;
  CHECK(hipModuleLoad(&m,hsaco));
  CHECK(hipModuleGetFunction(&f,m,"wmma_gemm_kernel"));
  int lds=0,regs=0,maxt=0,localb=0;
  CHECK(hipFuncGetAttribute(&lds ,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES     ,f));
  CHECK(hipFuncGetAttribute(&regs,HIP_FUNC_ATTRIBUTE_NUM_REGS             ,f));
  CHECK(hipFuncGetAttribute(&maxt,HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,f));
  CHECK(hipFuncGetAttribute(&localb,HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES   ,f));
  printf("loaded 'wmma_gemm_kernel' from %s\n",hsaco);
  printf("  LDS(shared) = %d bytes   (ABI expects 16896)\n",lds);
  printf("  num_regs    = %d\n",regs);
  printf("  max_threads = %d         (ABI expects 256)\n",maxt);
  printf("  local_bytes = %d\n",localb);
  printf("  -> %s\n",(lds==16896 && maxt==256)?"MATCHES ABI: GEMM binds in pure HIP":"mismatch");
  hipModuleUnload(m);
  return (lds==16896 && maxt==256)?0:2;
}
