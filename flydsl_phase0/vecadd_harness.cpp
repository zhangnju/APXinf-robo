// Phase-0 proof: launch a FlyDSL-generated kernel from a pure-HIP C++ program,
// exactly the way an ApxInf C-ABI adapter would (no Python / no FlyDSL at run time).
//
//   FlyDSL (Python DSL) --compile--> gfx1201 code object (vecadd_0.hsaco)
//   here: hipModuleLoad -> hipModuleGetFunction -> marshal kernargs -> hipModuleLaunchKernel
//
// Kernarg ABI (from the kernel's .amdhsa metadata, kernarg_segment_size=44):
//   [A_ptr : 8][A_size i32 : 4][B_ptr : 8][B_size i32 : 4][C_ptr : 8][C_size i32 : 4]
// block = 256 (known_block_size), tile = 1024 elems/block, LDS = 0.

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#define CHECK(x) do { hipError_t e=(x); if(e!=hipSuccess){                     \
  fprintf(stderr,"HIP error %d (%s) at line %d\n",e,hipGetErrorString(e),__LINE__); \
  return 1; } } while(0)

int main(int argc, char** argv) {
  const char* hsaco = (argc > 1) ? argv[1] : "/home/flydump/vecadd_0.hsaco";
  const char* kname = "vecAddKernel_0";
  const int   N     = 1024 * 1024;          // multiple of tile(1024)
  const int   TILE  = 1024;                 // elems per block (from the kernel)
  const int   BLOCK = 256;                  // known_block_size
  const size_t bytes = (size_t)N * sizeof(float);

  float *hA=(float*)malloc(bytes), *hB=(float*)malloc(bytes), *hC=(float*)malloc(bytes);
  for (int i=0;i<N;i++){ hA[i]=i*0.5f; hB[i]=-i*0.25f; hC[i]=-999.0f; }

  float *dA,*dB,*dC;
  CHECK(hipMalloc(&dA,bytes)); CHECK(hipMalloc(&dB,bytes)); CHECK(hipMalloc(&dC,bytes));
  CHECK(hipMemcpy(dA,hA,bytes,hipMemcpyHostToDevice));
  CHECK(hipMemcpy(dB,hB,bytes,hipMemcpyHostToDevice));

  hipModule_t   mod;
  hipFunction_t fn;
  CHECK(hipModuleLoad(&mod, hsaco));
  CHECK(hipModuleGetFunction(&fn, mod, kname));
  printf("loaded '%s' from %s\n", kname, hsaco);

  // Marshal the 44-byte kernarg buffer at the exact metadata offsets.
  unsigned char kargs[44];
  memset(kargs, 0, sizeof(kargs));
  int sz = N;
  memcpy(kargs +  0, &dA, 8);  memcpy(kargs +  8, &sz, 4);
  memcpy(kargs + 16, &dB, 8);  memcpy(kargs + 24, &sz, 4);
  memcpy(kargs + 32, &dC, 8);  memcpy(kargs + 40, &sz, 4);

  size_t argsize = sizeof(kargs);
  void* config[] = {
    HIP_LAUNCH_PARAM_BUFFER_POINTER, kargs,
    HIP_LAUNCH_PARAM_BUFFER_SIZE,    &argsize,
    HIP_LAUNCH_PARAM_END
  };

  int grid = N / TILE;   // one block per 1024-elem tile
  CHECK(hipModuleLaunchKernel(fn, grid,1,1, BLOCK,1,1,
                              /*sharedMem*/0, /*stream*/0,
                              /*kernelParams*/nullptr, /*extra*/config));
  CHECK(hipDeviceSynchronize());
  CHECK(hipMemcpy(hC,dC,bytes,hipMemcpyDeviceToHost));

  double maxerr=0.0; int bad=-1;
  for (int i=0;i<N;i++){ double e=fabs((double)hC[i]-((double)hA[i]+(double)hB[i]));
                         if (e>maxerr){ maxerr=e; if(e>1e-4&&bad<0) bad=i; } }
  printf("grid=%d block=%d N=%d  max_error=%.3e  ->  %s\n",
         grid, BLOCK, N, maxerr, (maxerr<1e-4? "PASS":"FAIL"));
  if (bad>=0) printf("first bad idx %d: got %g expected %g\n", bad, hC[bad], hA[bad]+hB[bad]);

  hipModuleUnload(mod); hipFree(dA); hipFree(dB); hipFree(dC);
  free(hA); free(hB); free(hC);
  return (maxerr<1e-4)?0:2;
}
