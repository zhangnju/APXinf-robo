#!/bin/bash
# Phase-4 build scaffold: hipify ApxInf's kernel/adapter layer and compile it for
# gfx1201 into a static archive (the HIP analog of libapxinf_kernels.a), applying
# the two standard CUDA->HIP fixes (warp 64-bit masks, fp8 e4m3_fnuz device casts).
# CUTLASS GEMM/FA adapters are intentionally excluded (replaced by hipBLASLt / CK / naive).
set -u
SRC=/home/APXinf-robo/apxinf/crates/apxinf-cuda
P=/home/apxinf_hip_build
rm -rf "$P"; mkdir -p "$P/kernels/custom" "$P/adapters"

# hipify custom kernels + the bf16/int8 adapters (skip cutlass_*, fa2_*)
for f in "$SRC"/kernels/custom/*.cuh; do hipify-perl "$f" > "$P/kernels/custom/$(basename "$f")" 2>/dev/null; done
for a in core_kernels_adapter custom_kernels static_bf16_adapter sampling_adapter cublas_adapter cublaslt_adapter w8a8_adapter; do
  [ -f "$SRC/adapters/$a.cu" ] && hipify-perl "$SRC/adapters/$a.cu" > "$P/adapters/$a.hip" 2>/dev/null
done

# fix 1: HIP warp-sync masks are 64-bit (literal and variable forms)
sed -i 's/_sync(0xffffffff,/_sync(0xffffffffffffffffULL,/g; s/_sync(mask,/_sync((unsigned long long)mask,/g' \
    "$P"/kernels/custom/*.cuh "$P"/adapters/*.hip
# fix 1b: rsqrtf is device-only on HIP -> host-safe form in the C-ABI adapters
sed -i 's/rsqrtf(/1.0f\/sqrtf(/g' "$P"/adapters/*.hip

# fix 2a: RDNA4 uses OCP fp8, NOT fnuz -- correct hipify-perl's stale default.
sed -i 's/__hip_fp8x2_e4m3_fnuz/__hip_fp8x2_e4m3/g; s/__hip_fp8_e4m3_fnuz/__hip_fp8_e4m3/g' \
    "$P"/kernels/custom/*.cuh "$P"/adapters/*.hip
# fix 2b: fp8 OCP e4m3 device-cast helpers (float ctor is host-only on ROCm)
cat > "$P/fp8_compat.h" <<'EOF'
#pragma once
#include <hip/hip_fp8.h>
#include <hip/hip_bf16.h>
__device__ __forceinline__ __hip_fp8_e4m3 apxinf_cvt_e4m3(float v){
  __hip_fp8_storage_t s=__hip_cvt_float_to_fp8(v,__HIP_SATFINITE,__HIP_E4M3);   // OCP e4m3 (RDNA4)
  return *reinterpret_cast<__hip_fp8_e4m3*>(&s); }
__device__ __forceinline__ __hip_fp8x2_e4m3 apxinf_cvt_e4m3x2(float2 v){
  __hip_fp8x2_storage_t s=__hip_cvt_float2_to_fp8x2(v,__HIP_SATFINITE,__HIP_E4M3);
  return *reinterpret_cast<__hip_fp8x2_e4m3*>(&s); }
// bf16 intrinsic name compat (CUDA rn-suffixed -> HIP names)
__device__ __forceinline__ __hip_bfloat16  __float2bfloat16_rn(float x){ return __float2bfloat16(x); }
__device__ __forceinline__ __hip_bfloat162 __floats2bfloat162_rn(float a,float b){ return __float22bfloat162_rn(make_float2(a,b)); }
EOF
sed -i 's/static_cast<__hip_fp8_e4m3>(/apxinf_cvt_e4m3(/g; s/static_cast<__hip_fp8x2_e4m3>(/apxinf_cvt_e4m3x2(/g; s/= __hip_fp8_e4m3(/= apxinf_cvt_e4m3(/g' \
    "$P"/kernels/custom/*.cuh "$P"/adapters/*.hip

# GEMM-based attention: replace naive mqa/mha kernels (82% of L1 time) with
# hipBLAS WMMA GEMM adapters. Rename the naive symbols out of the way + drop in ours.
sed -i 's/apxinf_static_mqa_bf16/apxinf_static_mqa_bf16_naive/g; s/apxinf_static_mha_bf16/apxinf_static_mha_bf16_naive/g' \
    "$P/adapters/static_bf16_adapter.hip"
# fp8-path f16 vision MHA (naive mha_flash_f16 was ~60% of fp8 L1) -> GEMM version in ours
sed -i 's/apxinf_static_mha_flash_f16/apxinf_static_mha_flash_f16_naive/g' \
    "$P/adapters/custom_kernels.hip"
cp /home/flydsl_phase0/hip_attn_gemm.hip "$P/adapters/hip_attn_gemm.hip"

# compile each adapter for gfx1201
cd "$P"
OK=0; FAIL=0; OBJS=""
for a in adapters/*.hip; do
  name=$(basename "$a" .hip)
  if hipcc -c "$a" -o "$name.o" --offload-arch=gfx1201 -std=c++17 -fPIC -include "$P/fp8_compat.h" -I"$P" -I/opt/rocm/include -I/opt/rocm/include/hipblas -I/opt/rocm/include/hipblaslt -I/opt/rocm/include/hipblas-common >"$name.log" 2>&1; then
    echo "  COMPILE OK   $name"; OK=$((OK+1)); OBJS="$OBJS $name.o"
  else
    echo "  COMPILE FAIL $name  -- $(grep -m1 -iE 'error:' "$name.log" | sed 's|.*error:|error:|' | cut -c1-90)"; FAIL=$((FAIL+1))
  fi
done
echo "SUMMARY: $OK adapters compiled, $FAIL failed"
if [ -n "$OBJS" ]; then
  /opt/rocm/llvm/bin/llvm-ar rcs libapxinf_hip_kernels.a $OBJS && echo "ARCHIVED: $(stat -c%s libapxinf_hip_kernels.a) bytes -> libapxinf_hip_kernels.a"
  # Also emit a shared lib (inherently PIC) for linking into apxinf_py.so.
  hipcc -shared $OBJS -o libapxinf_hip_kernels.so -L/opt/rocm/lib -lamdhip64 -lhipblas -lhipblaslt 2>/dev/null \
    && echo "SHARED: $(stat -c%s libapxinf_hip_kernels.so) bytes -> libapxinf_hip_kernels.so"
fi
