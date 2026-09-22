#!/bin/bash
# Phase-4 engine core: mechanically rename the apxinf-cuda crate's CUDA FFI to HIP.
# Targets specific identifiers (not a blind cuda->hip) so internal Cuda* struct
# names are left alone; only the FFI boundary + constants + device-attr values move.
set -u
S=/home/APXinf-robo-hip/apxinf/crates/apxinf-cuda/src
RS=$(find "$S" -name '*.rs')

# ── cuBLAS -> hipBLAS (types, fns, constants) ──
sed -i \
 -e 's/cublasHandle_t/hipblasHandle_t/g' \
 -e 's/cublasStatus_t/hipblasStatus_t/g' \
 -e 's/cublasOperation_t/hipblasOperation_t/g' \
 -e 's/cublasComputeType_t/hipblasComputeType_t/g' \
 -e 's/cublasCreate_v2/hipblasCreate/g' \
 -e 's/cublasDestroy_v2/hipblasDestroy/g' \
 -e 's/cublasSetStream_v2/hipblasSetStream/g' \
 -e 's/cublasGetVersion_v2/hipblasGetVersion/g' \
 -e 's/cublasSgemm_v2/hipblasSgemm/g' \
 -e 's/cublasGemmStridedBatchedEx/hipblasGemmStridedBatchedEx/g' \
 -e 's/cublasGemmEx/hipblasGemmEx/g' \
 -e 's/CUBLAS_STATUS_SUCCESS/HIPBLAS_STATUS_SUCCESS/g' \
 -e 's/CUBLAS_OP_N/HIPBLAS_OP_N/g' \
 -e 's/CUBLAS_OP_T/HIPBLAS_OP_T/g' \
 -e 's/CUBLAS_COMPUTE_32F/HIPBLAS_COMPUTE_32F/g' \
 -e 's/CUBLAS_COMPUTE_32I/HIPBLAS_COMPUTE_32I/g' \
 $RS

# ── CUDA datatype enum -> hipDataType (hipblas uses hipDataType, no _t) ──
sed -i -e 's/cudaDataType_t/hipDataType/g' \
 -e 's/CUDA_R_32F/HIP_R_32F/g' -e 's/CUDA_R_16F/HIP_R_16F/g' -e 's/CUDA_R_16BF/HIP_R_16BF/g' \
 -e 's/CUDA_R_8I/HIP_R_8I/g' -e 's/CUDA_R_32I/HIP_R_32I/g' \
 $RS

# ── CUDA runtime handle/type aliases ──
sed -i \
 -e 's/cudaError_t/hipError_t/g' \
 -e 's/cudaStream_t/hipStream_t/g' \
 -e 's/cudaEvent_t/hipEvent_t/g' \
 -e 's/cudaGraphExec_t/hipGraphExec_t/g' \
 -e 's/cudaGraph_t/hipGraph_t/g' \
 -e 's/cudaMemcpyKind/hipMemcpyKind/g' \
 -e 's/cudaStreamCaptureMode/hipStreamCaptureMode/g' \
 $RS

# ── CUDA runtime functions (note the renamed ones) ──
sed -i \
 -e 's/cudaHostAllocMapped/hipHostMallocMapped/g' -e 's/cudaHostAllocPortable/hipHostMallocPortable/g' \
 -e 's/cudaHostAllocWriteCombined/hipHostMallocWriteCombined/g' -e 's/cudaHostAllocDefault/hipHostMallocDefault/g' \
 -e 's/cudaHostGetDevicePointer/hipHostGetDevicePointer/g' \
 -e 's/cudaHostAlloc/hipHostMalloc/g' -e 's/cudaFreeHost/hipHostFree/g' \
 -e 's/cudaMallocManaged/hipMallocManaged/g' -e 's/cudaMalloc/hipMalloc/g' -e 's/cudaFree/hipFree/g' \
 -e 's/cudaMemcpyAsync/hipMemcpyAsync/g' -e 's/cudaMemcpy2DAsync/hipMemcpy2DAsync/g' -e 's/cudaMemcpy/hipMemcpy/g' \
 -e 's/cudaMemsetAsync/hipMemsetAsync/g' -e 's/cudaMemset/hipMemset/g' \
 -e 's/cudaStreamCreate/hipStreamCreate/g' -e 's/cudaStreamDestroy/hipStreamDestroy/g' \
 -e 's/cudaStreamSynchronize/hipStreamSynchronize/g' -e 's/cudaStreamBeginCapture/hipStreamBeginCapture/g' \
 -e 's/cudaStreamEndCapture/hipStreamEndCapture/g' \
 -e 's/cudaEventCreate/hipEventCreate/g' -e 's/cudaEventDestroy/hipEventDestroy/g' \
 -e 's/cudaEventRecord/hipEventRecord/g' -e 's/cudaEventSynchronize/hipEventSynchronize/g' \
 -e 's/cudaEventElapsedTime/hipEventElapsedTime/g' \
 -e 's/cudaDeviceSynchronize/hipDeviceSynchronize/g' -e 's/cudaDeviceGetAttribute/hipDeviceGetAttribute/g' \
 -e 's/cudaSetDevice/hipSetDevice/g' -e 's/cudaGetDeviceCount/hipGetDeviceCount/g' \
 -e 's/cudaRuntimeGetVersion/hipRuntimeGetVersion/g' \
 -e 's/cudaGetLastError/hipGetLastError/g' -e 's/cudaGetErrorString/hipGetErrorString/g' \
 -e 's/cudaProfilerStart/hipProfilerStart/g' -e 's/cudaProfilerStop/hipProfilerStop/g' \
 -e 's/cudaGraphInstantiate/hipGraphInstantiate/g' -e 's/cudaGraphLaunch/hipGraphLaunch/g' \
 -e 's/cudaGraphExecDestroy/hipGraphExecDestroy/g' -e 's/cudaGraphDestroy/hipGraphDestroy/g' \
 $RS

# ── CUDA runtime enum variants / constants ──
sed -i \
 -e 's/cudaMemcpyHostToDevice/hipMemcpyHostToDevice/g' -e 's/cudaMemcpyDeviceToHost/hipMemcpyDeviceToHost/g' \
 -e 's/cudaMemcpyDeviceToDevice/hipMemcpyDeviceToDevice/g' \
 -e 's/cudaStreamCaptureModeGlobal/hipStreamCaptureModeGlobal/g' \
 -e 's/cudaStreamCaptureModeThreadLocal/hipStreamCaptureModeThreadLocal/g' \
 -e 's/cudaStreamCaptureModeRelaxed/hipStreamCaptureModeRelaxed/g' \
 -e 's/CUDA_SUCCESS/HIP_SUCCESS/g' -e 's/cudaSuccess/hipSuccess/g' \
 $RS

# ── device-attribute enum VALUES differ on HIP (gfx1201-confirmed) ──
# CUDA 16/38/75/76 -> HIP 63/19/23/61
sed -i \
 -e 's/CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT: i32 = 16/HIP_DEV_ATTR_MULTIPROCESSOR_COUNT: i32 = 63/' \
 -e 's/CUDA_DEV_ATTR_L2_CACHE_SIZE: i32 = 38/HIP_DEV_ATTR_L2_CACHE_SIZE: i32 = 19/' \
 -e 's/CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: i32 = 75/HIP_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: i32 = 23/' \
 -e 's/CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: i32 = 76/HIP_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: i32 = 61/' \
 -e 's/CUDA_DEV_ATTR_/HIP_DEV_ATTR_/g' \
 $RS

echo "renamed $(echo "$RS" | wc -w) rust files"
grep -rlE 'cuda[A-Z]|cublas[A-Z]|CUBLAS_|CUDA_R_' "$S" 2>/dev/null | wc -l | xargs echo "files still with cuda/cublas FFI idents:"
