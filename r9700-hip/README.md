# ApxInf PI0.5 on AMD R9700 (RDNA4 / gfx1201) — HIP port + latency optimizations

This directory captures the work to run the ApxInf PI0.5 VLA engine on the AMD
Radeon AI PRO **R9700 (Navi 48, RDNA4, gfx1201)** via a CUDA→HIP port, plus the
optimizations that took the L1 latency from **320 ms → 53 ms (~6x)** and made
**fp8 beat bf16**.

The same optimizations apply unchanged to any gfx1201 card (e.g. the 16 GB
**RX 9070 XT** — same Navi 48 die; ~5 GB fp8 / ~8 GB bf16 footprint fits easily).

## Results (L1 = full model inference, `--views 2 --token-count 10 --action-horizon 10 --num-flow-steps 10`)

| Config | R9700 L1 | vs 4090 (34.7 ms) |
|---|---|---|
| naive eager baseline (first working HIP port) | 320 ms | 9.2x |
| bf16 + GEMM attention + HIP graph capture | 67 ms | 1.93x |
| **fp8 + GEMM attention + graph + TN weight layout** | **53 ms** | **1.53x** |

Reference bf16 GEMM throughput: R9700 ≈ 125 TFLOPS vs 4090 ≈ 167 TFLOPS (~0.75x);
the latency gap is dominated by memory bandwidth (640 vs 1008 GB/s), which is why
fp8 (halved weight bytes) wins.

## What's in here

```
r9700-hip/
  README.md                     this file
  patches/                      the source changes (all applied to ../apxinf)
    01-fp8-tn-cublaslt_adapter.diff   fp8 GEMM NN→TN weight layout (the fp8 win)
    02-pi05-graph-gate.diff           APXINF_PI05_NO_GRAPH env gate
    03-tactics-rocm-fallback.diff     _tactics.py: query GPU arch via torch on ROCm
    04-dual-target-cfg-gate.diff      apxinf-cuda → dual-target CUDA/HIP from one source
  hip-kernels/
    hip_attn_gemm.hip           GEMM-based attention adapters (replaces the naive
                                mqa/mha kernels); built into libapxinf_hip_kernels.so
  scripts/
    port_rust.sh                mechanical CUDA→HIP rename of the apxinf-cuda crate
    build_hip.rs                the crate's build.rs, retargeted to hipcc/gfx1201
    hipbuild.sh                 hipify + compile the C/CUDA kernel+adapter layer → .so
  harnesses/                    standalone validation/microbenchmarks (see below)
```

The 3 patches in `patches/` are **already applied** to `../apxinf` (the submodule
shows them as modified) — they are cross-platform source improvements that also
benefit the CUDA build. The rest (HIP port + attention .so) is gfx1201-specific.

## The three source changes (patches/)

1. **fp8 TN weight layout** (`cublaslt_adapter.cu`, the big fp8 win). The fp8 GEMM
   stored the weight **N-contiguous** (`[N,K]`, TRANSA=N) which forces slow fp8
   kernels on gfx1201 (2-3x slower than bf16 for M=512). Switching to the
   **K-contiguous "TN" layout** (`[K,N]`, TRANSA=T — the fp8-preferred layout torch
   uses) makes fp8 1.5-2x *faster* than bf16. Implemented for the plain + bias +
   residual GEMM variants via an `apxinf_tn_transpose_e4m3` kernel + a `tn_weight`
   helper that transposes each static weight **in place, once** at warmup (temp
   freed → no memory doubling; guarded against stream capture). Correctness is
   validated by the engine's own fp8 autotune (dequantized-reference compare) and
   bit-exact in `harnesses/fp8_tn_verify.cpp`.
2. **PI0.5 graph-capture gate** (`vla_runtime.rs`). `APXINF_PI05_NO_GRAPH=1` skips
   the capture attempt (debug/fallback switch). Not needed for normal runs — HIP
   graph capture WORKS after the attention sync fix (see below).
3. **ROCm tactic fallback** (`_tactics.py`). On ROCm there's no libcudart, so
   `cuda_sm` falls back to `torch.cuda.get_device_capability`.

## Dual-target crate (patch 04) — the clean merge, VERIFIED

`apxinf-cuda` now builds for **both CUDA and HIP from one source** — no sed-fork.
The trick: keep the `cuda*`/`cublas*` **names** as neutral identifiers everywhere,
and cfg-gate only the three things that actually differ, behind a build.rs-set
`apxinf_hip` cfg:

1. **FFI symbol link-names** — `#[cfg_attr(apxinf_hip, link_name = "hipMalloc")]`
   on each vendor extern fn (33 in cuda.rs, 7 in cublas.rs, 4 in driver.rs). Our
   own `apxinf_static_*` adapter symbols are identical on both → untouched. So is
   all of `cublaslt.rs`/`custom.rs` (they only declare `apxinf_static_*`).
2. **Enum VALUES** — cfg-duplicated: `CUBLAS_OP_N` 0→111, `OP_T` 1→112,
   `COMPUTE_32F` 68→2, `COMPUTE_32I` 72→9, device-attrs 16/38/75/76→63/19/23/61,
   GEMM algo −1/99→160. `hipDataType` values match CUDA (no gate). Callers use the
   same `CUBLAS_OP_N` name on both targets.
3. **build.rs** — `main()` dispatches: `APXINF_TARGET_HIP=1` → `hip_build()` (sets
   `apxinf_hip` cfg, links the prebuilt `.so` + amdhip64/hipblas/hipblaslt); else
   `cuda_build()` (the original nvcc/cutlass logic, unchanged). The `version()`
   stub is cfg-gated too (hipBLAS has no GetVersion → return 100000).

**Result:** the `not(apxinf_hip)` path is byte-for-byte the original CUDA behavior;
the `apxinf_hip` path is HIP. The rest of the crate (`context.rs`, `buffer.rs`,
`graph.rs`, `kernels/*`) is UNCHANGED — it calls the FFI by neutral name and works
on both. **Verified: `APXINF_TARGET_HIP=1` build → fp8 53.3 ms / bf16 71.5 ms on
the R9700**, identical to the old sed-fork. (CUDA-path build should be re-checked
on an NVIDIA box, but it's the original code + inert cfg attrs by construction.)

The C kernel/adapter layer is still hipified separately by `hipbuild.sh` into
`libapxinf_hip_kernels.so` (hipify-perl + fixes: warp masks 32→64-bit, `rsqrtf`→
`1.0f/sqrtf`, **RDNA4 fp8 = OCP `__hip_fp8_e4m3` NOT fnuz**, bf16 intrinsics; renames
the naive `mqa/mha` symbols out and links `hip_attn_gemm.hip`). The `.cu` sources
compile as-is for CUDA (nvcc). `scripts/port_rust.sh` + `scripts/build_hip.rs` are
kept for reference — they were the original sed-fork approach, now superseded by
the cfg-gated crate (patch 04).

### Build & run for HIP (gfx1201, ROCm 7.2.4)

```bash
cd flydsl_phase0 && bash hipbuild.sh          # → /home/apxinf_hip_build/libapxinf_hip_kernels.so
cd apxinf/crates/apxinf-py
APXINF_TARGET_HIP=1 APXINF_HIP_KERNEL_DIR=/home/apxinf_hip_build ROCM_PATH=/opt/rocm \
  maturin build --release --features cuda --skip-auditwheel
pip install --force-reinstall --no-deps ../../target/wheels/apxinf_py-*.whl
```
(For CUDA, drop `APXINF_TARGET_HIP` — the same source builds with nvcc.)

## Build & run (on a gfx1201 box, ROCm 7.2.4, from the ported tree)

```bash
# build the kernel .so (after editing hip_attn_gemm.hip or cublaslt_adapter.cu)
cd flydsl_phase0 && bash hipbuild.sh          # → /home/apxinf_hip_build/libapxinf_hip_kernels.so

# build the engine wheel (after a Rust change)
cd apxinf/crates/apxinf-py
LD_LIBRARY_PATH=/home/apxinf_hip_build APXINF_KERNEL_LIB_DIR=/home/apxinf_hip_build \
  maturin build --release --features cuda --skip-auditwheel
pip install --force-reinstall --no-deps ../../target/wheels/apxinf_py-*.whl

# run the benchmarks
export LD_LIBRARY_PATH=/home/apxinf_hip_build:$LD_LIBRARY_PATH
# bf16 (67 ms):
python scripts/bench_pi05.py --random-weights --precision bf16 --layer l1 \
  --views 2 --token-count 10 --action-horizon 10 --num-flow-steps 10 --warmup 10 --samples 100 --autotune
# fp8 (53 ms): add the FA2-direct-off flag (routes fp8 attention through mqa_f16, not the SM100 CUTLASS FA2)
APXINF_PI05_FA2_DIRECT_E4M3=off python scripts/bench_pi05.py --random-weights --precision fp8 --layer l1 \
  --views 2 --token-count 10 --action-horizon 10 --num-flow-steps 10 --warmup 10 --samples 100 --autotune
```

## Key techniques (the 320→53 ms journey)

1. **GEMM-based attention** (`hip_attn_gemm.hip`). The naive `mqa/mha` kernels
   (serial over key tokens) were ~82% of the eager baseline. Replaced with hipBLAS
   WMMA GEMMs (QK^T + softmax kernel + PV); mha uses `hipblasGemmStridedBatchedEx`
   batched over heads (6 launches/layer vs 64 tiny GEMMs). The fp8 path uses a
   separate f16 attention entry (`apxinf_static_mha_flash_f16`), also GEMM-ified.
2. **HIP graph capture** (the biggest single win, 167→67 ms). The blocker was a
   `hipStreamSynchronize` inside the mha adapter — **illegal during stream capture**,
   it silently invalidated the graph ("CUDA error 80" = capture-invalidation, not a
   real device error). Fix: guard the sync to only run when NOT capturing. The
   eager race it guards is handled for free by the graph's recorded stream order.
3. **fp8 TN weight layout** (80→53 ms, fp8 beats bf16). See patch 01 above.

## Harnesses (standalone validation / microbenchmarks)

- `fp8_tn_verify.cpp` — proves the NN vs TN transpose is bit-identical (max_diff=0).
- `fp8_bestof.cpp` — NN vs TN fp8 GEMM timing (TN 2-5x faster for M=512).
- `fp8_vs_bf16_gemm.cpp` / `fp8_torch_bench.py` — fp8 vs bf16 GEMM, ROCm 7.2.4 vs 7.14.1.
- `gemm_smallm_cmp.cpp` — rocBLAS vs hipBLASLt for the M=10 action-expert shapes.
- `mha_strided_test.cpp` / `apxinf_hip_mqa_gemm.cpp` — attention GEMM numeric checks.

Build any with: `hipcc <file>.cpp -o <file> -lhipblaslt --offload-arch=gfx1201 -I/opt/rocm/include/hipblaslt`
