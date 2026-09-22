# AMD ROCm/HIP validation harnesses (RDNA3/RDNA4)

The **HIP/ROCm backend itself lives upstream in the `apxinf` submodule** —
`crates/apxinf-cuda` builds for both CUDA and HIP from one source; see
`apxinf/crates/apxinf-cuda/hip/README.md` for the build & run recipe.

This directory keeps the **standalone microbenchmarks / numeric checks** used to
develop and verify that port. They are self-contained `hipcc` programs (not part
of the engine build).

## Results (PI0.5 L1, `--views 2 --token-count 10 --action-horizon 10 --num-flow-steps 10`)

| GPU | arch | precision | L1 |
|---|---|---|---|
| RTX 4090 (reference, CUDA 12.8) | Ada | bf16 | 34.7 ms |
| Radeon AI PRO R9700 | gfx1201 (RDNA4) | fp8 / bf16 | 53 / 67 ms |
| Radeon Pro W7900 | gfx1100 (RDNA3) | bf16 | 80 ms |

## Harnesses

| file | checks |
|---|---|
| `harnesses/fp8_tn_verify.cpp` | fp8 NN vs TN weight transpose is bit-identical (max_diff = 0) |
| `harnesses/fp8_bestof.cpp` | fp8 GEMM NN vs TN timing (TN 2–5× faster for M=512 on gfx1201) |
| `harnesses/fp8_vs_bf16_gemm.cpp` | fp8 vs bf16 GEMM (hipBLASLt) |
| `harnesses/fp8_torch_bench.py` | fp8 vs bf16 via `torch._scaled_mm` (ROCm 7.2.4 vs 7.14.1) |
| `harnesses/gemm_smallm_cmp.cpp` | rocBLAS vs hipBLASLt for the M=10 action-expert shapes |
| `harnesses/mha_strided_test.cpp` | strided-batched MHA numeric check (D=72 vision shape) |
| `harnesses/apxinf_hip_mqa_gemm.cpp` | GEMM-based MQA attention numeric check |

Build any with:

```bash
hipcc <file>.cpp -o <file> -lhipblaslt --offload-arch=gfx1201 -I/opt/rocm/include/hipblaslt
```
