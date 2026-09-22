// apxinf-hip build.rs (replaces the nvcc-based apxinf-cuda/build.rs).
// Links the pre-built HIP kernel archive (all custom kernels + base adapters,
// compiled by hipbuild.sh for gfx1201) + the HIP runtime and hipBLAS/hipBLASLt.
// Deliberately does NOT set the apxinf_fa2_* / apxinf_cutlass_* cfgs: the HIP
// build uses the plain custom-kernel attention path, so CUTLASS/FA2 are compiled
// out of the Rust source and never linked.
use std::env;

fn main() {
    // Declare every cfg the source checks (avoid unexpected-cfg lints).
    for c in [
        "nvtx_v2", "nvtx_v3",
        "apxinf_cutlass_fmha", "apxinf_cutlass_gemm", "apxinf_cutlass_bf16_sm89",
        "apxinf_cutlass_int8_sm80", "apxinf_fa2_sm80", "apxinf_fa2_f16_sm100",
        "apxinf_fa2_direct_e4m3_sm100",
    ] {
        println!("cargo:rustc-check-cfg=cfg({c})");
    }

    let rocm = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
    // Pre-built HIP kernel archive (built by hipbuild.sh); override via env.
    let kernel_dir = env::var("APXINF_HIP_KERNEL_DIR")
        .unwrap_or_else(|_| "/home/apxinf_hip_build".to_string());

    // Stable kernel build id (runtime consumes this env var).
    println!("cargo:rustc-env=APXINF_KERNEL_BUILD_ID=hip-gfx1201-v1");

    // Link the kernel archive + HIP runtime + hipBLAS/hipBLASLt (was cudart/cublas).
    println!("cargo:rustc-link-search=native={kernel_dir}");
    println!("cargo:rustc-link-lib=dylib=apxinf_hip_kernels");   // shared (PIC) kernel lib
    println!("cargo:rustc-link-arg=-Wl,-rpath,{kernel_dir}");    // find it at runtime
    println!("cargo:rustc-link-search=native={rocm}/lib");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{rocm}/lib");
    println!("cargo:rustc-link-lib=amdhip64");
    println!("cargo:rustc-link-lib=hipblas");
    println!("cargo:rustc-link-lib=hipblaslt");
    println!("cargo:rustc-link-lib=stdc++");

    // Mark the CUDA runtime feature on (the code registers PI0.5 under it).
    println!("cargo:rustc-cfg=feature=\"cuda\"");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=APXINF_HIP_KERNEL_DIR");
}
