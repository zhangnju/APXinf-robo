// apxinf-hip Phase-4: the HIP analog of apxinf-cuda/build.rs -- compile device
// kernels with hipcc (--offload-arch=gfx1201) into a static archive and link the
// HIP runtime, instead of nvcc + CUDA. This is the build.rs->hipcc port skeleton.
use std::env;
use std::process::Command;

fn main() {
    let rocm = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
    let out = env::var("OUT_DIR").unwrap();
    let arch = env::var("APXINF_HIP_ARCH").unwrap_or_else(|_| "gfx1201".to_string());

    // 1) compile device kernels with hipcc (was: nvcc -arch=sm_XX)
    let obj = format!("{out}/apx_kernel.o");
    let status = Command::new(format!("{rocm}/bin/hipcc"))
        .args([
            "-c", "kernel.hip", "-o", &obj,
            &format!("--offload-arch={arch}"),
            "-fPIC", "-O3", "-std=c++17",
            &format!("-I{rocm}/include"),
        ])
        .status()
        .expect("failed to run hipcc");
    assert!(status.success(), "hipcc failed");

    // 2) archive (was: ar rcs libapxinf_kernels.a ...)
    let lib = format!("{out}/libapx_kernel.a");
    let _ = std::fs::remove_file(&lib);
    let status = Command::new("ar").args(["rcs", &lib, &obj]).status().expect("ar");
    assert!(status.success());

    // 3) link the kernel archive + HIP runtime (was: -lcudart -lcublas ...)
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=apx_kernel");
    println!("cargo:rustc-link-search=native={rocm}/lib");
    println!("cargo:rustc-link-lib=amdhip64");   // HIP runtime (was cudart+cuda)
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rerun-if-changed=kernel.hip");
    println!("cargo:rerun-if-changed=build.rs");
}
