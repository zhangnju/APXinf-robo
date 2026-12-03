//! apxinf-hip Phase-4: HIP runtime FFI, mechanically ported from
//! apxinf-cuda/src/ffi/cuda.rs (cuda* -> hip*, CUDA device-attr enum values ->
//! HIP values). Proves the ported FFI + build.rs->hipcc scaffold links against
//! libamdhip64 and runs on gfx1201.

use std::ffi::c_void;

// ── HIP runtime types (was cudaError_t / cudaStream_t) ──────────────────
pub type hipError_t = i32;
pub type hipStream_t = *mut c_void;
pub const HIP_SUCCESS: hipError_t = 0;

#[repr(i32)]
#[derive(Debug, Clone, Copy)]
pub enum hipMemcpyKind {
    // Same numeric values as CUDA (1/2/3) — HIP kept them ABI-compatible.
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
}

// Device-attribute enum values differ from CUDA. Confirmed on gfx1201 against
// /opt/rocm/include/hip/hip_runtime_api.h (CUDA used 16/75/76/38):
pub const HIP_DEV_ATTR_MULTIPROCESSOR_COUNT: i32 = 63;
pub const HIP_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: i32 = 23;
pub const HIP_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: i32 = 61;
pub const HIP_DEV_ATTR_L2_CACHE_SIZE: i32 = 19;

// ── HIP runtime API (was cudaMalloc / cudaMemcpy / cudaStream* ...) ─────
extern "C" {
    fn hipMalloc(dev_ptr: *mut *mut c_void, size: usize) -> hipError_t;
    fn hipFree(dev_ptr: *mut c_void) -> hipError_t;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: hipMemcpyKind) -> hipError_t;
    fn hipDeviceSynchronize() -> hipError_t;
    fn hipStreamCreate(stream: *mut hipStream_t) -> hipError_t;
    fn hipStreamDestroy(stream: hipStream_t) -> hipError_t;
    fn hipStreamSynchronize(stream: hipStream_t) -> hipError_t;
    fn hipDeviceGetAttribute(value: *mut i32, attr: i32, device: i32) -> hipError_t;
    fn hipGetErrorString(error: hipError_t) -> *const std::ffi::c_char;

    // C-ABI kernel launcher from kernel.hip (compiled by build.rs via hipcc).
    fn apx_vecadd(a: *const f32, b: *const f32, c: *mut f32, n: i32, stream: hipStream_t);
}

fn check(err: hipError_t, ctx: &str) {
    if err != HIP_SUCCESS {
        let msg = unsafe {
            std::ffi::CStr::from_ptr(hipGetErrorString(err)).to_string_lossy().into_owned()
        };
        panic!("HIP error at {ctx}: {err} ({msg})");
    }
}

fn attr(a: i32) -> i32 {
    let mut v = 0i32;
    check(unsafe { hipDeviceGetAttribute(&mut v, a, 0) }, "hipDeviceGetAttribute");
    v
}

fn main() {
    // 1) device caps via the ported FFI (was cudaDeviceGetAttribute path)
    let cus = attr(HIP_DEV_ATTR_MULTIPROCESSOR_COUNT);
    let maj = attr(HIP_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR);
    let min = attr(HIP_DEV_ATTR_COMPUTE_CAPABILITY_MINOR);
    println!("HIP device: CUs={cus}  gfx{maj}{min}  (via ported hipDeviceGetAttribute FFI)");

    // 2) alloc + H2D/D2H + kernel launch on a hipStream (all via ported FFI)
    let n = 1 << 20;
    let bytes = n * std::mem::size_of::<f32>();
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| -(i as f32) * 0.25).collect();
    let mut c = vec![0f32; n];

    let mut da: *mut c_void = std::ptr::null_mut();
    let mut db: *mut c_void = std::ptr::null_mut();
    let mut dc: *mut c_void = std::ptr::null_mut();
    check(unsafe { hipMalloc(&mut da, bytes) }, "hipMalloc a");
    check(unsafe { hipMalloc(&mut db, bytes) }, "hipMalloc b");
    check(unsafe { hipMalloc(&mut dc, bytes) }, "hipMalloc c");
    check(unsafe { hipMemcpy(da, a.as_ptr() as *const c_void, bytes, hipMemcpyKind::HostToDevice) }, "H2D a");
    check(unsafe { hipMemcpy(db, b.as_ptr() as *const c_void, bytes, hipMemcpyKind::HostToDevice) }, "H2D b");

    let mut stream: hipStream_t = std::ptr::null_mut();
    check(unsafe { hipStreamCreate(&mut stream) }, "hipStreamCreate");
    unsafe { apx_vecadd(da as *const f32, db as *const f32, dc as *mut f32, n as i32, stream) };
    check(unsafe { hipStreamSynchronize(stream) }, "hipStreamSynchronize");
    check(unsafe { hipMemcpy(c.as_mut_ptr() as *mut c_void, dc, bytes, hipMemcpyKind::DeviceToHost) }, "D2H c");
    check(unsafe { hipDeviceSynchronize() }, "sync");

    let mut max_err = 0f32;
    for i in 0..n {
        let e = (c[i] - (a[i] + b[i])).abs();
        if e > max_err { max_err = e; }
    }
    check(unsafe { hipStreamDestroy(stream) }, "streamDestroy");
    unsafe { hipFree(da); hipFree(db); hipFree(dc); }

    println!("kernel launch via C-ABI + ported FFI: n={n} max_err={max_err:.3e} -> {}",
             if max_err == 0.0 { "PASS" } else { "FAIL" });
    assert_eq!(max_err, 0.0, "kernel result mismatch");
    println!("apxinf-hip Rust FFI (cuda->hip) + build.rs->hipcc: WORKS on gfx1201");
}
