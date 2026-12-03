# fp8 vs bf16 GEMM via torch (drives hipBLASLt). Answers: does ROCm 7.14.1 give
# better fp8 kernels for gfx1201 than 7.2.4? Compare the PI0.5 action-expert (M=10,
# bandwidth-bound) and prefix (M=512) shapes. On 7.2.4 fp8 was 2-3x SLOWER for M=512.
import torch, time

def sync(): torch.cuda.synchronize()

def bench_bf16(M, N, K, it=200):
    a = torch.randn(M, K, device='cuda', dtype=torch.bfloat16)
    b = torch.randn(K, N, device='cuda', dtype=torch.bfloat16)
    for _ in range(20): c = a @ b
    sync(); t = time.time()
    for _ in range(it): c = a @ b
    sync(); return (time.time() - t) / it

def bench_fp8(M, N, K, it=200):
    a = torch.randn(M, K, device='cuda').to(torch.float8_e4m3fn)
    b = torch.randn(N, K, device='cuda').to(torch.float8_e4m3fn).t()   # [K,N] column-major
    sa = torch.tensor(1.0, device='cuda'); sb = torch.tensor(1.0, device='cuda')
    def run(): return torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
    for _ in range(20): c = run()
    sync(); t = time.time()
    for _ in range(it): c = run()
    sync(); return (time.time() - t) / it

print("device:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
shapes = [(10,2048,2048),(10,4096,2048),(10,16384,2048),(10,2048,16384),
          (16,2048,2048),(16,16384,2048),
          (512,4304,1152),(512,2048,2048),(512,16384,2048)]
print(f"{'M x N x K':>20}   bf16(ms)   fp8(ms)   fp8 speedup")
for (M,N,K) in shapes:
    try: b = bench_bf16(M,N,K)*1e3
    except Exception as e: b = None; print(f"{M}x{N}x{K}: bf16 err {e}"); continue
    try: f = bench_fp8(M,N,K)*1e3
    except Exception as e: f = None; note = f"fp8 ERR: {str(e)[:40]}"
    if f: print(f"{M:>4}x{N:>6}x{K:<6}   {b:8.4f}   {f:8.4f}   {b/f:.2f}x")
    else: print(f"{M:>4}x{N:>6}x{K:<6}   {b:8.4f}   {'--':>8}   {note}")
