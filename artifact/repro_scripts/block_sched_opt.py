"""Paper §4.6 optimization comparison, without nsys.

The notebook times three ways of zero-filling a 4096x4096 fp16 tensor with `nsys nvprof`:
  1. torch.zeros            -> vectorized_elementwise FillFunctor kernel, 32768 blocks
  2. cuMemsetD16            -> CUDA driver memset
  3. zero_init_persistent   -> Triton persistent kernel, grid = #SMs
nsys is not installed here, so each variant is timed with CUDA events instead.
cuMemsetD16 is called through ctypes on libcuda, so cuda-python is not needed.
Paper numbers: 34,493 ns / 24,630 ns / 24,891 ns (~28% speedup).
"""
import ctypes
import statistics as st

import torch
import triton
import triton.language as tl

N = 4096 * 4096
WARMUP, REPS = 50, 500


@triton.jit
def zero_init_kernel_persistent(output_ptr, numel, BLOCK_SIZE: tl.constexpr, NUM_SMS: tl.constexpr):
    # same kernel as dynamic.ipynb cell 11 (Appendix F)
    start_pid = tl.program_id(axis=0)
    num_blocks = tl.cdiv(numel, BLOCK_SIZE)
    blocks_per_sm = num_blocks // NUM_SMS
    if start_pid < num_blocks % NUM_SMS:
        blocks_per_sm += 1
    block_id = start_pid - NUM_SMS
    for _ in range(blocks_per_sm):
        block_id += NUM_SMS
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < numel
        tl.store(output_ptr + offsets, tl.zeros([BLOCK_SIZE], dtype=tl.float16), mask=mask)


def zero_init_persistent(x):
    num_sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    grid = (min(num_sms, triton.cdiv(x.numel(), 128)),)
    zero_init_kernel_persistent[grid](x, x.numel(), BLOCK_SIZE=128, NUM_SMS=num_sms, num_warps=8)


libcuda = ctypes.CDLL("libcuda.so.1")
libcuda.cuMemsetD16_v2.argtypes = [ctypes.c_uint64, ctypes.c_ushort, ctypes.c_size_t]
libcuda.cuMemsetD16_v2.restype = ctypes.c_int


def memset(x):
    rc = libcuda.cuMemsetD16_v2(x.data_ptr(), 0, x.numel())
    assert rc == 0, f"cuMemsetD16 failed: {rc}"


def bench(fn, x):
    for _ in range(WARMUP):
        fn(x)
    torch.cuda.synchronize()
    times = []
    for _ in range(REPS):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(x); e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1e6)  # ns
    return st.median(times), min(times)


def kernel_ns(fn, x):
    """GPU-side kernel/memset duration via torch.profiler (CUPTI), like nsys reports.
    Event timing above also counts host launch latency, which is large for Triton's
    Python launcher and makes short kernels look slower than they are."""
    from torch.profiler import profile, ProfilerActivity
    for _ in range(WARMUP):
        fn(x)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(REPS):
            fn(x)
        torch.cuda.synchronize()
    durs = [e.device_time * 1000 for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time > 0]
    return st.median(durs), len(durs)


x = torch.empty((4096, 4096), dtype=torch.float16, device="cuda")
variants = [
    ("torch.zeros (fill_ kernel)", lambda t: t.zero_(), 34493),
    ("cuMemsetD16", memset, 24630),
    ("zero_init_persistent", zero_init_persistent, 24891),
]
base = None
for name, fn, paper in variants:
    x.fill_(1.0)
    med, mn = bench(fn, x)
    assert torch.count_nonzero(x).item() == 0, f"{name} did not zero the tensor"
    base = base or med
    print(f"[event]    {name:28} median {med:9.0f} ns  min {mn:9.0f} ns  speedup {1 - med / base:6.1%}   (paper {paper} ns)")

kbase = None
for name, fn, paper in variants:
    med, n = kernel_ns(fn, x)
    kbase = kbase or med
    print(f"[profiler] {name:28} kernel median {med:9.0f} ns (n={n})  speedup {1 - med / kbase:6.1%}   (paper {paper} ns)")
