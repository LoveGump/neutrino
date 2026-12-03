# AOT ID: ['1_inference']
from ctypes import c_void_p, c_long, c_int
import torch
import math
import random
import os
import tempfile
from math import inf, nan
from torch._inductor.hooks import run_intermediate_hooks
from torch._inductor.utils import maybe_profile
from torch._inductor.codegen.memory_planning import _align as align
from torch import device, empty_strided
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.select_algorithm import extern_kernels
from torch._inductor.codegen.multi_kernel import MultiKernelCall
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid, grid_combo_kernels, start_graph, end_graph
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch._inductor.kernel.mm_common
import torch._inductor.kernel.bmm

aten = torch.ops.aten
inductor_ops = torch.ops.inductor
_quantized = torch.ops._quantized
assert_size_stride = torch._C._dynamo.guards.assert_size_stride
empty_strided_cpu = torch._C._dynamo.guards._empty_strided_cpu
empty_strided_cuda = torch._C._dynamo.guards._empty_strided_cuda
empty_strided_xpu = torch._C._dynamo.guards._empty_strided_xpu
reinterpret_tensor = torch._C._dynamo.guards._reinterpret_tensor
alloc_from_pool = torch.ops.inductor._alloc_from_pool
async_compile = AsyncCompile()

import os
os.environ["TRITON_CACHE_DIR"] = "cache"


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/ty/ctyelcdcez6pe6a6is2fabjau3t5tr7iwavqf3w3qc6etpn5bxns.py
# Topologically Sorted Source Nodes: [inputs_embeds, pow_1, variance, add, rsqrt, hidden_states_1, hidden_states_2], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add => add
#   hidden_states_1 => mul
#   hidden_states_2 => mul_1
#   inputs_embeds => embedding
#   pow_1 => pow_1
#   rsqrt => rsqrt
#   variance => mean
# Graph fragment:
#   %embedding : [num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %pow_1 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%embedding, 2), kwargs = {})
#   %mean : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_1, [-1], True), kwargs = {})
#   %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean, 1e-05), kwargs = {})
#   %rsqrt : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%embedding, %rsqrt), kwargs = {})
#   %mul_1 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg2_1, %mul), kwargs = {})
triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0 = async_compile.triton('triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.reduction(
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000532736}
)
@triton.jit
def triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    _tmp9 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp1 = tl.full([XBLOCK, RBLOCK], 50280, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 50280)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 50280")
        tmp6 = tl.load(in_ptr1 + (r1 + (2048*tmp4)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp7 = tmp6 * tmp6
        tmp8 = tl.broadcast_to(tmp7, [XBLOCK, RBLOCK])
        tmp10 = _tmp9 + tmp8
        _tmp9 = tl.where(rmask & xmask, tmp10, _tmp9)
    tmp9 = tl.sum(_tmp9, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp11 = tl.load(in_ptr2 + (r1), rmask, eviction_policy='evict_last', other=0.0)
        tmp12 = tl.full([XBLOCK, RBLOCK], 50280, tl.int32)
        tmp13 = tmp0 + tmp12
        tmp14 = tmp0 < 0
        tmp15 = tl.where(tmp14, tmp13, tmp0)
        tl.device_assert(((0 <= tmp15) & (tmp15 < 50280)) | ~(xmask), "index out of bounds: 0 <= tmp15 < 50280")
        tmp17 = tl.load(in_ptr1 + (r1 + (2048*tmp15)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp18 = 2048.0
        tmp19 = tmp9 / tmp18
        tmp20 = 1e-05
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp24 = tmp11 * tmp23
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp24, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000532736
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/zr/czr3c7km3suom7drm3wdw72b4wsodothj5y2me5duerxkhutkshr.py
# Topologically Sorted Source Nodes: [linear], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   linear => mm
# Graph fragment:
#   %mm : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view, %permute), kwargs = {})
triton_tem_fused_mm_1 = async_compile.triton('triton_tem_fused_mm_1', '''
from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid



import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.template(
    num_stages=3,
    num_warps=4,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_1', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.068419584},
)
@triton.jit
def triton_tem_fused_mm_1(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 32
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 64
    A = arg_A
    B = arg_B

    M = 32
    N = 8192
    K = 2048
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    stride_am = 2048
    stride_ak = 1
    stride_bk = 1
    stride_bn = 2048

    # based on triton.ops.matmul
    pid = tl.program_id(0)
    grid_m = (M + BLOCK_M - 1) // BLOCK_M
    grid_n = (N + BLOCK_N - 1) // BLOCK_N

    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if (stride_am == 1 and stride_ak == M) or (stride_am == K and stride_ak == 1):
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    else:
        ram = rm % M
    if (stride_bk == 1 and stride_bn == K) or (stride_bk == N and stride_bn == 1):
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    else:
        rbn = rn % N
    rk = tl.arange(0, BLOCK_K)
    A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    for k in range(K, 0, -BLOCK_K):
        if EVEN_K:
            a = tl.load(A)
            b = tl.load(B)
        else:
            a = tl.load(A, mask=rk[None, :] < k, other=0.)
            b = tl.load(B, mask=rk[:, None] < k, other=0.)
        if B_PROLOGUE_CAST_TYPE is not None:
            b = b.to(B_PROLOGUE_CAST_TYPE)
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
        A += BLOCK_K * stride_ak
        B += BLOCK_K * stride_bk

    # rematerialize rm and rn to save registers
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    idx_m = rm[:, None]
    idx_n = rn[None, :]
    mask = (idx_m < M) & (idx_n < N)

    # inductor generates a suffix
    xindex = idx_n + (8192*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 8192), (8192, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_1.run(*args, grid=(64, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_1.benchmark_all_configs(*args, grid=(64, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.068419584
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta0 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 128, 'BLOCK_K': 64}


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/rl/crlxfsroqgtwovbdj7ecmmoxdmkhrtlf2nqych4qvcdvoa6ikrxx.py
# Topologically Sorted Source Nodes: [hidden_states_4], Original ATen: [aten.silu]
# Source node to ATen node mapping:
#   hidden_states_4 => mul_2, sigmoid
# Graph fragment:
#   %sigmoid : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%slice_1,), kwargs = {})
#   %mul_2 : [num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%slice_1, %sigmoid), kwargs = {})
triton_poi_fused_silu_2 = async_compile.triton('triton_poi_fused_silu_2', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.pointwise(
    size_hints=[131072], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_silu_2', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00106496},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_silu_2(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x2 = xindex
    x0 = xindex % 4096
    tmp0 = tl.load(in_ptr0 + (4*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp4 = tmp2 * tmp3
    tl.store(out_ptr0 + (x2), tmp4, None)


def get_args():
    arg_0 = rand_strided((32, 4096, 4), (16384, 4, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_silu_2.run(*args, 131072, grid=grid(131072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_silu_2.benchmark_all_configs(*args, 131072, grid=grid(131072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00106496
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/vp/cvpddas3b2iqw2dgwl3wxjkllmthdinela2ouwcq2jf5z5eop2x3.py
# Topologically Sorted Source Nodes: [ssm_parameters], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   ssm_parameters => mm_1
# Graph fragment:
#   %mm_1 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_2, %permute_3), kwargs = {})
triton_tem_fused_mm_3 = async_compile.triton('triton_tem_fused_mm_3', '''
from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid



import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.template(
    num_stages=5,
    num_warps=4,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_3', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.003166208},
)
@triton.jit
def triton_tem_fused_mm_3(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 32
    BLOCK_N : tl.constexpr = 32
    BLOCK_K : tl.constexpr = 128
    A = arg_A
    B = arg_B

    M = 32
    N = 160
    K = 4096
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    stride_am = 4096
    stride_ak = 1
    stride_bk = 1
    stride_bn = 4096

    # based on triton.ops.matmul
    pid = tl.program_id(0)
    grid_m = (M + BLOCK_M - 1) // BLOCK_M
    grid_n = (N + BLOCK_N - 1) // BLOCK_N

    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if (stride_am == 1 and stride_ak == M) or (stride_am == K and stride_ak == 1):
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    else:
        ram = rm % M
    if (stride_bk == 1 and stride_bn == K) or (stride_bk == N and stride_bn == 1):
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    else:
        rbn = rn % N
    rk = tl.arange(0, BLOCK_K)
    A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    for k in range(K, 0, -BLOCK_K):
        if EVEN_K:
            a = tl.load(A)
            b = tl.load(B)
        else:
            a = tl.load(A, mask=rk[None, :] < k, other=0.)
            b = tl.load(B, mask=rk[:, None] < k, other=0.)
        if B_PROLOGUE_CAST_TYPE is not None:
            b = b.to(B_PROLOGUE_CAST_TYPE)
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
        A += BLOCK_K * stride_ak
        B += BLOCK_K * stride_bk

    # rematerialize rm and rn to save registers
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    idx_m = rm[:, None]
    idx_n = rn[None, :]
    mask = (idx_m < M) & (idx_n < N)

    # inductor generates a suffix
    xindex = idx_n + (160*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_3.run(*args, grid=(5, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_3.benchmark_all_configs(*args, grid=(5, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.003166208
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta1 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 32, 'BLOCK_K': 128}


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/x5/cx527pht5lkxblrtcyy45ktox4lkt6el4ds34y47zj7ur3dhnpuc.py
# Topologically Sorted Source Nodes: [discrete_time_step], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   discrete_time_step => mm_2
# Graph fragment:
#   %mm_2 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_4, %permute_4), kwargs = {})
triton_tem_fused_mm_4 = async_compile.triton('triton_tem_fused_mm_4', '''
from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid



import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.template(
    num_stages=5,
    num_warps=8,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_4', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.002637824},
)
@triton.jit
def triton_tem_fused_mm_4(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 32
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    A = arg_A
    B = arg_B

    M = 32
    N = 4096
    K = 128
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    stride_am = 160
    stride_ak = 1
    stride_bk = 1
    stride_bn = 128

    # based on triton.ops.matmul
    pid = tl.program_id(0)
    grid_m = (M + BLOCK_M - 1) // BLOCK_M
    grid_n = (N + BLOCK_N - 1) // BLOCK_N

    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if (stride_am == 1 and stride_ak == M) or (stride_am == K and stride_ak == 1):
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    else:
        ram = rm % M
    if (stride_bk == 1 and stride_bn == K) or (stride_bk == N and stride_bn == 1):
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    else:
        rbn = rn % N
    rk = tl.arange(0, BLOCK_K)
    A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    for k in range(K, 0, -BLOCK_K):
        if EVEN_K:
            a = tl.load(A)
            b = tl.load(B)
        else:
            a = tl.load(A, mask=rk[None, :] < k, other=0.)
            b = tl.load(B, mask=rk[:, None] < k, other=0.)
        if B_PROLOGUE_CAST_TYPE is not None:
            b = b.to(B_PROLOGUE_CAST_TYPE)
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
        A += BLOCK_K * stride_ak
        B += BLOCK_K * stride_bk

    # rematerialize rm and rn to save registers
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    idx_m = rm[:, None]
    idx_n = rn[None, :]
    mask = (idx_m < M) & (idx_n < N)

    # inductor generates a suffix
    xindex = idx_n + (4096*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_4.run(*args, grid=(64, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_4.benchmark_all_configs(*args, grid=(64, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.002637824
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta2 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 64, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/7e/c7eatu3ruw3l2sfr5j7qu5esbtjkpbi32flgca2rsrrjdr4jlfsu.py
# Topologically Sorted Source Nodes: [ssm_state, mul_5, ssm_state_1], Original ATen: [aten.zeros, aten.mul, aten.add]
# Source node to ATen node mapping:
#   mul_5 => mul_6
#   ssm_state => full_default
#   ssm_state_1 => add_2
# Graph fragment:
#   %full_default : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([32, 4096, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select, %full_default), kwargs = {})
#   %add_2 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %select_1), kwargs = {})
triton_poi_fused_add_mul_zeros_5 = async_compile.triton('triton_poi_fused_add_mul_zeros_5', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.pointwise(
    size_hints=[2097152], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_zeros_5', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.009736192},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_zeros_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2097152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex % 65536
    x4 = (xindex // 16)
    x1 = (xindex // 16) % 4096
    x0 = xindex % 16
    x2 = (xindex // 65536)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (x3), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x4), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr3 + (128 + x0 + (160*x2)), None, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr4 + (x4), None, eviction_policy='evict_last')
    tmp1 = tl_math.exp(tmp0)
    tmp2 = -tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = 20.0
    tmp7 = tmp5 > tmp6
    tmp8 = tl_math.exp(tmp5)
    tmp9 = libdevice.log1p(tmp8)
    tmp10 = tl.where(tmp7, tmp5, tmp9)
    tmp11 = tmp2 * tmp10
    tmp12 = tl_math.exp(tmp11)
    tmp13 = 0.0
    tmp14 = tmp12 * tmp13
    tmp16 = tmp10 * tmp15
    tmp18 = tmp16 * tmp17
    tmp19 = tmp14 + tmp18
    tl.store(out_ptr0 + (x5), tmp19, None)


def get_args():
    arg_0 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_mul_zeros_5.run(*args, 2097152, grid=grid(2097152), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_add_mul_zeros_5.benchmark_all_configs(*args, 2097152, grid=grid(2097152))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.009736192
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/im/cimo5yhcuh5337m37fn3b5mxpjkrcxo5rjwbmespskt2ip6heetn.py
# Topologically Sorted Source Nodes: [ssm_state, mul_5, ssm_state_1, scan_output], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
# Source node to ATen node mapping:
#   mul_5 => mul_6
#   scan_output => bmm
#   ssm_state => full_default
#   ssm_state_1 => add_2
# Graph fragment:
#   %full_default : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([32, 4096, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select, %full_default), kwargs = {})
#   %add_2 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %select_1), kwargs = {})
#   %bmm : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand, %expand_1), kwargs = {})
triton_tem_fused_add_bmm_mul_zeros_6 = async_compile.triton('triton_tem_fused_add_bmm_mul_zeros_6', '''
from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid



import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.template(
    num_stages=3,
    num_warps=4,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_add_bmm_mul_zeros_6', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_add_bmm_mul_zeros_6(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 144

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 160
    stride_bk = 1
    stride_bn = 0

    # based on triton.ops.matmul
    pid = tl.program_id(0)
    grid_m = (M + BLOCK_M - 1) // BLOCK_M
    grid_n = (N + BLOCK_N - 1) // BLOCK_N

    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if (stride_am == 1 and stride_ak == M) or (stride_am == K and stride_ak == 1):
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    else:
        ram = rm % M
    if (stride_bk == 1 and stride_bn == K) or (stride_bk == N and stride_bn == 1):
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    else:
        rbn = rn % N

    rk = tl.arange(0, BLOCK_K)

    idx_q = tl.program_id(1)  # batch dimension for BMM
    A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak + idx_q*stride_aq)
    B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn + idx_q*stride_bq)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    for k in range(K, 0, -BLOCK_K):
        if EVEN_K:
            a = tl.load(A)
            b = tl.load(B)
        else:
            a = tl.load(A, mask=rk[None, :] < k, other=0.)
            b = tl.load(B, mask=rk[:, None] < k, other=0.)
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
        A += BLOCK_K * stride_ak
        B += BLOCK_K * stride_bk

    # rematerialize rm and rn to save registers
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    idx_q = tl.program_id(1)  # batch dimension for BMM
    idx_m = rm[:, None]
    idx_n = rn[None, :]
    mask = (idx_m < M) & (idx_n < N)

    # inductor generates a suffix
    xindex = idx_m + idx_n + (4096*idx_q)
    tl.store(out_ptr0 + (tl.broadcast_to(idx_m + (4096*idx_q), acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_add_bmm_mul_zeros_6.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_add_bmm_mul_zeros_6.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta3 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 128, 'BLOCK_N': 16, 'BLOCK_K': 16}


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/y6/cy6tn6btljlujczwqwdpjs3vfy7zpny3eguahikwvw7qq6rqp56i.py
# Topologically Sorted Source Nodes: [mul_6, scan_output_2, silu_1, scan_output_3], Original ATen: [aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   mul_6 => mul_7
#   scan_output_2 => add_3
#   scan_output_3 => mul_9
#   silu_1 => mul_8, sigmoid_1
# Graph fragment:
#   %mul_7 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %unsqueeze_9), kwargs = {})
#   %add_3 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_7, %mul_7), kwargs = {})
#   %sigmoid_1 : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%getitem_1,), kwargs = {})
#   %mul_8 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_1, %sigmoid_1), kwargs = {})
#   %mul_9 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_3, %mul_8), kwargs = {})
triton_poi_fused_add_mul_silu_7 = async_compile.triton('triton_poi_fused_add_mul_silu_7', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.pointwise(
    size_hints=[131072], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_silu_7', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.002113536},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_silu_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x2 = xindex
    x0 = xindex % 4096
    x1 = (xindex // 4096)
    tmp0 = tl.load(in_ptr0 + (x2), None)
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp2 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (4096 + x0 + (8192*x1)), None)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp0 + tmp3
    tmp6 = tl.sigmoid(tmp5)
    tmp7 = tmp5 * tmp6
    tmp8 = tmp4 * tmp7
    tl.store(in_out_ptr0 + (x2), tmp8, None)


def get_args():
    arg_0 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 8192), (8192, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_mul_silu_7.run(*args, 131072, grid=grid(131072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_add_mul_silu_7.benchmark_all_configs(*args, 131072, grid=grid(131072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.002113536
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/jt/cjtdd4rc7emxiqkrp6t3qjehw5xle2igpcrx5ztdc6ik7hryfivg.py
# Topologically Sorted Source Nodes: [contextualized_states], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   contextualized_states => mm_3
# Graph fragment:
#   %mm_3 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_9, %permute_7), kwargs = {})
triton_tem_fused_mm_8 = async_compile.triton('triton_tem_fused_mm_8', '''
from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid



import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.template(
    num_stages=5,
    num_warps=4,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_8', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.034340864},
)
@triton.jit
def triton_tem_fused_mm_8(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 32
    BLOCK_N : tl.constexpr = 32
    BLOCK_K : tl.constexpr = 128
    A = arg_A
    B = arg_B

    M = 32
    N = 2048
    K = 4096
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    stride_am = 4096
    stride_ak = 1
    stride_bk = 1
    stride_bn = 4096

    # based on triton.ops.matmul
    pid = tl.program_id(0)
    grid_m = (M + BLOCK_M - 1) // BLOCK_M
    grid_n = (N + BLOCK_N - 1) // BLOCK_N

    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if (stride_am == 1 and stride_ak == M) or (stride_am == K and stride_ak == 1):
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    else:
        ram = rm % M
    if (stride_bk == 1 and stride_bn == K) or (stride_bk == N and stride_bn == 1):
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    else:
        rbn = rn % N
    rk = tl.arange(0, BLOCK_K)
    A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    for k in range(K, 0, -BLOCK_K):
        if EVEN_K:
            a = tl.load(A)
            b = tl.load(B)
        else:
            a = tl.load(A, mask=rk[None, :] < k, other=0.)
            b = tl.load(B, mask=rk[:, None] < k, other=0.)
        if B_PROLOGUE_CAST_TYPE is not None:
            b = b.to(B_PROLOGUE_CAST_TYPE)
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
        A += BLOCK_K * stride_ak
        B += BLOCK_K * stride_bk

    # rematerialize rm and rn to save registers
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    idx_m = rm[:, None]
    idx_n = rn[None, :]
    mask = (idx_m < M) & (idx_n < N)

    # inductor generates a suffix
    xindex = idx_n + (2048*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_8.run(*args, grid=(64, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_8.benchmark_all_configs(*args, grid=(64, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.034340864
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/d7/cd7xohehvcaodufkqm5yqcaio3vsrq537hp55bmpobjhoei6pw6t.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, pow_2, variance_1, add_4, rsqrt_1, hidden_states_7, hidden_states_8], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_4 => add_5
#   hidden_states_5 => add_4
#   hidden_states_7 => mul_10
#   hidden_states_8 => mul_11
#   inputs_embeds => embedding
#   pow_2 => pow_2
#   rsqrt_1 => rsqrt_1
#   variance_1 => mean_1
# Graph fragment:
#   %embedding : [num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %add_4 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_10), kwargs = {})
#   %pow_2 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_4, 2), kwargs = {})
#   %mean_1 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_2, [-1], True), kwargs = {})
#   %add_5 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_1, 1e-05), kwargs = {})
#   %rsqrt_1 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_5,), kwargs = {})
#   %mul_10 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_4, %rsqrt_1), kwargs = {})
#   %mul_11 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg12_1, %mul_10), kwargs = {})
triton_red_fused_add_embedding_mean_mul_pow_rsqrt_9 = async_compile.triton('triton_red_fused_add_embedding_mean_mul_pow_rsqrt_9', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.reduction(
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_embedding_mean_mul_pow_rsqrt_9', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00079488}
)
@triton.jit
def triton_red_fused_add_embedding_mean_mul_pow_rsqrt_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    _tmp11 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp7 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.full([XBLOCK, RBLOCK], 50280, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 50280)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 50280")
        tmp6 = tl.load(in_ptr1 + (r1 + (2048*tmp4)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp8 = tmp6 + tmp7
        tmp9 = tmp8 * tmp8
        tmp10 = tl.broadcast_to(tmp9, [XBLOCK, RBLOCK])
        tmp12 = _tmp11 + tmp10
        _tmp11 = tl.where(rmask & xmask, tmp12, _tmp11)
    tmp11 = tl.sum(_tmp11, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp13 = tl.load(in_ptr3 + (r1), rmask, eviction_policy='evict_last', other=0.0)
        tmp20 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp14 = tl.full([XBLOCK, RBLOCK], 50280, tl.int32)
        tmp15 = tmp0 + tmp14
        tmp16 = tmp0 < 0
        tmp17 = tl.where(tmp16, tmp15, tmp0)
        tl.device_assert(((0 <= tmp17) & (tmp17 < 50280)) | ~(xmask), "index out of bounds: 0 <= tmp17 < 50280")
        tmp19 = tl.load(in_ptr1 + (r1 + (2048*tmp17)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp21 = tmp19 + tmp20
        tmp22 = 2048.0
        tmp23 = tmp11 / tmp22
        tmp24 = 1e-05
        tmp25 = tmp23 + tmp24
        tmp26 = libdevice.rsqrt(tmp25)
        tmp27 = tmp21 * tmp26
        tmp28 = tmp13 * tmp27
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp28, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_9.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_embedding_mean_mul_pow_rsqrt_9.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00079488
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/fj/cfjcpgw6c566ntw2v5kmsceiqmnfzpqr75e65nne5b7cclg442jr.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_11, pow_3, variance_2, add_8, rsqrt_2, hidden_states_13, hidden_states_14], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_8 => add_10
#   hidden_states_11 => add_9
#   hidden_states_13 => mul_20
#   hidden_states_14 => mul_21
#   hidden_states_5 => add_4
#   inputs_embeds => embedding
#   pow_3 => pow_3
#   rsqrt_2 => rsqrt_2
#   variance_2 => mean_2
# Graph fragment:
#   %embedding : [num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %add_4 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_10), kwargs = {})
#   %add_9 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, %view_21), kwargs = {})
#   %pow_3 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_9, 2), kwargs = {})
#   %mean_2 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_3, [-1], True), kwargs = {})
#   %add_10 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_2, 1e-05), kwargs = {})
#   %rsqrt_2 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_20 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_9, %rsqrt_2), kwargs = {})
#   %mul_21 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg22_1, %mul_20), kwargs = {})
triton_red_fused_add_embedding_mean_mul_pow_rsqrt_10 = async_compile.triton('triton_red_fused_add_embedding_mean_mul_pow_rsqrt_10', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.reduction(
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_embedding_mean_mul_pow_rsqrt_10', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.001057024}
)
@triton.jit
def triton_red_fused_add_embedding_mean_mul_pow_rsqrt_10(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    _tmp13 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp7 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp9 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.full([XBLOCK, RBLOCK], 50280, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 50280)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 50280")
        tmp6 = tl.load(in_ptr1 + (r1 + (2048*tmp4)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp8 = tmp6 + tmp7
        tmp10 = tmp8 + tmp9
        tmp11 = tmp10 * tmp10
        tmp12 = tl.broadcast_to(tmp11, [XBLOCK, RBLOCK])
        tmp14 = _tmp13 + tmp12
        _tmp13 = tl.where(rmask & xmask, tmp14, _tmp13)
    tmp13 = tl.sum(_tmp13, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp15 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0)
        tmp22 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp24 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp16 = tl.full([XBLOCK, RBLOCK], 50280, tl.int32)
        tmp17 = tmp0 + tmp16
        tmp18 = tmp0 < 0
        tmp19 = tl.where(tmp18, tmp17, tmp0)
        tl.device_assert(((0 <= tmp19) & (tmp19 < 50280)) | ~(xmask), "index out of bounds: 0 <= tmp19 < 50280")
        tmp21 = tl.load(in_ptr1 + (r1 + (2048*tmp19)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp23 = tmp21 + tmp22
        tmp25 = tmp23 + tmp24
        tmp26 = 2048.0
        tmp27 = tmp13 / tmp26
        tmp28 = 1e-05
        tmp29 = tmp27 + tmp28
        tmp30 = libdevice.rsqrt(tmp29)
        tmp31 = tmp25 * tmp30
        tmp32 = tmp15 * tmp31
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp32, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_10.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_embedding_mean_mul_pow_rsqrt_10.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.001057024
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/jn/cjnsudidjdgosw4k4hxv2ydtgxi7xgxe524vtg73bpyyktmthoo5.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_11, hidden_states_17, pow_4, variance_3, add_12, rsqrt_3, hidden_states_19, hidden_states_20], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_12 => add_15
#   hidden_states_11 => add_9
#   hidden_states_17 => add_14
#   hidden_states_19 => mul_30
#   hidden_states_20 => mul_31
#   hidden_states_5 => add_4
#   inputs_embeds => embedding
#   pow_4 => pow_4
#   rsqrt_3 => rsqrt_3
#   variance_3 => mean_3
# Graph fragment:
#   %embedding : [num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %add_4 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_10), kwargs = {})
#   %add_9 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, %view_21), kwargs = {})
#   %add_14 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_9, %view_32), kwargs = {})
#   %pow_4 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_14, 2), kwargs = {})
#   %mean_3 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_4, [-1], True), kwargs = {})
#   %add_15 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_3, 1e-05), kwargs = {})
#   %rsqrt_3 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_15,), kwargs = {})
#   %mul_30 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_14, %rsqrt_3), kwargs = {})
#   %mul_31 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg32_1, %mul_30), kwargs = {})
triton_red_fused_add_embedding_mean_mul_pow_rsqrt_11 = async_compile.triton('triton_red_fused_add_embedding_mean_mul_pow_rsqrt_11', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.reduction(
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*i64', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: '*fp32', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_embedding_mean_mul_pow_rsqrt_11', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.001581312}
)
@triton.jit
def triton_red_fused_add_embedding_mean_mul_pow_rsqrt_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    _tmp15 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp7 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp9 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp11 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([XBLOCK, RBLOCK], 50280, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 50280)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 50280")
        tmp6 = tl.load(in_ptr1 + (r1 + (2048*tmp4)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp8 = tmp6 + tmp7
        tmp10 = tmp8 + tmp9
        tmp12 = tmp10 + tmp11
        tmp13 = tmp12 * tmp12
        tmp14 = tl.broadcast_to(tmp13, [XBLOCK, RBLOCK])
        tmp16 = _tmp15 + tmp14
        _tmp15 = tl.where(rmask & xmask, tmp16, _tmp15)
        tl.store(in_out_ptr0 + (r1 + (2048*x0)), tmp12, rmask & xmask)
    tmp15 = tl.sum(_tmp15, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp17 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0)
        tmp18 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp19 = 2048.0
        tmp20 = tmp15 / tmp19
        tmp21 = 1e-05
        tmp22 = tmp20 + tmp21
        tmp23 = libdevice.rsqrt(tmp22)
        tmp24 = tmp18 * tmp23
        tmp25 = tmp17 * tmp24
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp25, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_6 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_11.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_embedding_mean_mul_pow_rsqrt_11.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.001581312
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/5z/c5zsen2vcch4uc5wqww33qhil7jaqhjrmpogeax5c7isvqzgbb7q.py
# Topologically Sorted Source Nodes: [hidden_states_23, pow_5, variance_4, add_16, rsqrt_4, hidden_states_25, hidden_states_26], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_16 => add_20
#   hidden_states_23 => add_19
#   hidden_states_25 => mul_40
#   hidden_states_26 => mul_41
#   pow_5 => pow_5
#   rsqrt_4 => rsqrt_4
#   variance_4 => mean_4
# Graph fragment:
#   %add_19 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %view_43), kwargs = {})
#   %pow_5 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_19, 2), kwargs = {})
#   %mean_4 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_5, [-1], True), kwargs = {})
#   %add_20 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_4, 1e-05), kwargs = {})
#   %rsqrt_4 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %mul_40 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_19, %rsqrt_4), kwargs = {})
#   %mul_41 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg42_1, %mul_40), kwargs = {})
triton_red_fused_add_mean_mul_pow_rsqrt_12 = async_compile.triton('triton_red_fused_add_mean_mul_pow_rsqrt_12', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.reduction(
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mean_mul_pow_rsqrt_12', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000794624}
)
@triton.jit
def triton_red_fused_add_mean_mul_pow_rsqrt_12(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp5 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp2 * tmp2
        tmp4 = tl.broadcast_to(tmp3, [XBLOCK, RBLOCK])
        tmp6 = _tmp5 + tmp4
        _tmp5 = tl.where(rmask & xmask, tmp6, _tmp5)
    tmp5 = tl.sum(_tmp5, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp7 = tl.load(in_ptr2 + (r1), rmask, eviction_policy='evict_last', other=0.0)
        tmp8 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp9 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp10 = tmp8 + tmp9
        tmp11 = 2048.0
        tmp12 = tmp5 / tmp11
        tmp13 = 1e-05
        tmp14 = tmp12 + tmp13
        tmp15 = libdevice.rsqrt(tmp14)
        tmp16 = tmp10 * tmp15
        tmp17 = tmp7 * tmp16
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp17, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_mean_mul_pow_rsqrt_12.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000794624
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/ia/cia665keipkf745r5qlsdc3rpx5smaktsirrfrbly2nercm2kxfe.py
# Topologically Sorted Source Nodes: [hidden_states_23, hidden_states_29, pow_6, variance_5, add_20, rsqrt_5, hidden_states_31, hidden_states_32], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_20 => add_25
#   hidden_states_23 => add_19
#   hidden_states_29 => add_24
#   hidden_states_31 => mul_50
#   hidden_states_32 => mul_51
#   pow_6 => pow_6
#   rsqrt_5 => rsqrt_5
#   variance_5 => mean_5
# Graph fragment:
#   %add_19 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %view_43), kwargs = {})
#   %add_24 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_19, %view_54), kwargs = {})
#   %pow_6 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_24, 2), kwargs = {})
#   %mean_5 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_6, [-1], True), kwargs = {})
#   %add_25 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_5, 1e-05), kwargs = {})
#   %rsqrt_5 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_25,), kwargs = {})
#   %mul_50 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_24, %rsqrt_5), kwargs = {})
#   %mul_51 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg52_1, %mul_50), kwargs = {})
triton_red_fused_add_mean_mul_pow_rsqrt_13 = async_compile.triton('triton_red_fused_add_mean_mul_pow_rsqrt_13', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.reduction(
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mean_mul_pow_rsqrt_13', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.001056768}
)
@triton.jit
def triton_red_fused_add_mean_mul_pow_rsqrt_13(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp7 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp5 = tmp4 * tmp4
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, RBLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(rmask & xmask, tmp8, _tmp7)
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp9 = tl.load(in_ptr3 + (r1), rmask, eviction_policy='evict_last', other=0.0)
        tmp10 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp11 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp13 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp12 = tmp10 + tmp11
        tmp14 = tmp12 + tmp13
        tmp15 = 2048.0
        tmp16 = tmp7 / tmp15
        tmp17 = 1e-05
        tmp18 = tmp16 + tmp17
        tmp19 = libdevice.rsqrt(tmp18)
        tmp20 = tmp14 * tmp19
        tmp21 = tmp9 * tmp20
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp21, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_mean_mul_pow_rsqrt_13.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.001056768
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/zu/czudumvoaemv2g7exdo56vercwio7eprnf3yt3t4xi3y6jftajrc.py
# Topologically Sorted Source Nodes: [hidden_states_23, hidden_states_29, hidden_states_35, pow_7, variance_6, add_24, rsqrt_6, hidden_states_37, hidden_states_38], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_24 => add_30
#   hidden_states_23 => add_19
#   hidden_states_29 => add_24
#   hidden_states_35 => add_29
#   hidden_states_37 => mul_60
#   hidden_states_38 => mul_61
#   pow_7 => pow_7
#   rsqrt_6 => rsqrt_6
#   variance_6 => mean_6
# Graph fragment:
#   %add_19 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %view_43), kwargs = {})
#   %add_24 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_19, %view_54), kwargs = {})
#   %add_29 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_24, %view_65), kwargs = {})
#   %pow_7 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_29, 2), kwargs = {})
#   %mean_6 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_7, [-1], True), kwargs = {})
#   %add_30 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_6, 1e-05), kwargs = {})
#   %rsqrt_6 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_30,), kwargs = {})
#   %mul_60 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, %rsqrt_6), kwargs = {})
#   %mul_61 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg62_1, %mul_60), kwargs = {})
triton_red_fused_add_mean_mul_pow_rsqrt_14 = async_compile.triton('triton_red_fused_add_mean_mul_pow_rsqrt_14', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.reduction(
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mean_mul_pow_rsqrt_14', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 9, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.001318912}
)
@triton.jit
def triton_red_fused_add_mean_mul_pow_rsqrt_14(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp9 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp5 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp6 = tmp4 + tmp5
        tmp7 = tmp6 * tmp6
        tmp8 = tl.broadcast_to(tmp7, [XBLOCK, RBLOCK])
        tmp10 = _tmp9 + tmp8
        _tmp9 = tl.where(rmask & xmask, tmp10, _tmp9)
    tmp9 = tl.sum(_tmp9, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp11 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0)
        tmp12 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp13 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp15 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp17 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp14 = tmp12 + tmp13
        tmp16 = tmp14 + tmp15
        tmp18 = tmp16 + tmp17
        tmp19 = 2048.0
        tmp20 = tmp9 / tmp19
        tmp21 = 1e-05
        tmp22 = tmp20 + tmp21
        tmp23 = libdevice.rsqrt(tmp22)
        tmp24 = tmp18 * tmp23
        tmp25 = tmp11 * tmp24
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp25, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_mean_mul_pow_rsqrt_14.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.001318912
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/og/cog7wnep7oyojkdklwnb23ef7tdxadatrtbai4e5gxnsal6cjp4i.py
# Topologically Sorted Source Nodes: [hidden_states_23, hidden_states_29, hidden_states_35, hidden_states_41, pow_8, variance_7, add_28, rsqrt_7, hidden_states_43, hidden_states_44], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_28 => add_35
#   hidden_states_23 => add_19
#   hidden_states_29 => add_24
#   hidden_states_35 => add_29
#   hidden_states_41 => add_34
#   hidden_states_43 => mul_70
#   hidden_states_44 => mul_71
#   pow_8 => pow_8
#   rsqrt_7 => rsqrt_7
#   variance_7 => mean_7
# Graph fragment:
#   %add_19 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %view_43), kwargs = {})
#   %add_24 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_19, %view_54), kwargs = {})
#   %add_29 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_24, %view_65), kwargs = {})
#   %add_34 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_29, %view_76), kwargs = {})
#   %pow_8 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_34, 2), kwargs = {})
#   %mean_7 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_8, [-1], True), kwargs = {})
#   %add_35 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_7, 1e-05), kwargs = {})
#   %rsqrt_7 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_35,), kwargs = {})
#   %mul_70 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_34, %rsqrt_7), kwargs = {})
#   %mul_71 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg72_1, %mul_70), kwargs = {})
triton_red_fused_add_mean_mul_pow_rsqrt_15 = async_compile.triton('triton_red_fused_add_mean_mul_pow_rsqrt_15', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.reduction(
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: '*fp32', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mean_mul_pow_rsqrt_15', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.0018432}
)
@triton.jit
def triton_red_fused_add_mean_mul_pow_rsqrt_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp11 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp3 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp5 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp7 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp6 = tmp4 + tmp5
        tmp8 = tmp6 + tmp7
        tmp9 = tmp8 * tmp8
        tmp10 = tl.broadcast_to(tmp9, [XBLOCK, RBLOCK])
        tmp12 = _tmp11 + tmp10
        _tmp11 = tl.where(rmask & xmask, tmp12, _tmp11)
        tl.store(in_out_ptr0 + (r1 + (2048*x0)), tmp8, rmask & xmask)
    tmp11 = tl.sum(_tmp11, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp13 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0)
        tmp14 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp15 = 2048.0
        tmp16 = tmp11 / tmp15
        tmp17 = 1e-05
        tmp18 = tmp16 + tmp17
        tmp19 = libdevice.rsqrt(tmp18)
        tmp20 = tmp14 * tmp19
        tmp21 = tmp13 * tmp20
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp21, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_6 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_mean_mul_pow_rsqrt_15.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.0018432
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/y2/cy2sg74n4boc6kkvvx73e3dyvpjd4prosuh6rl7stkinf3txptes.py
# Topologically Sorted Source Nodes: [hidden_states_47, hidden_states_53, hidden_states_59, hidden_states_65, pow_12, variance_11, add_44, rsqrt_11, hidden_states_67, hidden_states_68], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_44 => add_55
#   hidden_states_47 => add_39
#   hidden_states_53 => add_44
#   hidden_states_59 => add_49
#   hidden_states_65 => add_54
#   hidden_states_67 => mul_110
#   hidden_states_68 => mul_111
#   pow_12 => pow_12
#   rsqrt_11 => rsqrt_11
#   variance_11 => mean_11
# Graph fragment:
#   %add_39 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_34, %view_87), kwargs = {})
#   %add_44 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_39, %view_98), kwargs = {})
#   %add_49 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_44, %view_109), kwargs = {})
#   %add_54 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_49, %view_120), kwargs = {})
#   %pow_12 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_54, 2), kwargs = {})
#   %mean_11 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_12, [-1], True), kwargs = {})
#   %add_55 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_11, 1e-05), kwargs = {})
#   %rsqrt_11 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_55,), kwargs = {})
#   %mul_110 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_54, %rsqrt_11), kwargs = {})
#   %mul_111 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg112_1, %mul_110), kwargs = {})
triton_red_fused_add_mean_mul_pow_rsqrt_16 = async_compile.triton('triton_red_fused_add_mean_mul_pow_rsqrt_16', '''
import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid

@triton_heuristics.reduction(
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: '*fp32', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mean_mul_pow_rsqrt_16', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.0018432}
)
@triton.jit
def triton_red_fused_add_mean_mul_pow_rsqrt_16(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp11 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp3 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp5 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp7 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp6 = tmp4 + tmp5
        tmp8 = tmp6 + tmp7
        tmp9 = tmp8 * tmp8
        tmp10 = tl.broadcast_to(tmp9, [XBLOCK, RBLOCK])
        tmp12 = _tmp11 + tmp10
        _tmp11 = tl.where(rmask & xmask, tmp12, _tmp11)
        tl.store(in_out_ptr0 + (r1 + (2048*x0)), tmp8, rmask & xmask)
    tmp11 = tl.sum(_tmp11, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp13 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0)
        tmp14 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp15 = 2048.0
        tmp16 = tmp11 / tmp15
        tmp17 = 1e-05
        tmp18 = tmp16 + tmp17
        tmp19 = libdevice.rsqrt(tmp18)
        tmp20 = tmp14 * tmp19
        tmp21 = tmp13 * tmp20
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp21, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_6 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mean_mul_pow_rsqrt_16.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_mean_mul_pow_rsqrt_16.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.0018432
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpgzar1qdn/gr/cgrzeimqypx7ff56xp3rlf6d6b6nw5jg2jojontv2jon7nb4rcaz.py
# Topologically Sorted Source Nodes: [linear_192], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   linear_192 => mm_192
# Graph fragment:
#   %mm_192 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_528, %permute_384), kwargs = {})
triton_tem_fused_mm_17 = async_compile.triton('triton_tem_fused_mm_17', '''
from torch._dynamo.testing import rand_strided
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import torch
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid



import triton
import triton.language as tl
from triton.compiler.compiler import AttrsDescriptor

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, instance_descriptor, DeviceProperties

@triton_heuristics.template(
    num_stages=3,
    num_warps=4,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_17', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.418591744},
)
@triton.jit
def triton_tem_fused_mm_17(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 32
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 32
    A = arg_A
    B = arg_B

    M = 32
    N = 50280
    K = 2048
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    stride_am = 2048
    stride_ak = 1
    stride_bk = 1
    stride_bn = 2048

    # based on triton.ops.matmul
    pid = tl.program_id(0)
    grid_m = (M + BLOCK_M - 1) // BLOCK_M
    grid_n = (N + BLOCK_N - 1) // BLOCK_N

    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if (stride_am == 1 and stride_ak == M) or (stride_am == K and stride_ak == 1):
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    else:
        ram = rm % M
    if (stride_bk == 1 and stride_bn == K) or (stride_bk == N and stride_bn == 1):
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    else:
        rbn = rn % N
    rk = tl.arange(0, BLOCK_K)
    A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
    for k in range(K, 0, -BLOCK_K):
        if EVEN_K:
            a = tl.load(A)
            b = tl.load(B)
        else:
            a = tl.load(A, mask=rk[None, :] < k, other=0.)
            b = tl.load(B, mask=rk[:, None] < k, other=0.)
        if B_PROLOGUE_CAST_TYPE is not None:
            b = b.to(B_PROLOGUE_CAST_TYPE)
        acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)
        A += BLOCK_K * stride_ak
        B += BLOCK_K * stride_bk

    # rematerialize rm and rn to save registers
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    idx_m = rm[:, None]
    idx_n = rn[None, :]
    mask = (idx_m < M) & (idx_n < N)

    # inductor generates a suffix
    xindex = idx_n + (50280*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 50280), (50280, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_17.run(*args, grid=(393, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_17.benchmark_all_configs(*args, grid=(393, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.418591744
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta4 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 128, 'BLOCK_K': 32}


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1 = args
    args.clear()
    assert_size_stride(arg0_1, (32, 1), (1, 1))
    assert_size_stride(arg1_1, (50280, 2048), (2048, 1))
    assert_size_stride(arg2_1, (2048, ), (1, ))
    assert_size_stride(arg3_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg4_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg5_1, (4096, ), (1, ))
    assert_size_stride(arg6_1, (160, 4096), (4096, 1))
    assert_size_stride(arg7_1, (4096, 128), (128, 1))
    assert_size_stride(arg8_1, (4096, ), (1, ))
    assert_size_stride(arg9_1, (4096, 16), (16, 1))
    assert_size_stride(arg10_1, (4096, ), (1, ))
    assert_size_stride(arg11_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg12_1, (2048, ), (1, ))
    assert_size_stride(arg13_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg14_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg15_1, (4096, ), (1, ))
    assert_size_stride(arg16_1, (160, 4096), (4096, 1))
    assert_size_stride(arg17_1, (4096, 128), (128, 1))
    assert_size_stride(arg18_1, (4096, ), (1, ))
    assert_size_stride(arg19_1, (4096, 16), (16, 1))
    assert_size_stride(arg20_1, (4096, ), (1, ))
    assert_size_stride(arg21_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg22_1, (2048, ), (1, ))
    assert_size_stride(arg23_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg24_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg25_1, (4096, ), (1, ))
    assert_size_stride(arg26_1, (160, 4096), (4096, 1))
    assert_size_stride(arg27_1, (4096, 128), (128, 1))
    assert_size_stride(arg28_1, (4096, ), (1, ))
    assert_size_stride(arg29_1, (4096, 16), (16, 1))
    assert_size_stride(arg30_1, (4096, ), (1, ))
    assert_size_stride(arg31_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg32_1, (2048, ), (1, ))
    assert_size_stride(arg33_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg34_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg35_1, (4096, ), (1, ))
    assert_size_stride(arg36_1, (160, 4096), (4096, 1))
    assert_size_stride(arg37_1, (4096, 128), (128, 1))
    assert_size_stride(arg38_1, (4096, ), (1, ))
    assert_size_stride(arg39_1, (4096, 16), (16, 1))
    assert_size_stride(arg40_1, (4096, ), (1, ))
    assert_size_stride(arg41_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg42_1, (2048, ), (1, ))
    assert_size_stride(arg43_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg44_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg45_1, (4096, ), (1, ))
    assert_size_stride(arg46_1, (160, 4096), (4096, 1))
    assert_size_stride(arg47_1, (4096, 128), (128, 1))
    assert_size_stride(arg48_1, (4096, ), (1, ))
    assert_size_stride(arg49_1, (4096, 16), (16, 1))
    assert_size_stride(arg50_1, (4096, ), (1, ))
    assert_size_stride(arg51_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg52_1, (2048, ), (1, ))
    assert_size_stride(arg53_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg54_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg55_1, (4096, ), (1, ))
    assert_size_stride(arg56_1, (160, 4096), (4096, 1))
    assert_size_stride(arg57_1, (4096, 128), (128, 1))
    assert_size_stride(arg58_1, (4096, ), (1, ))
    assert_size_stride(arg59_1, (4096, 16), (16, 1))
    assert_size_stride(arg60_1, (4096, ), (1, ))
    assert_size_stride(arg61_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg62_1, (2048, ), (1, ))
    assert_size_stride(arg63_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg64_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg65_1, (4096, ), (1, ))
    assert_size_stride(arg66_1, (160, 4096), (4096, 1))
    assert_size_stride(arg67_1, (4096, 128), (128, 1))
    assert_size_stride(arg68_1, (4096, ), (1, ))
    assert_size_stride(arg69_1, (4096, 16), (16, 1))
    assert_size_stride(arg70_1, (4096, ), (1, ))
    assert_size_stride(arg71_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg72_1, (2048, ), (1, ))
    assert_size_stride(arg73_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg74_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg75_1, (4096, ), (1, ))
    assert_size_stride(arg76_1, (160, 4096), (4096, 1))
    assert_size_stride(arg77_1, (4096, 128), (128, 1))
    assert_size_stride(arg78_1, (4096, ), (1, ))
    assert_size_stride(arg79_1, (4096, 16), (16, 1))
    assert_size_stride(arg80_1, (4096, ), (1, ))
    assert_size_stride(arg81_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg82_1, (2048, ), (1, ))
    assert_size_stride(arg83_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg84_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg85_1, (4096, ), (1, ))
    assert_size_stride(arg86_1, (160, 4096), (4096, 1))
    assert_size_stride(arg87_1, (4096, 128), (128, 1))
    assert_size_stride(arg88_1, (4096, ), (1, ))
    assert_size_stride(arg89_1, (4096, 16), (16, 1))
    assert_size_stride(arg90_1, (4096, ), (1, ))
    assert_size_stride(arg91_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg92_1, (2048, ), (1, ))
    assert_size_stride(arg93_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg94_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg95_1, (4096, ), (1, ))
    assert_size_stride(arg96_1, (160, 4096), (4096, 1))
    assert_size_stride(arg97_1, (4096, 128), (128, 1))
    assert_size_stride(arg98_1, (4096, ), (1, ))
    assert_size_stride(arg99_1, (4096, 16), (16, 1))
    assert_size_stride(arg100_1, (4096, ), (1, ))
    assert_size_stride(arg101_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg102_1, (2048, ), (1, ))
    assert_size_stride(arg103_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg104_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg105_1, (4096, ), (1, ))
    assert_size_stride(arg106_1, (160, 4096), (4096, 1))
    assert_size_stride(arg107_1, (4096, 128), (128, 1))
    assert_size_stride(arg108_1, (4096, ), (1, ))
    assert_size_stride(arg109_1, (4096, 16), (16, 1))
    assert_size_stride(arg110_1, (4096, ), (1, ))
    assert_size_stride(arg111_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg112_1, (2048, ), (1, ))
    assert_size_stride(arg113_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg114_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg115_1, (4096, ), (1, ))
    assert_size_stride(arg116_1, (160, 4096), (4096, 1))
    assert_size_stride(arg117_1, (4096, 128), (128, 1))
    assert_size_stride(arg118_1, (4096, ), (1, ))
    assert_size_stride(arg119_1, (4096, 16), (16, 1))
    assert_size_stride(arg120_1, (4096, ), (1, ))
    assert_size_stride(arg121_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg122_1, (2048, ), (1, ))
    assert_size_stride(arg123_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg124_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg125_1, (4096, ), (1, ))
    assert_size_stride(arg126_1, (160, 4096), (4096, 1))
    assert_size_stride(arg127_1, (4096, 128), (128, 1))
    assert_size_stride(arg128_1, (4096, ), (1, ))
    assert_size_stride(arg129_1, (4096, 16), (16, 1))
    assert_size_stride(arg130_1, (4096, ), (1, ))
    assert_size_stride(arg131_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg132_1, (2048, ), (1, ))
    assert_size_stride(arg133_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg134_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg135_1, (4096, ), (1, ))
    assert_size_stride(arg136_1, (160, 4096), (4096, 1))
    assert_size_stride(arg137_1, (4096, 128), (128, 1))
    assert_size_stride(arg138_1, (4096, ), (1, ))
    assert_size_stride(arg139_1, (4096, 16), (16, 1))
    assert_size_stride(arg140_1, (4096, ), (1, ))
    assert_size_stride(arg141_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg142_1, (2048, ), (1, ))
    assert_size_stride(arg143_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg144_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg145_1, (4096, ), (1, ))
    assert_size_stride(arg146_1, (160, 4096), (4096, 1))
    assert_size_stride(arg147_1, (4096, 128), (128, 1))
    assert_size_stride(arg148_1, (4096, ), (1, ))
    assert_size_stride(arg149_1, (4096, 16), (16, 1))
    assert_size_stride(arg150_1, (4096, ), (1, ))
    assert_size_stride(arg151_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg152_1, (2048, ), (1, ))
    assert_size_stride(arg153_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg154_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg155_1, (4096, ), (1, ))
    assert_size_stride(arg156_1, (160, 4096), (4096, 1))
    assert_size_stride(arg157_1, (4096, 128), (128, 1))
    assert_size_stride(arg158_1, (4096, ), (1, ))
    assert_size_stride(arg159_1, (4096, 16), (16, 1))
    assert_size_stride(arg160_1, (4096, ), (1, ))
    assert_size_stride(arg161_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg162_1, (2048, ), (1, ))
    assert_size_stride(arg163_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg164_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg165_1, (4096, ), (1, ))
    assert_size_stride(arg166_1, (160, 4096), (4096, 1))
    assert_size_stride(arg167_1, (4096, 128), (128, 1))
    assert_size_stride(arg168_1, (4096, ), (1, ))
    assert_size_stride(arg169_1, (4096, 16), (16, 1))
    assert_size_stride(arg170_1, (4096, ), (1, ))
    assert_size_stride(arg171_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg172_1, (2048, ), (1, ))
    assert_size_stride(arg173_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg174_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg175_1, (4096, ), (1, ))
    assert_size_stride(arg176_1, (160, 4096), (4096, 1))
    assert_size_stride(arg177_1, (4096, 128), (128, 1))
    assert_size_stride(arg178_1, (4096, ), (1, ))
    assert_size_stride(arg179_1, (4096, 16), (16, 1))
    assert_size_stride(arg180_1, (4096, ), (1, ))
    assert_size_stride(arg181_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg182_1, (2048, ), (1, ))
    assert_size_stride(arg183_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg184_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg185_1, (4096, ), (1, ))
    assert_size_stride(arg186_1, (160, 4096), (4096, 1))
    assert_size_stride(arg187_1, (4096, 128), (128, 1))
    assert_size_stride(arg188_1, (4096, ), (1, ))
    assert_size_stride(arg189_1, (4096, 16), (16, 1))
    assert_size_stride(arg190_1, (4096, ), (1, ))
    assert_size_stride(arg191_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg192_1, (2048, ), (1, ))
    assert_size_stride(arg193_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg194_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg195_1, (4096, ), (1, ))
    assert_size_stride(arg196_1, (160, 4096), (4096, 1))
    assert_size_stride(arg197_1, (4096, 128), (128, 1))
    assert_size_stride(arg198_1, (4096, ), (1, ))
    assert_size_stride(arg199_1, (4096, 16), (16, 1))
    assert_size_stride(arg200_1, (4096, ), (1, ))
    assert_size_stride(arg201_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg202_1, (2048, ), (1, ))
    assert_size_stride(arg203_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg204_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg205_1, (4096, ), (1, ))
    assert_size_stride(arg206_1, (160, 4096), (4096, 1))
    assert_size_stride(arg207_1, (4096, 128), (128, 1))
    assert_size_stride(arg208_1, (4096, ), (1, ))
    assert_size_stride(arg209_1, (4096, 16), (16, 1))
    assert_size_stride(arg210_1, (4096, ), (1, ))
    assert_size_stride(arg211_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg212_1, (2048, ), (1, ))
    assert_size_stride(arg213_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg214_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg215_1, (4096, ), (1, ))
    assert_size_stride(arg216_1, (160, 4096), (4096, 1))
    assert_size_stride(arg217_1, (4096, 128), (128, 1))
    assert_size_stride(arg218_1, (4096, ), (1, ))
    assert_size_stride(arg219_1, (4096, 16), (16, 1))
    assert_size_stride(arg220_1, (4096, ), (1, ))
    assert_size_stride(arg221_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg222_1, (2048, ), (1, ))
    assert_size_stride(arg223_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg224_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg225_1, (4096, ), (1, ))
    assert_size_stride(arg226_1, (160, 4096), (4096, 1))
    assert_size_stride(arg227_1, (4096, 128), (128, 1))
    assert_size_stride(arg228_1, (4096, ), (1, ))
    assert_size_stride(arg229_1, (4096, 16), (16, 1))
    assert_size_stride(arg230_1, (4096, ), (1, ))
    assert_size_stride(arg231_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg232_1, (2048, ), (1, ))
    assert_size_stride(arg233_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg234_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg235_1, (4096, ), (1, ))
    assert_size_stride(arg236_1, (160, 4096), (4096, 1))
    assert_size_stride(arg237_1, (4096, 128), (128, 1))
    assert_size_stride(arg238_1, (4096, ), (1, ))
    assert_size_stride(arg239_1, (4096, 16), (16, 1))
    assert_size_stride(arg240_1, (4096, ), (1, ))
    assert_size_stride(arg241_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg242_1, (2048, ), (1, ))
    assert_size_stride(arg243_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg244_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg245_1, (4096, ), (1, ))
    assert_size_stride(arg246_1, (160, 4096), (4096, 1))
    assert_size_stride(arg247_1, (4096, 128), (128, 1))
    assert_size_stride(arg248_1, (4096, ), (1, ))
    assert_size_stride(arg249_1, (4096, 16), (16, 1))
    assert_size_stride(arg250_1, (4096, ), (1, ))
    assert_size_stride(arg251_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg252_1, (2048, ), (1, ))
    assert_size_stride(arg253_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg254_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg255_1, (4096, ), (1, ))
    assert_size_stride(arg256_1, (160, 4096), (4096, 1))
    assert_size_stride(arg257_1, (4096, 128), (128, 1))
    assert_size_stride(arg258_1, (4096, ), (1, ))
    assert_size_stride(arg259_1, (4096, 16), (16, 1))
    assert_size_stride(arg260_1, (4096, ), (1, ))
    assert_size_stride(arg261_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg262_1, (2048, ), (1, ))
    assert_size_stride(arg263_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg264_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg265_1, (4096, ), (1, ))
    assert_size_stride(arg266_1, (160, 4096), (4096, 1))
    assert_size_stride(arg267_1, (4096, 128), (128, 1))
    assert_size_stride(arg268_1, (4096, ), (1, ))
    assert_size_stride(arg269_1, (4096, 16), (16, 1))
    assert_size_stride(arg270_1, (4096, ), (1, ))
    assert_size_stride(arg271_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg272_1, (2048, ), (1, ))
    assert_size_stride(arg273_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg274_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg275_1, (4096, ), (1, ))
    assert_size_stride(arg276_1, (160, 4096), (4096, 1))
    assert_size_stride(arg277_1, (4096, 128), (128, 1))
    assert_size_stride(arg278_1, (4096, ), (1, ))
    assert_size_stride(arg279_1, (4096, 16), (16, 1))
    assert_size_stride(arg280_1, (4096, ), (1, ))
    assert_size_stride(arg281_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg282_1, (2048, ), (1, ))
    assert_size_stride(arg283_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg284_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg285_1, (4096, ), (1, ))
    assert_size_stride(arg286_1, (160, 4096), (4096, 1))
    assert_size_stride(arg287_1, (4096, 128), (128, 1))
    assert_size_stride(arg288_1, (4096, ), (1, ))
    assert_size_stride(arg289_1, (4096, 16), (16, 1))
    assert_size_stride(arg290_1, (4096, ), (1, ))
    assert_size_stride(arg291_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg292_1, (2048, ), (1, ))
    assert_size_stride(arg293_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg294_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg295_1, (4096, ), (1, ))
    assert_size_stride(arg296_1, (160, 4096), (4096, 1))
    assert_size_stride(arg297_1, (4096, 128), (128, 1))
    assert_size_stride(arg298_1, (4096, ), (1, ))
    assert_size_stride(arg299_1, (4096, 16), (16, 1))
    assert_size_stride(arg300_1, (4096, ), (1, ))
    assert_size_stride(arg301_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg302_1, (2048, ), (1, ))
    assert_size_stride(arg303_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg304_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg305_1, (4096, ), (1, ))
    assert_size_stride(arg306_1, (160, 4096), (4096, 1))
    assert_size_stride(arg307_1, (4096, 128), (128, 1))
    assert_size_stride(arg308_1, (4096, ), (1, ))
    assert_size_stride(arg309_1, (4096, 16), (16, 1))
    assert_size_stride(arg310_1, (4096, ), (1, ))
    assert_size_stride(arg311_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg312_1, (2048, ), (1, ))
    assert_size_stride(arg313_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg314_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg315_1, (4096, ), (1, ))
    assert_size_stride(arg316_1, (160, 4096), (4096, 1))
    assert_size_stride(arg317_1, (4096, 128), (128, 1))
    assert_size_stride(arg318_1, (4096, ), (1, ))
    assert_size_stride(arg319_1, (4096, 16), (16, 1))
    assert_size_stride(arg320_1, (4096, ), (1, ))
    assert_size_stride(arg321_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg322_1, (2048, ), (1, ))
    assert_size_stride(arg323_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg324_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg325_1, (4096, ), (1, ))
    assert_size_stride(arg326_1, (160, 4096), (4096, 1))
    assert_size_stride(arg327_1, (4096, 128), (128, 1))
    assert_size_stride(arg328_1, (4096, ), (1, ))
    assert_size_stride(arg329_1, (4096, 16), (16, 1))
    assert_size_stride(arg330_1, (4096, ), (1, ))
    assert_size_stride(arg331_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg332_1, (2048, ), (1, ))
    assert_size_stride(arg333_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg334_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg335_1, (4096, ), (1, ))
    assert_size_stride(arg336_1, (160, 4096), (4096, 1))
    assert_size_stride(arg337_1, (4096, 128), (128, 1))
    assert_size_stride(arg338_1, (4096, ), (1, ))
    assert_size_stride(arg339_1, (4096, 16), (16, 1))
    assert_size_stride(arg340_1, (4096, ), (1, ))
    assert_size_stride(arg341_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg342_1, (2048, ), (1, ))
    assert_size_stride(arg343_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg344_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg345_1, (4096, ), (1, ))
    assert_size_stride(arg346_1, (160, 4096), (4096, 1))
    assert_size_stride(arg347_1, (4096, 128), (128, 1))
    assert_size_stride(arg348_1, (4096, ), (1, ))
    assert_size_stride(arg349_1, (4096, 16), (16, 1))
    assert_size_stride(arg350_1, (4096, ), (1, ))
    assert_size_stride(arg351_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg352_1, (2048, ), (1, ))
    assert_size_stride(arg353_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg354_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg355_1, (4096, ), (1, ))
    assert_size_stride(arg356_1, (160, 4096), (4096, 1))
    assert_size_stride(arg357_1, (4096, 128), (128, 1))
    assert_size_stride(arg358_1, (4096, ), (1, ))
    assert_size_stride(arg359_1, (4096, 16), (16, 1))
    assert_size_stride(arg360_1, (4096, ), (1, ))
    assert_size_stride(arg361_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg362_1, (2048, ), (1, ))
    assert_size_stride(arg363_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg364_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg365_1, (4096, ), (1, ))
    assert_size_stride(arg366_1, (160, 4096), (4096, 1))
    assert_size_stride(arg367_1, (4096, 128), (128, 1))
    assert_size_stride(arg368_1, (4096, ), (1, ))
    assert_size_stride(arg369_1, (4096, 16), (16, 1))
    assert_size_stride(arg370_1, (4096, ), (1, ))
    assert_size_stride(arg371_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg372_1, (2048, ), (1, ))
    assert_size_stride(arg373_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg374_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg375_1, (4096, ), (1, ))
    assert_size_stride(arg376_1, (160, 4096), (4096, 1))
    assert_size_stride(arg377_1, (4096, 128), (128, 1))
    assert_size_stride(arg378_1, (4096, ), (1, ))
    assert_size_stride(arg379_1, (4096, 16), (16, 1))
    assert_size_stride(arg380_1, (4096, ), (1, ))
    assert_size_stride(arg381_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg382_1, (2048, ), (1, ))
    assert_size_stride(arg383_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg384_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg385_1, (4096, ), (1, ))
    assert_size_stride(arg386_1, (160, 4096), (4096, 1))
    assert_size_stride(arg387_1, (4096, 128), (128, 1))
    assert_size_stride(arg388_1, (4096, ), (1, ))
    assert_size_stride(arg389_1, (4096, 16), (16, 1))
    assert_size_stride(arg390_1, (4096, ), (1, ))
    assert_size_stride(arg391_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg392_1, (2048, ), (1, ))
    assert_size_stride(arg393_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg394_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg395_1, (4096, ), (1, ))
    assert_size_stride(arg396_1, (160, 4096), (4096, 1))
    assert_size_stride(arg397_1, (4096, 128), (128, 1))
    assert_size_stride(arg398_1, (4096, ), (1, ))
    assert_size_stride(arg399_1, (4096, 16), (16, 1))
    assert_size_stride(arg400_1, (4096, ), (1, ))
    assert_size_stride(arg401_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg402_1, (2048, ), (1, ))
    assert_size_stride(arg403_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg404_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg405_1, (4096, ), (1, ))
    assert_size_stride(arg406_1, (160, 4096), (4096, 1))
    assert_size_stride(arg407_1, (4096, 128), (128, 1))
    assert_size_stride(arg408_1, (4096, ), (1, ))
    assert_size_stride(arg409_1, (4096, 16), (16, 1))
    assert_size_stride(arg410_1, (4096, ), (1, ))
    assert_size_stride(arg411_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg412_1, (2048, ), (1, ))
    assert_size_stride(arg413_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg414_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg415_1, (4096, ), (1, ))
    assert_size_stride(arg416_1, (160, 4096), (4096, 1))
    assert_size_stride(arg417_1, (4096, 128), (128, 1))
    assert_size_stride(arg418_1, (4096, ), (1, ))
    assert_size_stride(arg419_1, (4096, 16), (16, 1))
    assert_size_stride(arg420_1, (4096, ), (1, ))
    assert_size_stride(arg421_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg422_1, (2048, ), (1, ))
    assert_size_stride(arg423_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg424_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg425_1, (4096, ), (1, ))
    assert_size_stride(arg426_1, (160, 4096), (4096, 1))
    assert_size_stride(arg427_1, (4096, 128), (128, 1))
    assert_size_stride(arg428_1, (4096, ), (1, ))
    assert_size_stride(arg429_1, (4096, 16), (16, 1))
    assert_size_stride(arg430_1, (4096, ), (1, ))
    assert_size_stride(arg431_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg432_1, (2048, ), (1, ))
    assert_size_stride(arg433_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg434_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg435_1, (4096, ), (1, ))
    assert_size_stride(arg436_1, (160, 4096), (4096, 1))
    assert_size_stride(arg437_1, (4096, 128), (128, 1))
    assert_size_stride(arg438_1, (4096, ), (1, ))
    assert_size_stride(arg439_1, (4096, 16), (16, 1))
    assert_size_stride(arg440_1, (4096, ), (1, ))
    assert_size_stride(arg441_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg442_1, (2048, ), (1, ))
    assert_size_stride(arg443_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg444_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg445_1, (4096, ), (1, ))
    assert_size_stride(arg446_1, (160, 4096), (4096, 1))
    assert_size_stride(arg447_1, (4096, 128), (128, 1))
    assert_size_stride(arg448_1, (4096, ), (1, ))
    assert_size_stride(arg449_1, (4096, 16), (16, 1))
    assert_size_stride(arg450_1, (4096, ), (1, ))
    assert_size_stride(arg451_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg452_1, (2048, ), (1, ))
    assert_size_stride(arg453_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg454_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg455_1, (4096, ), (1, ))
    assert_size_stride(arg456_1, (160, 4096), (4096, 1))
    assert_size_stride(arg457_1, (4096, 128), (128, 1))
    assert_size_stride(arg458_1, (4096, ), (1, ))
    assert_size_stride(arg459_1, (4096, 16), (16, 1))
    assert_size_stride(arg460_1, (4096, ), (1, ))
    assert_size_stride(arg461_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg462_1, (2048, ), (1, ))
    assert_size_stride(arg463_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg464_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg465_1, (4096, ), (1, ))
    assert_size_stride(arg466_1, (160, 4096), (4096, 1))
    assert_size_stride(arg467_1, (4096, 128), (128, 1))
    assert_size_stride(arg468_1, (4096, ), (1, ))
    assert_size_stride(arg469_1, (4096, 16), (16, 1))
    assert_size_stride(arg470_1, (4096, ), (1, ))
    assert_size_stride(arg471_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg472_1, (2048, ), (1, ))
    assert_size_stride(arg473_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg474_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg475_1, (4096, ), (1, ))
    assert_size_stride(arg476_1, (160, 4096), (4096, 1))
    assert_size_stride(arg477_1, (4096, 128), (128, 1))
    assert_size_stride(arg478_1, (4096, ), (1, ))
    assert_size_stride(arg479_1, (4096, 16), (16, 1))
    assert_size_stride(arg480_1, (4096, ), (1, ))
    assert_size_stride(arg481_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg482_1, (2048, ), (1, ))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf1 = empty_strided_cuda((32, 1, 2048), (2048, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [inputs_embeds, pow_1, variance, add, rsqrt, hidden_states_1, hidden_states_2], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0.run(arg0_1, arg1_1, arg2_1, buf1, 32, 2048, grid=grid(32), stream=stream0)
        del arg2_1
        buf2 = empty_strided_cuda((32, 8192), (8192, 1), torch.float32)
        # Topologically Sorted Source Nodes: [linear], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1, arg3_1, buf2, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg3_1
        # Topologically Sorted Source Nodes: [conv1d], Original ATen: [aten.convolution]
        buf3 = extern_kernels.convolution(reinterpret_tensor(buf2, (32, 4096, 1), (8192, 1, 8192), 0), arg4_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf3, (32, 4096, 4), (16384, 4, 1))
        del arg4_1
        buf4 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [hidden_states_4], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf3, arg5_1, buf4, 131072, grid=grid(131072), stream=stream0)
        del arg5_1
        del buf3
        buf5 = empty_strided_cuda((32, 160), (160, 1), torch.float32)
        # Topologically Sorted Source Nodes: [ssm_parameters], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf4, arg6_1, buf5, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg6_1
        buf6 = empty_strided_cuda((32, 4096), (4096, 1), torch.float32)
        # Topologically Sorted Source Nodes: [discrete_time_step], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf5, arg7_1, buf6, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg7_1
        buf7 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        # Topologically Sorted Source Nodes: [ssm_state, mul_5, ssm_state_1], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg9_1, buf6, arg8_1, buf5, buf4, buf7, 2097152, grid=grid(2097152), stream=stream0)
        del arg8_1
        del arg9_1
        buf8 = reinterpret_tensor(buf6, (32, 4096, 1), (4096, 1, 1), 0); del buf6  # reuse
        # Topologically Sorted Source Nodes: [ssm_state, mul_5, ssm_state_1, scan_output], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf7, buf5, buf8, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf9 = buf4; del buf4  # reuse
        # Topologically Sorted Source Nodes: [mul_6, scan_output_2, silu_1, scan_output_3], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf9, buf8, arg10_1, buf2, 131072, grid=grid(131072), stream=stream0)
        del arg10_1
        buf10 = reinterpret_tensor(buf1, (32, 2048), (2048, 1), 0); del buf1  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf9, arg11_1, buf10, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg11_1
        buf12 = empty_strided_cuda((32, 1, 2048), (2048, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, pow_2, variance_1, add_4, rsqrt_1, hidden_states_7, hidden_states_8], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_9.run(arg0_1, arg1_1, buf10, arg12_1, buf12, 32, 2048, grid=grid(32), stream=stream0)
        del arg12_1
        buf13 = buf2; del buf2  # reuse
        # Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf12, arg13_1, buf13, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg13_1
        # Topologically Sorted Source Nodes: [conv1d_1], Original ATen: [aten.convolution]
        buf14 = extern_kernels.convolution(reinterpret_tensor(buf13, (32, 4096, 1), (8192, 1, 8192), 0), arg14_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf14, (32, 4096, 4), (16384, 4, 1))
        del arg14_1
        buf15 = buf9; del buf9  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_10], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf14, arg15_1, buf15, 131072, grid=grid(131072), stream=stream0)
        del arg15_1
        del buf14
        buf16 = buf5; del buf5  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_1], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf15, arg16_1, buf16, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg16_1
        buf17 = reinterpret_tensor(buf8, (32, 4096), (4096, 1), 0); del buf8  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_2], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf16, arg17_1, buf17, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg17_1
        buf18 = buf7; del buf7  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_2, mul_13, ssm_state_3], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg19_1, buf17, arg18_1, buf16, buf15, buf18, 2097152, grid=grid(2097152), stream=stream0)
        del arg18_1
        del arg19_1
        buf19 = reinterpret_tensor(buf17, (32, 4096, 1), (4096, 1, 1), 0); del buf17  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_2, mul_13, ssm_state_3, scan_output_4], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf18, buf16, buf19, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf20 = buf15; del buf15  # reuse
        # Topologically Sorted Source Nodes: [mul_14, scan_output_6, silu_3, scan_output_7], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf20, buf19, arg20_1, buf13, 131072, grid=grid(131072), stream=stream0)
        del arg20_1
        buf21 = reinterpret_tensor(buf12, (32, 2048), (2048, 1), 0); del buf12  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_1], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf20, arg21_1, buf21, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg21_1
        buf23 = empty_strided_cuda((32, 1, 2048), (2048, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_11, pow_3, variance_2, add_8, rsqrt_2, hidden_states_13, hidden_states_14], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_10.run(arg0_1, arg1_1, buf10, buf21, arg22_1, buf23, 32, 2048, grid=grid(32), stream=stream0)
        del arg22_1
        buf24 = buf13; del buf13  # reuse
        # Topologically Sorted Source Nodes: [linear_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf23, arg23_1, buf24, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg23_1
        # Topologically Sorted Source Nodes: [conv1d_2], Original ATen: [aten.convolution]
        buf25 = extern_kernels.convolution(reinterpret_tensor(buf24, (32, 4096, 1), (8192, 1, 8192), 0), arg24_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf25, (32, 4096, 4), (16384, 4, 1))
        del arg24_1
        buf26 = buf20; del buf20  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_16], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf25, arg25_1, buf26, 131072, grid=grid(131072), stream=stream0)
        del arg25_1
        del buf25
        buf27 = buf16; del buf16  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_2], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf26, arg26_1, buf27, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg26_1
        buf28 = reinterpret_tensor(buf19, (32, 4096), (4096, 1), 0); del buf19  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf27, arg27_1, buf28, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg27_1
        buf29 = buf18; del buf18  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_4, mul_21, ssm_state_5], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg29_1, buf28, arg28_1, buf27, buf26, buf29, 2097152, grid=grid(2097152), stream=stream0)
        del arg28_1
        del arg29_1
        buf30 = reinterpret_tensor(buf28, (32, 4096, 1), (4096, 1, 1), 0); del buf28  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_4, mul_21, ssm_state_5, scan_output_8], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf29, buf27, buf30, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf31 = buf26; del buf26  # reuse
        # Topologically Sorted Source Nodes: [mul_22, scan_output_10, silu_5, scan_output_11], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf31, buf30, arg30_1, buf24, 131072, grid=grid(131072), stream=stream0)
        del arg30_1
        buf32 = reinterpret_tensor(buf23, (32, 2048), (2048, 1), 0); del buf23  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_2], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf31, arg31_1, buf32, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg31_1
        buf33 = reinterpret_tensor(buf10, (32, 1, 2048), (2048, 65536, 1), 0); del buf10  # reuse
        buf35 = empty_strided_cuda((32, 1, 2048), (2048, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_11, hidden_states_17, pow_4, variance_3, add_12, rsqrt_3, hidden_states_19, hidden_states_20], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_11.run(buf33, arg0_1, arg1_1, buf21, buf32, arg32_1, buf35, 32, 2048, grid=grid(32), stream=stream0)
        del arg0_1
        del arg32_1
        buf36 = buf24; del buf24  # reuse
        # Topologically Sorted Source Nodes: [linear_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf35, arg33_1, buf36, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg33_1
        # Topologically Sorted Source Nodes: [conv1d_3], Original ATen: [aten.convolution]
        buf37 = extern_kernels.convolution(reinterpret_tensor(buf36, (32, 4096, 1), (8192, 1, 8192), 0), arg34_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf37, (32, 4096, 4), (16384, 4, 1))
        del arg34_1
        buf38 = buf31; del buf31  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_22], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf37, arg35_1, buf38, 131072, grid=grid(131072), stream=stream0)
        del arg35_1
        del buf37
        buf39 = buf27; del buf27  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf38, arg36_1, buf39, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg36_1
        buf40 = reinterpret_tensor(buf30, (32, 4096), (4096, 1), 0); del buf30  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf39, arg37_1, buf40, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg37_1
        buf41 = buf29; del buf29  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_6, mul_29, ssm_state_7], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg39_1, buf40, arg38_1, buf39, buf38, buf41, 2097152, grid=grid(2097152), stream=stream0)
        del arg38_1
        del arg39_1
        buf42 = reinterpret_tensor(buf40, (32, 4096, 1), (4096, 1, 1), 0); del buf40  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_6, mul_29, ssm_state_7, scan_output_12], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf41, buf39, buf42, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf43 = buf38; del buf38  # reuse
        # Topologically Sorted Source Nodes: [mul_30, scan_output_14, silu_7, scan_output_15], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf43, buf42, arg40_1, buf36, 131072, grid=grid(131072), stream=stream0)
        del arg40_1
        buf44 = reinterpret_tensor(buf35, (32, 2048), (2048, 1), 0); del buf35  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf43, arg41_1, buf44, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg41_1
        buf46 = reinterpret_tensor(buf32, (32, 1, 2048), (2048, 2048, 1), 0); del buf32  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_23, pow_5, variance_4, add_16, rsqrt_4, hidden_states_25, hidden_states_26], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf33, buf44, arg42_1, buf46, 32, 2048, grid=grid(32), stream=stream0)
        del arg42_1
        buf47 = buf36; del buf36  # reuse
        # Topologically Sorted Source Nodes: [linear_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf46, arg43_1, buf47, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg43_1
        # Topologically Sorted Source Nodes: [conv1d_4], Original ATen: [aten.convolution]
        buf48 = extern_kernels.convolution(reinterpret_tensor(buf47, (32, 4096, 1), (8192, 1, 8192), 0), arg44_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf48, (32, 4096, 4), (16384, 4, 1))
        del arg44_1
        buf49 = buf43; del buf43  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_28], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf48, arg45_1, buf49, 131072, grid=grid(131072), stream=stream0)
        del arg45_1
        del buf48
        buf50 = buf39; del buf39  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf49, arg46_1, buf50, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg46_1
        buf51 = reinterpret_tensor(buf42, (32, 4096), (4096, 1), 0); del buf42  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf50, arg47_1, buf51, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg47_1
        buf52 = buf41; del buf41  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_8, mul_37, ssm_state_9], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg49_1, buf51, arg48_1, buf50, buf49, buf52, 2097152, grid=grid(2097152), stream=stream0)
        del arg48_1
        del arg49_1
        buf53 = reinterpret_tensor(buf51, (32, 4096, 1), (4096, 1, 1), 0); del buf51  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_8, mul_37, ssm_state_9, scan_output_16], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf52, buf50, buf53, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf54 = buf49; del buf49  # reuse
        # Topologically Sorted Source Nodes: [mul_38, scan_output_18, silu_9, scan_output_19], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf54, buf53, arg50_1, buf47, 131072, grid=grid(131072), stream=stream0)
        del arg50_1
        buf55 = reinterpret_tensor(buf46, (32, 2048), (2048, 1), 0); del buf46  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf54, arg51_1, buf55, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg51_1
        buf57 = reinterpret_tensor(buf21, (32, 1, 2048), (2048, 2048, 1), 0); del buf21  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_23, hidden_states_29, pow_6, variance_5, add_20, rsqrt_5, hidden_states_31, hidden_states_32], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf33, buf44, buf55, arg52_1, buf57, 32, 2048, grid=grid(32), stream=stream0)
        del arg52_1
        buf58 = buf47; del buf47  # reuse
        # Topologically Sorted Source Nodes: [linear_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf57, arg53_1, buf58, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg53_1
        # Topologically Sorted Source Nodes: [conv1d_5], Original ATen: [aten.convolution]
        buf59 = extern_kernels.convolution(reinterpret_tensor(buf58, (32, 4096, 1), (8192, 1, 8192), 0), arg54_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf59, (32, 4096, 4), (16384, 4, 1))
        del arg54_1
        buf60 = buf54; del buf54  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_34], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf59, arg55_1, buf60, 131072, grid=grid(131072), stream=stream0)
        del arg55_1
        del buf59
        buf61 = buf50; del buf50  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf60, arg56_1, buf61, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg56_1
        buf62 = reinterpret_tensor(buf53, (32, 4096), (4096, 1), 0); del buf53  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf61, arg57_1, buf62, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg57_1
        buf63 = buf52; del buf52  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_10, mul_45, ssm_state_11], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg59_1, buf62, arg58_1, buf61, buf60, buf63, 2097152, grid=grid(2097152), stream=stream0)
        del arg58_1
        del arg59_1
        buf64 = reinterpret_tensor(buf62, (32, 4096, 1), (4096, 1, 1), 0); del buf62  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_10, mul_45, ssm_state_11, scan_output_20], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf63, buf61, buf64, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf65 = buf60; del buf60  # reuse
        # Topologically Sorted Source Nodes: [mul_46, scan_output_22, silu_11, scan_output_23], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf65, buf64, arg60_1, buf58, 131072, grid=grid(131072), stream=stream0)
        del arg60_1
        buf66 = reinterpret_tensor(buf57, (32, 2048), (2048, 1), 0); del buf57  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf65, arg61_1, buf66, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg61_1
        buf68 = empty_strided_cuda((32, 1, 2048), (2048, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [hidden_states_23, hidden_states_29, hidden_states_35, pow_7, variance_6, add_24, rsqrt_6, hidden_states_37, hidden_states_38], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf33, buf44, buf55, buf66, arg62_1, buf68, 32, 2048, grid=grid(32), stream=stream0)
        del arg62_1
        buf69 = buf58; del buf58  # reuse
        # Topologically Sorted Source Nodes: [linear_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf68, arg63_1, buf69, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg63_1
        # Topologically Sorted Source Nodes: [conv1d_6], Original ATen: [aten.convolution]
        buf70 = extern_kernels.convolution(reinterpret_tensor(buf69, (32, 4096, 1), (8192, 1, 8192), 0), arg64_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf70, (32, 4096, 4), (16384, 4, 1))
        del arg64_1
        buf71 = buf65; del buf65  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_40], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf70, arg65_1, buf71, 131072, grid=grid(131072), stream=stream0)
        del arg65_1
        del buf70
        buf72 = buf61; del buf61  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf71, arg66_1, buf72, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg66_1
        buf73 = reinterpret_tensor(buf64, (32, 4096), (4096, 1), 0); del buf64  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf72, arg67_1, buf73, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg67_1
        buf74 = buf63; del buf63  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_12, mul_53, ssm_state_13], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg69_1, buf73, arg68_1, buf72, buf71, buf74, 2097152, grid=grid(2097152), stream=stream0)
        del arg68_1
        del arg69_1
        buf75 = reinterpret_tensor(buf73, (32, 4096, 1), (4096, 1, 1), 0); del buf73  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_12, mul_53, ssm_state_13, scan_output_24], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf74, buf72, buf75, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf76 = buf71; del buf71  # reuse
        # Topologically Sorted Source Nodes: [mul_54, scan_output_26, silu_13, scan_output_27], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf76, buf75, arg70_1, buf69, 131072, grid=grid(131072), stream=stream0)
        del arg70_1
        buf77 = reinterpret_tensor(buf68, (32, 2048), (2048, 1), 0); del buf68  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf76, arg71_1, buf77, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg71_1
        buf78 = buf33; del buf33  # reuse
        buf80 = empty_strided_cuda((32, 1, 2048), (2048, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [hidden_states_23, hidden_states_29, hidden_states_35, hidden_states_41, pow_8, variance_7, add_28, rsqrt_7, hidden_states_43, hidden_states_44], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(buf78, buf44, buf55, buf66, buf77, arg72_1, buf80, 32, 2048, grid=grid(32), stream=stream0)
        del arg72_1
        buf81 = buf69; del buf69  # reuse
        # Topologically Sorted Source Nodes: [linear_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf80, arg73_1, buf81, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg73_1
        # Topologically Sorted Source Nodes: [conv1d_7], Original ATen: [aten.convolution]
        buf82 = extern_kernels.convolution(reinterpret_tensor(buf81, (32, 4096, 1), (8192, 1, 8192), 0), arg74_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf82, (32, 4096, 4), (16384, 4, 1))
        del arg74_1
        buf83 = buf76; del buf76  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_46], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf82, arg75_1, buf83, 131072, grid=grid(131072), stream=stream0)
        del arg75_1
        del buf82
        buf84 = buf72; del buf72  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf83, arg76_1, buf84, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg76_1
        buf85 = reinterpret_tensor(buf75, (32, 4096), (4096, 1), 0); del buf75  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_14], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf84, arg77_1, buf85, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg77_1
        buf86 = buf74; del buf74  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_14, mul_61, ssm_state_15], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg79_1, buf85, arg78_1, buf84, buf83, buf86, 2097152, grid=grid(2097152), stream=stream0)
        del arg78_1
        del arg79_1
        buf87 = reinterpret_tensor(buf85, (32, 4096, 1), (4096, 1, 1), 0); del buf85  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_14, mul_61, ssm_state_15, scan_output_28], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf86, buf84, buf87, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf88 = buf83; del buf83  # reuse
        # Topologically Sorted Source Nodes: [mul_62, scan_output_30, silu_15, scan_output_31], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf88, buf87, arg80_1, buf81, 131072, grid=grid(131072), stream=stream0)
        del arg80_1
        buf89 = reinterpret_tensor(buf80, (32, 2048), (2048, 1), 0); del buf80  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf88, arg81_1, buf89, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg81_1
        buf91 = reinterpret_tensor(buf77, (32, 1, 2048), (2048, 2048, 1), 0); del buf77  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_47, pow_9, variance_8, add_32, rsqrt_8, hidden_states_49, hidden_states_50], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf78, buf89, arg82_1, buf91, 32, 2048, grid=grid(32), stream=stream0)
        del arg82_1
        buf92 = buf81; del buf81  # reuse
        # Topologically Sorted Source Nodes: [linear_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf91, arg83_1, buf92, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg83_1
        # Topologically Sorted Source Nodes: [conv1d_8], Original ATen: [aten.convolution]
        buf93 = extern_kernels.convolution(reinterpret_tensor(buf92, (32, 4096, 1), (8192, 1, 8192), 0), arg84_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf93, (32, 4096, 4), (16384, 4, 1))
        del arg84_1
        buf94 = buf88; del buf88  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_52], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf93, arg85_1, buf94, 131072, grid=grid(131072), stream=stream0)
        del arg85_1
        del buf93
        buf95 = buf84; del buf84  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf94, arg86_1, buf95, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg86_1
        buf96 = reinterpret_tensor(buf87, (32, 4096), (4096, 1), 0); del buf87  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf95, arg87_1, buf96, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg87_1
        buf97 = buf86; del buf86  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_16, mul_69, ssm_state_17], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg89_1, buf96, arg88_1, buf95, buf94, buf97, 2097152, grid=grid(2097152), stream=stream0)
        del arg88_1
        del arg89_1
        buf98 = reinterpret_tensor(buf96, (32, 4096, 1), (4096, 1, 1), 0); del buf96  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_16, mul_69, ssm_state_17, scan_output_32], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf97, buf95, buf98, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf99 = buf94; del buf94  # reuse
        # Topologically Sorted Source Nodes: [mul_70, scan_output_34, silu_17, scan_output_35], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf99, buf98, arg90_1, buf92, 131072, grid=grid(131072), stream=stream0)
        del arg90_1
        buf100 = reinterpret_tensor(buf91, (32, 2048), (2048, 1), 0); del buf91  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf99, arg91_1, buf100, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg91_1
        buf102 = reinterpret_tensor(buf66, (32, 1, 2048), (2048, 2048, 1), 0); del buf66  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_47, hidden_states_53, pow_10, variance_9, add_36, rsqrt_9, hidden_states_55, hidden_states_56], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf78, buf89, buf100, arg92_1, buf102, 32, 2048, grid=grid(32), stream=stream0)
        del arg92_1
        buf103 = buf92; del buf92  # reuse
        # Topologically Sorted Source Nodes: [linear_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf102, arg93_1, buf103, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg93_1
        # Topologically Sorted Source Nodes: [conv1d_9], Original ATen: [aten.convolution]
        buf104 = extern_kernels.convolution(reinterpret_tensor(buf103, (32, 4096, 1), (8192, 1, 8192), 0), arg94_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf104, (32, 4096, 4), (16384, 4, 1))
        del arg94_1
        buf105 = buf99; del buf99  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_58], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf104, arg95_1, buf105, 131072, grid=grid(131072), stream=stream0)
        del arg95_1
        del buf104
        buf106 = buf95; del buf95  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf105, arg96_1, buf106, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg96_1
        buf107 = reinterpret_tensor(buf98, (32, 4096), (4096, 1), 0); del buf98  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf106, arg97_1, buf107, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg97_1
        buf108 = buf97; del buf97  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_18, mul_77, ssm_state_19], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg99_1, buf107, arg98_1, buf106, buf105, buf108, 2097152, grid=grid(2097152), stream=stream0)
        del arg98_1
        del arg99_1
        buf109 = reinterpret_tensor(buf107, (32, 4096, 1), (4096, 1, 1), 0); del buf107  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_18, mul_77, ssm_state_19, scan_output_36], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf108, buf106, buf109, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf110 = buf105; del buf105  # reuse
        # Topologically Sorted Source Nodes: [mul_78, scan_output_38, silu_19, scan_output_39], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf110, buf109, arg100_1, buf103, 131072, grid=grid(131072), stream=stream0)
        del arg100_1
        buf111 = reinterpret_tensor(buf102, (32, 2048), (2048, 1), 0); del buf102  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf110, arg101_1, buf111, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg101_1
        buf113 = reinterpret_tensor(buf55, (32, 1, 2048), (2048, 2048, 1), 0); del buf55  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_47, hidden_states_53, hidden_states_59, pow_11, variance_10, add_40, rsqrt_10, hidden_states_61, hidden_states_62], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf78, buf89, buf100, buf111, arg102_1, buf113, 32, 2048, grid=grid(32), stream=stream0)
        del arg102_1
        buf114 = buf103; del buf103  # reuse
        # Topologically Sorted Source Nodes: [linear_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf113, arg103_1, buf114, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg103_1
        # Topologically Sorted Source Nodes: [conv1d_10], Original ATen: [aten.convolution]
        buf115 = extern_kernels.convolution(reinterpret_tensor(buf114, (32, 4096, 1), (8192, 1, 8192), 0), arg104_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf115, (32, 4096, 4), (16384, 4, 1))
        del arg104_1
        buf116 = buf110; del buf110  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_64], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf115, arg105_1, buf116, 131072, grid=grid(131072), stream=stream0)
        del arg105_1
        del buf115
        buf117 = buf106; del buf106  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf116, arg106_1, buf117, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg106_1
        buf118 = reinterpret_tensor(buf109, (32, 4096), (4096, 1), 0); del buf109  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf117, arg107_1, buf118, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg107_1
        buf119 = buf108; del buf108  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_20, mul_85, ssm_state_21], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg109_1, buf118, arg108_1, buf117, buf116, buf119, 2097152, grid=grid(2097152), stream=stream0)
        del arg108_1
        del arg109_1
        buf120 = reinterpret_tensor(buf118, (32, 4096, 1), (4096, 1, 1), 0); del buf118  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_20, mul_85, ssm_state_21, scan_output_40], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf119, buf117, buf120, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf121 = buf116; del buf116  # reuse
        # Topologically Sorted Source Nodes: [mul_86, scan_output_42, silu_21, scan_output_43], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf121, buf120, arg110_1, buf114, 131072, grid=grid(131072), stream=stream0)
        del arg110_1
        buf122 = reinterpret_tensor(buf113, (32, 2048), (2048, 1), 0); del buf113  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf121, arg111_1, buf122, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg111_1
        buf123 = reinterpret_tensor(buf100, (32, 1, 2048), (2048, 65536, 1), 0); del buf100  # reuse
        buf125 = reinterpret_tensor(buf44, (32, 1, 2048), (2048, 2048, 1), 0); del buf44  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_47, hidden_states_53, hidden_states_59, hidden_states_65, pow_12, variance_11, add_44, rsqrt_11, hidden_states_67, hidden_states_68], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_16.run(buf123, buf78, buf89, buf111, buf122, arg112_1, buf125, 32, 2048, grid=grid(32), stream=stream0)
        del arg112_1
        buf126 = buf114; del buf114  # reuse
        # Topologically Sorted Source Nodes: [linear_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf125, arg113_1, buf126, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg113_1
        # Topologically Sorted Source Nodes: [conv1d_11], Original ATen: [aten.convolution]
        buf127 = extern_kernels.convolution(reinterpret_tensor(buf126, (32, 4096, 1), (8192, 1, 8192), 0), arg114_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf127, (32, 4096, 4), (16384, 4, 1))
        del arg114_1
        buf128 = buf121; del buf121  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_70], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf127, arg115_1, buf128, 131072, grid=grid(131072), stream=stream0)
        del arg115_1
        del buf127
        buf129 = buf117; del buf117  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf128, arg116_1, buf129, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg116_1
        buf130 = reinterpret_tensor(buf120, (32, 4096), (4096, 1), 0); del buf120  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_22], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf129, arg117_1, buf130, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg117_1
        buf131 = buf119; del buf119  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_22, mul_93, ssm_state_23], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg119_1, buf130, arg118_1, buf129, buf128, buf131, 2097152, grid=grid(2097152), stream=stream0)
        del arg118_1
        del arg119_1
        buf132 = reinterpret_tensor(buf130, (32, 4096, 1), (4096, 1, 1), 0); del buf130  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_22, mul_93, ssm_state_23, scan_output_44], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf131, buf129, buf132, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf133 = buf128; del buf128  # reuse
        # Topologically Sorted Source Nodes: [mul_94, scan_output_46, silu_23, scan_output_47], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf133, buf132, arg120_1, buf126, 131072, grid=grid(131072), stream=stream0)
        del arg120_1
        buf134 = reinterpret_tensor(buf125, (32, 2048), (2048, 1), 0); del buf125  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf133, arg121_1, buf134, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg121_1
        buf136 = reinterpret_tensor(buf89, (32, 1, 2048), (2048, 2048, 1), 0); del buf89  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_71, pow_13, variance_12, add_48, rsqrt_12, hidden_states_73, hidden_states_74], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf123, buf134, arg122_1, buf136, 32, 2048, grid=grid(32), stream=stream0)
        del arg122_1
        buf137 = buf126; del buf126  # reuse
        # Topologically Sorted Source Nodes: [linear_48], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf136, arg123_1, buf137, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg123_1
        # Topologically Sorted Source Nodes: [conv1d_12], Original ATen: [aten.convolution]
        buf138 = extern_kernels.convolution(reinterpret_tensor(buf137, (32, 4096, 1), (8192, 1, 8192), 0), arg124_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf138, (32, 4096, 4), (16384, 4, 1))
        del arg124_1
        buf139 = buf133; del buf133  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_76], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf138, arg125_1, buf139, 131072, grid=grid(131072), stream=stream0)
        del arg125_1
        del buf138
        buf140 = buf129; del buf129  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf139, arg126_1, buf140, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg126_1
        buf141 = reinterpret_tensor(buf132, (32, 4096), (4096, 1), 0); del buf132  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf140, arg127_1, buf141, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg127_1
        buf142 = buf131; del buf131  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_24, mul_101, ssm_state_25], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg129_1, buf141, arg128_1, buf140, buf139, buf142, 2097152, grid=grid(2097152), stream=stream0)
        del arg128_1
        del arg129_1
        buf143 = reinterpret_tensor(buf141, (32, 4096, 1), (4096, 1, 1), 0); del buf141  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_24, mul_101, ssm_state_25, scan_output_48], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf142, buf140, buf143, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf144 = buf139; del buf139  # reuse
        # Topologically Sorted Source Nodes: [mul_102, scan_output_50, silu_25, scan_output_51], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf144, buf143, arg130_1, buf137, 131072, grid=grid(131072), stream=stream0)
        del arg130_1
        buf145 = reinterpret_tensor(buf136, (32, 2048), (2048, 1), 0); del buf136  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf144, arg131_1, buf145, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg131_1
        buf147 = reinterpret_tensor(buf78, (32, 1, 2048), (2048, 2048, 1), 0); del buf78  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_71, hidden_states_77, pow_14, variance_13, add_52, rsqrt_13, hidden_states_79, hidden_states_80], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf123, buf134, buf145, arg132_1, buf147, 32, 2048, grid=grid(32), stream=stream0)
        del arg132_1
        buf148 = buf137; del buf137  # reuse
        # Topologically Sorted Source Nodes: [linear_52], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf147, arg133_1, buf148, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg133_1
        # Topologically Sorted Source Nodes: [conv1d_13], Original ATen: [aten.convolution]
        buf149 = extern_kernels.convolution(reinterpret_tensor(buf148, (32, 4096, 1), (8192, 1, 8192), 0), arg134_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf149, (32, 4096, 4), (16384, 4, 1))
        del arg134_1
        buf150 = buf144; del buf144  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_82], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf149, arg135_1, buf150, 131072, grid=grid(131072), stream=stream0)
        del arg135_1
        del buf149
        buf151 = buf140; del buf140  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_13], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf150, arg136_1, buf151, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg136_1
        buf152 = reinterpret_tensor(buf143, (32, 4096), (4096, 1), 0); del buf143  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_26], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf151, arg137_1, buf152, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg137_1
        buf153 = buf142; del buf142  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_26, mul_109, ssm_state_27], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg139_1, buf152, arg138_1, buf151, buf150, buf153, 2097152, grid=grid(2097152), stream=stream0)
        del arg138_1
        del arg139_1
        buf154 = reinterpret_tensor(buf152, (32, 4096, 1), (4096, 1, 1), 0); del buf152  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_26, mul_109, ssm_state_27, scan_output_52], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf153, buf151, buf154, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf155 = buf150; del buf150  # reuse
        # Topologically Sorted Source Nodes: [mul_110, scan_output_54, silu_27, scan_output_55], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf155, buf154, arg140_1, buf148, 131072, grid=grid(131072), stream=stream0)
        del arg140_1
        buf156 = reinterpret_tensor(buf147, (32, 2048), (2048, 1), 0); del buf147  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_13], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf155, arg141_1, buf156, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg141_1
        buf158 = reinterpret_tensor(buf122, (32, 1, 2048), (2048, 2048, 1), 0); del buf122  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_71, hidden_states_77, hidden_states_83, pow_15, variance_14, add_56, rsqrt_14, hidden_states_85, hidden_states_86], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf123, buf134, buf145, buf156, arg142_1, buf158, 32, 2048, grid=grid(32), stream=stream0)
        del arg142_1
        buf159 = buf148; del buf148  # reuse
        # Topologically Sorted Source Nodes: [linear_56], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf158, arg143_1, buf159, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg143_1
        # Topologically Sorted Source Nodes: [conv1d_14], Original ATen: [aten.convolution]
        buf160 = extern_kernels.convolution(reinterpret_tensor(buf159, (32, 4096, 1), (8192, 1, 8192), 0), arg144_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf160, (32, 4096, 4), (16384, 4, 1))
        del arg144_1
        buf161 = buf155; del buf155  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_88], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf160, arg145_1, buf161, 131072, grid=grid(131072), stream=stream0)
        del arg145_1
        del buf160
        buf162 = buf151; del buf151  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_14], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf161, arg146_1, buf162, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg146_1
        buf163 = reinterpret_tensor(buf154, (32, 4096), (4096, 1), 0); del buf154  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf162, arg147_1, buf163, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg147_1
        buf164 = buf153; del buf153  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_28, mul_117, ssm_state_29], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg149_1, buf163, arg148_1, buf162, buf161, buf164, 2097152, grid=grid(2097152), stream=stream0)
        del arg148_1
        del arg149_1
        buf165 = reinterpret_tensor(buf163, (32, 4096, 1), (4096, 1, 1), 0); del buf163  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_28, mul_117, ssm_state_29, scan_output_56], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf164, buf162, buf165, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf166 = buf161; del buf161  # reuse
        # Topologically Sorted Source Nodes: [mul_118, scan_output_58, silu_29, scan_output_59], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf166, buf165, arg150_1, buf159, 131072, grid=grid(131072), stream=stream0)
        del arg150_1
        buf167 = reinterpret_tensor(buf158, (32, 2048), (2048, 1), 0); del buf158  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_14], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf166, arg151_1, buf167, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg151_1
        buf168 = buf123; del buf123  # reuse
        buf170 = reinterpret_tensor(buf111, (32, 1, 2048), (2048, 2048, 1), 0); del buf111  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_71, hidden_states_77, hidden_states_83, hidden_states_89, pow_16, variance_15, add_60, rsqrt_15, hidden_states_91, hidden_states_92], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(buf168, buf134, buf145, buf156, buf167, arg152_1, buf170, 32, 2048, grid=grid(32), stream=stream0)
        del arg152_1
        buf171 = buf159; del buf159  # reuse
        # Topologically Sorted Source Nodes: [linear_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf170, arg153_1, buf171, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg153_1
        # Topologically Sorted Source Nodes: [conv1d_15], Original ATen: [aten.convolution]
        buf172 = extern_kernels.convolution(reinterpret_tensor(buf171, (32, 4096, 1), (8192, 1, 8192), 0), arg154_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf172, (32, 4096, 4), (16384, 4, 1))
        del arg154_1
        buf173 = buf166; del buf166  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_94], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf172, arg155_1, buf173, 131072, grid=grid(131072), stream=stream0)
        del arg155_1
        del buf172
        buf174 = buf162; del buf162  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf173, arg156_1, buf174, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg156_1
        buf175 = reinterpret_tensor(buf165, (32, 4096), (4096, 1), 0); del buf165  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf174, arg157_1, buf175, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg157_1
        buf176 = buf164; del buf164  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_30, mul_125, ssm_state_31], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg159_1, buf175, arg158_1, buf174, buf173, buf176, 2097152, grid=grid(2097152), stream=stream0)
        del arg158_1
        del arg159_1
        buf177 = reinterpret_tensor(buf175, (32, 4096, 1), (4096, 1, 1), 0); del buf175  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_30, mul_125, ssm_state_31, scan_output_60], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf176, buf174, buf177, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf178 = buf173; del buf173  # reuse
        # Topologically Sorted Source Nodes: [mul_126, scan_output_62, silu_31, scan_output_63], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf178, buf177, arg160_1, buf171, 131072, grid=grid(131072), stream=stream0)
        del arg160_1
        buf179 = reinterpret_tensor(buf170, (32, 2048), (2048, 1), 0); del buf170  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf178, arg161_1, buf179, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg161_1
        buf181 = reinterpret_tensor(buf167, (32, 1, 2048), (2048, 2048, 1), 0); del buf167  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_95, pow_17, variance_16, add_64, rsqrt_16, hidden_states_97, hidden_states_98], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf168, buf179, arg162_1, buf181, 32, 2048, grid=grid(32), stream=stream0)
        del arg162_1
        buf182 = buf171; del buf171  # reuse
        # Topologically Sorted Source Nodes: [linear_64], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf181, arg163_1, buf182, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg163_1
        # Topologically Sorted Source Nodes: [conv1d_16], Original ATen: [aten.convolution]
        buf183 = extern_kernels.convolution(reinterpret_tensor(buf182, (32, 4096, 1), (8192, 1, 8192), 0), arg164_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf183, (32, 4096, 4), (16384, 4, 1))
        del arg164_1
        buf184 = buf178; del buf178  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_100], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf183, arg165_1, buf184, 131072, grid=grid(131072), stream=stream0)
        del arg165_1
        del buf183
        buf185 = buf174; del buf174  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf184, arg166_1, buf185, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg166_1
        buf186 = reinterpret_tensor(buf177, (32, 4096), (4096, 1), 0); del buf177  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf185, arg167_1, buf186, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg167_1
        buf187 = buf176; del buf176  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_32, mul_133, ssm_state_33], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg169_1, buf186, arg168_1, buf185, buf184, buf187, 2097152, grid=grid(2097152), stream=stream0)
        del arg168_1
        del arg169_1
        buf188 = reinterpret_tensor(buf186, (32, 4096, 1), (4096, 1, 1), 0); del buf186  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_32, mul_133, ssm_state_33, scan_output_64], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf187, buf185, buf188, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf189 = buf184; del buf184  # reuse
        # Topologically Sorted Source Nodes: [mul_134, scan_output_66, silu_33, scan_output_67], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf189, buf188, arg170_1, buf182, 131072, grid=grid(131072), stream=stream0)
        del arg170_1
        buf190 = reinterpret_tensor(buf181, (32, 2048), (2048, 1), 0); del buf181  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf189, arg171_1, buf190, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg171_1
        buf192 = reinterpret_tensor(buf156, (32, 1, 2048), (2048, 2048, 1), 0); del buf156  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_95, hidden_states_101, pow_18, variance_17, add_68, rsqrt_17, hidden_states_103, hidden_states_104], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf168, buf179, buf190, arg172_1, buf192, 32, 2048, grid=grid(32), stream=stream0)
        del arg172_1
        buf193 = buf182; del buf182  # reuse
        # Topologically Sorted Source Nodes: [linear_68], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf192, arg173_1, buf193, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg173_1
        # Topologically Sorted Source Nodes: [conv1d_17], Original ATen: [aten.convolution]
        buf194 = extern_kernels.convolution(reinterpret_tensor(buf193, (32, 4096, 1), (8192, 1, 8192), 0), arg174_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf194, (32, 4096, 4), (16384, 4, 1))
        del arg174_1
        buf195 = buf189; del buf189  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_106], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf194, arg175_1, buf195, 131072, grid=grid(131072), stream=stream0)
        del arg175_1
        del buf194
        buf196 = buf185; del buf185  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_17], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf195, arg176_1, buf196, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg176_1
        buf197 = reinterpret_tensor(buf188, (32, 4096), (4096, 1), 0); del buf188  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_34], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf196, arg177_1, buf197, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg177_1
        buf198 = buf187; del buf187  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_34, mul_141, ssm_state_35], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg179_1, buf197, arg178_1, buf196, buf195, buf198, 2097152, grid=grid(2097152), stream=stream0)
        del arg178_1
        del arg179_1
        buf199 = reinterpret_tensor(buf197, (32, 4096, 1), (4096, 1, 1), 0); del buf197  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_34, mul_141, ssm_state_35, scan_output_68], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf198, buf196, buf199, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf200 = buf195; del buf195  # reuse
        # Topologically Sorted Source Nodes: [mul_142, scan_output_70, silu_35, scan_output_71], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf200, buf199, arg180_1, buf193, 131072, grid=grid(131072), stream=stream0)
        del arg180_1
        buf201 = reinterpret_tensor(buf192, (32, 2048), (2048, 1), 0); del buf192  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_17], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf200, arg181_1, buf201, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg181_1
        buf203 = reinterpret_tensor(buf145, (32, 1, 2048), (2048, 2048, 1), 0); del buf145  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_95, hidden_states_101, hidden_states_107, pow_19, variance_18, add_72, rsqrt_18, hidden_states_109, hidden_states_110], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf168, buf179, buf190, buf201, arg182_1, buf203, 32, 2048, grid=grid(32), stream=stream0)
        del arg182_1
        buf204 = buf193; del buf193  # reuse
        # Topologically Sorted Source Nodes: [linear_72], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf203, arg183_1, buf204, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg183_1
        # Topologically Sorted Source Nodes: [conv1d_18], Original ATen: [aten.convolution]
        buf205 = extern_kernels.convolution(reinterpret_tensor(buf204, (32, 4096, 1), (8192, 1, 8192), 0), arg184_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf205, (32, 4096, 4), (16384, 4, 1))
        del arg184_1
        buf206 = buf200; del buf200  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_112], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf205, arg185_1, buf206, 131072, grid=grid(131072), stream=stream0)
        del arg185_1
        del buf205
        buf207 = buf196; del buf196  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf206, arg186_1, buf207, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg186_1
        buf208 = reinterpret_tensor(buf199, (32, 4096), (4096, 1), 0); del buf199  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf207, arg187_1, buf208, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg187_1
        buf209 = buf198; del buf198  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_36, mul_149, ssm_state_37], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg189_1, buf208, arg188_1, buf207, buf206, buf209, 2097152, grid=grid(2097152), stream=stream0)
        del arg188_1
        del arg189_1
        buf210 = reinterpret_tensor(buf208, (32, 4096, 1), (4096, 1, 1), 0); del buf208  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_36, mul_149, ssm_state_37, scan_output_72], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf209, buf207, buf210, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf211 = buf206; del buf206  # reuse
        # Topologically Sorted Source Nodes: [mul_150, scan_output_74, silu_37, scan_output_75], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf211, buf210, arg190_1, buf204, 131072, grid=grid(131072), stream=stream0)
        del arg190_1
        buf212 = reinterpret_tensor(buf203, (32, 2048), (2048, 1), 0); del buf203  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf211, arg191_1, buf212, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg191_1
        buf213 = buf168; del buf168  # reuse
        buf215 = reinterpret_tensor(buf134, (32, 1, 2048), (2048, 2048, 1), 0); del buf134  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_95, hidden_states_101, hidden_states_107, hidden_states_113, pow_20, variance_19, add_76, rsqrt_19, hidden_states_115, hidden_states_116], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(buf213, buf179, buf190, buf201, buf212, arg192_1, buf215, 32, 2048, grid=grid(32), stream=stream0)
        del arg192_1
        buf216 = buf204; del buf204  # reuse
        # Topologically Sorted Source Nodes: [linear_76], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf215, arg193_1, buf216, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg193_1
        # Topologically Sorted Source Nodes: [conv1d_19], Original ATen: [aten.convolution]
        buf217 = extern_kernels.convolution(reinterpret_tensor(buf216, (32, 4096, 1), (8192, 1, 8192), 0), arg194_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf217, (32, 4096, 4), (16384, 4, 1))
        del arg194_1
        buf218 = buf211; del buf211  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_118], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf217, arg195_1, buf218, 131072, grid=grid(131072), stream=stream0)
        del arg195_1
        del buf217
        buf219 = buf207; del buf207  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf218, arg196_1, buf219, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg196_1
        buf220 = reinterpret_tensor(buf210, (32, 4096), (4096, 1), 0); del buf210  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_38], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf219, arg197_1, buf220, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg197_1
        buf221 = buf209; del buf209  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_38, mul_157, ssm_state_39], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg199_1, buf220, arg198_1, buf219, buf218, buf221, 2097152, grid=grid(2097152), stream=stream0)
        del arg198_1
        del arg199_1
        buf222 = reinterpret_tensor(buf220, (32, 4096, 1), (4096, 1, 1), 0); del buf220  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_38, mul_157, ssm_state_39, scan_output_76], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf221, buf219, buf222, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf223 = buf218; del buf218  # reuse
        # Topologically Sorted Source Nodes: [mul_158, scan_output_78, silu_39, scan_output_79], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf223, buf222, arg200_1, buf216, 131072, grid=grid(131072), stream=stream0)
        del arg200_1
        buf224 = reinterpret_tensor(buf215, (32, 2048), (2048, 1), 0); del buf215  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf223, arg201_1, buf224, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg201_1
        buf226 = reinterpret_tensor(buf212, (32, 1, 2048), (2048, 2048, 1), 0); del buf212  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, pow_21, variance_20, add_80, rsqrt_20, hidden_states_121, hidden_states_122], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf213, buf224, arg202_1, buf226, 32, 2048, grid=grid(32), stream=stream0)
        del arg202_1
        buf227 = buf216; del buf216  # reuse
        # Topologically Sorted Source Nodes: [linear_80], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf226, arg203_1, buf227, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg203_1
        # Topologically Sorted Source Nodes: [conv1d_20], Original ATen: [aten.convolution]
        buf228 = extern_kernels.convolution(reinterpret_tensor(buf227, (32, 4096, 1), (8192, 1, 8192), 0), arg204_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf228, (32, 4096, 4), (16384, 4, 1))
        del arg204_1
        buf229 = buf223; del buf223  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_124], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf228, arg205_1, buf229, 131072, grid=grid(131072), stream=stream0)
        del arg205_1
        del buf228
        buf230 = buf219; del buf219  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf229, arg206_1, buf230, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg206_1
        buf231 = reinterpret_tensor(buf222, (32, 4096), (4096, 1), 0); del buf222  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf230, arg207_1, buf231, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg207_1
        buf232 = buf221; del buf221  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_40, mul_165, ssm_state_41], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg209_1, buf231, arg208_1, buf230, buf229, buf232, 2097152, grid=grid(2097152), stream=stream0)
        del arg208_1
        del arg209_1
        buf233 = reinterpret_tensor(buf231, (32, 4096, 1), (4096, 1, 1), 0); del buf231  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_40, mul_165, ssm_state_41, scan_output_80], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf232, buf230, buf233, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf234 = buf229; del buf229  # reuse
        # Topologically Sorted Source Nodes: [mul_166, scan_output_82, silu_41, scan_output_83], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf234, buf233, arg210_1, buf227, 131072, grid=grid(131072), stream=stream0)
        del arg210_1
        buf235 = reinterpret_tensor(buf226, (32, 2048), (2048, 1), 0); del buf226  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf234, arg211_1, buf235, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg211_1
        buf237 = reinterpret_tensor(buf201, (32, 1, 2048), (2048, 2048, 1), 0); del buf201  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, pow_22, variance_21, add_84, rsqrt_21, hidden_states_127, hidden_states_128], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf213, buf224, buf235, arg212_1, buf237, 32, 2048, grid=grid(32), stream=stream0)
        del arg212_1
        buf238 = buf227; del buf227  # reuse
        # Topologically Sorted Source Nodes: [linear_84], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf237, arg213_1, buf238, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg213_1
        # Topologically Sorted Source Nodes: [conv1d_21], Original ATen: [aten.convolution]
        buf239 = extern_kernels.convolution(reinterpret_tensor(buf238, (32, 4096, 1), (8192, 1, 8192), 0), arg214_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf239, (32, 4096, 4), (16384, 4, 1))
        del arg214_1
        buf240 = buf234; del buf234  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_130], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf239, arg215_1, buf240, 131072, grid=grid(131072), stream=stream0)
        del arg215_1
        del buf239
        buf241 = buf230; del buf230  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_21], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf240, arg216_1, buf241, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg216_1
        buf242 = reinterpret_tensor(buf233, (32, 4096), (4096, 1), 0); del buf233  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_42], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf241, arg217_1, buf242, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg217_1
        buf243 = buf232; del buf232  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_42, mul_173, ssm_state_43], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg219_1, buf242, arg218_1, buf241, buf240, buf243, 2097152, grid=grid(2097152), stream=stream0)
        del arg218_1
        del arg219_1
        buf244 = reinterpret_tensor(buf242, (32, 4096, 1), (4096, 1, 1), 0); del buf242  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_42, mul_173, ssm_state_43, scan_output_84], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf243, buf241, buf244, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf245 = buf240; del buf240  # reuse
        # Topologically Sorted Source Nodes: [mul_174, scan_output_86, silu_43, scan_output_87], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf245, buf244, arg220_1, buf238, 131072, grid=grid(131072), stream=stream0)
        del arg220_1
        buf246 = reinterpret_tensor(buf237, (32, 2048), (2048, 1), 0); del buf237  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_21], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf245, arg221_1, buf246, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg221_1
        buf248 = reinterpret_tensor(buf190, (32, 1, 2048), (2048, 2048, 1), 0); del buf190  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_131, pow_23, variance_22, add_88, rsqrt_22, hidden_states_133, hidden_states_134], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf213, buf224, buf235, buf246, arg222_1, buf248, 32, 2048, grid=grid(32), stream=stream0)
        del arg222_1
        buf249 = buf238; del buf238  # reuse
        # Topologically Sorted Source Nodes: [linear_88], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf248, arg223_1, buf249, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg223_1
        # Topologically Sorted Source Nodes: [conv1d_22], Original ATen: [aten.convolution]
        buf250 = extern_kernels.convolution(reinterpret_tensor(buf249, (32, 4096, 1), (8192, 1, 8192), 0), arg224_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf250, (32, 4096, 4), (16384, 4, 1))
        del arg224_1
        buf251 = buf245; del buf245  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_136], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf250, arg225_1, buf251, 131072, grid=grid(131072), stream=stream0)
        del arg225_1
        del buf250
        buf252 = buf241; del buf241  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_22], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf251, arg226_1, buf252, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg226_1
        buf253 = reinterpret_tensor(buf244, (32, 4096), (4096, 1), 0); del buf244  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf252, arg227_1, buf253, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg227_1
        buf254 = buf243; del buf243  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_44, mul_181, ssm_state_45], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg229_1, buf253, arg228_1, buf252, buf251, buf254, 2097152, grid=grid(2097152), stream=stream0)
        del arg228_1
        del arg229_1
        buf255 = reinterpret_tensor(buf253, (32, 4096, 1), (4096, 1, 1), 0); del buf253  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_44, mul_181, ssm_state_45, scan_output_88], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf254, buf252, buf255, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf256 = buf251; del buf251  # reuse
        # Topologically Sorted Source Nodes: [mul_182, scan_output_90, silu_45, scan_output_91], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf256, buf255, arg230_1, buf249, 131072, grid=grid(131072), stream=stream0)
        del arg230_1
        buf257 = reinterpret_tensor(buf248, (32, 2048), (2048, 1), 0); del buf248  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_22], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf256, arg231_1, buf257, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg231_1
        buf258 = buf213; del buf213  # reuse
        buf260 = reinterpret_tensor(buf179, (32, 1, 2048), (2048, 2048, 1), 0); del buf179  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_131, hidden_states_137, pow_24, variance_23, add_92, rsqrt_23, hidden_states_139, hidden_states_140], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(buf258, buf224, buf235, buf246, buf257, arg232_1, buf260, 32, 2048, grid=grid(32), stream=stream0)
        del arg232_1
        buf261 = buf249; del buf249  # reuse
        # Topologically Sorted Source Nodes: [linear_92], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf260, arg233_1, buf261, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg233_1
        # Topologically Sorted Source Nodes: [conv1d_23], Original ATen: [aten.convolution]
        buf262 = extern_kernels.convolution(reinterpret_tensor(buf261, (32, 4096, 1), (8192, 1, 8192), 0), arg234_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf262, (32, 4096, 4), (16384, 4, 1))
        del arg234_1
        buf263 = buf256; del buf256  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_142], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf262, arg235_1, buf263, 131072, grid=grid(131072), stream=stream0)
        del arg235_1
        del buf262
        buf264 = buf252; del buf252  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_23], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf263, arg236_1, buf264, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg236_1
        buf265 = reinterpret_tensor(buf255, (32, 4096), (4096, 1), 0); del buf255  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_46], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf264, arg237_1, buf265, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg237_1
        buf266 = buf254; del buf254  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_46, mul_189, ssm_state_47], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg239_1, buf265, arg238_1, buf264, buf263, buf266, 2097152, grid=grid(2097152), stream=stream0)
        del arg238_1
        del arg239_1
        buf267 = reinterpret_tensor(buf265, (32, 4096, 1), (4096, 1, 1), 0); del buf265  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_46, mul_189, ssm_state_47, scan_output_92], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf266, buf264, buf267, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf268 = buf263; del buf263  # reuse
        # Topologically Sorted Source Nodes: [mul_190, scan_output_94, silu_47, scan_output_95], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf268, buf267, arg240_1, buf261, 131072, grid=grid(131072), stream=stream0)
        del arg240_1
        buf269 = reinterpret_tensor(buf260, (32, 2048), (2048, 1), 0); del buf260  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_23], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf268, arg241_1, buf269, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg241_1
        buf271 = reinterpret_tensor(buf257, (32, 1, 2048), (2048, 2048, 1), 0); del buf257  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_143, pow_25, variance_24, add_96, rsqrt_24, hidden_states_145, hidden_states_146], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf258, buf269, arg242_1, buf271, 32, 2048, grid=grid(32), stream=stream0)
        del arg242_1
        buf272 = buf261; del buf261  # reuse
        # Topologically Sorted Source Nodes: [linear_96], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf271, arg243_1, buf272, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg243_1
        # Topologically Sorted Source Nodes: [conv1d_24], Original ATen: [aten.convolution]
        buf273 = extern_kernels.convolution(reinterpret_tensor(buf272, (32, 4096, 1), (8192, 1, 8192), 0), arg244_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf273, (32, 4096, 4), (16384, 4, 1))
        del arg244_1
        buf274 = buf268; del buf268  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_148], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf273, arg245_1, buf274, 131072, grid=grid(131072), stream=stream0)
        del arg245_1
        del buf273
        buf275 = buf264; del buf264  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf274, arg246_1, buf275, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg246_1
        buf276 = reinterpret_tensor(buf267, (32, 4096), (4096, 1), 0); del buf267  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_48], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf275, arg247_1, buf276, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg247_1
        buf277 = buf266; del buf266  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_48, mul_197, ssm_state_49], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg249_1, buf276, arg248_1, buf275, buf274, buf277, 2097152, grid=grid(2097152), stream=stream0)
        del arg248_1
        del arg249_1
        buf278 = reinterpret_tensor(buf276, (32, 4096, 1), (4096, 1, 1), 0); del buf276  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_48, mul_197, ssm_state_49, scan_output_96], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf277, buf275, buf278, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf279 = buf274; del buf274  # reuse
        # Topologically Sorted Source Nodes: [mul_198, scan_output_98, silu_49, scan_output_99], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf279, buf278, arg250_1, buf272, 131072, grid=grid(131072), stream=stream0)
        del arg250_1
        buf280 = reinterpret_tensor(buf271, (32, 2048), (2048, 1), 0); del buf271  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf279, arg251_1, buf280, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg251_1
        buf282 = reinterpret_tensor(buf246, (32, 1, 2048), (2048, 2048, 1), 0); del buf246  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_143, hidden_states_149, pow_26, variance_25, add_100, rsqrt_25, hidden_states_151, hidden_states_152], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf258, buf269, buf280, arg252_1, buf282, 32, 2048, grid=grid(32), stream=stream0)
        del arg252_1
        buf283 = buf272; del buf272  # reuse
        # Topologically Sorted Source Nodes: [linear_100], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf282, arg253_1, buf283, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg253_1
        # Topologically Sorted Source Nodes: [conv1d_25], Original ATen: [aten.convolution]
        buf284 = extern_kernels.convolution(reinterpret_tensor(buf283, (32, 4096, 1), (8192, 1, 8192), 0), arg254_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf284, (32, 4096, 4), (16384, 4, 1))
        del arg254_1
        buf285 = buf279; del buf279  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_154], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf284, arg255_1, buf285, 131072, grid=grid(131072), stream=stream0)
        del arg255_1
        del buf284
        buf286 = buf275; del buf275  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf285, arg256_1, buf286, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg256_1
        buf287 = reinterpret_tensor(buf278, (32, 4096), (4096, 1), 0); del buf278  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_50], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf286, arg257_1, buf287, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg257_1
        buf288 = buf277; del buf277  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_50, mul_205, ssm_state_51], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg259_1, buf287, arg258_1, buf286, buf285, buf288, 2097152, grid=grid(2097152), stream=stream0)
        del arg258_1
        del arg259_1
        buf289 = reinterpret_tensor(buf287, (32, 4096, 1), (4096, 1, 1), 0); del buf287  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_50, mul_205, ssm_state_51, scan_output_100], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf288, buf286, buf289, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf290 = buf285; del buf285  # reuse
        # Topologically Sorted Source Nodes: [mul_206, scan_output_102, silu_51, scan_output_103], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf290, buf289, arg260_1, buf283, 131072, grid=grid(131072), stream=stream0)
        del arg260_1
        buf291 = reinterpret_tensor(buf282, (32, 2048), (2048, 1), 0); del buf282  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf290, arg261_1, buf291, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg261_1
        buf293 = reinterpret_tensor(buf235, (32, 1, 2048), (2048, 2048, 1), 0); del buf235  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_143, hidden_states_149, hidden_states_155, pow_27, variance_26, add_104, rsqrt_26, hidden_states_157, hidden_states_158], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf258, buf269, buf280, buf291, arg262_1, buf293, 32, 2048, grid=grid(32), stream=stream0)
        del arg262_1
        buf294 = buf283; del buf283  # reuse
        # Topologically Sorted Source Nodes: [linear_104], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf293, arg263_1, buf294, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg263_1
        # Topologically Sorted Source Nodes: [conv1d_26], Original ATen: [aten.convolution]
        buf295 = extern_kernels.convolution(reinterpret_tensor(buf294, (32, 4096, 1), (8192, 1, 8192), 0), arg264_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf295, (32, 4096, 4), (16384, 4, 1))
        del arg264_1
        buf296 = buf290; del buf290  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_160], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf295, arg265_1, buf296, 131072, grid=grid(131072), stream=stream0)
        del arg265_1
        del buf295
        buf297 = buf286; del buf286  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_26], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf296, arg266_1, buf297, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg266_1
        buf298 = reinterpret_tensor(buf289, (32, 4096), (4096, 1), 0); del buf289  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_52], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf297, arg267_1, buf298, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg267_1
        buf299 = buf288; del buf288  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_52, mul_213, ssm_state_53], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg269_1, buf298, arg268_1, buf297, buf296, buf299, 2097152, grid=grid(2097152), stream=stream0)
        del arg268_1
        del arg269_1
        buf300 = reinterpret_tensor(buf298, (32, 4096, 1), (4096, 1, 1), 0); del buf298  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_52, mul_213, ssm_state_53, scan_output_104], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf299, buf297, buf300, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf301 = buf296; del buf296  # reuse
        # Topologically Sorted Source Nodes: [mul_214, scan_output_106, silu_53, scan_output_107], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf301, buf300, arg270_1, buf294, 131072, grid=grid(131072), stream=stream0)
        del arg270_1
        buf302 = reinterpret_tensor(buf293, (32, 2048), (2048, 1), 0); del buf293  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_26], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf301, arg271_1, buf302, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg271_1
        buf303 = buf258; del buf258  # reuse
        buf305 = reinterpret_tensor(buf224, (32, 1, 2048), (2048, 2048, 1), 0); del buf224  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_143, hidden_states_149, hidden_states_155, hidden_states_161, pow_28, variance_27, add_108, rsqrt_27, hidden_states_163, hidden_states_164], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(buf303, buf269, buf280, buf291, buf302, arg272_1, buf305, 32, 2048, grid=grid(32), stream=stream0)
        del arg272_1
        buf306 = buf294; del buf294  # reuse
        # Topologically Sorted Source Nodes: [linear_108], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf305, arg273_1, buf306, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg273_1
        # Topologically Sorted Source Nodes: [conv1d_27], Original ATen: [aten.convolution]
        buf307 = extern_kernels.convolution(reinterpret_tensor(buf306, (32, 4096, 1), (8192, 1, 8192), 0), arg274_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf307, (32, 4096, 4), (16384, 4, 1))
        del arg274_1
        buf308 = buf301; del buf301  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_166], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf307, arg275_1, buf308, 131072, grid=grid(131072), stream=stream0)
        del arg275_1
        del buf307
        buf309 = buf297; del buf297  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf308, arg276_1, buf309, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg276_1
        buf310 = reinterpret_tensor(buf300, (32, 4096), (4096, 1), 0); del buf300  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_54], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf309, arg277_1, buf310, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg277_1
        buf311 = buf299; del buf299  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_54, mul_221, ssm_state_55], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg279_1, buf310, arg278_1, buf309, buf308, buf311, 2097152, grid=grid(2097152), stream=stream0)
        del arg278_1
        del arg279_1
        buf312 = reinterpret_tensor(buf310, (32, 4096, 1), (4096, 1, 1), 0); del buf310  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_54, mul_221, ssm_state_55, scan_output_108], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf311, buf309, buf312, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf313 = buf308; del buf308  # reuse
        # Topologically Sorted Source Nodes: [mul_222, scan_output_110, silu_55, scan_output_111], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf313, buf312, arg280_1, buf306, 131072, grid=grid(131072), stream=stream0)
        del arg280_1
        buf314 = reinterpret_tensor(buf305, (32, 2048), (2048, 1), 0); del buf305  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf313, arg281_1, buf314, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg281_1
        buf316 = reinterpret_tensor(buf302, (32, 1, 2048), (2048, 2048, 1), 0); del buf302  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_167, pow_29, variance_28, add_112, rsqrt_28, hidden_states_169, hidden_states_170], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf303, buf314, arg282_1, buf316, 32, 2048, grid=grid(32), stream=stream0)
        del arg282_1
        buf317 = buf306; del buf306  # reuse
        # Topologically Sorted Source Nodes: [linear_112], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf316, arg283_1, buf317, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg283_1
        # Topologically Sorted Source Nodes: [conv1d_28], Original ATen: [aten.convolution]
        buf318 = extern_kernels.convolution(reinterpret_tensor(buf317, (32, 4096, 1), (8192, 1, 8192), 0), arg284_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf318, (32, 4096, 4), (16384, 4, 1))
        del arg284_1
        buf319 = buf313; del buf313  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_172], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf318, arg285_1, buf319, 131072, grid=grid(131072), stream=stream0)
        del arg285_1
        del buf318
        buf320 = buf309; del buf309  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf319, arg286_1, buf320, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg286_1
        buf321 = reinterpret_tensor(buf312, (32, 4096), (4096, 1), 0); del buf312  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_56], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf320, arg287_1, buf321, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg287_1
        buf322 = buf311; del buf311  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_56, mul_229, ssm_state_57], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg289_1, buf321, arg288_1, buf320, buf319, buf322, 2097152, grid=grid(2097152), stream=stream0)
        del arg288_1
        del arg289_1
        buf323 = reinterpret_tensor(buf321, (32, 4096, 1), (4096, 1, 1), 0); del buf321  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_56, mul_229, ssm_state_57, scan_output_112], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf322, buf320, buf323, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf324 = buf319; del buf319  # reuse
        # Topologically Sorted Source Nodes: [mul_230, scan_output_114, silu_57, scan_output_115], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf324, buf323, arg290_1, buf317, 131072, grid=grid(131072), stream=stream0)
        del arg290_1
        buf325 = reinterpret_tensor(buf316, (32, 2048), (2048, 1), 0); del buf316  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf324, arg291_1, buf325, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg291_1
        buf327 = reinterpret_tensor(buf291, (32, 1, 2048), (2048, 2048, 1), 0); del buf291  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_167, hidden_states_173, pow_30, variance_29, add_116, rsqrt_29, hidden_states_175, hidden_states_176], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf303, buf314, buf325, arg292_1, buf327, 32, 2048, grid=grid(32), stream=stream0)
        del arg292_1
        buf328 = buf317; del buf317  # reuse
        # Topologically Sorted Source Nodes: [linear_116], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf327, arg293_1, buf328, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg293_1
        # Topologically Sorted Source Nodes: [conv1d_29], Original ATen: [aten.convolution]
        buf329 = extern_kernels.convolution(reinterpret_tensor(buf328, (32, 4096, 1), (8192, 1, 8192), 0), arg294_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf329, (32, 4096, 4), (16384, 4, 1))
        del arg294_1
        buf330 = buf324; del buf324  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_178], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf329, arg295_1, buf330, 131072, grid=grid(131072), stream=stream0)
        del arg295_1
        del buf329
        buf331 = buf320; del buf320  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_29], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf330, arg296_1, buf331, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg296_1
        buf332 = reinterpret_tensor(buf323, (32, 4096), (4096, 1), 0); del buf323  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_58], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf331, arg297_1, buf332, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg297_1
        buf333 = buf322; del buf322  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_58, mul_237, ssm_state_59], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg299_1, buf332, arg298_1, buf331, buf330, buf333, 2097152, grid=grid(2097152), stream=stream0)
        del arg298_1
        del arg299_1
        buf334 = reinterpret_tensor(buf332, (32, 4096, 1), (4096, 1, 1), 0); del buf332  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_58, mul_237, ssm_state_59, scan_output_116], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf333, buf331, buf334, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf335 = buf330; del buf330  # reuse
        # Topologically Sorted Source Nodes: [mul_238, scan_output_118, silu_59, scan_output_119], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf335, buf334, arg300_1, buf328, 131072, grid=grid(131072), stream=stream0)
        del arg300_1
        buf336 = reinterpret_tensor(buf327, (32, 2048), (2048, 1), 0); del buf327  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_29], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf335, arg301_1, buf336, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg301_1
        buf338 = reinterpret_tensor(buf280, (32, 1, 2048), (2048, 2048, 1), 0); del buf280  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_167, hidden_states_173, hidden_states_179, pow_31, variance_30, add_120, rsqrt_30, hidden_states_181, hidden_states_182], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf303, buf314, buf325, buf336, arg302_1, buf338, 32, 2048, grid=grid(32), stream=stream0)
        del arg302_1
        buf339 = buf328; del buf328  # reuse
        # Topologically Sorted Source Nodes: [linear_120], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf338, arg303_1, buf339, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg303_1
        # Topologically Sorted Source Nodes: [conv1d_30], Original ATen: [aten.convolution]
        buf340 = extern_kernels.convolution(reinterpret_tensor(buf339, (32, 4096, 1), (8192, 1, 8192), 0), arg304_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf340, (32, 4096, 4), (16384, 4, 1))
        del arg304_1
        buf341 = buf335; del buf335  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_184], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf340, arg305_1, buf341, 131072, grid=grid(131072), stream=stream0)
        del arg305_1
        del buf340
        buf342 = buf331; del buf331  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf341, arg306_1, buf342, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg306_1
        buf343 = reinterpret_tensor(buf334, (32, 4096), (4096, 1), 0); del buf334  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf342, arg307_1, buf343, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg307_1
        buf344 = buf333; del buf333  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_60, mul_245, ssm_state_61], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg309_1, buf343, arg308_1, buf342, buf341, buf344, 2097152, grid=grid(2097152), stream=stream0)
        del arg308_1
        del arg309_1
        buf345 = reinterpret_tensor(buf343, (32, 4096, 1), (4096, 1, 1), 0); del buf343  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_60, mul_245, ssm_state_61, scan_output_120], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf344, buf342, buf345, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf346 = buf341; del buf341  # reuse
        # Topologically Sorted Source Nodes: [mul_246, scan_output_122, silu_61, scan_output_123], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf346, buf345, arg310_1, buf339, 131072, grid=grid(131072), stream=stream0)
        del arg310_1
        buf347 = reinterpret_tensor(buf338, (32, 2048), (2048, 1), 0); del buf338  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf346, arg311_1, buf347, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg311_1
        buf348 = buf303; del buf303  # reuse
        buf350 = reinterpret_tensor(buf269, (32, 1, 2048), (2048, 2048, 1), 0); del buf269  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_167, hidden_states_173, hidden_states_179, hidden_states_185, pow_32, variance_31, add_124, rsqrt_31, hidden_states_187, hidden_states_188], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(buf348, buf314, buf325, buf336, buf347, arg312_1, buf350, 32, 2048, grid=grid(32), stream=stream0)
        del arg312_1
        buf351 = buf339; del buf339  # reuse
        # Topologically Sorted Source Nodes: [linear_124], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf350, arg313_1, buf351, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg313_1
        # Topologically Sorted Source Nodes: [conv1d_31], Original ATen: [aten.convolution]
        buf352 = extern_kernels.convolution(reinterpret_tensor(buf351, (32, 4096, 1), (8192, 1, 8192), 0), arg314_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf352, (32, 4096, 4), (16384, 4, 1))
        del arg314_1
        buf353 = buf346; del buf346  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_190], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf352, arg315_1, buf353, 131072, grid=grid(131072), stream=stream0)
        del arg315_1
        del buf352
        buf354 = buf342; del buf342  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_31], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf353, arg316_1, buf354, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg316_1
        buf355 = reinterpret_tensor(buf345, (32, 4096), (4096, 1), 0); del buf345  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_62], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf354, arg317_1, buf355, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg317_1
        buf356 = buf344; del buf344  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_62, mul_253, ssm_state_63], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg319_1, buf355, arg318_1, buf354, buf353, buf356, 2097152, grid=grid(2097152), stream=stream0)
        del arg318_1
        del arg319_1
        buf357 = reinterpret_tensor(buf355, (32, 4096, 1), (4096, 1, 1), 0); del buf355  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_62, mul_253, ssm_state_63, scan_output_124], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf356, buf354, buf357, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf358 = buf353; del buf353  # reuse
        # Topologically Sorted Source Nodes: [mul_254, scan_output_126, silu_63, scan_output_127], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf358, buf357, arg320_1, buf351, 131072, grid=grid(131072), stream=stream0)
        del arg320_1
        buf359 = reinterpret_tensor(buf350, (32, 2048), (2048, 1), 0); del buf350  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_31], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf358, arg321_1, buf359, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg321_1
        buf361 = reinterpret_tensor(buf347, (32, 1, 2048), (2048, 2048, 1), 0); del buf347  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_191, pow_33, variance_32, add_128, rsqrt_32, hidden_states_193, hidden_states_194], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf348, buf359, arg322_1, buf361, 32, 2048, grid=grid(32), stream=stream0)
        del arg322_1
        buf362 = buf351; del buf351  # reuse
        # Topologically Sorted Source Nodes: [linear_128], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf361, arg323_1, buf362, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg323_1
        # Topologically Sorted Source Nodes: [conv1d_32], Original ATen: [aten.convolution]
        buf363 = extern_kernels.convolution(reinterpret_tensor(buf362, (32, 4096, 1), (8192, 1, 8192), 0), arg324_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf363, (32, 4096, 4), (16384, 4, 1))
        del arg324_1
        buf364 = buf358; del buf358  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_196], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf363, arg325_1, buf364, 131072, grid=grid(131072), stream=stream0)
        del arg325_1
        del buf363
        buf365 = buf354; del buf354  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf364, arg326_1, buf365, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg326_1
        buf366 = reinterpret_tensor(buf357, (32, 4096), (4096, 1), 0); del buf357  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_64], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf365, arg327_1, buf366, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg327_1
        buf367 = buf356; del buf356  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_64, mul_261, ssm_state_65], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg329_1, buf366, arg328_1, buf365, buf364, buf367, 2097152, grid=grid(2097152), stream=stream0)
        del arg328_1
        del arg329_1
        buf368 = reinterpret_tensor(buf366, (32, 4096, 1), (4096, 1, 1), 0); del buf366  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_64, mul_261, ssm_state_65, scan_output_128], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf367, buf365, buf368, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf369 = buf364; del buf364  # reuse
        # Topologically Sorted Source Nodes: [mul_262, scan_output_130, silu_65, scan_output_131], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf369, buf368, arg330_1, buf362, 131072, grid=grid(131072), stream=stream0)
        del arg330_1
        buf370 = reinterpret_tensor(buf361, (32, 2048), (2048, 1), 0); del buf361  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf369, arg331_1, buf370, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg331_1
        buf372 = reinterpret_tensor(buf336, (32, 1, 2048), (2048, 2048, 1), 0); del buf336  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_191, hidden_states_197, pow_34, variance_33, add_132, rsqrt_33, hidden_states_199, hidden_states_200], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf348, buf359, buf370, arg332_1, buf372, 32, 2048, grid=grid(32), stream=stream0)
        del arg332_1
        buf373 = buf362; del buf362  # reuse
        # Topologically Sorted Source Nodes: [linear_132], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf372, arg333_1, buf373, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg333_1
        # Topologically Sorted Source Nodes: [conv1d_33], Original ATen: [aten.convolution]
        buf374 = extern_kernels.convolution(reinterpret_tensor(buf373, (32, 4096, 1), (8192, 1, 8192), 0), arg334_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf374, (32, 4096, 4), (16384, 4, 1))
        del arg334_1
        buf375 = buf369; del buf369  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_202], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf374, arg335_1, buf375, 131072, grid=grid(131072), stream=stream0)
        del arg335_1
        del buf374
        buf376 = buf365; del buf365  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_33], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf375, arg336_1, buf376, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg336_1
        buf377 = reinterpret_tensor(buf368, (32, 4096), (4096, 1), 0); del buf368  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_66], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf376, arg337_1, buf377, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg337_1
        buf378 = buf367; del buf367  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_66, mul_269, ssm_state_67], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg339_1, buf377, arg338_1, buf376, buf375, buf378, 2097152, grid=grid(2097152), stream=stream0)
        del arg338_1
        del arg339_1
        buf379 = reinterpret_tensor(buf377, (32, 4096, 1), (4096, 1, 1), 0); del buf377  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_66, mul_269, ssm_state_67, scan_output_132], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf378, buf376, buf379, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf380 = buf375; del buf375  # reuse
        # Topologically Sorted Source Nodes: [mul_270, scan_output_134, silu_67, scan_output_135], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf380, buf379, arg340_1, buf373, 131072, grid=grid(131072), stream=stream0)
        del arg340_1
        buf381 = reinterpret_tensor(buf372, (32, 2048), (2048, 1), 0); del buf372  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_33], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf380, arg341_1, buf381, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg341_1
        buf383 = reinterpret_tensor(buf325, (32, 1, 2048), (2048, 2048, 1), 0); del buf325  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_191, hidden_states_197, hidden_states_203, pow_35, variance_34, add_136, rsqrt_34, hidden_states_205, hidden_states_206], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf348, buf359, buf370, buf381, arg342_1, buf383, 32, 2048, grid=grid(32), stream=stream0)
        del arg342_1
        buf384 = buf373; del buf373  # reuse
        # Topologically Sorted Source Nodes: [linear_136], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf383, arg343_1, buf384, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg343_1
        # Topologically Sorted Source Nodes: [conv1d_34], Original ATen: [aten.convolution]
        buf385 = extern_kernels.convolution(reinterpret_tensor(buf384, (32, 4096, 1), (8192, 1, 8192), 0), arg344_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf385, (32, 4096, 4), (16384, 4, 1))
        del arg344_1
        buf386 = buf380; del buf380  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_208], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf385, arg345_1, buf386, 131072, grid=grid(131072), stream=stream0)
        del arg345_1
        del buf385
        buf387 = buf376; del buf376  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_34], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf386, arg346_1, buf387, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg346_1
        buf388 = reinterpret_tensor(buf379, (32, 4096), (4096, 1), 0); del buf379  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_68], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf387, arg347_1, buf388, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg347_1
        buf389 = buf378; del buf378  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_68, mul_277, ssm_state_69], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg349_1, buf388, arg348_1, buf387, buf386, buf389, 2097152, grid=grid(2097152), stream=stream0)
        del arg348_1
        del arg349_1
        buf390 = reinterpret_tensor(buf388, (32, 4096, 1), (4096, 1, 1), 0); del buf388  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_68, mul_277, ssm_state_69, scan_output_136], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf389, buf387, buf390, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf391 = buf386; del buf386  # reuse
        # Topologically Sorted Source Nodes: [mul_278, scan_output_138, silu_69, scan_output_139], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf391, buf390, arg350_1, buf384, 131072, grid=grid(131072), stream=stream0)
        del arg350_1
        buf392 = reinterpret_tensor(buf383, (32, 2048), (2048, 1), 0); del buf383  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_34], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf391, arg351_1, buf392, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg351_1
        buf393 = buf348; del buf348  # reuse
        buf395 = reinterpret_tensor(buf314, (32, 1, 2048), (2048, 2048, 1), 0); del buf314  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_191, hidden_states_197, hidden_states_203, hidden_states_209, pow_36, variance_35, add_140, rsqrt_35, hidden_states_211, hidden_states_212], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(buf393, buf359, buf370, buf381, buf392, arg352_1, buf395, 32, 2048, grid=grid(32), stream=stream0)
        del arg352_1
        buf396 = buf384; del buf384  # reuse
        # Topologically Sorted Source Nodes: [linear_140], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf395, arg353_1, buf396, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg353_1
        # Topologically Sorted Source Nodes: [conv1d_35], Original ATen: [aten.convolution]
        buf397 = extern_kernels.convolution(reinterpret_tensor(buf396, (32, 4096, 1), (8192, 1, 8192), 0), arg354_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf397, (32, 4096, 4), (16384, 4, 1))
        del arg354_1
        buf398 = buf391; del buf391  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_214], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf397, arg355_1, buf398, 131072, grid=grid(131072), stream=stream0)
        del arg355_1
        del buf397
        buf399 = buf387; del buf387  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf398, arg356_1, buf399, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg356_1
        buf400 = reinterpret_tensor(buf390, (32, 4096), (4096, 1), 0); del buf390  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_70], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf399, arg357_1, buf400, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg357_1
        buf401 = buf389; del buf389  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_70, mul_285, ssm_state_71], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg359_1, buf400, arg358_1, buf399, buf398, buf401, 2097152, grid=grid(2097152), stream=stream0)
        del arg358_1
        del arg359_1
        buf402 = reinterpret_tensor(buf400, (32, 4096, 1), (4096, 1, 1), 0); del buf400  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_70, mul_285, ssm_state_71, scan_output_140], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf401, buf399, buf402, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf403 = buf398; del buf398  # reuse
        # Topologically Sorted Source Nodes: [mul_286, scan_output_142, silu_71, scan_output_143], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf403, buf402, arg360_1, buf396, 131072, grid=grid(131072), stream=stream0)
        del arg360_1
        buf404 = reinterpret_tensor(buf395, (32, 2048), (2048, 1), 0); del buf395  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf403, arg361_1, buf404, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg361_1
        buf406 = reinterpret_tensor(buf392, (32, 1, 2048), (2048, 2048, 1), 0); del buf392  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_215, pow_37, variance_36, add_144, rsqrt_36, hidden_states_217, hidden_states_218], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf393, buf404, arg362_1, buf406, 32, 2048, grid=grid(32), stream=stream0)
        del arg362_1
        buf407 = buf396; del buf396  # reuse
        # Topologically Sorted Source Nodes: [linear_144], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf406, arg363_1, buf407, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg363_1
        # Topologically Sorted Source Nodes: [conv1d_36], Original ATen: [aten.convolution]
        buf408 = extern_kernels.convolution(reinterpret_tensor(buf407, (32, 4096, 1), (8192, 1, 8192), 0), arg364_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf408, (32, 4096, 4), (16384, 4, 1))
        del arg364_1
        buf409 = buf403; del buf403  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_220], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf408, arg365_1, buf409, 131072, grid=grid(131072), stream=stream0)
        del arg365_1
        del buf408
        buf410 = buf399; del buf399  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf409, arg366_1, buf410, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg366_1
        buf411 = reinterpret_tensor(buf402, (32, 4096), (4096, 1), 0); del buf402  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_72], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf410, arg367_1, buf411, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg367_1
        buf412 = buf401; del buf401  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_72, mul_293, ssm_state_73], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg369_1, buf411, arg368_1, buf410, buf409, buf412, 2097152, grid=grid(2097152), stream=stream0)
        del arg368_1
        del arg369_1
        buf413 = reinterpret_tensor(buf411, (32, 4096, 1), (4096, 1, 1), 0); del buf411  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_72, mul_293, ssm_state_73, scan_output_144], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf412, buf410, buf413, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf414 = buf409; del buf409  # reuse
        # Topologically Sorted Source Nodes: [mul_294, scan_output_146, silu_73, scan_output_147], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf414, buf413, arg370_1, buf407, 131072, grid=grid(131072), stream=stream0)
        del arg370_1
        buf415 = reinterpret_tensor(buf406, (32, 2048), (2048, 1), 0); del buf406  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf414, arg371_1, buf415, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg371_1
        buf417 = reinterpret_tensor(buf381, (32, 1, 2048), (2048, 2048, 1), 0); del buf381  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_215, hidden_states_221, pow_38, variance_37, add_148, rsqrt_37, hidden_states_223, hidden_states_224], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf393, buf404, buf415, arg372_1, buf417, 32, 2048, grid=grid(32), stream=stream0)
        del arg372_1
        buf418 = buf407; del buf407  # reuse
        # Topologically Sorted Source Nodes: [linear_148], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf417, arg373_1, buf418, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg373_1
        # Topologically Sorted Source Nodes: [conv1d_37], Original ATen: [aten.convolution]
        buf419 = extern_kernels.convolution(reinterpret_tensor(buf418, (32, 4096, 1), (8192, 1, 8192), 0), arg374_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf419, (32, 4096, 4), (16384, 4, 1))
        del arg374_1
        buf420 = buf414; del buf414  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_226], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf419, arg375_1, buf420, 131072, grid=grid(131072), stream=stream0)
        del arg375_1
        del buf419
        buf421 = buf410; del buf410  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_37], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf420, arg376_1, buf421, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg376_1
        buf422 = reinterpret_tensor(buf413, (32, 4096), (4096, 1), 0); del buf413  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_74], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf421, arg377_1, buf422, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg377_1
        buf423 = buf412; del buf412  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_74, mul_301, ssm_state_75], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg379_1, buf422, arg378_1, buf421, buf420, buf423, 2097152, grid=grid(2097152), stream=stream0)
        del arg378_1
        del arg379_1
        buf424 = reinterpret_tensor(buf422, (32, 4096, 1), (4096, 1, 1), 0); del buf422  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_74, mul_301, ssm_state_75, scan_output_148], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf423, buf421, buf424, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf425 = buf420; del buf420  # reuse
        # Topologically Sorted Source Nodes: [mul_302, scan_output_150, silu_75, scan_output_151], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf425, buf424, arg380_1, buf418, 131072, grid=grid(131072), stream=stream0)
        del arg380_1
        buf426 = reinterpret_tensor(buf417, (32, 2048), (2048, 1), 0); del buf417  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_37], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf425, arg381_1, buf426, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg381_1
        buf428 = reinterpret_tensor(buf370, (32, 1, 2048), (2048, 2048, 1), 0); del buf370  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_215, hidden_states_221, hidden_states_227, pow_39, variance_38, add_152, rsqrt_38, hidden_states_229, hidden_states_230], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf393, buf404, buf415, buf426, arg382_1, buf428, 32, 2048, grid=grid(32), stream=stream0)
        del arg382_1
        buf429 = buf418; del buf418  # reuse
        # Topologically Sorted Source Nodes: [linear_152], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf428, arg383_1, buf429, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg383_1
        # Topologically Sorted Source Nodes: [conv1d_38], Original ATen: [aten.convolution]
        buf430 = extern_kernels.convolution(reinterpret_tensor(buf429, (32, 4096, 1), (8192, 1, 8192), 0), arg384_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf430, (32, 4096, 4), (16384, 4, 1))
        del arg384_1
        buf431 = buf425; del buf425  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_232], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf430, arg385_1, buf431, 131072, grid=grid(131072), stream=stream0)
        del arg385_1
        del buf430
        buf432 = buf421; del buf421  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_38], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf431, arg386_1, buf432, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg386_1
        buf433 = reinterpret_tensor(buf424, (32, 4096), (4096, 1), 0); del buf424  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_76], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf432, arg387_1, buf433, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg387_1
        buf434 = buf423; del buf423  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_76, mul_309, ssm_state_77], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg389_1, buf433, arg388_1, buf432, buf431, buf434, 2097152, grid=grid(2097152), stream=stream0)
        del arg388_1
        del arg389_1
        buf435 = reinterpret_tensor(buf433, (32, 4096, 1), (4096, 1, 1), 0); del buf433  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_76, mul_309, ssm_state_77, scan_output_152], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf434, buf432, buf435, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf436 = buf431; del buf431  # reuse
        # Topologically Sorted Source Nodes: [mul_310, scan_output_154, silu_77, scan_output_155], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf436, buf435, arg390_1, buf429, 131072, grid=grid(131072), stream=stream0)
        del arg390_1
        buf437 = reinterpret_tensor(buf428, (32, 2048), (2048, 1), 0); del buf428  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_38], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf436, arg391_1, buf437, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg391_1
        buf438 = buf393; del buf393  # reuse
        buf440 = reinterpret_tensor(buf359, (32, 1, 2048), (2048, 2048, 1), 0); del buf359  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_215, hidden_states_221, hidden_states_227, hidden_states_233, pow_40, variance_39, add_156, rsqrt_39, hidden_states_235, hidden_states_236], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(buf438, buf404, buf415, buf426, buf437, arg392_1, buf440, 32, 2048, grid=grid(32), stream=stream0)
        del arg392_1
        buf441 = buf429; del buf429  # reuse
        # Topologically Sorted Source Nodes: [linear_156], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf440, arg393_1, buf441, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg393_1
        # Topologically Sorted Source Nodes: [conv1d_39], Original ATen: [aten.convolution]
        buf442 = extern_kernels.convolution(reinterpret_tensor(buf441, (32, 4096, 1), (8192, 1, 8192), 0), arg394_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf442, (32, 4096, 4), (16384, 4, 1))
        del arg394_1
        buf443 = buf436; del buf436  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_238], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf442, arg395_1, buf443, 131072, grid=grid(131072), stream=stream0)
        del arg395_1
        del buf442
        buf444 = buf432; del buf432  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf443, arg396_1, buf444, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg396_1
        buf445 = reinterpret_tensor(buf435, (32, 4096), (4096, 1), 0); del buf435  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_78], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf444, arg397_1, buf445, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg397_1
        buf446 = buf434; del buf434  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_78, mul_317, ssm_state_79], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg399_1, buf445, arg398_1, buf444, buf443, buf446, 2097152, grid=grid(2097152), stream=stream0)
        del arg398_1
        del arg399_1
        buf447 = reinterpret_tensor(buf445, (32, 4096, 1), (4096, 1, 1), 0); del buf445  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_78, mul_317, ssm_state_79, scan_output_156], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf446, buf444, buf447, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf448 = buf443; del buf443  # reuse
        # Topologically Sorted Source Nodes: [mul_318, scan_output_158, silu_79, scan_output_159], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf448, buf447, arg400_1, buf441, 131072, grid=grid(131072), stream=stream0)
        del arg400_1
        buf449 = reinterpret_tensor(buf440, (32, 2048), (2048, 1), 0); del buf440  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf448, arg401_1, buf449, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg401_1
        buf451 = reinterpret_tensor(buf437, (32, 1, 2048), (2048, 2048, 1), 0); del buf437  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, pow_41, variance_40, add_160, rsqrt_40, hidden_states_241, hidden_states_242], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf438, buf449, arg402_1, buf451, 32, 2048, grid=grid(32), stream=stream0)
        del arg402_1
        buf452 = buf441; del buf441  # reuse
        # Topologically Sorted Source Nodes: [linear_160], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf451, arg403_1, buf452, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg403_1
        # Topologically Sorted Source Nodes: [conv1d_40], Original ATen: [aten.convolution]
        buf453 = extern_kernels.convolution(reinterpret_tensor(buf452, (32, 4096, 1), (8192, 1, 8192), 0), arg404_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf453, (32, 4096, 4), (16384, 4, 1))
        del arg404_1
        buf454 = buf448; del buf448  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_244], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf453, arg405_1, buf454, 131072, grid=grid(131072), stream=stream0)
        del arg405_1
        del buf453
        buf455 = buf444; del buf444  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf454, arg406_1, buf455, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg406_1
        buf456 = reinterpret_tensor(buf447, (32, 4096), (4096, 1), 0); del buf447  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_80], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf455, arg407_1, buf456, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg407_1
        buf457 = buf446; del buf446  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_80, mul_325, ssm_state_81], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg409_1, buf456, arg408_1, buf455, buf454, buf457, 2097152, grid=grid(2097152), stream=stream0)
        del arg408_1
        del arg409_1
        buf458 = reinterpret_tensor(buf456, (32, 4096, 1), (4096, 1, 1), 0); del buf456  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_80, mul_325, ssm_state_81, scan_output_160], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf457, buf455, buf458, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf459 = buf454; del buf454  # reuse
        # Topologically Sorted Source Nodes: [mul_326, scan_output_162, silu_81, scan_output_163], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf459, buf458, arg410_1, buf452, 131072, grid=grid(131072), stream=stream0)
        del arg410_1
        buf460 = reinterpret_tensor(buf451, (32, 2048), (2048, 1), 0); del buf451  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf459, arg411_1, buf460, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg411_1
        buf462 = reinterpret_tensor(buf426, (32, 1, 2048), (2048, 2048, 1), 0); del buf426  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_245, pow_42, variance_41, add_164, rsqrt_41, hidden_states_247, hidden_states_248], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf438, buf449, buf460, arg412_1, buf462, 32, 2048, grid=grid(32), stream=stream0)
        del arg412_1
        buf463 = buf452; del buf452  # reuse
        # Topologically Sorted Source Nodes: [linear_164], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf462, arg413_1, buf463, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg413_1
        # Topologically Sorted Source Nodes: [conv1d_41], Original ATen: [aten.convolution]
        buf464 = extern_kernels.convolution(reinterpret_tensor(buf463, (32, 4096, 1), (8192, 1, 8192), 0), arg414_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf464, (32, 4096, 4), (16384, 4, 1))
        del arg414_1
        buf465 = buf459; del buf459  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_250], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf464, arg415_1, buf465, 131072, grid=grid(131072), stream=stream0)
        del arg415_1
        del buf464
        buf466 = buf455; del buf455  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_41], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf465, arg416_1, buf466, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg416_1
        buf467 = reinterpret_tensor(buf458, (32, 4096), (4096, 1), 0); del buf458  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_82], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf466, arg417_1, buf467, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg417_1
        buf468 = buf457; del buf457  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_82, mul_333, ssm_state_83], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg419_1, buf467, arg418_1, buf466, buf465, buf468, 2097152, grid=grid(2097152), stream=stream0)
        del arg418_1
        del arg419_1
        buf469 = reinterpret_tensor(buf467, (32, 4096, 1), (4096, 1, 1), 0); del buf467  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_82, mul_333, ssm_state_83, scan_output_164], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf468, buf466, buf469, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf470 = buf465; del buf465  # reuse
        # Topologically Sorted Source Nodes: [mul_334, scan_output_166, silu_83, scan_output_167], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf470, buf469, arg420_1, buf463, 131072, grid=grid(131072), stream=stream0)
        del arg420_1
        buf471 = reinterpret_tensor(buf462, (32, 2048), (2048, 1), 0); del buf462  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_41], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf470, arg421_1, buf471, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg421_1
        buf473 = reinterpret_tensor(buf415, (32, 1, 2048), (2048, 2048, 1), 0); del buf415  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_245, hidden_states_251, pow_43, variance_42, add_168, rsqrt_42, hidden_states_253, hidden_states_254], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf438, buf449, buf460, buf471, arg422_1, buf473, 32, 2048, grid=grid(32), stream=stream0)
        del arg422_1
        buf474 = buf463; del buf463  # reuse
        # Topologically Sorted Source Nodes: [linear_168], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf473, arg423_1, buf474, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg423_1
        # Topologically Sorted Source Nodes: [conv1d_42], Original ATen: [aten.convolution]
        buf475 = extern_kernels.convolution(reinterpret_tensor(buf474, (32, 4096, 1), (8192, 1, 8192), 0), arg424_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf475, (32, 4096, 4), (16384, 4, 1))
        del arg424_1
        buf476 = buf470; del buf470  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_256], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf475, arg425_1, buf476, 131072, grid=grid(131072), stream=stream0)
        del arg425_1
        del buf475
        buf477 = buf466; del buf466  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_42], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf476, arg426_1, buf477, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg426_1
        buf478 = reinterpret_tensor(buf469, (32, 4096), (4096, 1), 0); del buf469  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_84], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf477, arg427_1, buf478, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg427_1
        buf479 = buf468; del buf468  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_84, mul_341, ssm_state_85], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg429_1, buf478, arg428_1, buf477, buf476, buf479, 2097152, grid=grid(2097152), stream=stream0)
        del arg428_1
        del arg429_1
        buf480 = reinterpret_tensor(buf478, (32, 4096, 1), (4096, 1, 1), 0); del buf478  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_84, mul_341, ssm_state_85, scan_output_168], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf479, buf477, buf480, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf481 = buf476; del buf476  # reuse
        # Topologically Sorted Source Nodes: [mul_342, scan_output_170, silu_85, scan_output_171], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf481, buf480, arg430_1, buf474, 131072, grid=grid(131072), stream=stream0)
        del arg430_1
        buf482 = reinterpret_tensor(buf473, (32, 2048), (2048, 1), 0); del buf473  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_42], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf481, arg431_1, buf482, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg431_1
        buf483 = buf438; del buf438  # reuse
        buf485 = reinterpret_tensor(buf404, (32, 1, 2048), (2048, 2048, 1), 0); del buf404  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_245, hidden_states_251, hidden_states_257, pow_44, variance_43, add_172, rsqrt_43, hidden_states_259, hidden_states_260], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(buf483, buf449, buf460, buf471, buf482, arg432_1, buf485, 32, 2048, grid=grid(32), stream=stream0)
        del arg432_1
        buf486 = buf474; del buf474  # reuse
        # Topologically Sorted Source Nodes: [linear_172], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf485, arg433_1, buf486, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg433_1
        # Topologically Sorted Source Nodes: [conv1d_43], Original ATen: [aten.convolution]
        buf487 = extern_kernels.convolution(reinterpret_tensor(buf486, (32, 4096, 1), (8192, 1, 8192), 0), arg434_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf487, (32, 4096, 4), (16384, 4, 1))
        del arg434_1
        buf488 = buf481; del buf481  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_262], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf487, arg435_1, buf488, 131072, grid=grid(131072), stream=stream0)
        del arg435_1
        del buf487
        buf489 = buf477; del buf477  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_43], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf488, arg436_1, buf489, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg436_1
        buf490 = reinterpret_tensor(buf480, (32, 4096), (4096, 1), 0); del buf480  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_86], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf489, arg437_1, buf490, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg437_1
        buf491 = buf479; del buf479  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_86, mul_349, ssm_state_87], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg439_1, buf490, arg438_1, buf489, buf488, buf491, 2097152, grid=grid(2097152), stream=stream0)
        del arg438_1
        del arg439_1
        buf492 = reinterpret_tensor(buf490, (32, 4096, 1), (4096, 1, 1), 0); del buf490  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_86, mul_349, ssm_state_87, scan_output_172], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf491, buf489, buf492, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf493 = buf488; del buf488  # reuse
        # Topologically Sorted Source Nodes: [mul_350, scan_output_174, silu_87, scan_output_175], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf493, buf492, arg440_1, buf486, 131072, grid=grid(131072), stream=stream0)
        del arg440_1
        buf494 = reinterpret_tensor(buf485, (32, 2048), (2048, 1), 0); del buf485  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_43], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf493, arg441_1, buf494, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg441_1
        buf496 = reinterpret_tensor(buf482, (32, 1, 2048), (2048, 2048, 1), 0); del buf482  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_263, pow_45, variance_44, add_176, rsqrt_44, hidden_states_265, hidden_states_266], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf483, buf494, arg442_1, buf496, 32, 2048, grid=grid(32), stream=stream0)
        del arg442_1
        buf497 = buf486; del buf486  # reuse
        # Topologically Sorted Source Nodes: [linear_176], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf496, arg443_1, buf497, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg443_1
        # Topologically Sorted Source Nodes: [conv1d_44], Original ATen: [aten.convolution]
        buf498 = extern_kernels.convolution(reinterpret_tensor(buf497, (32, 4096, 1), (8192, 1, 8192), 0), arg444_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf498, (32, 4096, 4), (16384, 4, 1))
        del arg444_1
        buf499 = buf493; del buf493  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_268], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf498, arg445_1, buf499, 131072, grid=grid(131072), stream=stream0)
        del arg445_1
        del buf498
        buf500 = buf489; del buf489  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf499, arg446_1, buf500, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg446_1
        buf501 = reinterpret_tensor(buf492, (32, 4096), (4096, 1), 0); del buf492  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_88], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf500, arg447_1, buf501, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg447_1
        buf502 = buf491; del buf491  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_88, mul_357, ssm_state_89], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg449_1, buf501, arg448_1, buf500, buf499, buf502, 2097152, grid=grid(2097152), stream=stream0)
        del arg448_1
        del arg449_1
        buf503 = reinterpret_tensor(buf501, (32, 4096, 1), (4096, 1, 1), 0); del buf501  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_88, mul_357, ssm_state_89, scan_output_176], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf502, buf500, buf503, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf504 = buf499; del buf499  # reuse
        # Topologically Sorted Source Nodes: [mul_358, scan_output_178, silu_89, scan_output_179], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf504, buf503, arg450_1, buf497, 131072, grid=grid(131072), stream=stream0)
        del arg450_1
        buf505 = reinterpret_tensor(buf496, (32, 2048), (2048, 1), 0); del buf496  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf504, arg451_1, buf505, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg451_1
        buf507 = reinterpret_tensor(buf471, (32, 1, 2048), (2048, 2048, 1), 0); del buf471  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_263, hidden_states_269, pow_46, variance_45, add_180, rsqrt_45, hidden_states_271, hidden_states_272], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_13.run(buf483, buf494, buf505, arg452_1, buf507, 32, 2048, grid=grid(32), stream=stream0)
        del arg452_1
        buf508 = buf497; del buf497  # reuse
        # Topologically Sorted Source Nodes: [linear_180], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf507, arg453_1, buf508, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg453_1
        # Topologically Sorted Source Nodes: [conv1d_45], Original ATen: [aten.convolution]
        buf509 = extern_kernels.convolution(reinterpret_tensor(buf508, (32, 4096, 1), (8192, 1, 8192), 0), arg454_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf509, (32, 4096, 4), (16384, 4, 1))
        del arg454_1
        buf510 = buf504; del buf504  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_274], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf509, arg455_1, buf510, 131072, grid=grid(131072), stream=stream0)
        del arg455_1
        del buf509
        buf511 = buf500; del buf500  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf510, arg456_1, buf511, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg456_1
        buf512 = reinterpret_tensor(buf503, (32, 4096), (4096, 1), 0); del buf503  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_90], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf511, arg457_1, buf512, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg457_1
        buf513 = buf502; del buf502  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_90, mul_365, ssm_state_91], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg459_1, buf512, arg458_1, buf511, buf510, buf513, 2097152, grid=grid(2097152), stream=stream0)
        del arg458_1
        del arg459_1
        buf514 = reinterpret_tensor(buf512, (32, 4096, 1), (4096, 1, 1), 0); del buf512  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_90, mul_365, ssm_state_91, scan_output_180], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf513, buf511, buf514, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf515 = buf510; del buf510  # reuse
        # Topologically Sorted Source Nodes: [mul_366, scan_output_182, silu_91, scan_output_183], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf515, buf514, arg460_1, buf508, 131072, grid=grid(131072), stream=stream0)
        del arg460_1
        buf516 = reinterpret_tensor(buf507, (32, 2048), (2048, 1), 0); del buf507  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf515, arg461_1, buf516, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg461_1
        buf518 = reinterpret_tensor(buf460, (32, 1, 2048), (2048, 2048, 1), 0); del buf460  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_263, hidden_states_269, hidden_states_275, pow_47, variance_46, add_184, rsqrt_46, hidden_states_277, hidden_states_278], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_14.run(buf483, buf494, buf505, buf516, arg462_1, buf518, 32, 2048, grid=grid(32), stream=stream0)
        del arg462_1
        buf519 = buf508; del buf508  # reuse
        # Topologically Sorted Source Nodes: [linear_184], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf518, arg463_1, buf519, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg463_1
        # Topologically Sorted Source Nodes: [conv1d_46], Original ATen: [aten.convolution]
        buf520 = extern_kernels.convolution(reinterpret_tensor(buf519, (32, 4096, 1), (8192, 1, 8192), 0), arg464_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf520, (32, 4096, 4), (16384, 4, 1))
        del arg464_1
        buf521 = buf515; del buf515  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_280], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf520, arg465_1, buf521, 131072, grid=grid(131072), stream=stream0)
        del arg465_1
        del buf520
        buf522 = buf511; del buf511  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_46], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf521, arg466_1, buf522, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg466_1
        buf523 = reinterpret_tensor(buf514, (32, 4096), (4096, 1), 0); del buf514  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_92], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf522, arg467_1, buf523, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg467_1
        buf524 = buf513; del buf513  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_92, mul_373, ssm_state_93], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg469_1, buf523, arg468_1, buf522, buf521, buf524, 2097152, grid=grid(2097152), stream=stream0)
        del arg468_1
        del arg469_1
        buf525 = reinterpret_tensor(buf523, (32, 4096, 1), (4096, 1, 1), 0); del buf523  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_92, mul_373, ssm_state_93, scan_output_184], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf524, buf522, buf525, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf526 = buf521; del buf521  # reuse
        # Topologically Sorted Source Nodes: [mul_374, scan_output_186, silu_93, scan_output_187], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf526, buf525, arg470_1, buf519, 131072, grid=grid(131072), stream=stream0)
        del arg470_1
        buf527 = reinterpret_tensor(buf518, (32, 2048), (2048, 1), 0); del buf518  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_46], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf526, arg471_1, buf527, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg471_1
        buf528 = buf483; del buf483  # reuse
        buf530 = reinterpret_tensor(buf449, (32, 1, 2048), (2048, 2048, 1), 0); del buf449  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_263, hidden_states_269, hidden_states_275, hidden_states_281, pow_48, variance_47, add_188, rsqrt_47, hidden_states_283, hidden_states_284], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_15.run(buf528, buf494, buf505, buf516, buf527, arg472_1, buf530, 32, 2048, grid=grid(32), stream=stream0)
        del arg472_1
        del buf494
        del buf505
        del buf516
        buf531 = buf519; del buf519  # reuse
        # Topologically Sorted Source Nodes: [linear_188], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf530, arg473_1, buf531, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta0), stream=stream0)
        del arg473_1
        # Topologically Sorted Source Nodes: [conv1d_47], Original ATen: [aten.convolution]
        buf532 = extern_kernels.convolution(reinterpret_tensor(buf531, (32, 4096, 1), (8192, 1, 8192), 0), arg474_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf532, (32, 4096, 4), (16384, 4, 1))
        del arg474_1
        buf533 = buf526; del buf526  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_286], Original ATen: [aten.silu]
        triton_poi_fused_silu_2.run(buf532, arg475_1, buf533, 131072, grid=grid(131072), stream=stream0)
        del arg475_1
        del buf532
        buf534 = buf522; del buf522  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_47], Original ATen: [aten.mm]
        triton_tem_fused_mm_3.run(buf533, arg476_1, buf534, grid=torch._inductor.kernel.mm_common.mm_grid(32, 160, meta1), stream=stream0)
        del arg476_1
        buf535 = reinterpret_tensor(buf525, (32, 4096), (4096, 1), 0); del buf525  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_94], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf534, arg477_1, buf535, grid=torch._inductor.kernel.mm_common.mm_grid(32, 4096, meta2), stream=stream0)
        del arg477_1
        buf536 = buf524; del buf524  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_94, mul_381, ssm_state_95], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_5.run(arg479_1, buf535, arg478_1, buf534, buf533, buf536, 2097152, grid=grid(2097152), stream=stream0)
        del arg478_1
        del arg479_1
        buf537 = reinterpret_tensor(buf535, (32, 4096, 1), (4096, 1, 1), 0); del buf535  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_94, mul_381, ssm_state_95, scan_output_188], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_6.run(buf536, buf534, buf537, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf534
        del buf536
        buf538 = buf533; del buf533  # reuse
        # Topologically Sorted Source Nodes: [mul_382, scan_output_190, silu_95, scan_output_191], Original ATen: [aten.mul, aten.add, aten.silu]
        triton_poi_fused_add_mul_silu_7.run(buf538, buf537, arg480_1, buf531, 131072, grid=grid(131072), stream=stream0)
        del arg480_1
        del buf531
        del buf537
        buf539 = reinterpret_tensor(buf530, (32, 2048), (2048, 1), 0); del buf530  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_47], Original ATen: [aten.mm]
        triton_tem_fused_mm_8.run(buf538, arg481_1, buf539, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta1), stream=stream0)
        del arg481_1
        del buf538
        buf541 = reinterpret_tensor(buf527, (32, 1, 2048), (2048, 2048, 1), 0); del buf527  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_287, pow_49, variance_48, add_192, rsqrt_48, hidden_states_289, hidden_states_290], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_12.run(buf528, buf539, arg482_1, buf541, 32, 2048, grid=grid(32), stream=stream0)
        del arg482_1
        del buf528
        del buf539
        buf542 = empty_strided_cuda((32, 50280), (50280, 1), torch.float32)
        # Topologically Sorted Source Nodes: [linear_192], Original ATen: [aten.mm]
        triton_tem_fused_mm_17.run(buf541, arg1_1, buf542, grid=torch._inductor.kernel.mm_common.mm_grid(32, 50280, meta4), stream=stream0)
        del arg1_1
        del buf541
    return (reinterpret_tensor(buf542, (32, 1, 50280), (50280, 50280, 1), 0), )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg287_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg288_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg289_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg290_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg291_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg293_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg294_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg295_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg296_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg297_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg298_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg299_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg300_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg301_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg302_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg303_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg304_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg305_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg306_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg307_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg308_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg309_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg310_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg311_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg312_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg313_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg314_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg315_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg316_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg317_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg318_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg319_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg320_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg321_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg322_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg323_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg324_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg325_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg326_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg327_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg328_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg329_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg330_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg331_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg332_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg333_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg334_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg335_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg336_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg337_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg338_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg339_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg340_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg341_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg342_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg343_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg344_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg345_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg346_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg347_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg348_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg349_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg350_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg351_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg352_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg353_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg354_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg355_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg356_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg357_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg358_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg359_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg360_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg361_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg362_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg363_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg364_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg365_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg366_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg367_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg368_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg369_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg370_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg371_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg372_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg373_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg374_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg375_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg376_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg377_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg378_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg379_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg380_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg381_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg382_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg383_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg384_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg385_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg386_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg387_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg388_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg389_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg390_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg391_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg392_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg393_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg394_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg395_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg396_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg397_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg398_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg399_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg400_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg401_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg402_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg403_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg404_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg405_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg406_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg407_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg408_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg409_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg410_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg411_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg412_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg413_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg414_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg415_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg416_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg417_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg418_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg419_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg420_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg421_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg422_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg423_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg424_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg425_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg426_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg427_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg428_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg429_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg430_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg431_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg432_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg433_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg434_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg435_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg436_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg437_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg438_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg439_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg440_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg441_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg442_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg443_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg444_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg445_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg446_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg447_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg448_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg449_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg450_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg451_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg452_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg453_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg454_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg455_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg456_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg457_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg458_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg459_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg460_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg461_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg462_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg463_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg464_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg465_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg466_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg467_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg468_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg469_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg470_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg471_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg472_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg473_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg474_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg475_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg476_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg477_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg478_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg479_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg480_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg481_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg482_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1])
    return print_performance(fn, times=1, repeat=1)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
    print(f"max memory: {torch.cuda.max_memory_allocated(device=None)}")
