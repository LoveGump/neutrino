# AOT ID: ['0_inference']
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


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/nd/cndfniedzeqheuqzahptmdus3dgu7cfbpqodnlly4yl4rix7rgyq.py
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
    size_hints=[512, 2048],
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.005778176}
)
@triton.jit
def triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 352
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
    arg_0 = rand_strided((32, 11), (11, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0.run(*args, 352, 2048, grid=grid(352), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0.benchmark_all_configs(*args, 352, 2048, grid=grid(352))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.005778176
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/26/c26pvk4n2jsp22jigoomaaqelluq3amwx5eqw7e7563hytr7wxcr.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_1', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.081526784},
)
@triton.jit
def triton_tem_fused_mm_1(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 32
    A = arg_A
    B = arg_B

    M = 352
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
    arg_0 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 8192), (8192, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_1.run(*args, grid=(192, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_1.benchmark_all_configs(*args, grid=(192, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.081526784
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta0 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/7b/c7bscth54gjjqv3qsouvhqaqwfyqxucy2xyowiklxktu47add3q3.py
# Topologically Sorted Source Nodes: [hidden_states_4], Original ATen: [aten.mul]
# Source node to ATen node mapping:
#   hidden_states_4 => mul_2
# Graph fragment:
#   %mul_2 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem, %unsqueeze), kwargs = {})
triton_poi_fused_mul_2 = async_compile.triton('triton_poi_fused_mul_2', '''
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
    size_hints=[131072, 16], tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*i64', 2: '*fp32', 3: 'i32', 4: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_2', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.011537152},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_2(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 131072
    xnumel = 11
    yoffset = (tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[None, :]
    ymask = tl.full([XBLOCK, YBLOCK], True, tl.int1)
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    x2 = xindex
    y0 = yindex % 4096
    y1 = (yindex // 4096)
    y3 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + (8192*x2) + (90112*y1)), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2 + (11*y1)), xmask, eviction_policy='evict_last')
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 * tmp2
    tl.store(out_ptr0 + (x2 + (11*y3)), tmp3, xmask)


def get_args():
    arg_0 = rand_strided((352, 8192), (8192, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 11), (11, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((32, 4096, 11), (45056, 11, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_mul_2.run(*args, 131072, 11, grid=grid(131072, 11), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_mul_2.benchmark_all_configs(*args, 131072, 11, grid=grid(131072, 11))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.011537152
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/ja/cjawe7c3pcdhhuej4cvrbfr7tpi35jda7fptzhh4lu5g3yvjpgsc.py
# Topologically Sorted Source Nodes: [ssm_parameters], Original ATen: [aten.clone]
# Source node to ATen node mapping:
#   ssm_parameters => clone
# Graph fragment:
#   %clone : [num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_2,), kwargs = {memory_format: torch.contiguous_format})
triton_poi_fused_clone_3 = async_compile.triton('triton_poi_fused_clone_3', '''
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
    size_hints=[131072, 16], tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*i64', 3: '*fp32', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clone_3', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 3, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.011553536},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 131072
    xnumel = 11
    yoffset = (tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[None, :]
    ymask = tl.full([XBLOCK, YBLOCK], True, tl.int1)
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = yindex % 4096
    y1 = (yindex // 4096)
    tmp0 = tl.load(in_ptr0 + (x2 + (14*y3)), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (y0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x2 + (11*y1)), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp4 = tmp2 * tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = tmp4 * tmp6
    tl.store(out_ptr0 + (y0 + (4096*x2) + (45056*y1)), tmp7, xmask)


def get_args():
    arg_0 = rand_strided((32, 4096, 14), (57344, 14, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 11), (11, 1), device='cuda:0', dtype=torch.int64)
    arg_3 = rand_strided((32, 11, 4096), (45056, 4096, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_clone_3.run(*args, 131072, 11, grid=grid(131072, 11), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_clone_3.benchmark_all_configs(*args, 131072, 11, grid=grid(131072, 11))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.011553536
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/qi/cqikzkwehxtxvd4ocknjdg4trrgghg25yigtn2dh67e3yied5tzo.py
# Topologically Sorted Source Nodes: [ssm_parameters], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   ssm_parameters => mm_1
# Graph fragment:
#   %mm_1 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_2, %permute_3), kwargs = {})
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
    num_stages=2,
    num_warps=4,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_4', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008613888},
)
@triton.jit
def triton_tem_fused_mm_4(arg_A, arg_B, out_ptr0):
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

    M = 352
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
    arg_0 = rand_strided((32, 11, 4096), (45056, 4096, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_4.run(*args, grid=(55, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_4.benchmark_all_configs(*args, grid=(55, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008613888
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta1 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 32, 'BLOCK_K': 128}


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/h6/ch6ljluxc7b5yof4i2rwspthg6ldft7sr6akwsb62c3rdmfge2en.py
# Topologically Sorted Source Nodes: [discrete_time_step], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   discrete_time_step => mm_2
# Graph fragment:
#   %mm_2 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_4, %permute_4), kwargs = {})
triton_tem_fused_mm_5 = async_compile.triton('triton_tem_fused_mm_5', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_5', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008044544},
)
@triton.jit
def triton_tem_fused_mm_5(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 32
    A = arg_A
    B = arg_B

    M = 352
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
    arg_0 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_5.run(*args, grid=(192, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_5.benchmark_all_configs(*args, grid=(192, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008044544
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta2 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/d5/cd5o3yhwwzqsfojh5hegghf6ymvqrdyq3d554oxb62mm5opkjkqj.py
# Topologically Sorted Source Nodes: [discrete_B, deltaB_u], Original ATen: [aten.mul]
# Source node to ATen node mapping:
#   deltaB_u => mul_7
#   discrete_B => mul_6
# Graph fragment:
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_5, %unsqueeze_6), kwargs = {})
#   %mul_7 : [num_users=11] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %unsqueeze_7), kwargs = {})
triton_poi_fused_mul_6 = async_compile.triton('triton_poi_fused_mul_6', '''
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
    size_hints=[33554432], 
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*i64', 6: '*fp32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_6', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.105642752},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_6(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 23068672
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x1 = (xindex // 16) % 11
    x2 = (xindex // 176) % 4096
    x3 = (xindex // 720896)
    x0 = xindex % 16
    x4 = (xindex // 176)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (x2 + (4096*x1) + (45056*x3)), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x2), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (128 + x0 + (160*x1) + (1760*x3)), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x1 + (14*x4)), None, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x2), None, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr5 + (x1 + (11*x3)), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = 20.0
    tmp4 = tmp2 > tmp3
    tmp5 = tl_math.exp(tmp2)
    tmp6 = libdevice.log1p(tmp5)
    tmp7 = tl.where(tmp4, tmp2, tmp6)
    tmp9 = tmp7 * tmp8
    tmp12 = tmp10 + tmp11
    tmp13 = tl.sigmoid(tmp12)
    tmp14 = tmp12 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp18 = tmp9 * tmp17
    tl.store(out_ptr0 + (x5), tmp18, None)


def get_args():
    arg_0 = rand_strided((352, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 4096, 14), (57344, 14, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((32, 11), (11, 1), device='cuda:0', dtype=torch.int64)
    arg_6 = rand_strided((32, 4096, 11, 16), (720896, 176, 16, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_mul_6.run(*args, 23068672, grid=grid(23068672), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_mul_6.benchmark_all_configs(*args, 23068672, grid=grid(23068672))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.105642752
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/n6/cn6v4ugfypyvafsfz43vbda6rzrduoqeynszh3l4aufua4pqln6f.py
# Topologically Sorted Source Nodes: [ssm_state, mul_7, ssm_state_1, mul_8, ssm_state_2, mul_9, ssm_state_3, mul_10, ssm_state_4, mul_11, ssm_state_5, mul_12, ssm_state_6, mul_13, ssm_state_7, mul_14, ssm_state_8, mul_15, ssm_state_9, mul_16, ssm_state_10, mul_17, ssm_state_11], Original ATen: [aten.zeros, aten.mul, aten.add]
# Source node to ATen node mapping:
#   mul_10 => mul_11
#   mul_11 => mul_12
#   mul_12 => mul_13
#   mul_13 => mul_14
#   mul_14 => mul_15
#   mul_15 => mul_16
#   mul_16 => mul_17
#   mul_17 => mul_18
#   mul_7 => mul_8
#   mul_8 => mul_9
#   mul_9 => mul_10
#   ssm_state => full_default
#   ssm_state_1 => add_2
#   ssm_state_10 => add_11
#   ssm_state_11 => add_12
#   ssm_state_2 => add_3
#   ssm_state_3 => add_4
#   ssm_state_4 => add_5
#   ssm_state_5 => add_6
#   ssm_state_6 => add_7
#   ssm_state_7 => add_8
#   ssm_state_8 => add_9
#   ssm_state_9 => add_10
# Graph fragment:
#   %full_default : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([32, 4096, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_8 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select, %full_default), kwargs = {})
#   %add_2 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %select_1), kwargs = {})
#   %mul_9 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_4, %add_2), kwargs = {})
#   %add_3 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %select_5), kwargs = {})
#   %mul_10 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_8, %add_3), kwargs = {})
#   %add_4 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %select_9), kwargs = {})
#   %mul_11 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_12, %add_4), kwargs = {})
#   %add_5 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %select_13), kwargs = {})
#   %mul_12 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_16, %add_5), kwargs = {})
#   %add_6 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_12, %select_17), kwargs = {})
#   %mul_13 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_20, %add_6), kwargs = {})
#   %add_7 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %select_21), kwargs = {})
#   %mul_14 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_24, %add_7), kwargs = {})
#   %add_8 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %select_25), kwargs = {})
#   %mul_15 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_28, %add_8), kwargs = {})
#   %add_9 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %select_29), kwargs = {})
#   %mul_16 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_32, %add_9), kwargs = {})
#   %add_10 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_16, %select_33), kwargs = {})
#   %mul_17 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_36, %add_10), kwargs = {})
#   %add_11 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %select_37), kwargs = {})
#   %mul_18 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_40, %add_11), kwargs = {})
#   %add_12 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_18, %select_41), kwargs = {})
triton_poi_fused_add_mul_zeros_7 = async_compile.triton('triton_poi_fused_add_mul_zeros_7', '''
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
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: '*fp32', 7: '*fp32', 8: '*fp32', 9: '*fp32', 10: '*fp32', 11: '*fp32', 12: '*fp32', 13: '*fp32', 14: '*fp32', 15: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_mul_zeros_7', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 24, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.190595072},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_zeros_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, out_ptr4, out_ptr5, out_ptr6, out_ptr7, out_ptr8, out_ptr9, out_ptr10, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2097152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex % 65536
    x1 = (xindex // 16) % 4096
    x2 = (xindex // 65536)
    x0 = xindex % 16
    x4 = (xindex // 16)
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (x3), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr3 + (x0 + (176*x4)), None)
    tmp17 = tl.load(in_ptr1 + (4096 + x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr3 + (16 + x0 + (176*x4)), None)
    tmp28 = tl.load(in_ptr1 + (8192 + x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp37 = tl.load(in_ptr3 + (32 + x0 + (176*x4)), None)
    tmp39 = tl.load(in_ptr1 + (12288 + x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp48 = tl.load(in_ptr3 + (48 + x0 + (176*x4)), None)
    tmp50 = tl.load(in_ptr1 + (16384 + x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp59 = tl.load(in_ptr3 + (64 + x0 + (176*x4)), None)
    tmp61 = tl.load(in_ptr1 + (20480 + x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp70 = tl.load(in_ptr3 + (80 + x0 + (176*x4)), None)
    tmp72 = tl.load(in_ptr1 + (24576 + x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp81 = tl.load(in_ptr3 + (96 + x0 + (176*x4)), None)
    tmp83 = tl.load(in_ptr1 + (28672 + x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp92 = tl.load(in_ptr3 + (112 + x0 + (176*x4)), None)
    tmp94 = tl.load(in_ptr1 + (32768 + x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp103 = tl.load(in_ptr3 + (128 + x0 + (176*x4)), None)
    tmp105 = tl.load(in_ptr1 + (36864 + x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp114 = tl.load(in_ptr3 + (144 + x0 + (176*x4)), None)
    tmp116 = tl.load(in_ptr1 + (40960 + x1 + (45056*x2)), None, eviction_policy='evict_last')
    tmp125 = tl.load(in_ptr3 + (160 + x0 + (176*x4)), None)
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
    tmp16 = tmp14 + tmp15
    tmp18 = tmp17 + tmp4
    tmp19 = tmp18 > tmp6
    tmp20 = tl_math.exp(tmp18)
    tmp21 = libdevice.log1p(tmp20)
    tmp22 = tl.where(tmp19, tmp18, tmp21)
    tmp23 = tmp2 * tmp22
    tmp24 = tl_math.exp(tmp23)
    tmp25 = tmp24 * tmp16
    tmp27 = tmp25 + tmp26
    tmp29 = tmp28 + tmp4
    tmp30 = tmp29 > tmp6
    tmp31 = tl_math.exp(tmp29)
    tmp32 = libdevice.log1p(tmp31)
    tmp33 = tl.where(tmp30, tmp29, tmp32)
    tmp34 = tmp2 * tmp33
    tmp35 = tl_math.exp(tmp34)
    tmp36 = tmp35 * tmp27
    tmp38 = tmp36 + tmp37
    tmp40 = tmp39 + tmp4
    tmp41 = tmp40 > tmp6
    tmp42 = tl_math.exp(tmp40)
    tmp43 = libdevice.log1p(tmp42)
    tmp44 = tl.where(tmp41, tmp40, tmp43)
    tmp45 = tmp2 * tmp44
    tmp46 = tl_math.exp(tmp45)
    tmp47 = tmp46 * tmp38
    tmp49 = tmp47 + tmp48
    tmp51 = tmp50 + tmp4
    tmp52 = tmp51 > tmp6
    tmp53 = tl_math.exp(tmp51)
    tmp54 = libdevice.log1p(tmp53)
    tmp55 = tl.where(tmp52, tmp51, tmp54)
    tmp56 = tmp2 * tmp55
    tmp57 = tl_math.exp(tmp56)
    tmp58 = tmp57 * tmp49
    tmp60 = tmp58 + tmp59
    tmp62 = tmp61 + tmp4
    tmp63 = tmp62 > tmp6
    tmp64 = tl_math.exp(tmp62)
    tmp65 = libdevice.log1p(tmp64)
    tmp66 = tl.where(tmp63, tmp62, tmp65)
    tmp67 = tmp2 * tmp66
    tmp68 = tl_math.exp(tmp67)
    tmp69 = tmp68 * tmp60
    tmp71 = tmp69 + tmp70
    tmp73 = tmp72 + tmp4
    tmp74 = tmp73 > tmp6
    tmp75 = tl_math.exp(tmp73)
    tmp76 = libdevice.log1p(tmp75)
    tmp77 = tl.where(tmp74, tmp73, tmp76)
    tmp78 = tmp2 * tmp77
    tmp79 = tl_math.exp(tmp78)
    tmp80 = tmp79 * tmp71
    tmp82 = tmp80 + tmp81
    tmp84 = tmp83 + tmp4
    tmp85 = tmp84 > tmp6
    tmp86 = tl_math.exp(tmp84)
    tmp87 = libdevice.log1p(tmp86)
    tmp88 = tl.where(tmp85, tmp84, tmp87)
    tmp89 = tmp2 * tmp88
    tmp90 = tl_math.exp(tmp89)
    tmp91 = tmp90 * tmp82
    tmp93 = tmp91 + tmp92
    tmp95 = tmp94 + tmp4
    tmp96 = tmp95 > tmp6
    tmp97 = tl_math.exp(tmp95)
    tmp98 = libdevice.log1p(tmp97)
    tmp99 = tl.where(tmp96, tmp95, tmp98)
    tmp100 = tmp2 * tmp99
    tmp101 = tl_math.exp(tmp100)
    tmp102 = tmp101 * tmp93
    tmp104 = tmp102 + tmp103
    tmp106 = tmp105 + tmp4
    tmp107 = tmp106 > tmp6
    tmp108 = tl_math.exp(tmp106)
    tmp109 = libdevice.log1p(tmp108)
    tmp110 = tl.where(tmp107, tmp106, tmp109)
    tmp111 = tmp2 * tmp110
    tmp112 = tl_math.exp(tmp111)
    tmp113 = tmp112 * tmp104
    tmp115 = tmp113 + tmp114
    tmp117 = tmp116 + tmp4
    tmp118 = tmp117 > tmp6
    tmp119 = tl_math.exp(tmp117)
    tmp120 = libdevice.log1p(tmp119)
    tmp121 = tl.where(tmp118, tmp117, tmp120)
    tmp122 = tmp2 * tmp121
    tmp123 = tl_math.exp(tmp122)
    tmp124 = tmp123 * tmp115
    tmp126 = tmp124 + tmp125
    tl.store(out_ptr0 + (x5), tmp16, None)
    tl.store(out_ptr1 + (x5), tmp27, None)
    tl.store(out_ptr2 + (x5), tmp38, None)
    tl.store(out_ptr3 + (x5), tmp49, None)
    tl.store(out_ptr4 + (x5), tmp60, None)
    tl.store(out_ptr5 + (x5), tmp71, None)
    tl.store(out_ptr6 + (x5), tmp82, None)
    tl.store(out_ptr7 + (x5), tmp93, None)
    tl.store(out_ptr8 + (x5), tmp104, None)
    tl.store(out_ptr9 + (x5), tmp115, None)
    tl.store(out_ptr10 + (x5), tmp126, None)


def get_args():
    arg_0 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((352, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 4096, 11, 16), (720896, 176, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_6 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_7 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_8 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_9 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_10 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_11 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_12 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_13 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    arg_14 = rand_strided((32, 4096, 16), (65536, 16, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, arg_8, arg_9, arg_10, arg_11, arg_12, arg_13, arg_14,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_mul_zeros_7.run(*args, 2097152, grid=grid(2097152), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_add_mul_zeros_7.benchmark_all_configs(*args, 2097152, grid=grid(2097152))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.190595072
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/e3/ce33qhg2q7ngdzqffb7235eogup5lyd2crvue46lavzcvq6wm72l.py
# Topologically Sorted Source Nodes: [ssm_state, mul_7, ssm_state_1, scan_output], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
# Source node to ATen node mapping:
#   mul_7 => mul_8
#   scan_output => bmm
#   ssm_state => full_default
#   ssm_state_1 => add_2
# Graph fragment:
#   %full_default : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([32, 4096, 16], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %mul_8 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select, %full_default), kwargs = {})
#   %add_2 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %select_1), kwargs = {})
#   %bmm : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand, %expand_1), kwargs = {})
triton_tem_fused_add_bmm_mul_zeros_8 = async_compile.triton('triton_tem_fused_add_bmm_mul_zeros_8', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_add_bmm_mul_zeros_8', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_add_bmm_mul_zeros_8(arg_A, arg_B, out_ptr0):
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

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_add_bmm_mul_zeros_8.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_add_bmm_mul_zeros_8.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta3 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 128, 'BLOCK_N': 16, 'BLOCK_K': 16}


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/yj/cyjinn5frfvmjkywwstp3htpawiuh6ow5cc53awuyxlreefdmgwk.py
# Topologically Sorted Source Nodes: [scan_output_1], Original ATen: [aten.bmm]
# Source node to ATen node mapping:
#   scan_output_1 => bmm_1
# Graph fragment:
#   %bmm_1 : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_2, %expand_3), kwargs = {})
triton_tem_fused_bmm_9 = async_compile.triton('triton_tem_fused_bmm_9', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_bmm_9', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_bmm_9(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 304

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_bmm_9.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_bmm_9.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/6e/c6exhqusxw7inm3c6hldkel3zl4pyiiofywd3nkwhqxf4ix7sphl.py
# Topologically Sorted Source Nodes: [scan_output_2], Original ATen: [aten.bmm]
# Source node to ATen node mapping:
#   scan_output_2 => bmm_2
# Graph fragment:
#   %bmm_2 : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_4, %expand_5), kwargs = {})
triton_tem_fused_bmm_10 = async_compile.triton('triton_tem_fused_bmm_10', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_bmm_10', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_bmm_10(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 464

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_bmm_10.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_bmm_10.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/zc/czc62v7dzo5utm5ycny46w3wa6upoa5znfszn7fppthzjpwubf2u.py
# Topologically Sorted Source Nodes: [scan_output_3], Original ATen: [aten.bmm]
# Source node to ATen node mapping:
#   scan_output_3 => bmm_3
# Graph fragment:
#   %bmm_3 : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_6, %expand_7), kwargs = {})
triton_tem_fused_bmm_11 = async_compile.triton('triton_tem_fused_bmm_11', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_bmm_11', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_bmm_11(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 624

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_bmm_11.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_bmm_11.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/tt/cttkzidhufgnbv4cfmkci52jjl3r7m7lsalcle5ae4knnsavvygw.py
# Topologically Sorted Source Nodes: [scan_output_4], Original ATen: [aten.bmm]
# Source node to ATen node mapping:
#   scan_output_4 => bmm_4
# Graph fragment:
#   %bmm_4 : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_8, %expand_9), kwargs = {})
triton_tem_fused_bmm_12 = async_compile.triton('triton_tem_fused_bmm_12', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_bmm_12', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_bmm_12(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 784

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_bmm_12.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_bmm_12.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/u6/cu67gnq4z4uatsosjrcsdmj3mkdzrfjhxyijqkuw6rohz2kqk2by.py
# Topologically Sorted Source Nodes: [scan_output_5], Original ATen: [aten.bmm]
# Source node to ATen node mapping:
#   scan_output_5 => bmm_5
# Graph fragment:
#   %bmm_5 : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_10, %expand_11), kwargs = {})
triton_tem_fused_bmm_13 = async_compile.triton('triton_tem_fused_bmm_13', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_bmm_13', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_bmm_13(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 944

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_bmm_13.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_bmm_13.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/xu/cxuwdv7wyyq4hdweigsauvafi2kfe7w4rvw57gwjkolzd5mltj3j.py
# Topologically Sorted Source Nodes: [scan_output_6], Original ATen: [aten.bmm]
# Source node to ATen node mapping:
#   scan_output_6 => bmm_6
# Graph fragment:
#   %bmm_6 : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_12, %expand_13), kwargs = {})
triton_tem_fused_bmm_14 = async_compile.triton('triton_tem_fused_bmm_14', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_bmm_14', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_bmm_14(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 1104

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_bmm_14.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_bmm_14.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/3r/c3racvniwa3h5cudim7diolzk6wsdslz6qximybqwxaqgqtl7v3r.py
# Topologically Sorted Source Nodes: [scan_output_7], Original ATen: [aten.bmm]
# Source node to ATen node mapping:
#   scan_output_7 => bmm_7
# Graph fragment:
#   %bmm_7 : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_14, %expand_15), kwargs = {})
triton_tem_fused_bmm_15 = async_compile.triton('triton_tem_fused_bmm_15', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_bmm_15', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_bmm_15(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 1264

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_bmm_15.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_bmm_15.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/w3/cw3xrqngegnjkuqaeilayejj5uh5joct44ujzqobrqvazg7xo7og.py
# Topologically Sorted Source Nodes: [scan_output_8], Original ATen: [aten.bmm]
# Source node to ATen node mapping:
#   scan_output_8 => bmm_8
# Graph fragment:
#   %bmm_8 : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_16, %expand_17), kwargs = {})
triton_tem_fused_bmm_16 = async_compile.triton('triton_tem_fused_bmm_16', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_bmm_16', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_bmm_16(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 1424

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_bmm_16.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_bmm_16.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/2d/c2d4oraothqsl5poxcgpweasxgs63mm4r7zjog45gpe6ijtmz7bs.py
# Topologically Sorted Source Nodes: [scan_output_9], Original ATen: [aten.bmm]
# Source node to ATen node mapping:
#   scan_output_9 => bmm_9
# Graph fragment:
#   %bmm_9 : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_18, %expand_19), kwargs = {})
triton_tem_fused_bmm_17 = async_compile.triton('triton_tem_fused_bmm_17', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_bmm_17', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_bmm_17(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 1584

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_bmm_17.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_bmm_17.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/mi/cmikrhrwwuy6fn4azzpsn437hl7vbaycjarzt6yxgjowcunlsgrr.py
# Topologically Sorted Source Nodes: [mul_17, ssm_state_11, scan_output_10], Original ATen: [aten.mul, aten.add, aten.bmm]
# Source node to ATen node mapping:
#   mul_17 => mul_18
#   scan_output_10 => bmm_10
#   ssm_state_11 => add_12
# Graph fragment:
#   %mul_18 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_40, %add_11), kwargs = {})
#   %add_12 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_18, %select_41), kwargs = {})
#   %bmm_10 : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_20, %expand_21), kwargs = {})
triton_tem_fused_add_bmm_mul_18 = async_compile.triton('triton_tem_fused_add_bmm_mul_18', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_add_bmm_mul_18', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008914944},
)
@triton.jit
def triton_tem_fused_add_bmm_mul_18(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B + 1744

    M = 4096
    N = 1
    K = 16

    stride_aq = 65536
    stride_am = 16
    stride_ak = 1

    stride_bq = 1760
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
    arg_1 = rand_strided((352, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_add_bmm_mul_18.run(*args, grid=(32, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_add_bmm_mul_18.benchmark_all_configs(*args, grid=(32, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008914944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/o6/co6c5wortbukybajj7dcavltsn35zhu5ffc6lmagt4but76d7dxv.py
# Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
# Source node to ATen node mapping:
#   scan_output_11 => cat
# Graph fragment:
#   %cat : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24, %unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29], -1), kwargs = {})
triton_poi_fused_stack_19 = async_compile.triton('triton_poi_fused_stack_19', '''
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
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_stack_19', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.001048576},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_stack_19(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tl.store(out_ptr0 + (11*x0), tmp0, None)


def get_args():
    arg_0 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 4096, 1), (45056, 11, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_stack_19.run(*args, 131072, grid=grid(131072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_stack_19.benchmark_all_configs(*args, 131072, grid=grid(131072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.001048576
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/56/c56cxoctgk42pvclqhgqvbru5f6lp5hr6mzai3i3nvsof2wkdwzn.py
# Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
# Source node to ATen node mapping:
#   scan_output_11 => cat
# Graph fragment:
#   %cat : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_19, %unsqueeze_20, %unsqueeze_21, %unsqueeze_22, %unsqueeze_23, %unsqueeze_24, %unsqueeze_25, %unsqueeze_26, %unsqueeze_27, %unsqueeze_28, %unsqueeze_29], -1), kwargs = {})
triton_poi_fused_stack_20 = async_compile.triton('triton_poi_fused_stack_20', '''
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
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_stack_20', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.001048576},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_stack_20(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tl.store(out_ptr0 + (11*x0), tmp0, None)


def get_args():
    arg_0 = rand_strided((32, 4096, 1), (4096, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 4096, 1), (45056, 11, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_stack_20.run(*args, 131072, grid=grid(131072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_stack_20.benchmark_all_configs(*args, 131072, grid=grid(131072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.001048576
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/jv/cjv3bc5r2doe5xixuf6p2jtmv2b4tsbxm3wrcg63mbksnxf43ng7.py
# Topologically Sorted Source Nodes: [contextualized_states], Original ATen: [aten.clone]
# Source node to ATen node mapping:
#   contextualized_states => clone_1
# Graph fragment:
#   %clone_1 : [num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_6,), kwargs = {memory_format: torch.contiguous_format})
triton_poi_fused_clone_21 = async_compile.triton('triton_poi_fused_clone_21', '''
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
    size_hints=[512, 4096], tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*i64', 4: '*fp32', 5: '*fp32', 6: '*fp32', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_clone_21', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.023104256},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 352
    xnumel = 4096
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[None, :]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK, YBLOCK], True, tl.int1)
    x2 = xindex
    y0 = yindex % 11
    y1 = (yindex // 11)
    y3 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + (11*x2) + (45056*y1)), ymask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (y0 + (14*x2) + (57344*y1)), ymask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x2), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (y3), ymask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x2), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (4096 + x2 + (8192*y3)), ymask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tl.sigmoid(tmp3)
    tmp5 = tmp3 * tmp4
    tmp7 = tmp6.to(tl.float32)
    tmp8 = tmp5 * tmp7
    tmp10 = tmp8 * tmp9
    tmp11 = tmp0 + tmp10
    tmp13 = tl.sigmoid(tmp12)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp11 * tmp14
    tl.store(out_ptr0 + (x2 + (4096*y3)), tmp15, ymask)


def get_args():
    arg_0 = rand_strided((32, 4096, 11), (45056, 11, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 4096, 14), (57344, 14, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 11), (11, 1), device='cuda:0', dtype=torch.int64)
    arg_4 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((352, 8192), (8192, 1), device='cuda:0', dtype=torch.float32)
    arg_6 = rand_strided((32, 11, 4096), (45056, 4096, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_clone_21.run(*args, 352, 4096, grid=grid(352, 4096), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_clone_21.benchmark_all_configs(*args, 352, 4096, grid=grid(352, 4096))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.023104256
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/33/c33taz6665iqcxy5mxfrkdrupofnndjz4jqdq4ll2ymjz6ky5apr.py
# Topologically Sorted Source Nodes: [contextualized_states], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   contextualized_states => mm_3
# Graph fragment:
#   %mm_3 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_39, %permute_7), kwargs = {})
triton_tem_fused_mm_22 = async_compile.triton('triton_tem_fused_mm_22', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_22', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.042205184},
)
@triton.jit
def triton_tem_fused_mm_22(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 32
    A = arg_A
    B = arg_B

    M = 352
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
    arg_0 = rand_strided((32, 11, 4096), (45056, 4096, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_22.run(*args, grid=(96, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_22.benchmark_all_configs(*args, grid=(96, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.042205184
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/v5/cv5xp33n46sudnoulxbpszkh26oji3bvefkce7hnehvllrv7waxh.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_7, pow_2, variance_1, add_14, rsqrt_1, hidden_states_9, hidden_states_10], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_14 => add_15
#   hidden_states_10 => mul_23
#   hidden_states_7 => add_14
#   hidden_states_9 => mul_22
#   inputs_embeds => embedding
#   pow_2 => pow_2
#   rsqrt_1 => rsqrt_1
#   variance_1 => mean_1
# Graph fragment:
#   %embedding : [num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %add_14 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_40), kwargs = {})
#   %pow_2 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_14, 2), kwargs = {})
#   %mean_1 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_2, [-1], True), kwargs = {})
#   %add_15 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_1, 1e-05), kwargs = {})
#   %rsqrt_1 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_15,), kwargs = {})
#   %mul_22 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_14, %rsqrt_1), kwargs = {})
#   %mul_23 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg13_1, %mul_22), kwargs = {})
triton_red_fused_add_embedding_mean_mul_pow_rsqrt_23 = async_compile.triton('triton_red_fused_add_embedding_mean_mul_pow_rsqrt_23', '''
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
    size_hints=[512, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_embedding_mean_mul_pow_rsqrt_23', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00866176}
)
@triton.jit
def triton_red_fused_add_embedding_mean_mul_pow_rsqrt_23(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 352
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
    arg_0 = rand_strided((32, 11), (11, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_23.run(*args, 352, 2048, grid=grid(352), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_embedding_mean_mul_pow_rsqrt_23.benchmark_all_configs(*args, 352, 2048, grid=grid(352))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00866176
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/4i/c4ifk2oxwecmr5gdi6kv672eccp6wgktjpq6ain6ishxtpxagw4o.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_7, hidden_states_15, pow_3, variance_2, add_28, rsqrt_2, hidden_states_17, hidden_states_18], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_28 => add_30
#   hidden_states_15 => add_29
#   hidden_states_17 => mul_44
#   hidden_states_18 => mul_45
#   hidden_states_7 => add_14
#   inputs_embeds => embedding
#   pow_3 => pow_3
#   rsqrt_2 => rsqrt_2
#   variance_2 => mean_2
# Graph fragment:
#   %embedding : [num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %add_14 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_40), kwargs = {})
#   %add_29 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %view_81), kwargs = {})
#   %pow_3 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_29, 2), kwargs = {})
#   %mean_2 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_3, [-1], True), kwargs = {})
#   %add_30 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_2, 1e-05), kwargs = {})
#   %rsqrt_2 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_30,), kwargs = {})
#   %mul_44 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, %rsqrt_2), kwargs = {})
#   %mul_45 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg23_1, %mul_44), kwargs = {})
triton_red_fused_add_embedding_mean_mul_pow_rsqrt_24 = async_compile.triton('triton_red_fused_add_embedding_mean_mul_pow_rsqrt_24', '''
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
    size_hints=[512, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_embedding_mean_mul_pow_rsqrt_24', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.011545344}
)
@triton.jit
def triton_red_fused_add_embedding_mean_mul_pow_rsqrt_24(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 352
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
    arg_0 = rand_strided((32, 11), (11, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_24.run(*args, 352, 2048, grid=grid(352), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_embedding_mean_mul_pow_rsqrt_24.benchmark_all_configs(*args, 352, 2048, grid=grid(352))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.011545344
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/yx/cyxvdzxiwhldie2fqo3eh2lsv5kpejuhaicb2xhm7aafsche7vno.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_7, hidden_states_15, hidden_states_23, pow_4, variance_3, add_42, rsqrt_3, hidden_states_25, hidden_states_26], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_42 => add_45
#   hidden_states_15 => add_29
#   hidden_states_23 => add_44
#   hidden_states_25 => mul_66
#   hidden_states_26 => mul_67
#   hidden_states_7 => add_14
#   inputs_embeds => embedding
#   pow_4 => pow_4
#   rsqrt_3 => rsqrt_3
#   variance_3 => mean_3
# Graph fragment:
#   %embedding : [num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %add_14 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_40), kwargs = {})
#   %add_29 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %view_81), kwargs = {})
#   %add_44 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_29, %view_122), kwargs = {})
#   %pow_4 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_44, 2), kwargs = {})
#   %mean_3 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_4, [-1], True), kwargs = {})
#   %add_45 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_3, 1e-05), kwargs = {})
#   %rsqrt_3 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_45,), kwargs = {})
#   %mul_66 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_44, %rsqrt_3), kwargs = {})
#   %mul_67 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg33_1, %mul_66), kwargs = {})
triton_red_fused_add_embedding_mean_mul_pow_rsqrt_25 = async_compile.triton('triton_red_fused_add_embedding_mean_mul_pow_rsqrt_25', '''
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
    size_hints=[512, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*i64', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: '*fp32', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_embedding_mean_mul_pow_rsqrt_25', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.017312512}
)
@triton.jit
def triton_red_fused_add_embedding_mean_mul_pow_rsqrt_25(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 352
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
        tmp7 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp9 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp11 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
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
    arg_0 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 11), (11, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_6 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_25.run(*args, 352, 2048, grid=grid(352), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_embedding_mean_mul_pow_rsqrt_25.benchmark_all_configs(*args, 352, 2048, grid=grid(352))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.017312512
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/fi/cfipbxm2hdb7wlf6z7u7lpildy2einnfccla3sitd7pm5c6d4jvt.py
# Topologically Sorted Source Nodes: [hidden_states_31, pow_5, variance_4, add_56, rsqrt_4, hidden_states_33, hidden_states_34], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_56 => add_60
#   hidden_states_31 => add_59
#   hidden_states_33 => mul_88
#   hidden_states_34 => mul_89
#   pow_5 => pow_5
#   rsqrt_4 => rsqrt_4
#   variance_4 => mean_4
# Graph fragment:
#   %add_59 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_44, %view_163), kwargs = {})
#   %pow_5 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_59, 2), kwargs = {})
#   %mean_4 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_5, [-1], True), kwargs = {})
#   %add_60 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_4, 1e-05), kwargs = {})
#   %rsqrt_4 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_60,), kwargs = {})
#   %mul_88 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_59, %rsqrt_4), kwargs = {})
#   %mul_89 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg43_1, %mul_88), kwargs = {})
triton_red_fused_add_mean_mul_pow_rsqrt_26 = async_compile.triton('triton_red_fused_add_mean_mul_pow_rsqrt_26', '''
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
    size_hints=[512, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mean_mul_pow_rsqrt_26', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008658944}
)
@triton.jit
def triton_red_fused_add_mean_mul_pow_rsqrt_26(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 352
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
    arg_0 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(*args, 352, 2048, grid=grid(352), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_mean_mul_pow_rsqrt_26.benchmark_all_configs(*args, 352, 2048, grid=grid(352))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008658944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/23/c23zbpqhk27yl6z433zrfwhtg73aaco2shkftrgwgwbvpjtbh2ad.py
# Topologically Sorted Source Nodes: [hidden_states_31, hidden_states_39, pow_6, variance_5, add_70, rsqrt_5, hidden_states_41, hidden_states_42], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_70 => add_75
#   hidden_states_31 => add_59
#   hidden_states_39 => add_74
#   hidden_states_41 => mul_110
#   hidden_states_42 => mul_111
#   pow_6 => pow_6
#   rsqrt_5 => rsqrt_5
#   variance_5 => mean_5
# Graph fragment:
#   %add_59 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_44, %view_163), kwargs = {})
#   %add_74 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_59, %view_204), kwargs = {})
#   %pow_6 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_74, 2), kwargs = {})
#   %mean_5 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_6, [-1], True), kwargs = {})
#   %add_75 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_5, 1e-05), kwargs = {})
#   %rsqrt_5 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_75,), kwargs = {})
#   %mul_110 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_74, %rsqrt_5), kwargs = {})
#   %mul_111 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg53_1, %mul_110), kwargs = {})
triton_red_fused_add_mean_mul_pow_rsqrt_27 = async_compile.triton('triton_red_fused_add_mean_mul_pow_rsqrt_27', '''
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
    size_hints=[512, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mean_mul_pow_rsqrt_27', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.011542528}
)
@triton.jit
def triton_red_fused_add_mean_mul_pow_rsqrt_27(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 352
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
    arg_0 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(*args, 352, 2048, grid=grid(352), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_mean_mul_pow_rsqrt_27.benchmark_all_configs(*args, 352, 2048, grid=grid(352))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.011542528
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/th/cthjmykfgm42ki54fcdxduochmqctxpprhoarcgushyzodoy6om7.py
# Topologically Sorted Source Nodes: [hidden_states_31, hidden_states_39, hidden_states_47, pow_7, variance_6, add_84, rsqrt_6, hidden_states_49, hidden_states_50], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_84 => add_90
#   hidden_states_31 => add_59
#   hidden_states_39 => add_74
#   hidden_states_47 => add_89
#   hidden_states_49 => mul_132
#   hidden_states_50 => mul_133
#   pow_7 => pow_7
#   rsqrt_6 => rsqrt_6
#   variance_6 => mean_6
# Graph fragment:
#   %add_59 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_44, %view_163), kwargs = {})
#   %add_74 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_59, %view_204), kwargs = {})
#   %add_89 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_74, %view_245), kwargs = {})
#   %pow_7 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_89, 2), kwargs = {})
#   %mean_6 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_7, [-1], True), kwargs = {})
#   %add_90 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_6, 1e-05), kwargs = {})
#   %rsqrt_6 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_90,), kwargs = {})
#   %mul_132 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_89, %rsqrt_6), kwargs = {})
#   %mul_133 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg63_1, %mul_132), kwargs = {})
triton_red_fused_add_mean_mul_pow_rsqrt_28 = async_compile.triton('triton_red_fused_add_mean_mul_pow_rsqrt_28', '''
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
    size_hints=[512, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mean_mul_pow_rsqrt_28', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 9, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.014426112}
)
@triton.jit
def triton_red_fused_add_mean_mul_pow_rsqrt_28(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 352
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
    arg_0 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(*args, 352, 2048, grid=grid(352), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_mean_mul_pow_rsqrt_28.benchmark_all_configs(*args, 352, 2048, grid=grid(352))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.014426112
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/bm/cbm4hbjx4rx5r2r3a3rieb4rkj7wwbaambyu4hdm3cfmwmvn6i6l.py
# Topologically Sorted Source Nodes: [hidden_states_31, hidden_states_39, hidden_states_47, hidden_states_55, pow_8, variance_7, add_98, rsqrt_7, hidden_states_57, hidden_states_58], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_98 => add_105
#   hidden_states_31 => add_59
#   hidden_states_39 => add_74
#   hidden_states_47 => add_89
#   hidden_states_55 => add_104
#   hidden_states_57 => mul_154
#   hidden_states_58 => mul_155
#   pow_8 => pow_8
#   rsqrt_7 => rsqrt_7
#   variance_7 => mean_7
# Graph fragment:
#   %add_59 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_44, %view_163), kwargs = {})
#   %add_74 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_59, %view_204), kwargs = {})
#   %add_89 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_74, %view_245), kwargs = {})
#   %add_104 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_89, %view_286), kwargs = {})
#   %pow_8 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_104, 2), kwargs = {})
#   %mean_7 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_8, [-1], True), kwargs = {})
#   %add_105 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_7, 1e-05), kwargs = {})
#   %rsqrt_7 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_105,), kwargs = {})
#   %mul_154 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_104, %rsqrt_7), kwargs = {})
#   %mul_155 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg73_1, %mul_154), kwargs = {})
triton_red_fused_add_mean_mul_pow_rsqrt_29 = async_compile.triton('triton_red_fused_add_mean_mul_pow_rsqrt_29', '''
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
    size_hints=[512, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: '*fp32', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mean_mul_pow_rsqrt_29', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.02019328}
)
@triton.jit
def triton_red_fused_add_mean_mul_pow_rsqrt_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 352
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
    arg_0 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_6 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(*args, 352, 2048, grid=grid(352), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_mean_mul_pow_rsqrt_29.benchmark_all_configs(*args, 352, 2048, grid=grid(352))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.02019328
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/oa/coazwm2zbfug5iwkl4rffu3fc2q4y57iyww3caimbafc2saz64l4.py
# Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_167, hidden_states_175, hidden_states_183, pow_24, variance_23, add_322, rsqrt_23, hidden_states_185, hidden_states_186], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_322 => add_345
#   hidden_states_159 => add_299
#   hidden_states_167 => add_314
#   hidden_states_175 => add_329
#   hidden_states_183 => add_344
#   hidden_states_185 => mul_506
#   hidden_states_186 => mul_507
#   pow_24 => pow_24
#   rsqrt_23 => rsqrt_23
#   variance_23 => mean_23
# Graph fragment:
#   %add_299 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_284, %view_819), kwargs = {})
#   %add_314 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_299, %view_860), kwargs = {})
#   %add_329 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_314, %view_901), kwargs = {})
#   %add_344 : [num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_329, %view_942), kwargs = {})
#   %pow_24 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_344, 2), kwargs = {})
#   %mean_23 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_24, [-1], True), kwargs = {})
#   %add_345 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_23, 1e-05), kwargs = {})
#   %rsqrt_23 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_345,), kwargs = {})
#   %mul_506 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_344, %rsqrt_23), kwargs = {})
#   %mul_507 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg233_1, %mul_506), kwargs = {})
triton_red_fused_add_mean_mul_pow_rsqrt_30 = async_compile.triton('triton_red_fused_add_mean_mul_pow_rsqrt_30', '''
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
    size_hints=[512, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32', 3: '*fp32', 4: '*fp32', 5: '*fp32', 6: '*fp32', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_mean_mul_pow_rsqrt_30', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.02019328}
)
@triton.jit
def triton_red_fused_add_mean_mul_pow_rsqrt_30(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 352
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
        tmp3 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp5 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
        tmp7 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0)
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
    arg_0 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_4 = rand_strided((352, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float32)
    arg_6 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_mean_mul_pow_rsqrt_30.run(*args, 352, 2048, grid=grid(352), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_mean_mul_pow_rsqrt_30.benchmark_all_configs(*args, 352, 2048, grid=grid(352))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.02019328
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2tfx99k9/uf/cufvgfxnoyoafnzyhgn2vvaw3ypkjhladsng2qosl5audiawbx7f.py
# Topologically Sorted Source Nodes: [linear_192], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   linear_192 => mm_192
# Graph fragment:
#   %mm_192 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_1968, %permute_384), kwargs = {})
triton_tem_fused_mm_31 = async_compile.triton('triton_tem_fused_mm_31', '''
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_31', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.485571584},
)
@triton.jit
def triton_tem_fused_mm_31(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 32
    A = arg_A
    B = arg_B

    M = 352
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
    arg_0 = rand_strided((32, 11, 2048), (22528, 2048, 1), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((352, 50280), (50280, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_31.run(*args, grid=(1179, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_31.benchmark_all_configs(*args, grid=(1179, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.485571584
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1 = args
    args.clear()
    assert_size_stride(arg0_1, (32, 11), (11, 1))
    assert_size_stride(arg1_1, (50280, 2048), (2048, 1))
    assert_size_stride(arg2_1, (2048, ), (1, ))
    assert_size_stride(arg3_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg4_1, (32, 11), (11, 1))
    assert_size_stride(arg5_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg6_1, (4096, ), (1, ))
    assert_size_stride(arg7_1, (160, 4096), (4096, 1))
    assert_size_stride(arg8_1, (4096, 128), (128, 1))
    assert_size_stride(arg9_1, (4096, ), (1, ))
    assert_size_stride(arg10_1, (4096, 16), (16, 1))
    assert_size_stride(arg11_1, (4096, ), (1, ))
    assert_size_stride(arg12_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg13_1, (2048, ), (1, ))
    assert_size_stride(arg14_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg15_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg16_1, (4096, ), (1, ))
    assert_size_stride(arg17_1, (160, 4096), (4096, 1))
    assert_size_stride(arg18_1, (4096, 128), (128, 1))
    assert_size_stride(arg19_1, (4096, ), (1, ))
    assert_size_stride(arg20_1, (4096, 16), (16, 1))
    assert_size_stride(arg21_1, (4096, ), (1, ))
    assert_size_stride(arg22_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg23_1, (2048, ), (1, ))
    assert_size_stride(arg24_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg25_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg26_1, (4096, ), (1, ))
    assert_size_stride(arg27_1, (160, 4096), (4096, 1))
    assert_size_stride(arg28_1, (4096, 128), (128, 1))
    assert_size_stride(arg29_1, (4096, ), (1, ))
    assert_size_stride(arg30_1, (4096, 16), (16, 1))
    assert_size_stride(arg31_1, (4096, ), (1, ))
    assert_size_stride(arg32_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg33_1, (2048, ), (1, ))
    assert_size_stride(arg34_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg35_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg36_1, (4096, ), (1, ))
    assert_size_stride(arg37_1, (160, 4096), (4096, 1))
    assert_size_stride(arg38_1, (4096, 128), (128, 1))
    assert_size_stride(arg39_1, (4096, ), (1, ))
    assert_size_stride(arg40_1, (4096, 16), (16, 1))
    assert_size_stride(arg41_1, (4096, ), (1, ))
    assert_size_stride(arg42_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg43_1, (2048, ), (1, ))
    assert_size_stride(arg44_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg45_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg46_1, (4096, ), (1, ))
    assert_size_stride(arg47_1, (160, 4096), (4096, 1))
    assert_size_stride(arg48_1, (4096, 128), (128, 1))
    assert_size_stride(arg49_1, (4096, ), (1, ))
    assert_size_stride(arg50_1, (4096, 16), (16, 1))
    assert_size_stride(arg51_1, (4096, ), (1, ))
    assert_size_stride(arg52_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg53_1, (2048, ), (1, ))
    assert_size_stride(arg54_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg55_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg56_1, (4096, ), (1, ))
    assert_size_stride(arg57_1, (160, 4096), (4096, 1))
    assert_size_stride(arg58_1, (4096, 128), (128, 1))
    assert_size_stride(arg59_1, (4096, ), (1, ))
    assert_size_stride(arg60_1, (4096, 16), (16, 1))
    assert_size_stride(arg61_1, (4096, ), (1, ))
    assert_size_stride(arg62_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg63_1, (2048, ), (1, ))
    assert_size_stride(arg64_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg65_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg66_1, (4096, ), (1, ))
    assert_size_stride(arg67_1, (160, 4096), (4096, 1))
    assert_size_stride(arg68_1, (4096, 128), (128, 1))
    assert_size_stride(arg69_1, (4096, ), (1, ))
    assert_size_stride(arg70_1, (4096, 16), (16, 1))
    assert_size_stride(arg71_1, (4096, ), (1, ))
    assert_size_stride(arg72_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg73_1, (2048, ), (1, ))
    assert_size_stride(arg74_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg75_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg76_1, (4096, ), (1, ))
    assert_size_stride(arg77_1, (160, 4096), (4096, 1))
    assert_size_stride(arg78_1, (4096, 128), (128, 1))
    assert_size_stride(arg79_1, (4096, ), (1, ))
    assert_size_stride(arg80_1, (4096, 16), (16, 1))
    assert_size_stride(arg81_1, (4096, ), (1, ))
    assert_size_stride(arg82_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg83_1, (2048, ), (1, ))
    assert_size_stride(arg84_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg85_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg86_1, (4096, ), (1, ))
    assert_size_stride(arg87_1, (160, 4096), (4096, 1))
    assert_size_stride(arg88_1, (4096, 128), (128, 1))
    assert_size_stride(arg89_1, (4096, ), (1, ))
    assert_size_stride(arg90_1, (4096, 16), (16, 1))
    assert_size_stride(arg91_1, (4096, ), (1, ))
    assert_size_stride(arg92_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg93_1, (2048, ), (1, ))
    assert_size_stride(arg94_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg95_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg96_1, (4096, ), (1, ))
    assert_size_stride(arg97_1, (160, 4096), (4096, 1))
    assert_size_stride(arg98_1, (4096, 128), (128, 1))
    assert_size_stride(arg99_1, (4096, ), (1, ))
    assert_size_stride(arg100_1, (4096, 16), (16, 1))
    assert_size_stride(arg101_1, (4096, ), (1, ))
    assert_size_stride(arg102_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg103_1, (2048, ), (1, ))
    assert_size_stride(arg104_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg105_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg106_1, (4096, ), (1, ))
    assert_size_stride(arg107_1, (160, 4096), (4096, 1))
    assert_size_stride(arg108_1, (4096, 128), (128, 1))
    assert_size_stride(arg109_1, (4096, ), (1, ))
    assert_size_stride(arg110_1, (4096, 16), (16, 1))
    assert_size_stride(arg111_1, (4096, ), (1, ))
    assert_size_stride(arg112_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg113_1, (2048, ), (1, ))
    assert_size_stride(arg114_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg115_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg116_1, (4096, ), (1, ))
    assert_size_stride(arg117_1, (160, 4096), (4096, 1))
    assert_size_stride(arg118_1, (4096, 128), (128, 1))
    assert_size_stride(arg119_1, (4096, ), (1, ))
    assert_size_stride(arg120_1, (4096, 16), (16, 1))
    assert_size_stride(arg121_1, (4096, ), (1, ))
    assert_size_stride(arg122_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg123_1, (2048, ), (1, ))
    assert_size_stride(arg124_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg125_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg126_1, (4096, ), (1, ))
    assert_size_stride(arg127_1, (160, 4096), (4096, 1))
    assert_size_stride(arg128_1, (4096, 128), (128, 1))
    assert_size_stride(arg129_1, (4096, ), (1, ))
    assert_size_stride(arg130_1, (4096, 16), (16, 1))
    assert_size_stride(arg131_1, (4096, ), (1, ))
    assert_size_stride(arg132_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg133_1, (2048, ), (1, ))
    assert_size_stride(arg134_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg135_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg136_1, (4096, ), (1, ))
    assert_size_stride(arg137_1, (160, 4096), (4096, 1))
    assert_size_stride(arg138_1, (4096, 128), (128, 1))
    assert_size_stride(arg139_1, (4096, ), (1, ))
    assert_size_stride(arg140_1, (4096, 16), (16, 1))
    assert_size_stride(arg141_1, (4096, ), (1, ))
    assert_size_stride(arg142_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg143_1, (2048, ), (1, ))
    assert_size_stride(arg144_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg145_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg146_1, (4096, ), (1, ))
    assert_size_stride(arg147_1, (160, 4096), (4096, 1))
    assert_size_stride(arg148_1, (4096, 128), (128, 1))
    assert_size_stride(arg149_1, (4096, ), (1, ))
    assert_size_stride(arg150_1, (4096, 16), (16, 1))
    assert_size_stride(arg151_1, (4096, ), (1, ))
    assert_size_stride(arg152_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg153_1, (2048, ), (1, ))
    assert_size_stride(arg154_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg155_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg156_1, (4096, ), (1, ))
    assert_size_stride(arg157_1, (160, 4096), (4096, 1))
    assert_size_stride(arg158_1, (4096, 128), (128, 1))
    assert_size_stride(arg159_1, (4096, ), (1, ))
    assert_size_stride(arg160_1, (4096, 16), (16, 1))
    assert_size_stride(arg161_1, (4096, ), (1, ))
    assert_size_stride(arg162_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg163_1, (2048, ), (1, ))
    assert_size_stride(arg164_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg165_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg166_1, (4096, ), (1, ))
    assert_size_stride(arg167_1, (160, 4096), (4096, 1))
    assert_size_stride(arg168_1, (4096, 128), (128, 1))
    assert_size_stride(arg169_1, (4096, ), (1, ))
    assert_size_stride(arg170_1, (4096, 16), (16, 1))
    assert_size_stride(arg171_1, (4096, ), (1, ))
    assert_size_stride(arg172_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg173_1, (2048, ), (1, ))
    assert_size_stride(arg174_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg175_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg176_1, (4096, ), (1, ))
    assert_size_stride(arg177_1, (160, 4096), (4096, 1))
    assert_size_stride(arg178_1, (4096, 128), (128, 1))
    assert_size_stride(arg179_1, (4096, ), (1, ))
    assert_size_stride(arg180_1, (4096, 16), (16, 1))
    assert_size_stride(arg181_1, (4096, ), (1, ))
    assert_size_stride(arg182_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg183_1, (2048, ), (1, ))
    assert_size_stride(arg184_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg185_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg186_1, (4096, ), (1, ))
    assert_size_stride(arg187_1, (160, 4096), (4096, 1))
    assert_size_stride(arg188_1, (4096, 128), (128, 1))
    assert_size_stride(arg189_1, (4096, ), (1, ))
    assert_size_stride(arg190_1, (4096, 16), (16, 1))
    assert_size_stride(arg191_1, (4096, ), (1, ))
    assert_size_stride(arg192_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg193_1, (2048, ), (1, ))
    assert_size_stride(arg194_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg195_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg196_1, (4096, ), (1, ))
    assert_size_stride(arg197_1, (160, 4096), (4096, 1))
    assert_size_stride(arg198_1, (4096, 128), (128, 1))
    assert_size_stride(arg199_1, (4096, ), (1, ))
    assert_size_stride(arg200_1, (4096, 16), (16, 1))
    assert_size_stride(arg201_1, (4096, ), (1, ))
    assert_size_stride(arg202_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg203_1, (2048, ), (1, ))
    assert_size_stride(arg204_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg205_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg206_1, (4096, ), (1, ))
    assert_size_stride(arg207_1, (160, 4096), (4096, 1))
    assert_size_stride(arg208_1, (4096, 128), (128, 1))
    assert_size_stride(arg209_1, (4096, ), (1, ))
    assert_size_stride(arg210_1, (4096, 16), (16, 1))
    assert_size_stride(arg211_1, (4096, ), (1, ))
    assert_size_stride(arg212_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg213_1, (2048, ), (1, ))
    assert_size_stride(arg214_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg215_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg216_1, (4096, ), (1, ))
    assert_size_stride(arg217_1, (160, 4096), (4096, 1))
    assert_size_stride(arg218_1, (4096, 128), (128, 1))
    assert_size_stride(arg219_1, (4096, ), (1, ))
    assert_size_stride(arg220_1, (4096, 16), (16, 1))
    assert_size_stride(arg221_1, (4096, ), (1, ))
    assert_size_stride(arg222_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg223_1, (2048, ), (1, ))
    assert_size_stride(arg224_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg225_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg226_1, (4096, ), (1, ))
    assert_size_stride(arg227_1, (160, 4096), (4096, 1))
    assert_size_stride(arg228_1, (4096, 128), (128, 1))
    assert_size_stride(arg229_1, (4096, ), (1, ))
    assert_size_stride(arg230_1, (4096, 16), (16, 1))
    assert_size_stride(arg231_1, (4096, ), (1, ))
    assert_size_stride(arg232_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg233_1, (2048, ), (1, ))
    assert_size_stride(arg234_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg235_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg236_1, (4096, ), (1, ))
    assert_size_stride(arg237_1, (160, 4096), (4096, 1))
    assert_size_stride(arg238_1, (4096, 128), (128, 1))
    assert_size_stride(arg239_1, (4096, ), (1, ))
    assert_size_stride(arg240_1, (4096, 16), (16, 1))
    assert_size_stride(arg241_1, (4096, ), (1, ))
    assert_size_stride(arg242_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg243_1, (2048, ), (1, ))
    assert_size_stride(arg244_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg245_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg246_1, (4096, ), (1, ))
    assert_size_stride(arg247_1, (160, 4096), (4096, 1))
    assert_size_stride(arg248_1, (4096, 128), (128, 1))
    assert_size_stride(arg249_1, (4096, ), (1, ))
    assert_size_stride(arg250_1, (4096, 16), (16, 1))
    assert_size_stride(arg251_1, (4096, ), (1, ))
    assert_size_stride(arg252_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg253_1, (2048, ), (1, ))
    assert_size_stride(arg254_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg255_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg256_1, (4096, ), (1, ))
    assert_size_stride(arg257_1, (160, 4096), (4096, 1))
    assert_size_stride(arg258_1, (4096, 128), (128, 1))
    assert_size_stride(arg259_1, (4096, ), (1, ))
    assert_size_stride(arg260_1, (4096, 16), (16, 1))
    assert_size_stride(arg261_1, (4096, ), (1, ))
    assert_size_stride(arg262_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg263_1, (2048, ), (1, ))
    assert_size_stride(arg264_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg265_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg266_1, (4096, ), (1, ))
    assert_size_stride(arg267_1, (160, 4096), (4096, 1))
    assert_size_stride(arg268_1, (4096, 128), (128, 1))
    assert_size_stride(arg269_1, (4096, ), (1, ))
    assert_size_stride(arg270_1, (4096, 16), (16, 1))
    assert_size_stride(arg271_1, (4096, ), (1, ))
    assert_size_stride(arg272_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg273_1, (2048, ), (1, ))
    assert_size_stride(arg274_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg275_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg276_1, (4096, ), (1, ))
    assert_size_stride(arg277_1, (160, 4096), (4096, 1))
    assert_size_stride(arg278_1, (4096, 128), (128, 1))
    assert_size_stride(arg279_1, (4096, ), (1, ))
    assert_size_stride(arg280_1, (4096, 16), (16, 1))
    assert_size_stride(arg281_1, (4096, ), (1, ))
    assert_size_stride(arg282_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg283_1, (2048, ), (1, ))
    assert_size_stride(arg284_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg285_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg286_1, (4096, ), (1, ))
    assert_size_stride(arg287_1, (160, 4096), (4096, 1))
    assert_size_stride(arg288_1, (4096, 128), (128, 1))
    assert_size_stride(arg289_1, (4096, ), (1, ))
    assert_size_stride(arg290_1, (4096, 16), (16, 1))
    assert_size_stride(arg291_1, (4096, ), (1, ))
    assert_size_stride(arg292_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg293_1, (2048, ), (1, ))
    assert_size_stride(arg294_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg295_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg296_1, (4096, ), (1, ))
    assert_size_stride(arg297_1, (160, 4096), (4096, 1))
    assert_size_stride(arg298_1, (4096, 128), (128, 1))
    assert_size_stride(arg299_1, (4096, ), (1, ))
    assert_size_stride(arg300_1, (4096, 16), (16, 1))
    assert_size_stride(arg301_1, (4096, ), (1, ))
    assert_size_stride(arg302_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg303_1, (2048, ), (1, ))
    assert_size_stride(arg304_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg305_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg306_1, (4096, ), (1, ))
    assert_size_stride(arg307_1, (160, 4096), (4096, 1))
    assert_size_stride(arg308_1, (4096, 128), (128, 1))
    assert_size_stride(arg309_1, (4096, ), (1, ))
    assert_size_stride(arg310_1, (4096, 16), (16, 1))
    assert_size_stride(arg311_1, (4096, ), (1, ))
    assert_size_stride(arg312_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg313_1, (2048, ), (1, ))
    assert_size_stride(arg314_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg315_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg316_1, (4096, ), (1, ))
    assert_size_stride(arg317_1, (160, 4096), (4096, 1))
    assert_size_stride(arg318_1, (4096, 128), (128, 1))
    assert_size_stride(arg319_1, (4096, ), (1, ))
    assert_size_stride(arg320_1, (4096, 16), (16, 1))
    assert_size_stride(arg321_1, (4096, ), (1, ))
    assert_size_stride(arg322_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg323_1, (2048, ), (1, ))
    assert_size_stride(arg324_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg325_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg326_1, (4096, ), (1, ))
    assert_size_stride(arg327_1, (160, 4096), (4096, 1))
    assert_size_stride(arg328_1, (4096, 128), (128, 1))
    assert_size_stride(arg329_1, (4096, ), (1, ))
    assert_size_stride(arg330_1, (4096, 16), (16, 1))
    assert_size_stride(arg331_1, (4096, ), (1, ))
    assert_size_stride(arg332_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg333_1, (2048, ), (1, ))
    assert_size_stride(arg334_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg335_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg336_1, (4096, ), (1, ))
    assert_size_stride(arg337_1, (160, 4096), (4096, 1))
    assert_size_stride(arg338_1, (4096, 128), (128, 1))
    assert_size_stride(arg339_1, (4096, ), (1, ))
    assert_size_stride(arg340_1, (4096, 16), (16, 1))
    assert_size_stride(arg341_1, (4096, ), (1, ))
    assert_size_stride(arg342_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg343_1, (2048, ), (1, ))
    assert_size_stride(arg344_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg345_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg346_1, (4096, ), (1, ))
    assert_size_stride(arg347_1, (160, 4096), (4096, 1))
    assert_size_stride(arg348_1, (4096, 128), (128, 1))
    assert_size_stride(arg349_1, (4096, ), (1, ))
    assert_size_stride(arg350_1, (4096, 16), (16, 1))
    assert_size_stride(arg351_1, (4096, ), (1, ))
    assert_size_stride(arg352_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg353_1, (2048, ), (1, ))
    assert_size_stride(arg354_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg355_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg356_1, (4096, ), (1, ))
    assert_size_stride(arg357_1, (160, 4096), (4096, 1))
    assert_size_stride(arg358_1, (4096, 128), (128, 1))
    assert_size_stride(arg359_1, (4096, ), (1, ))
    assert_size_stride(arg360_1, (4096, 16), (16, 1))
    assert_size_stride(arg361_1, (4096, ), (1, ))
    assert_size_stride(arg362_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg363_1, (2048, ), (1, ))
    assert_size_stride(arg364_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg365_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg366_1, (4096, ), (1, ))
    assert_size_stride(arg367_1, (160, 4096), (4096, 1))
    assert_size_stride(arg368_1, (4096, 128), (128, 1))
    assert_size_stride(arg369_1, (4096, ), (1, ))
    assert_size_stride(arg370_1, (4096, 16), (16, 1))
    assert_size_stride(arg371_1, (4096, ), (1, ))
    assert_size_stride(arg372_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg373_1, (2048, ), (1, ))
    assert_size_stride(arg374_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg375_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg376_1, (4096, ), (1, ))
    assert_size_stride(arg377_1, (160, 4096), (4096, 1))
    assert_size_stride(arg378_1, (4096, 128), (128, 1))
    assert_size_stride(arg379_1, (4096, ), (1, ))
    assert_size_stride(arg380_1, (4096, 16), (16, 1))
    assert_size_stride(arg381_1, (4096, ), (1, ))
    assert_size_stride(arg382_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg383_1, (2048, ), (1, ))
    assert_size_stride(arg384_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg385_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg386_1, (4096, ), (1, ))
    assert_size_stride(arg387_1, (160, 4096), (4096, 1))
    assert_size_stride(arg388_1, (4096, 128), (128, 1))
    assert_size_stride(arg389_1, (4096, ), (1, ))
    assert_size_stride(arg390_1, (4096, 16), (16, 1))
    assert_size_stride(arg391_1, (4096, ), (1, ))
    assert_size_stride(arg392_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg393_1, (2048, ), (1, ))
    assert_size_stride(arg394_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg395_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg396_1, (4096, ), (1, ))
    assert_size_stride(arg397_1, (160, 4096), (4096, 1))
    assert_size_stride(arg398_1, (4096, 128), (128, 1))
    assert_size_stride(arg399_1, (4096, ), (1, ))
    assert_size_stride(arg400_1, (4096, 16), (16, 1))
    assert_size_stride(arg401_1, (4096, ), (1, ))
    assert_size_stride(arg402_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg403_1, (2048, ), (1, ))
    assert_size_stride(arg404_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg405_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg406_1, (4096, ), (1, ))
    assert_size_stride(arg407_1, (160, 4096), (4096, 1))
    assert_size_stride(arg408_1, (4096, 128), (128, 1))
    assert_size_stride(arg409_1, (4096, ), (1, ))
    assert_size_stride(arg410_1, (4096, 16), (16, 1))
    assert_size_stride(arg411_1, (4096, ), (1, ))
    assert_size_stride(arg412_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg413_1, (2048, ), (1, ))
    assert_size_stride(arg414_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg415_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg416_1, (4096, ), (1, ))
    assert_size_stride(arg417_1, (160, 4096), (4096, 1))
    assert_size_stride(arg418_1, (4096, 128), (128, 1))
    assert_size_stride(arg419_1, (4096, ), (1, ))
    assert_size_stride(arg420_1, (4096, 16), (16, 1))
    assert_size_stride(arg421_1, (4096, ), (1, ))
    assert_size_stride(arg422_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg423_1, (2048, ), (1, ))
    assert_size_stride(arg424_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg425_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg426_1, (4096, ), (1, ))
    assert_size_stride(arg427_1, (160, 4096), (4096, 1))
    assert_size_stride(arg428_1, (4096, 128), (128, 1))
    assert_size_stride(arg429_1, (4096, ), (1, ))
    assert_size_stride(arg430_1, (4096, 16), (16, 1))
    assert_size_stride(arg431_1, (4096, ), (1, ))
    assert_size_stride(arg432_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg433_1, (2048, ), (1, ))
    assert_size_stride(arg434_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg435_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg436_1, (4096, ), (1, ))
    assert_size_stride(arg437_1, (160, 4096), (4096, 1))
    assert_size_stride(arg438_1, (4096, 128), (128, 1))
    assert_size_stride(arg439_1, (4096, ), (1, ))
    assert_size_stride(arg440_1, (4096, 16), (16, 1))
    assert_size_stride(arg441_1, (4096, ), (1, ))
    assert_size_stride(arg442_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg443_1, (2048, ), (1, ))
    assert_size_stride(arg444_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg445_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg446_1, (4096, ), (1, ))
    assert_size_stride(arg447_1, (160, 4096), (4096, 1))
    assert_size_stride(arg448_1, (4096, 128), (128, 1))
    assert_size_stride(arg449_1, (4096, ), (1, ))
    assert_size_stride(arg450_1, (4096, 16), (16, 1))
    assert_size_stride(arg451_1, (4096, ), (1, ))
    assert_size_stride(arg452_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg453_1, (2048, ), (1, ))
    assert_size_stride(arg454_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg455_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg456_1, (4096, ), (1, ))
    assert_size_stride(arg457_1, (160, 4096), (4096, 1))
    assert_size_stride(arg458_1, (4096, 128), (128, 1))
    assert_size_stride(arg459_1, (4096, ), (1, ))
    assert_size_stride(arg460_1, (4096, 16), (16, 1))
    assert_size_stride(arg461_1, (4096, ), (1, ))
    assert_size_stride(arg462_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg463_1, (2048, ), (1, ))
    assert_size_stride(arg464_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg465_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg466_1, (4096, ), (1, ))
    assert_size_stride(arg467_1, (160, 4096), (4096, 1))
    assert_size_stride(arg468_1, (4096, 128), (128, 1))
    assert_size_stride(arg469_1, (4096, ), (1, ))
    assert_size_stride(arg470_1, (4096, 16), (16, 1))
    assert_size_stride(arg471_1, (4096, ), (1, ))
    assert_size_stride(arg472_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg473_1, (2048, ), (1, ))
    assert_size_stride(arg474_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg475_1, (4096, 1, 4), (4, 4, 1))
    assert_size_stride(arg476_1, (4096, ), (1, ))
    assert_size_stride(arg477_1, (160, 4096), (4096, 1))
    assert_size_stride(arg478_1, (4096, 128), (128, 1))
    assert_size_stride(arg479_1, (4096, ), (1, ))
    assert_size_stride(arg480_1, (4096, 16), (16, 1))
    assert_size_stride(arg481_1, (4096, ), (1, ))
    assert_size_stride(arg482_1, (2048, 4096), (4096, 1))
    assert_size_stride(arg483_1, (2048, ), (1, ))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf1 = empty_strided_cuda((32, 11, 2048), (22528, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [inputs_embeds, pow_1, variance, add, rsqrt, hidden_states_1, hidden_states_2], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
        stream0 = get_raw_stream(0)
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_0.run(arg0_1, arg1_1, arg2_1, buf1, 352, 2048, grid=grid(352), stream=stream0)
        del arg2_1
        buf2 = empty_strided_cuda((352, 8192), (8192, 1), torch.float32)
        # Topologically Sorted Source Nodes: [linear], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1, arg3_1, buf2, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg3_1
        buf3 = empty_strided_cuda((32, 4096, 11), (45056, 11, 1), torch.float32)
        # Topologically Sorted Source Nodes: [hidden_states_4], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf2, arg4_1, buf3, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_4, conv1d], Original ATen: [aten.mul, aten.convolution]
        buf4 = extern_kernels.convolution(buf3, arg5_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf4, (32, 4096, 14), (57344, 14, 1))
        del arg5_1
        buf5 = reinterpret_tensor(buf3, (32, 11, 4096), (45056, 4096, 1), 0); del buf3  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf4, arg6_1, arg4_1, buf5, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf6 = empty_strided_cuda((352, 160), (160, 1), torch.float32)
        # Topologically Sorted Source Nodes: [ssm_parameters], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf5, arg7_1, buf6, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg7_1
        buf7 = reinterpret_tensor(buf5, (352, 4096), (4096, 1), 0); del buf5  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf6, arg8_1, buf7, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg8_1
        buf8 = empty_strided_cuda((32, 4096, 11, 16), (720896, 176, 16, 1), torch.float32)
        # Topologically Sorted Source Nodes: [discrete_B, deltaB_u], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf7, arg9_1, buf6, buf4, arg6_1, arg4_1, buf8, 23068672, grid=grid(23068672), stream=stream0)
        buf9 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        buf11 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        buf13 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        buf15 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        buf17 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        buf19 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        buf21 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        buf23 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        buf25 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        buf27 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        buf29 = empty_strided_cuda((32, 4096, 16), (65536, 16, 1), torch.float32)
        # Topologically Sorted Source Nodes: [ssm_state, mul_7, ssm_state_1, mul_8, ssm_state_2, mul_9, ssm_state_3, mul_10, ssm_state_4, mul_11, ssm_state_5, mul_12, ssm_state_6, mul_13, ssm_state_7, mul_14, ssm_state_8, mul_15, ssm_state_9, mul_16, ssm_state_10, mul_17, ssm_state_11], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg10_1, buf7, arg9_1, buf8, buf9, buf11, buf13, buf15, buf17, buf19, buf21, buf23, buf25, buf27, buf29, 2097152, grid=grid(2097152), stream=stream0)
        del arg10_1
        del arg9_1
        buf10 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [ssm_state, mul_7, ssm_state_1, scan_output], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf9, buf6, buf10, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf12 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [scan_output_1], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf11, buf6, buf12, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf14 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [scan_output_2], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf13, buf6, buf14, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf16 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [scan_output_3], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf15, buf6, buf16, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf18 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [scan_output_4], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf17, buf6, buf18, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf20 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [scan_output_5], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf19, buf6, buf20, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf22 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [scan_output_6], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf21, buf6, buf22, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf24 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [scan_output_7], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf23, buf6, buf24, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf26 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [scan_output_8], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf25, buf6, buf26, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf28 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [scan_output_9], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf27, buf6, buf28, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf30 = empty_strided_cuda((32, 4096, 1), (4096, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [mul_17, ssm_state_11, scan_output_10], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf29, buf6, buf30, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf42 = reinterpret_tensor(buf7, (32, 4096, 11), (45056, 11, 1), 0); del buf7  # reuse
        buf31 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf10, buf31, 131072, grid=grid(131072), stream=stream0)
        buf32 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf12, buf32, 131072, grid=grid(131072), stream=stream0)
        buf33 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf14, buf33, 131072, grid=grid(131072), stream=stream0)
        buf34 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf16, buf34, 131072, grid=grid(131072), stream=stream0)
        buf35 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf18, buf35, 131072, grid=grid(131072), stream=stream0)
        buf36 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf20, buf36, 131072, grid=grid(131072), stream=stream0)
        buf37 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf22, buf37, 131072, grid=grid(131072), stream=stream0)
        buf38 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf24, buf38, 131072, grid=grid(131072), stream=stream0)
        buf39 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf26, buf39, 131072, grid=grid(131072), stream=stream0)
        buf40 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf28, buf40, 131072, grid=grid(131072), stream=stream0)
        buf41 = reinterpret_tensor(buf42, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_11], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf30, buf41, 131072, grid=grid(131072), stream=stream0)
        buf43 = empty_strided_cuda((32, 11, 4096), (45056, 4096, 1), torch.float32)
        # Topologically Sorted Source Nodes: [contextualized_states], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf42, buf4, arg6_1, arg4_1, arg11_1, buf2, buf43, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg11_1
        del arg6_1
        del buf31
        del buf32
        del buf33
        del buf34
        del buf35
        del buf36
        del buf37
        del buf38
        del buf39
        del buf4
        del buf40
        del buf41
        buf44 = reinterpret_tensor(buf1, (352, 2048), (2048, 1), 0); del buf1  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf43, arg12_1, buf44, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg12_1
        buf46 = empty_strided_cuda((32, 11, 2048), (22528, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_7, pow_2, variance_1, add_14, rsqrt_1, hidden_states_9, hidden_states_10], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_23.run(arg0_1, arg1_1, buf44, arg13_1, buf46, 352, 2048, grid=grid(352), stream=stream0)
        del arg13_1
        buf47 = buf2; del buf2  # reuse
        # Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf46, arg14_1, buf47, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg14_1
        buf48 = reinterpret_tensor(buf43, (32, 4096, 11), (45056, 11, 1), 0); del buf43  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_12], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf47, arg4_1, buf48, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_12, conv1d_1], Original ATen: [aten.mul, aten.convolution]
        buf49 = extern_kernels.convolution(buf48, arg15_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf49, (32, 4096, 14), (57344, 14, 1))
        del arg15_1
        buf50 = reinterpret_tensor(buf48, (32, 11, 4096), (45056, 4096, 1), 0); del buf48  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_1], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf49, arg16_1, arg4_1, buf50, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf51 = buf6; del buf6  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_1], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf50, arg17_1, buf51, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg17_1
        buf52 = reinterpret_tensor(buf50, (352, 4096), (4096, 1), 0); del buf50  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_2], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf51, arg18_1, buf52, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg18_1
        buf53 = buf8; del buf8  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_1, deltaB_u_1], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf52, arg19_1, buf51, buf49, arg16_1, arg4_1, buf53, 23068672, grid=grid(23068672), stream=stream0)
        buf54 = buf29; del buf29  # reuse
        buf56 = buf27; del buf27  # reuse
        buf58 = buf25; del buf25  # reuse
        buf60 = buf23; del buf23  # reuse
        buf62 = buf21; del buf21  # reuse
        buf64 = buf19; del buf19  # reuse
        buf66 = buf17; del buf17  # reuse
        buf68 = buf15; del buf15  # reuse
        buf70 = buf13; del buf13  # reuse
        buf72 = buf11; del buf11  # reuse
        buf74 = buf9; del buf9  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_12, mul_27, ssm_state_13, mul_28, ssm_state_14, mul_29, ssm_state_15, mul_30, ssm_state_16, mul_31, ssm_state_17, mul_32, ssm_state_18, mul_33, ssm_state_19, mul_34, ssm_state_20, mul_35, ssm_state_21, mul_36, ssm_state_22, mul_37, ssm_state_23], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg20_1, buf52, arg19_1, buf53, buf54, buf56, buf58, buf60, buf62, buf64, buf66, buf68, buf70, buf72, buf74, 2097152, grid=grid(2097152), stream=stream0)
        del arg19_1
        del arg20_1
        buf55 = buf30; del buf30  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_12, mul_27, ssm_state_13, scan_output_14], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf54, buf51, buf55, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf57 = buf28; del buf28  # reuse
        # Topologically Sorted Source Nodes: [scan_output_15], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf56, buf51, buf57, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf59 = buf26; del buf26  # reuse
        # Topologically Sorted Source Nodes: [scan_output_16], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf58, buf51, buf59, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf61 = buf24; del buf24  # reuse
        # Topologically Sorted Source Nodes: [scan_output_17], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf60, buf51, buf61, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf63 = buf22; del buf22  # reuse
        # Topologically Sorted Source Nodes: [scan_output_18], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf62, buf51, buf63, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf65 = buf20; del buf20  # reuse
        # Topologically Sorted Source Nodes: [scan_output_19], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf64, buf51, buf65, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf67 = buf18; del buf18  # reuse
        # Topologically Sorted Source Nodes: [scan_output_20], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf66, buf51, buf67, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf69 = buf16; del buf16  # reuse
        # Topologically Sorted Source Nodes: [scan_output_21], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf68, buf51, buf69, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf71 = buf14; del buf14  # reuse
        # Topologically Sorted Source Nodes: [scan_output_22], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf70, buf51, buf71, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf73 = buf12; del buf12  # reuse
        # Topologically Sorted Source Nodes: [scan_output_23], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf72, buf51, buf73, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf75 = buf10; del buf10  # reuse
        # Topologically Sorted Source Nodes: [mul_37, ssm_state_23, scan_output_24], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf74, buf51, buf75, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf87 = reinterpret_tensor(buf52, (32, 4096, 11), (45056, 11, 1), 0); del buf52  # reuse
        buf76 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf55, buf76, 131072, grid=grid(131072), stream=stream0)
        buf77 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf57, buf77, 131072, grid=grid(131072), stream=stream0)
        buf78 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf59, buf78, 131072, grid=grid(131072), stream=stream0)
        buf79 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf61, buf79, 131072, grid=grid(131072), stream=stream0)
        buf80 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf63, buf80, 131072, grid=grid(131072), stream=stream0)
        buf81 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf65, buf81, 131072, grid=grid(131072), stream=stream0)
        buf82 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf67, buf82, 131072, grid=grid(131072), stream=stream0)
        buf83 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf69, buf83, 131072, grid=grid(131072), stream=stream0)
        buf84 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf71, buf84, 131072, grid=grid(131072), stream=stream0)
        buf85 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf73, buf85, 131072, grid=grid(131072), stream=stream0)
        buf86 = reinterpret_tensor(buf87, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_25], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf75, buf86, 131072, grid=grid(131072), stream=stream0)
        buf88 = reinterpret_tensor(buf42, (32, 11, 4096), (45056, 4096, 1), 0); del buf42  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_1], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf87, buf49, arg16_1, arg4_1, arg21_1, buf47, buf88, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg16_1
        del arg21_1
        del buf49
        del buf76
        del buf77
        del buf78
        del buf79
        del buf80
        del buf81
        del buf82
        del buf83
        del buf84
        del buf85
        del buf86
        buf89 = reinterpret_tensor(buf46, (352, 2048), (2048, 1), 0); del buf46  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_1], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf88, arg22_1, buf89, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg22_1
        buf91 = empty_strided_cuda((32, 11, 2048), (22528, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_7, hidden_states_15, pow_3, variance_2, add_28, rsqrt_2, hidden_states_17, hidden_states_18], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_24.run(arg0_1, arg1_1, buf44, buf89, arg23_1, buf91, 352, 2048, grid=grid(352), stream=stream0)
        del arg23_1
        buf92 = buf47; del buf47  # reuse
        # Topologically Sorted Source Nodes: [linear_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf91, arg24_1, buf92, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg24_1
        buf93 = reinterpret_tensor(buf88, (32, 4096, 11), (45056, 11, 1), 0); del buf88  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_20], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf92, arg4_1, buf93, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_20, conv1d_2], Original ATen: [aten.mul, aten.convolution]
        buf94 = extern_kernels.convolution(buf93, arg25_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf94, (32, 4096, 14), (57344, 14, 1))
        del arg25_1
        buf95 = reinterpret_tensor(buf93, (32, 11, 4096), (45056, 4096, 1), 0); del buf93  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_2], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf94, arg26_1, arg4_1, buf95, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf96 = buf51; del buf51  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_2], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf95, arg27_1, buf96, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg27_1
        buf97 = reinterpret_tensor(buf95, (352, 4096), (4096, 1), 0); del buf95  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf96, arg28_1, buf97, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg28_1
        buf98 = buf53; del buf53  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_2, deltaB_u_2], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf97, arg29_1, buf96, buf94, arg26_1, arg4_1, buf98, 23068672, grid=grid(23068672), stream=stream0)
        buf99 = buf74; del buf74  # reuse
        buf101 = buf72; del buf72  # reuse
        buf103 = buf70; del buf70  # reuse
        buf105 = buf68; del buf68  # reuse
        buf107 = buf66; del buf66  # reuse
        buf109 = buf64; del buf64  # reuse
        buf111 = buf62; del buf62  # reuse
        buf113 = buf60; del buf60  # reuse
        buf115 = buf58; del buf58  # reuse
        buf117 = buf56; del buf56  # reuse
        buf119 = buf54; del buf54  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_24, mul_47, ssm_state_25, mul_48, ssm_state_26, mul_49, ssm_state_27, mul_50, ssm_state_28, mul_51, ssm_state_29, mul_52, ssm_state_30, mul_53, ssm_state_31, mul_54, ssm_state_32, mul_55, ssm_state_33, mul_56, ssm_state_34, mul_57, ssm_state_35], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg30_1, buf97, arg29_1, buf98, buf99, buf101, buf103, buf105, buf107, buf109, buf111, buf113, buf115, buf117, buf119, 2097152, grid=grid(2097152), stream=stream0)
        del arg29_1
        del arg30_1
        buf100 = buf75; del buf75  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_24, mul_47, ssm_state_25, scan_output_28], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf99, buf96, buf100, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf102 = buf73; del buf73  # reuse
        # Topologically Sorted Source Nodes: [scan_output_29], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf101, buf96, buf102, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf104 = buf71; del buf71  # reuse
        # Topologically Sorted Source Nodes: [scan_output_30], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf103, buf96, buf104, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf106 = buf69; del buf69  # reuse
        # Topologically Sorted Source Nodes: [scan_output_31], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf105, buf96, buf106, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf108 = buf67; del buf67  # reuse
        # Topologically Sorted Source Nodes: [scan_output_32], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf107, buf96, buf108, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf110 = buf65; del buf65  # reuse
        # Topologically Sorted Source Nodes: [scan_output_33], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf109, buf96, buf110, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf112 = buf63; del buf63  # reuse
        # Topologically Sorted Source Nodes: [scan_output_34], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf111, buf96, buf112, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf114 = buf61; del buf61  # reuse
        # Topologically Sorted Source Nodes: [scan_output_35], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf113, buf96, buf114, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf116 = buf59; del buf59  # reuse
        # Topologically Sorted Source Nodes: [scan_output_36], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf115, buf96, buf116, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf118 = buf57; del buf57  # reuse
        # Topologically Sorted Source Nodes: [scan_output_37], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf117, buf96, buf118, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf120 = buf55; del buf55  # reuse
        # Topologically Sorted Source Nodes: [mul_57, ssm_state_35, scan_output_38], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf119, buf96, buf120, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf132 = reinterpret_tensor(buf97, (32, 4096, 11), (45056, 11, 1), 0); del buf97  # reuse
        buf121 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf100, buf121, 131072, grid=grid(131072), stream=stream0)
        buf122 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf102, buf122, 131072, grid=grid(131072), stream=stream0)
        buf123 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf104, buf123, 131072, grid=grid(131072), stream=stream0)
        buf124 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf106, buf124, 131072, grid=grid(131072), stream=stream0)
        buf125 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf108, buf125, 131072, grid=grid(131072), stream=stream0)
        buf126 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf110, buf126, 131072, grid=grid(131072), stream=stream0)
        buf127 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf112, buf127, 131072, grid=grid(131072), stream=stream0)
        buf128 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf114, buf128, 131072, grid=grid(131072), stream=stream0)
        buf129 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf116, buf129, 131072, grid=grid(131072), stream=stream0)
        buf130 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf118, buf130, 131072, grid=grid(131072), stream=stream0)
        buf131 = reinterpret_tensor(buf132, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_39], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf120, buf131, 131072, grid=grid(131072), stream=stream0)
        buf133 = reinterpret_tensor(buf87, (32, 11, 4096), (45056, 4096, 1), 0); del buf87  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_2], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf132, buf94, arg26_1, arg4_1, arg31_1, buf92, buf133, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg26_1
        del arg31_1
        del buf121
        del buf122
        del buf123
        del buf124
        del buf125
        del buf126
        del buf127
        del buf128
        del buf129
        del buf130
        del buf131
        del buf94
        buf134 = reinterpret_tensor(buf91, (352, 2048), (2048, 1), 0); del buf91  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_2], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf133, arg32_1, buf134, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg32_1
        buf135 = reinterpret_tensor(buf134, (32, 11, 2048), (22528, 2048, 1), 0); del buf134  # reuse
        buf137 = empty_strided_cuda((32, 11, 2048), (22528, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_7, hidden_states_15, hidden_states_23, pow_4, variance_3, add_42, rsqrt_3, hidden_states_25, hidden_states_26], Original ATen: [aten.embedding, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_embedding_mean_mul_pow_rsqrt_25.run(buf135, arg0_1, arg1_1, buf44, buf89, arg33_1, buf137, 352, 2048, grid=grid(352), stream=stream0)
        del arg0_1
        del arg33_1
        buf138 = buf92; del buf92  # reuse
        # Topologically Sorted Source Nodes: [linear_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf137, arg34_1, buf138, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg34_1
        buf139 = reinterpret_tensor(buf133, (32, 4096, 11), (45056, 11, 1), 0); del buf133  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_28], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf138, arg4_1, buf139, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_28, conv1d_3], Original ATen: [aten.mul, aten.convolution]
        buf140 = extern_kernels.convolution(buf139, arg35_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf140, (32, 4096, 14), (57344, 14, 1))
        del arg35_1
        buf141 = reinterpret_tensor(buf139, (32, 11, 4096), (45056, 4096, 1), 0); del buf139  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_3], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf140, arg36_1, arg4_1, buf141, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf142 = buf96; del buf96  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf141, arg37_1, buf142, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg37_1
        buf143 = reinterpret_tensor(buf141, (352, 4096), (4096, 1), 0); del buf141  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf142, arg38_1, buf143, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg38_1
        buf144 = buf98; del buf98  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_3, deltaB_u_3], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf143, arg39_1, buf142, buf140, arg36_1, arg4_1, buf144, 23068672, grid=grid(23068672), stream=stream0)
        buf145 = buf119; del buf119  # reuse
        buf147 = buf117; del buf117  # reuse
        buf149 = buf115; del buf115  # reuse
        buf151 = buf113; del buf113  # reuse
        buf153 = buf111; del buf111  # reuse
        buf155 = buf109; del buf109  # reuse
        buf157 = buf107; del buf107  # reuse
        buf159 = buf105; del buf105  # reuse
        buf161 = buf103; del buf103  # reuse
        buf163 = buf101; del buf101  # reuse
        buf165 = buf99; del buf99  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_36, mul_67, ssm_state_37, mul_68, ssm_state_38, mul_69, ssm_state_39, mul_70, ssm_state_40, mul_71, ssm_state_41, mul_72, ssm_state_42, mul_73, ssm_state_43, mul_74, ssm_state_44, mul_75, ssm_state_45, mul_76, ssm_state_46, mul_77, ssm_state_47], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg40_1, buf143, arg39_1, buf144, buf145, buf147, buf149, buf151, buf153, buf155, buf157, buf159, buf161, buf163, buf165, 2097152, grid=grid(2097152), stream=stream0)
        del arg39_1
        del arg40_1
        buf146 = buf120; del buf120  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_36, mul_67, ssm_state_37, scan_output_42], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf145, buf142, buf146, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf148 = buf118; del buf118  # reuse
        # Topologically Sorted Source Nodes: [scan_output_43], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf147, buf142, buf148, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf150 = buf116; del buf116  # reuse
        # Topologically Sorted Source Nodes: [scan_output_44], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf149, buf142, buf150, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf152 = buf114; del buf114  # reuse
        # Topologically Sorted Source Nodes: [scan_output_45], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf151, buf142, buf152, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf154 = buf112; del buf112  # reuse
        # Topologically Sorted Source Nodes: [scan_output_46], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf153, buf142, buf154, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf156 = buf110; del buf110  # reuse
        # Topologically Sorted Source Nodes: [scan_output_47], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf155, buf142, buf156, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf158 = buf108; del buf108  # reuse
        # Topologically Sorted Source Nodes: [scan_output_48], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf157, buf142, buf158, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf160 = buf106; del buf106  # reuse
        # Topologically Sorted Source Nodes: [scan_output_49], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf159, buf142, buf160, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf162 = buf104; del buf104  # reuse
        # Topologically Sorted Source Nodes: [scan_output_50], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf161, buf142, buf162, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf164 = buf102; del buf102  # reuse
        # Topologically Sorted Source Nodes: [scan_output_51], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf163, buf142, buf164, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf166 = buf100; del buf100  # reuse
        # Topologically Sorted Source Nodes: [mul_77, ssm_state_47, scan_output_52], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf165, buf142, buf166, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf178 = reinterpret_tensor(buf143, (32, 4096, 11), (45056, 11, 1), 0); del buf143  # reuse
        buf167 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf146, buf167, 131072, grid=grid(131072), stream=stream0)
        buf168 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf148, buf168, 131072, grid=grid(131072), stream=stream0)
        buf169 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf150, buf169, 131072, grid=grid(131072), stream=stream0)
        buf170 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf152, buf170, 131072, grid=grid(131072), stream=stream0)
        buf171 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf154, buf171, 131072, grid=grid(131072), stream=stream0)
        buf172 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf156, buf172, 131072, grid=grid(131072), stream=stream0)
        buf173 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf158, buf173, 131072, grid=grid(131072), stream=stream0)
        buf174 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf160, buf174, 131072, grid=grid(131072), stream=stream0)
        buf175 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf162, buf175, 131072, grid=grid(131072), stream=stream0)
        buf176 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf164, buf176, 131072, grid=grid(131072), stream=stream0)
        buf177 = reinterpret_tensor(buf178, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_53], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf166, buf177, 131072, grid=grid(131072), stream=stream0)
        buf179 = reinterpret_tensor(buf132, (32, 11, 4096), (45056, 4096, 1), 0); del buf132  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_3], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf178, buf140, arg36_1, arg4_1, arg41_1, buf138, buf179, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg36_1
        del arg41_1
        del buf140
        del buf167
        del buf168
        del buf169
        del buf170
        del buf171
        del buf172
        del buf173
        del buf174
        del buf175
        del buf176
        del buf177
        buf180 = reinterpret_tensor(buf137, (352, 2048), (2048, 1), 0); del buf137  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf179, arg42_1, buf180, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg42_1
        buf182 = reinterpret_tensor(buf89, (32, 11, 2048), (22528, 2048, 1), 0); del buf89  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_31, pow_5, variance_4, add_56, rsqrt_4, hidden_states_33, hidden_states_34], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf135, buf180, arg43_1, buf182, 352, 2048, grid=grid(352), stream=stream0)
        del arg43_1
        buf183 = buf138; del buf138  # reuse
        # Topologically Sorted Source Nodes: [linear_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf182, arg44_1, buf183, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg44_1
        buf184 = reinterpret_tensor(buf179, (32, 4096, 11), (45056, 11, 1), 0); del buf179  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_36], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf183, arg4_1, buf184, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_36, conv1d_4], Original ATen: [aten.mul, aten.convolution]
        buf185 = extern_kernels.convolution(buf184, arg45_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf185, (32, 4096, 14), (57344, 14, 1))
        del arg45_1
        buf186 = reinterpret_tensor(buf184, (32, 11, 4096), (45056, 4096, 1), 0); del buf184  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_4], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf185, arg46_1, arg4_1, buf186, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf187 = buf142; del buf142  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf186, arg47_1, buf187, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg47_1
        buf188 = reinterpret_tensor(buf186, (352, 4096), (4096, 1), 0); del buf186  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf187, arg48_1, buf188, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg48_1
        buf189 = buf144; del buf144  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_4, deltaB_u_4], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf188, arg49_1, buf187, buf185, arg46_1, arg4_1, buf189, 23068672, grid=grid(23068672), stream=stream0)
        buf190 = buf165; del buf165  # reuse
        buf192 = buf163; del buf163  # reuse
        buf194 = buf161; del buf161  # reuse
        buf196 = buf159; del buf159  # reuse
        buf198 = buf157; del buf157  # reuse
        buf200 = buf155; del buf155  # reuse
        buf202 = buf153; del buf153  # reuse
        buf204 = buf151; del buf151  # reuse
        buf206 = buf149; del buf149  # reuse
        buf208 = buf147; del buf147  # reuse
        buf210 = buf145; del buf145  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_48, mul_87, ssm_state_49, mul_88, ssm_state_50, mul_89, ssm_state_51, mul_90, ssm_state_52, mul_91, ssm_state_53, mul_92, ssm_state_54, mul_93, ssm_state_55, mul_94, ssm_state_56, mul_95, ssm_state_57, mul_96, ssm_state_58, mul_97, ssm_state_59], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg50_1, buf188, arg49_1, buf189, buf190, buf192, buf194, buf196, buf198, buf200, buf202, buf204, buf206, buf208, buf210, 2097152, grid=grid(2097152), stream=stream0)
        del arg49_1
        del arg50_1
        buf191 = buf166; del buf166  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_48, mul_87, ssm_state_49, scan_output_56], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf190, buf187, buf191, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf193 = buf164; del buf164  # reuse
        # Topologically Sorted Source Nodes: [scan_output_57], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf192, buf187, buf193, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf195 = buf162; del buf162  # reuse
        # Topologically Sorted Source Nodes: [scan_output_58], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf194, buf187, buf195, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf197 = buf160; del buf160  # reuse
        # Topologically Sorted Source Nodes: [scan_output_59], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf196, buf187, buf197, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf199 = buf158; del buf158  # reuse
        # Topologically Sorted Source Nodes: [scan_output_60], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf198, buf187, buf199, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf201 = buf156; del buf156  # reuse
        # Topologically Sorted Source Nodes: [scan_output_61], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf200, buf187, buf201, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf203 = buf154; del buf154  # reuse
        # Topologically Sorted Source Nodes: [scan_output_62], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf202, buf187, buf203, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf205 = buf152; del buf152  # reuse
        # Topologically Sorted Source Nodes: [scan_output_63], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf204, buf187, buf205, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf207 = buf150; del buf150  # reuse
        # Topologically Sorted Source Nodes: [scan_output_64], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf206, buf187, buf207, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf209 = buf148; del buf148  # reuse
        # Topologically Sorted Source Nodes: [scan_output_65], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf208, buf187, buf209, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf211 = buf146; del buf146  # reuse
        # Topologically Sorted Source Nodes: [mul_97, ssm_state_59, scan_output_66], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf210, buf187, buf211, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf223 = reinterpret_tensor(buf188, (32, 4096, 11), (45056, 11, 1), 0); del buf188  # reuse
        buf212 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf191, buf212, 131072, grid=grid(131072), stream=stream0)
        buf213 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf193, buf213, 131072, grid=grid(131072), stream=stream0)
        buf214 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf195, buf214, 131072, grid=grid(131072), stream=stream0)
        buf215 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf197, buf215, 131072, grid=grid(131072), stream=stream0)
        buf216 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf199, buf216, 131072, grid=grid(131072), stream=stream0)
        buf217 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf201, buf217, 131072, grid=grid(131072), stream=stream0)
        buf218 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf203, buf218, 131072, grid=grid(131072), stream=stream0)
        buf219 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf205, buf219, 131072, grid=grid(131072), stream=stream0)
        buf220 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf207, buf220, 131072, grid=grid(131072), stream=stream0)
        buf221 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf209, buf221, 131072, grid=grid(131072), stream=stream0)
        buf222 = reinterpret_tensor(buf223, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_67], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf211, buf222, 131072, grid=grid(131072), stream=stream0)
        buf224 = reinterpret_tensor(buf178, (32, 11, 4096), (45056, 4096, 1), 0); del buf178  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_4], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf223, buf185, arg46_1, arg4_1, arg51_1, buf183, buf224, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg46_1
        del arg51_1
        del buf185
        del buf212
        del buf213
        del buf214
        del buf215
        del buf216
        del buf217
        del buf218
        del buf219
        del buf220
        del buf221
        del buf222
        buf225 = reinterpret_tensor(buf182, (352, 2048), (2048, 1), 0); del buf182  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf224, arg52_1, buf225, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg52_1
        buf227 = reinterpret_tensor(buf44, (32, 11, 2048), (22528, 2048, 1), 0); del buf44  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_31, hidden_states_39, pow_6, variance_5, add_70, rsqrt_5, hidden_states_41, hidden_states_42], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf135, buf180, buf225, arg53_1, buf227, 352, 2048, grid=grid(352), stream=stream0)
        del arg53_1
        buf228 = buf183; del buf183  # reuse
        # Topologically Sorted Source Nodes: [linear_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf227, arg54_1, buf228, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg54_1
        buf229 = reinterpret_tensor(buf224, (32, 4096, 11), (45056, 11, 1), 0); del buf224  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_44], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf228, arg4_1, buf229, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_44, conv1d_5], Original ATen: [aten.mul, aten.convolution]
        buf230 = extern_kernels.convolution(buf229, arg55_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf230, (32, 4096, 14), (57344, 14, 1))
        del arg55_1
        buf231 = reinterpret_tensor(buf229, (32, 11, 4096), (45056, 4096, 1), 0); del buf229  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_5], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf230, arg56_1, arg4_1, buf231, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf232 = buf187; del buf187  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf231, arg57_1, buf232, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg57_1
        buf233 = reinterpret_tensor(buf231, (352, 4096), (4096, 1), 0); del buf231  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf232, arg58_1, buf233, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg58_1
        buf234 = buf189; del buf189  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_5, deltaB_u_5], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf233, arg59_1, buf232, buf230, arg56_1, arg4_1, buf234, 23068672, grid=grid(23068672), stream=stream0)
        buf235 = buf210; del buf210  # reuse
        buf237 = buf208; del buf208  # reuse
        buf239 = buf206; del buf206  # reuse
        buf241 = buf204; del buf204  # reuse
        buf243 = buf202; del buf202  # reuse
        buf245 = buf200; del buf200  # reuse
        buf247 = buf198; del buf198  # reuse
        buf249 = buf196; del buf196  # reuse
        buf251 = buf194; del buf194  # reuse
        buf253 = buf192; del buf192  # reuse
        buf255 = buf190; del buf190  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_60, mul_107, ssm_state_61, mul_108, ssm_state_62, mul_109, ssm_state_63, mul_110, ssm_state_64, mul_111, ssm_state_65, mul_112, ssm_state_66, mul_113, ssm_state_67, mul_114, ssm_state_68, mul_115, ssm_state_69, mul_116, ssm_state_70, mul_117, ssm_state_71], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg60_1, buf233, arg59_1, buf234, buf235, buf237, buf239, buf241, buf243, buf245, buf247, buf249, buf251, buf253, buf255, 2097152, grid=grid(2097152), stream=stream0)
        del arg59_1
        del arg60_1
        buf236 = buf211; del buf211  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_60, mul_107, ssm_state_61, scan_output_70], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf235, buf232, buf236, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf238 = buf209; del buf209  # reuse
        # Topologically Sorted Source Nodes: [scan_output_71], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf237, buf232, buf238, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf240 = buf207; del buf207  # reuse
        # Topologically Sorted Source Nodes: [scan_output_72], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf239, buf232, buf240, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf242 = buf205; del buf205  # reuse
        # Topologically Sorted Source Nodes: [scan_output_73], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf241, buf232, buf242, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf244 = buf203; del buf203  # reuse
        # Topologically Sorted Source Nodes: [scan_output_74], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf243, buf232, buf244, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf246 = buf201; del buf201  # reuse
        # Topologically Sorted Source Nodes: [scan_output_75], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf245, buf232, buf246, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf248 = buf199; del buf199  # reuse
        # Topologically Sorted Source Nodes: [scan_output_76], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf247, buf232, buf248, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf250 = buf197; del buf197  # reuse
        # Topologically Sorted Source Nodes: [scan_output_77], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf249, buf232, buf250, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf252 = buf195; del buf195  # reuse
        # Topologically Sorted Source Nodes: [scan_output_78], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf251, buf232, buf252, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf254 = buf193; del buf193  # reuse
        # Topologically Sorted Source Nodes: [scan_output_79], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf253, buf232, buf254, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf256 = buf191; del buf191  # reuse
        # Topologically Sorted Source Nodes: [mul_117, ssm_state_71, scan_output_80], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf255, buf232, buf256, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf268 = reinterpret_tensor(buf233, (32, 4096, 11), (45056, 11, 1), 0); del buf233  # reuse
        buf257 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf236, buf257, 131072, grid=grid(131072), stream=stream0)
        buf258 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf238, buf258, 131072, grid=grid(131072), stream=stream0)
        buf259 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf240, buf259, 131072, grid=grid(131072), stream=stream0)
        buf260 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf242, buf260, 131072, grid=grid(131072), stream=stream0)
        buf261 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf244, buf261, 131072, grid=grid(131072), stream=stream0)
        buf262 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf246, buf262, 131072, grid=grid(131072), stream=stream0)
        buf263 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf248, buf263, 131072, grid=grid(131072), stream=stream0)
        buf264 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf250, buf264, 131072, grid=grid(131072), stream=stream0)
        buf265 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf252, buf265, 131072, grid=grid(131072), stream=stream0)
        buf266 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf254, buf266, 131072, grid=grid(131072), stream=stream0)
        buf267 = reinterpret_tensor(buf268, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_81], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf256, buf267, 131072, grid=grid(131072), stream=stream0)
        buf269 = reinterpret_tensor(buf223, (32, 11, 4096), (45056, 4096, 1), 0); del buf223  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_5], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf268, buf230, arg56_1, arg4_1, arg61_1, buf228, buf269, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg56_1
        del arg61_1
        del buf230
        del buf257
        del buf258
        del buf259
        del buf260
        del buf261
        del buf262
        del buf263
        del buf264
        del buf265
        del buf266
        del buf267
        buf270 = reinterpret_tensor(buf227, (352, 2048), (2048, 1), 0); del buf227  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf269, arg62_1, buf270, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg62_1
        buf272 = empty_strided_cuda((32, 11, 2048), (22528, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [hidden_states_31, hidden_states_39, hidden_states_47, pow_7, variance_6, add_84, rsqrt_6, hidden_states_49, hidden_states_50], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf135, buf180, buf225, buf270, arg63_1, buf272, 352, 2048, grid=grid(352), stream=stream0)
        del arg63_1
        buf273 = buf228; del buf228  # reuse
        # Topologically Sorted Source Nodes: [linear_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf272, arg64_1, buf273, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg64_1
        buf274 = reinterpret_tensor(buf269, (32, 4096, 11), (45056, 11, 1), 0); del buf269  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_52], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf273, arg4_1, buf274, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_52, conv1d_6], Original ATen: [aten.mul, aten.convolution]
        buf275 = extern_kernels.convolution(buf274, arg65_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf275, (32, 4096, 14), (57344, 14, 1))
        del arg65_1
        buf276 = reinterpret_tensor(buf274, (32, 11, 4096), (45056, 4096, 1), 0); del buf274  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_6], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf275, arg66_1, arg4_1, buf276, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf277 = buf232; del buf232  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf276, arg67_1, buf277, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg67_1
        buf278 = reinterpret_tensor(buf276, (352, 4096), (4096, 1), 0); del buf276  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf277, arg68_1, buf278, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg68_1
        buf279 = buf234; del buf234  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_6, deltaB_u_6], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf278, arg69_1, buf277, buf275, arg66_1, arg4_1, buf279, 23068672, grid=grid(23068672), stream=stream0)
        buf280 = buf255; del buf255  # reuse
        buf282 = buf253; del buf253  # reuse
        buf284 = buf251; del buf251  # reuse
        buf286 = buf249; del buf249  # reuse
        buf288 = buf247; del buf247  # reuse
        buf290 = buf245; del buf245  # reuse
        buf292 = buf243; del buf243  # reuse
        buf294 = buf241; del buf241  # reuse
        buf296 = buf239; del buf239  # reuse
        buf298 = buf237; del buf237  # reuse
        buf300 = buf235; del buf235  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_72, mul_127, ssm_state_73, mul_128, ssm_state_74, mul_129, ssm_state_75, mul_130, ssm_state_76, mul_131, ssm_state_77, mul_132, ssm_state_78, mul_133, ssm_state_79, mul_134, ssm_state_80, mul_135, ssm_state_81, mul_136, ssm_state_82, mul_137, ssm_state_83], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg70_1, buf278, arg69_1, buf279, buf280, buf282, buf284, buf286, buf288, buf290, buf292, buf294, buf296, buf298, buf300, 2097152, grid=grid(2097152), stream=stream0)
        del arg69_1
        del arg70_1
        buf281 = buf256; del buf256  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_72, mul_127, ssm_state_73, scan_output_84], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf280, buf277, buf281, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf283 = buf254; del buf254  # reuse
        # Topologically Sorted Source Nodes: [scan_output_85], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf282, buf277, buf283, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf285 = buf252; del buf252  # reuse
        # Topologically Sorted Source Nodes: [scan_output_86], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf284, buf277, buf285, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf287 = buf250; del buf250  # reuse
        # Topologically Sorted Source Nodes: [scan_output_87], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf286, buf277, buf287, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf289 = buf248; del buf248  # reuse
        # Topologically Sorted Source Nodes: [scan_output_88], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf288, buf277, buf289, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf291 = buf246; del buf246  # reuse
        # Topologically Sorted Source Nodes: [scan_output_89], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf290, buf277, buf291, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf293 = buf244; del buf244  # reuse
        # Topologically Sorted Source Nodes: [scan_output_90], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf292, buf277, buf293, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf295 = buf242; del buf242  # reuse
        # Topologically Sorted Source Nodes: [scan_output_91], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf294, buf277, buf295, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf297 = buf240; del buf240  # reuse
        # Topologically Sorted Source Nodes: [scan_output_92], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf296, buf277, buf297, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf299 = buf238; del buf238  # reuse
        # Topologically Sorted Source Nodes: [scan_output_93], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf298, buf277, buf299, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf301 = buf236; del buf236  # reuse
        # Topologically Sorted Source Nodes: [mul_137, ssm_state_83, scan_output_94], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf300, buf277, buf301, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf313 = reinterpret_tensor(buf278, (32, 4096, 11), (45056, 11, 1), 0); del buf278  # reuse
        buf302 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf281, buf302, 131072, grid=grid(131072), stream=stream0)
        buf303 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf283, buf303, 131072, grid=grid(131072), stream=stream0)
        buf304 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf285, buf304, 131072, grid=grid(131072), stream=stream0)
        buf305 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf287, buf305, 131072, grid=grid(131072), stream=stream0)
        buf306 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf289, buf306, 131072, grid=grid(131072), stream=stream0)
        buf307 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf291, buf307, 131072, grid=grid(131072), stream=stream0)
        buf308 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf293, buf308, 131072, grid=grid(131072), stream=stream0)
        buf309 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf295, buf309, 131072, grid=grid(131072), stream=stream0)
        buf310 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf297, buf310, 131072, grid=grid(131072), stream=stream0)
        buf311 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf299, buf311, 131072, grid=grid(131072), stream=stream0)
        buf312 = reinterpret_tensor(buf313, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_95], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf301, buf312, 131072, grid=grid(131072), stream=stream0)
        buf314 = reinterpret_tensor(buf268, (32, 11, 4096), (45056, 4096, 1), 0); del buf268  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_6], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf313, buf275, arg66_1, arg4_1, arg71_1, buf273, buf314, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg66_1
        del arg71_1
        del buf275
        del buf302
        del buf303
        del buf304
        del buf305
        del buf306
        del buf307
        del buf308
        del buf309
        del buf310
        del buf311
        del buf312
        buf315 = reinterpret_tensor(buf272, (352, 2048), (2048, 1), 0); del buf272  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf314, arg72_1, buf315, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg72_1
        buf316 = buf135; del buf135  # reuse
        buf318 = empty_strided_cuda((32, 11, 2048), (22528, 2048, 1), torch.float32)
        # Topologically Sorted Source Nodes: [hidden_states_31, hidden_states_39, hidden_states_47, hidden_states_55, pow_8, variance_7, add_98, rsqrt_7, hidden_states_57, hidden_states_58], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(buf316, buf180, buf225, buf270, buf315, arg73_1, buf318, 352, 2048, grid=grid(352), stream=stream0)
        del arg73_1
        buf319 = buf273; del buf273  # reuse
        # Topologically Sorted Source Nodes: [linear_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf318, arg74_1, buf319, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg74_1
        buf320 = reinterpret_tensor(buf314, (32, 4096, 11), (45056, 11, 1), 0); del buf314  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_60], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf319, arg4_1, buf320, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_60, conv1d_7], Original ATen: [aten.mul, aten.convolution]
        buf321 = extern_kernels.convolution(buf320, arg75_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf321, (32, 4096, 14), (57344, 14, 1))
        del arg75_1
        buf322 = reinterpret_tensor(buf320, (32, 11, 4096), (45056, 4096, 1), 0); del buf320  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_7], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf321, arg76_1, arg4_1, buf322, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf323 = buf277; del buf277  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf322, arg77_1, buf323, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg77_1
        buf324 = reinterpret_tensor(buf322, (352, 4096), (4096, 1), 0); del buf322  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_14], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf323, arg78_1, buf324, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg78_1
        buf325 = buf279; del buf279  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_7, deltaB_u_7], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf324, arg79_1, buf323, buf321, arg76_1, arg4_1, buf325, 23068672, grid=grid(23068672), stream=stream0)
        buf326 = buf300; del buf300  # reuse
        buf328 = buf298; del buf298  # reuse
        buf330 = buf296; del buf296  # reuse
        buf332 = buf294; del buf294  # reuse
        buf334 = buf292; del buf292  # reuse
        buf336 = buf290; del buf290  # reuse
        buf338 = buf288; del buf288  # reuse
        buf340 = buf286; del buf286  # reuse
        buf342 = buf284; del buf284  # reuse
        buf344 = buf282; del buf282  # reuse
        buf346 = buf280; del buf280  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_84, mul_147, ssm_state_85, mul_148, ssm_state_86, mul_149, ssm_state_87, mul_150, ssm_state_88, mul_151, ssm_state_89, mul_152, ssm_state_90, mul_153, ssm_state_91, mul_154, ssm_state_92, mul_155, ssm_state_93, mul_156, ssm_state_94, mul_157, ssm_state_95], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg80_1, buf324, arg79_1, buf325, buf326, buf328, buf330, buf332, buf334, buf336, buf338, buf340, buf342, buf344, buf346, 2097152, grid=grid(2097152), stream=stream0)
        del arg79_1
        del arg80_1
        buf327 = buf301; del buf301  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_84, mul_147, ssm_state_85, scan_output_98], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf326, buf323, buf327, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf329 = buf299; del buf299  # reuse
        # Topologically Sorted Source Nodes: [scan_output_99], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf328, buf323, buf329, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf331 = buf297; del buf297  # reuse
        # Topologically Sorted Source Nodes: [scan_output_100], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf330, buf323, buf331, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf333 = buf295; del buf295  # reuse
        # Topologically Sorted Source Nodes: [scan_output_101], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf332, buf323, buf333, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf335 = buf293; del buf293  # reuse
        # Topologically Sorted Source Nodes: [scan_output_102], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf334, buf323, buf335, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf337 = buf291; del buf291  # reuse
        # Topologically Sorted Source Nodes: [scan_output_103], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf336, buf323, buf337, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf339 = buf289; del buf289  # reuse
        # Topologically Sorted Source Nodes: [scan_output_104], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf338, buf323, buf339, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf341 = buf287; del buf287  # reuse
        # Topologically Sorted Source Nodes: [scan_output_105], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf340, buf323, buf341, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf343 = buf285; del buf285  # reuse
        # Topologically Sorted Source Nodes: [scan_output_106], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf342, buf323, buf343, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf345 = buf283; del buf283  # reuse
        # Topologically Sorted Source Nodes: [scan_output_107], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf344, buf323, buf345, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf347 = buf281; del buf281  # reuse
        # Topologically Sorted Source Nodes: [mul_157, ssm_state_95, scan_output_108], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf346, buf323, buf347, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf359 = reinterpret_tensor(buf324, (32, 4096, 11), (45056, 11, 1), 0); del buf324  # reuse
        buf348 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf327, buf348, 131072, grid=grid(131072), stream=stream0)
        buf349 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf329, buf349, 131072, grid=grid(131072), stream=stream0)
        buf350 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf331, buf350, 131072, grid=grid(131072), stream=stream0)
        buf351 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf333, buf351, 131072, grid=grid(131072), stream=stream0)
        buf352 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf335, buf352, 131072, grid=grid(131072), stream=stream0)
        buf353 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf337, buf353, 131072, grid=grid(131072), stream=stream0)
        buf354 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf339, buf354, 131072, grid=grid(131072), stream=stream0)
        buf355 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf341, buf355, 131072, grid=grid(131072), stream=stream0)
        buf356 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf343, buf356, 131072, grid=grid(131072), stream=stream0)
        buf357 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf345, buf357, 131072, grid=grid(131072), stream=stream0)
        buf358 = reinterpret_tensor(buf359, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_109], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf347, buf358, 131072, grid=grid(131072), stream=stream0)
        buf360 = reinterpret_tensor(buf313, (32, 11, 4096), (45056, 4096, 1), 0); del buf313  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_7], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf359, buf321, arg76_1, arg4_1, arg81_1, buf319, buf360, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg76_1
        del arg81_1
        del buf321
        del buf348
        del buf349
        del buf350
        del buf351
        del buf352
        del buf353
        del buf354
        del buf355
        del buf356
        del buf357
        del buf358
        buf361 = reinterpret_tensor(buf318, (352, 2048), (2048, 1), 0); del buf318  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf360, arg82_1, buf361, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg82_1
        buf363 = reinterpret_tensor(buf315, (32, 11, 2048), (22528, 2048, 1), 0); del buf315  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_63, pow_9, variance_8, add_112, rsqrt_8, hidden_states_65, hidden_states_66], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf316, buf361, arg83_1, buf363, 352, 2048, grid=grid(352), stream=stream0)
        del arg83_1
        buf364 = buf319; del buf319  # reuse
        # Topologically Sorted Source Nodes: [linear_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf363, arg84_1, buf364, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg84_1
        buf365 = reinterpret_tensor(buf360, (32, 4096, 11), (45056, 11, 1), 0); del buf360  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_68], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf364, arg4_1, buf365, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_68, conv1d_8], Original ATen: [aten.mul, aten.convolution]
        buf366 = extern_kernels.convolution(buf365, arg85_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf366, (32, 4096, 14), (57344, 14, 1))
        del arg85_1
        buf367 = reinterpret_tensor(buf365, (32, 11, 4096), (45056, 4096, 1), 0); del buf365  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_8], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf366, arg86_1, arg4_1, buf367, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf368 = buf323; del buf323  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf367, arg87_1, buf368, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg87_1
        buf369 = reinterpret_tensor(buf367, (352, 4096), (4096, 1), 0); del buf367  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf368, arg88_1, buf369, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg88_1
        buf370 = buf325; del buf325  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_8, deltaB_u_8], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf369, arg89_1, buf368, buf366, arg86_1, arg4_1, buf370, 23068672, grid=grid(23068672), stream=stream0)
        buf371 = buf346; del buf346  # reuse
        buf373 = buf344; del buf344  # reuse
        buf375 = buf342; del buf342  # reuse
        buf377 = buf340; del buf340  # reuse
        buf379 = buf338; del buf338  # reuse
        buf381 = buf336; del buf336  # reuse
        buf383 = buf334; del buf334  # reuse
        buf385 = buf332; del buf332  # reuse
        buf387 = buf330; del buf330  # reuse
        buf389 = buf328; del buf328  # reuse
        buf391 = buf326; del buf326  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_96, mul_167, ssm_state_97, mul_168, ssm_state_98, mul_169, ssm_state_99, mul_170, ssm_state_100, mul_171, ssm_state_101, mul_172, ssm_state_102, mul_173, ssm_state_103, mul_174, ssm_state_104, mul_175, ssm_state_105, mul_176, ssm_state_106, mul_177, ssm_state_107], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg90_1, buf369, arg89_1, buf370, buf371, buf373, buf375, buf377, buf379, buf381, buf383, buf385, buf387, buf389, buf391, 2097152, grid=grid(2097152), stream=stream0)
        del arg89_1
        del arg90_1
        buf372 = buf347; del buf347  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_96, mul_167, ssm_state_97, scan_output_112], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf371, buf368, buf372, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf374 = buf345; del buf345  # reuse
        # Topologically Sorted Source Nodes: [scan_output_113], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf373, buf368, buf374, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf376 = buf343; del buf343  # reuse
        # Topologically Sorted Source Nodes: [scan_output_114], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf375, buf368, buf376, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf378 = buf341; del buf341  # reuse
        # Topologically Sorted Source Nodes: [scan_output_115], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf377, buf368, buf378, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf380 = buf339; del buf339  # reuse
        # Topologically Sorted Source Nodes: [scan_output_116], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf379, buf368, buf380, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf382 = buf337; del buf337  # reuse
        # Topologically Sorted Source Nodes: [scan_output_117], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf381, buf368, buf382, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf384 = buf335; del buf335  # reuse
        # Topologically Sorted Source Nodes: [scan_output_118], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf383, buf368, buf384, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf386 = buf333; del buf333  # reuse
        # Topologically Sorted Source Nodes: [scan_output_119], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf385, buf368, buf386, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf388 = buf331; del buf331  # reuse
        # Topologically Sorted Source Nodes: [scan_output_120], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf387, buf368, buf388, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf390 = buf329; del buf329  # reuse
        # Topologically Sorted Source Nodes: [scan_output_121], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf389, buf368, buf390, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf392 = buf327; del buf327  # reuse
        # Topologically Sorted Source Nodes: [mul_177, ssm_state_107, scan_output_122], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf391, buf368, buf392, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf404 = reinterpret_tensor(buf369, (32, 4096, 11), (45056, 11, 1), 0); del buf369  # reuse
        buf393 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf372, buf393, 131072, grid=grid(131072), stream=stream0)
        buf394 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf374, buf394, 131072, grid=grid(131072), stream=stream0)
        buf395 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf376, buf395, 131072, grid=grid(131072), stream=stream0)
        buf396 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf378, buf396, 131072, grid=grid(131072), stream=stream0)
        buf397 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf380, buf397, 131072, grid=grid(131072), stream=stream0)
        buf398 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf382, buf398, 131072, grid=grid(131072), stream=stream0)
        buf399 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf384, buf399, 131072, grid=grid(131072), stream=stream0)
        buf400 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf386, buf400, 131072, grid=grid(131072), stream=stream0)
        buf401 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf388, buf401, 131072, grid=grid(131072), stream=stream0)
        buf402 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf390, buf402, 131072, grid=grid(131072), stream=stream0)
        buf403 = reinterpret_tensor(buf404, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_123], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf392, buf403, 131072, grid=grid(131072), stream=stream0)
        buf405 = reinterpret_tensor(buf359, (32, 11, 4096), (45056, 4096, 1), 0); del buf359  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_8], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf404, buf366, arg86_1, arg4_1, arg91_1, buf364, buf405, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg86_1
        del arg91_1
        del buf366
        del buf393
        del buf394
        del buf395
        del buf396
        del buf397
        del buf398
        del buf399
        del buf400
        del buf401
        del buf402
        del buf403
        buf406 = reinterpret_tensor(buf363, (352, 2048), (2048, 1), 0); del buf363  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf405, arg92_1, buf406, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg92_1
        buf408 = reinterpret_tensor(buf270, (32, 11, 2048), (22528, 2048, 1), 0); del buf270  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_63, hidden_states_71, pow_10, variance_9, add_126, rsqrt_9, hidden_states_73, hidden_states_74], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf316, buf361, buf406, arg93_1, buf408, 352, 2048, grid=grid(352), stream=stream0)
        del arg93_1
        buf409 = buf364; del buf364  # reuse
        # Topologically Sorted Source Nodes: [linear_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf408, arg94_1, buf409, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg94_1
        buf410 = reinterpret_tensor(buf405, (32, 4096, 11), (45056, 11, 1), 0); del buf405  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_76], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf409, arg4_1, buf410, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_76, conv1d_9], Original ATen: [aten.mul, aten.convolution]
        buf411 = extern_kernels.convolution(buf410, arg95_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf411, (32, 4096, 14), (57344, 14, 1))
        del arg95_1
        buf412 = reinterpret_tensor(buf410, (32, 11, 4096), (45056, 4096, 1), 0); del buf410  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_9], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf411, arg96_1, arg4_1, buf412, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf413 = buf368; del buf368  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf412, arg97_1, buf413, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg97_1
        buf414 = reinterpret_tensor(buf412, (352, 4096), (4096, 1), 0); del buf412  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf413, arg98_1, buf414, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg98_1
        buf415 = buf370; del buf370  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_9, deltaB_u_9], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf414, arg99_1, buf413, buf411, arg96_1, arg4_1, buf415, 23068672, grid=grid(23068672), stream=stream0)
        buf416 = buf391; del buf391  # reuse
        buf418 = buf389; del buf389  # reuse
        buf420 = buf387; del buf387  # reuse
        buf422 = buf385; del buf385  # reuse
        buf424 = buf383; del buf383  # reuse
        buf426 = buf381; del buf381  # reuse
        buf428 = buf379; del buf379  # reuse
        buf430 = buf377; del buf377  # reuse
        buf432 = buf375; del buf375  # reuse
        buf434 = buf373; del buf373  # reuse
        buf436 = buf371; del buf371  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_108, mul_187, ssm_state_109, mul_188, ssm_state_110, mul_189, ssm_state_111, mul_190, ssm_state_112, mul_191, ssm_state_113, mul_192, ssm_state_114, mul_193, ssm_state_115, mul_194, ssm_state_116, mul_195, ssm_state_117, mul_196, ssm_state_118, mul_197, ssm_state_119], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg100_1, buf414, arg99_1, buf415, buf416, buf418, buf420, buf422, buf424, buf426, buf428, buf430, buf432, buf434, buf436, 2097152, grid=grid(2097152), stream=stream0)
        del arg100_1
        del arg99_1
        buf417 = buf392; del buf392  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_108, mul_187, ssm_state_109, scan_output_126], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf416, buf413, buf417, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf419 = buf390; del buf390  # reuse
        # Topologically Sorted Source Nodes: [scan_output_127], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf418, buf413, buf419, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf421 = buf388; del buf388  # reuse
        # Topologically Sorted Source Nodes: [scan_output_128], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf420, buf413, buf421, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf423 = buf386; del buf386  # reuse
        # Topologically Sorted Source Nodes: [scan_output_129], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf422, buf413, buf423, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf425 = buf384; del buf384  # reuse
        # Topologically Sorted Source Nodes: [scan_output_130], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf424, buf413, buf425, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf427 = buf382; del buf382  # reuse
        # Topologically Sorted Source Nodes: [scan_output_131], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf426, buf413, buf427, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf429 = buf380; del buf380  # reuse
        # Topologically Sorted Source Nodes: [scan_output_132], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf428, buf413, buf429, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf431 = buf378; del buf378  # reuse
        # Topologically Sorted Source Nodes: [scan_output_133], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf430, buf413, buf431, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf433 = buf376; del buf376  # reuse
        # Topologically Sorted Source Nodes: [scan_output_134], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf432, buf413, buf433, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf435 = buf374; del buf374  # reuse
        # Topologically Sorted Source Nodes: [scan_output_135], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf434, buf413, buf435, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf437 = buf372; del buf372  # reuse
        # Topologically Sorted Source Nodes: [mul_197, ssm_state_119, scan_output_136], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf436, buf413, buf437, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf449 = reinterpret_tensor(buf414, (32, 4096, 11), (45056, 11, 1), 0); del buf414  # reuse
        buf438 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf417, buf438, 131072, grid=grid(131072), stream=stream0)
        buf439 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf419, buf439, 131072, grid=grid(131072), stream=stream0)
        buf440 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf421, buf440, 131072, grid=grid(131072), stream=stream0)
        buf441 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf423, buf441, 131072, grid=grid(131072), stream=stream0)
        buf442 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf425, buf442, 131072, grid=grid(131072), stream=stream0)
        buf443 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf427, buf443, 131072, grid=grid(131072), stream=stream0)
        buf444 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf429, buf444, 131072, grid=grid(131072), stream=stream0)
        buf445 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf431, buf445, 131072, grid=grid(131072), stream=stream0)
        buf446 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf433, buf446, 131072, grid=grid(131072), stream=stream0)
        buf447 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf435, buf447, 131072, grid=grid(131072), stream=stream0)
        buf448 = reinterpret_tensor(buf449, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_137], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf437, buf448, 131072, grid=grid(131072), stream=stream0)
        buf450 = reinterpret_tensor(buf404, (32, 11, 4096), (45056, 4096, 1), 0); del buf404  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_9], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf449, buf411, arg96_1, arg4_1, arg101_1, buf409, buf450, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg101_1
        del arg96_1
        del buf411
        del buf438
        del buf439
        del buf440
        del buf441
        del buf442
        del buf443
        del buf444
        del buf445
        del buf446
        del buf447
        del buf448
        buf451 = reinterpret_tensor(buf408, (352, 2048), (2048, 1), 0); del buf408  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf450, arg102_1, buf451, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg102_1
        buf453 = reinterpret_tensor(buf225, (32, 11, 2048), (22528, 2048, 1), 0); del buf225  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_63, hidden_states_71, hidden_states_79, pow_11, variance_10, add_140, rsqrt_10, hidden_states_81, hidden_states_82], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf316, buf361, buf406, buf451, arg103_1, buf453, 352, 2048, grid=grid(352), stream=stream0)
        del arg103_1
        buf454 = buf409; del buf409  # reuse
        # Topologically Sorted Source Nodes: [linear_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf453, arg104_1, buf454, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg104_1
        buf455 = reinterpret_tensor(buf450, (32, 4096, 11), (45056, 11, 1), 0); del buf450  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_84], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf454, arg4_1, buf455, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_84, conv1d_10], Original ATen: [aten.mul, aten.convolution]
        buf456 = extern_kernels.convolution(buf455, arg105_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf456, (32, 4096, 14), (57344, 14, 1))
        del arg105_1
        buf457 = reinterpret_tensor(buf455, (32, 11, 4096), (45056, 4096, 1), 0); del buf455  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_10], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf456, arg106_1, arg4_1, buf457, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf458 = buf413; del buf413  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf457, arg107_1, buf458, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg107_1
        buf459 = reinterpret_tensor(buf457, (352, 4096), (4096, 1), 0); del buf457  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf458, arg108_1, buf459, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg108_1
        buf460 = buf415; del buf415  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_10, deltaB_u_10], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf459, arg109_1, buf458, buf456, arg106_1, arg4_1, buf460, 23068672, grid=grid(23068672), stream=stream0)
        buf461 = buf436; del buf436  # reuse
        buf463 = buf434; del buf434  # reuse
        buf465 = buf432; del buf432  # reuse
        buf467 = buf430; del buf430  # reuse
        buf469 = buf428; del buf428  # reuse
        buf471 = buf426; del buf426  # reuse
        buf473 = buf424; del buf424  # reuse
        buf475 = buf422; del buf422  # reuse
        buf477 = buf420; del buf420  # reuse
        buf479 = buf418; del buf418  # reuse
        buf481 = buf416; del buf416  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_120, mul_207, ssm_state_121, mul_208, ssm_state_122, mul_209, ssm_state_123, mul_210, ssm_state_124, mul_211, ssm_state_125, mul_212, ssm_state_126, mul_213, ssm_state_127, mul_214, ssm_state_128, mul_215, ssm_state_129, mul_216, ssm_state_130, mul_217, ssm_state_131], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg110_1, buf459, arg109_1, buf460, buf461, buf463, buf465, buf467, buf469, buf471, buf473, buf475, buf477, buf479, buf481, 2097152, grid=grid(2097152), stream=stream0)
        del arg109_1
        del arg110_1
        buf462 = buf437; del buf437  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_120, mul_207, ssm_state_121, scan_output_140], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf461, buf458, buf462, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf464 = buf435; del buf435  # reuse
        # Topologically Sorted Source Nodes: [scan_output_141], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf463, buf458, buf464, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf466 = buf433; del buf433  # reuse
        # Topologically Sorted Source Nodes: [scan_output_142], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf465, buf458, buf466, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf468 = buf431; del buf431  # reuse
        # Topologically Sorted Source Nodes: [scan_output_143], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf467, buf458, buf468, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf470 = buf429; del buf429  # reuse
        # Topologically Sorted Source Nodes: [scan_output_144], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf469, buf458, buf470, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf472 = buf427; del buf427  # reuse
        # Topologically Sorted Source Nodes: [scan_output_145], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf471, buf458, buf472, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf474 = buf425; del buf425  # reuse
        # Topologically Sorted Source Nodes: [scan_output_146], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf473, buf458, buf474, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf476 = buf423; del buf423  # reuse
        # Topologically Sorted Source Nodes: [scan_output_147], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf475, buf458, buf476, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf478 = buf421; del buf421  # reuse
        # Topologically Sorted Source Nodes: [scan_output_148], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf477, buf458, buf478, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf480 = buf419; del buf419  # reuse
        # Topologically Sorted Source Nodes: [scan_output_149], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf479, buf458, buf480, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf482 = buf417; del buf417  # reuse
        # Topologically Sorted Source Nodes: [mul_217, ssm_state_131, scan_output_150], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf481, buf458, buf482, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf494 = reinterpret_tensor(buf459, (32, 4096, 11), (45056, 11, 1), 0); del buf459  # reuse
        buf483 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf462, buf483, 131072, grid=grid(131072), stream=stream0)
        buf484 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf464, buf484, 131072, grid=grid(131072), stream=stream0)
        buf485 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf466, buf485, 131072, grid=grid(131072), stream=stream0)
        buf486 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf468, buf486, 131072, grid=grid(131072), stream=stream0)
        buf487 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf470, buf487, 131072, grid=grid(131072), stream=stream0)
        buf488 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf472, buf488, 131072, grid=grid(131072), stream=stream0)
        buf489 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf474, buf489, 131072, grid=grid(131072), stream=stream0)
        buf490 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf476, buf490, 131072, grid=grid(131072), stream=stream0)
        buf491 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf478, buf491, 131072, grid=grid(131072), stream=stream0)
        buf492 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf480, buf492, 131072, grid=grid(131072), stream=stream0)
        buf493 = reinterpret_tensor(buf494, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_151], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf482, buf493, 131072, grid=grid(131072), stream=stream0)
        buf495 = reinterpret_tensor(buf449, (32, 11, 4096), (45056, 4096, 1), 0); del buf449  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_10], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf494, buf456, arg106_1, arg4_1, arg111_1, buf454, buf495, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg106_1
        del arg111_1
        del buf456
        del buf483
        del buf484
        del buf485
        del buf486
        del buf487
        del buf488
        del buf489
        del buf490
        del buf491
        del buf492
        del buf493
        buf496 = reinterpret_tensor(buf453, (352, 2048), (2048, 1), 0); del buf453  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf495, arg112_1, buf496, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg112_1
        buf497 = buf316; del buf316  # reuse
        buf499 = reinterpret_tensor(buf180, (32, 11, 2048), (22528, 2048, 1), 0); del buf180  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_63, hidden_states_71, hidden_states_79, hidden_states_87, pow_12, variance_11, add_154, rsqrt_11, hidden_states_89, hidden_states_90], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(buf497, buf361, buf406, buf451, buf496, arg113_1, buf499, 352, 2048, grid=grid(352), stream=stream0)
        del arg113_1
        buf500 = buf454; del buf454  # reuse
        # Topologically Sorted Source Nodes: [linear_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf499, arg114_1, buf500, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg114_1
        buf501 = reinterpret_tensor(buf495, (32, 4096, 11), (45056, 11, 1), 0); del buf495  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_92], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf500, arg4_1, buf501, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_92, conv1d_11], Original ATen: [aten.mul, aten.convolution]
        buf502 = extern_kernels.convolution(buf501, arg115_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf502, (32, 4096, 14), (57344, 14, 1))
        del arg115_1
        buf503 = reinterpret_tensor(buf501, (32, 11, 4096), (45056, 4096, 1), 0); del buf501  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_11], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf502, arg116_1, arg4_1, buf503, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf504 = buf458; del buf458  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf503, arg117_1, buf504, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg117_1
        buf505 = reinterpret_tensor(buf503, (352, 4096), (4096, 1), 0); del buf503  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_22], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf504, arg118_1, buf505, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg118_1
        buf506 = buf460; del buf460  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_11, deltaB_u_11], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf505, arg119_1, buf504, buf502, arg116_1, arg4_1, buf506, 23068672, grid=grid(23068672), stream=stream0)
        buf507 = buf481; del buf481  # reuse
        buf509 = buf479; del buf479  # reuse
        buf511 = buf477; del buf477  # reuse
        buf513 = buf475; del buf475  # reuse
        buf515 = buf473; del buf473  # reuse
        buf517 = buf471; del buf471  # reuse
        buf519 = buf469; del buf469  # reuse
        buf521 = buf467; del buf467  # reuse
        buf523 = buf465; del buf465  # reuse
        buf525 = buf463; del buf463  # reuse
        buf527 = buf461; del buf461  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_132, mul_227, ssm_state_133, mul_228, ssm_state_134, mul_229, ssm_state_135, mul_230, ssm_state_136, mul_231, ssm_state_137, mul_232, ssm_state_138, mul_233, ssm_state_139, mul_234, ssm_state_140, mul_235, ssm_state_141, mul_236, ssm_state_142, mul_237, ssm_state_143], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg120_1, buf505, arg119_1, buf506, buf507, buf509, buf511, buf513, buf515, buf517, buf519, buf521, buf523, buf525, buf527, 2097152, grid=grid(2097152), stream=stream0)
        del arg119_1
        del arg120_1
        buf508 = buf482; del buf482  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_132, mul_227, ssm_state_133, scan_output_154], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf507, buf504, buf508, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf510 = buf480; del buf480  # reuse
        # Topologically Sorted Source Nodes: [scan_output_155], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf509, buf504, buf510, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf512 = buf478; del buf478  # reuse
        # Topologically Sorted Source Nodes: [scan_output_156], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf511, buf504, buf512, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf514 = buf476; del buf476  # reuse
        # Topologically Sorted Source Nodes: [scan_output_157], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf513, buf504, buf514, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf516 = buf474; del buf474  # reuse
        # Topologically Sorted Source Nodes: [scan_output_158], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf515, buf504, buf516, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf518 = buf472; del buf472  # reuse
        # Topologically Sorted Source Nodes: [scan_output_159], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf517, buf504, buf518, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf520 = buf470; del buf470  # reuse
        # Topologically Sorted Source Nodes: [scan_output_160], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf519, buf504, buf520, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf522 = buf468; del buf468  # reuse
        # Topologically Sorted Source Nodes: [scan_output_161], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf521, buf504, buf522, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf524 = buf466; del buf466  # reuse
        # Topologically Sorted Source Nodes: [scan_output_162], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf523, buf504, buf524, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf526 = buf464; del buf464  # reuse
        # Topologically Sorted Source Nodes: [scan_output_163], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf525, buf504, buf526, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf528 = buf462; del buf462  # reuse
        # Topologically Sorted Source Nodes: [mul_237, ssm_state_143, scan_output_164], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf527, buf504, buf528, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf540 = reinterpret_tensor(buf505, (32, 4096, 11), (45056, 11, 1), 0); del buf505  # reuse
        buf529 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf508, buf529, 131072, grid=grid(131072), stream=stream0)
        buf530 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf510, buf530, 131072, grid=grid(131072), stream=stream0)
        buf531 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf512, buf531, 131072, grid=grid(131072), stream=stream0)
        buf532 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf514, buf532, 131072, grid=grid(131072), stream=stream0)
        buf533 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf516, buf533, 131072, grid=grid(131072), stream=stream0)
        buf534 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf518, buf534, 131072, grid=grid(131072), stream=stream0)
        buf535 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf520, buf535, 131072, grid=grid(131072), stream=stream0)
        buf536 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf522, buf536, 131072, grid=grid(131072), stream=stream0)
        buf537 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf524, buf537, 131072, grid=grid(131072), stream=stream0)
        buf538 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf526, buf538, 131072, grid=grid(131072), stream=stream0)
        buf539 = reinterpret_tensor(buf540, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_165], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf528, buf539, 131072, grid=grid(131072), stream=stream0)
        buf541 = reinterpret_tensor(buf494, (32, 11, 4096), (45056, 4096, 1), 0); del buf494  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_11], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf540, buf502, arg116_1, arg4_1, arg121_1, buf500, buf541, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg116_1
        del arg121_1
        del buf502
        del buf529
        del buf530
        del buf531
        del buf532
        del buf533
        del buf534
        del buf535
        del buf536
        del buf537
        del buf538
        del buf539
        buf542 = reinterpret_tensor(buf499, (352, 2048), (2048, 1), 0); del buf499  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf541, arg122_1, buf542, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg122_1
        buf544 = reinterpret_tensor(buf496, (32, 11, 2048), (22528, 2048, 1), 0); del buf496  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_95, pow_13, variance_12, add_168, rsqrt_12, hidden_states_97, hidden_states_98], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf497, buf542, arg123_1, buf544, 352, 2048, grid=grid(352), stream=stream0)
        del arg123_1
        buf545 = buf500; del buf500  # reuse
        # Topologically Sorted Source Nodes: [linear_48], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf544, arg124_1, buf545, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg124_1
        buf546 = reinterpret_tensor(buf541, (32, 4096, 11), (45056, 11, 1), 0); del buf541  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_100], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf545, arg4_1, buf546, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_100, conv1d_12], Original ATen: [aten.mul, aten.convolution]
        buf547 = extern_kernels.convolution(buf546, arg125_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf547, (32, 4096, 14), (57344, 14, 1))
        del arg125_1
        buf548 = reinterpret_tensor(buf546, (32, 11, 4096), (45056, 4096, 1), 0); del buf546  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_12], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf547, arg126_1, arg4_1, buf548, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf549 = buf504; del buf504  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf548, arg127_1, buf549, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg127_1
        buf550 = reinterpret_tensor(buf548, (352, 4096), (4096, 1), 0); del buf548  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf549, arg128_1, buf550, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg128_1
        buf551 = buf506; del buf506  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_12, deltaB_u_12], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf550, arg129_1, buf549, buf547, arg126_1, arg4_1, buf551, 23068672, grid=grid(23068672), stream=stream0)
        buf552 = buf527; del buf527  # reuse
        buf554 = buf525; del buf525  # reuse
        buf556 = buf523; del buf523  # reuse
        buf558 = buf521; del buf521  # reuse
        buf560 = buf519; del buf519  # reuse
        buf562 = buf517; del buf517  # reuse
        buf564 = buf515; del buf515  # reuse
        buf566 = buf513; del buf513  # reuse
        buf568 = buf511; del buf511  # reuse
        buf570 = buf509; del buf509  # reuse
        buf572 = buf507; del buf507  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_144, mul_247, ssm_state_145, mul_248, ssm_state_146, mul_249, ssm_state_147, mul_250, ssm_state_148, mul_251, ssm_state_149, mul_252, ssm_state_150, mul_253, ssm_state_151, mul_254, ssm_state_152, mul_255, ssm_state_153, mul_256, ssm_state_154, mul_257, ssm_state_155], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg130_1, buf550, arg129_1, buf551, buf552, buf554, buf556, buf558, buf560, buf562, buf564, buf566, buf568, buf570, buf572, 2097152, grid=grid(2097152), stream=stream0)
        del arg129_1
        del arg130_1
        buf553 = buf528; del buf528  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_144, mul_247, ssm_state_145, scan_output_168], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf552, buf549, buf553, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf555 = buf526; del buf526  # reuse
        # Topologically Sorted Source Nodes: [scan_output_169], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf554, buf549, buf555, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf557 = buf524; del buf524  # reuse
        # Topologically Sorted Source Nodes: [scan_output_170], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf556, buf549, buf557, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf559 = buf522; del buf522  # reuse
        # Topologically Sorted Source Nodes: [scan_output_171], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf558, buf549, buf559, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf561 = buf520; del buf520  # reuse
        # Topologically Sorted Source Nodes: [scan_output_172], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf560, buf549, buf561, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf563 = buf518; del buf518  # reuse
        # Topologically Sorted Source Nodes: [scan_output_173], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf562, buf549, buf563, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf565 = buf516; del buf516  # reuse
        # Topologically Sorted Source Nodes: [scan_output_174], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf564, buf549, buf565, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf567 = buf514; del buf514  # reuse
        # Topologically Sorted Source Nodes: [scan_output_175], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf566, buf549, buf567, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf569 = buf512; del buf512  # reuse
        # Topologically Sorted Source Nodes: [scan_output_176], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf568, buf549, buf569, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf571 = buf510; del buf510  # reuse
        # Topologically Sorted Source Nodes: [scan_output_177], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf570, buf549, buf571, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf573 = buf508; del buf508  # reuse
        # Topologically Sorted Source Nodes: [mul_257, ssm_state_155, scan_output_178], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf572, buf549, buf573, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf585 = reinterpret_tensor(buf550, (32, 4096, 11), (45056, 11, 1), 0); del buf550  # reuse
        buf574 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf553, buf574, 131072, grid=grid(131072), stream=stream0)
        buf575 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf555, buf575, 131072, grid=grid(131072), stream=stream0)
        buf576 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf557, buf576, 131072, grid=grid(131072), stream=stream0)
        buf577 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf559, buf577, 131072, grid=grid(131072), stream=stream0)
        buf578 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf561, buf578, 131072, grid=grid(131072), stream=stream0)
        buf579 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf563, buf579, 131072, grid=grid(131072), stream=stream0)
        buf580 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf565, buf580, 131072, grid=grid(131072), stream=stream0)
        buf581 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf567, buf581, 131072, grid=grid(131072), stream=stream0)
        buf582 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf569, buf582, 131072, grid=grid(131072), stream=stream0)
        buf583 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf571, buf583, 131072, grid=grid(131072), stream=stream0)
        buf584 = reinterpret_tensor(buf585, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_179], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf573, buf584, 131072, grid=grid(131072), stream=stream0)
        buf586 = reinterpret_tensor(buf540, (32, 11, 4096), (45056, 4096, 1), 0); del buf540  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_12], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf585, buf547, arg126_1, arg4_1, arg131_1, buf545, buf586, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg126_1
        del arg131_1
        del buf547
        del buf574
        del buf575
        del buf576
        del buf577
        del buf578
        del buf579
        del buf580
        del buf581
        del buf582
        del buf583
        del buf584
        buf587 = reinterpret_tensor(buf544, (352, 2048), (2048, 1), 0); del buf544  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf586, arg132_1, buf587, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg132_1
        buf589 = reinterpret_tensor(buf451, (32, 11, 2048), (22528, 2048, 1), 0); del buf451  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_95, hidden_states_103, pow_14, variance_13, add_182, rsqrt_13, hidden_states_105, hidden_states_106], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf497, buf542, buf587, arg133_1, buf589, 352, 2048, grid=grid(352), stream=stream0)
        del arg133_1
        buf590 = buf545; del buf545  # reuse
        # Topologically Sorted Source Nodes: [linear_52], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf589, arg134_1, buf590, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg134_1
        buf591 = reinterpret_tensor(buf586, (32, 4096, 11), (45056, 11, 1), 0); del buf586  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_108], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf590, arg4_1, buf591, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_108, conv1d_13], Original ATen: [aten.mul, aten.convolution]
        buf592 = extern_kernels.convolution(buf591, arg135_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf592, (32, 4096, 14), (57344, 14, 1))
        del arg135_1
        buf593 = reinterpret_tensor(buf591, (32, 11, 4096), (45056, 4096, 1), 0); del buf591  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_13], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf592, arg136_1, arg4_1, buf593, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf594 = buf549; del buf549  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_13], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf593, arg137_1, buf594, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg137_1
        buf595 = reinterpret_tensor(buf593, (352, 4096), (4096, 1), 0); del buf593  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_26], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf594, arg138_1, buf595, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg138_1
        buf596 = buf551; del buf551  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_13, deltaB_u_13], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf595, arg139_1, buf594, buf592, arg136_1, arg4_1, buf596, 23068672, grid=grid(23068672), stream=stream0)
        buf597 = buf572; del buf572  # reuse
        buf599 = buf570; del buf570  # reuse
        buf601 = buf568; del buf568  # reuse
        buf603 = buf566; del buf566  # reuse
        buf605 = buf564; del buf564  # reuse
        buf607 = buf562; del buf562  # reuse
        buf609 = buf560; del buf560  # reuse
        buf611 = buf558; del buf558  # reuse
        buf613 = buf556; del buf556  # reuse
        buf615 = buf554; del buf554  # reuse
        buf617 = buf552; del buf552  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_156, mul_267, ssm_state_157, mul_268, ssm_state_158, mul_269, ssm_state_159, mul_270, ssm_state_160, mul_271, ssm_state_161, mul_272, ssm_state_162, mul_273, ssm_state_163, mul_274, ssm_state_164, mul_275, ssm_state_165, mul_276, ssm_state_166, mul_277, ssm_state_167], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg140_1, buf595, arg139_1, buf596, buf597, buf599, buf601, buf603, buf605, buf607, buf609, buf611, buf613, buf615, buf617, 2097152, grid=grid(2097152), stream=stream0)
        del arg139_1
        del arg140_1
        buf598 = buf573; del buf573  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_156, mul_267, ssm_state_157, scan_output_182], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf597, buf594, buf598, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf600 = buf571; del buf571  # reuse
        # Topologically Sorted Source Nodes: [scan_output_183], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf599, buf594, buf600, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf602 = buf569; del buf569  # reuse
        # Topologically Sorted Source Nodes: [scan_output_184], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf601, buf594, buf602, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf604 = buf567; del buf567  # reuse
        # Topologically Sorted Source Nodes: [scan_output_185], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf603, buf594, buf604, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf606 = buf565; del buf565  # reuse
        # Topologically Sorted Source Nodes: [scan_output_186], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf605, buf594, buf606, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf608 = buf563; del buf563  # reuse
        # Topologically Sorted Source Nodes: [scan_output_187], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf607, buf594, buf608, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf610 = buf561; del buf561  # reuse
        # Topologically Sorted Source Nodes: [scan_output_188], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf609, buf594, buf610, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf612 = buf559; del buf559  # reuse
        # Topologically Sorted Source Nodes: [scan_output_189], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf611, buf594, buf612, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf614 = buf557; del buf557  # reuse
        # Topologically Sorted Source Nodes: [scan_output_190], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf613, buf594, buf614, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf616 = buf555; del buf555  # reuse
        # Topologically Sorted Source Nodes: [scan_output_191], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf615, buf594, buf616, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf618 = buf553; del buf553  # reuse
        # Topologically Sorted Source Nodes: [mul_277, ssm_state_167, scan_output_192], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf617, buf594, buf618, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf630 = reinterpret_tensor(buf595, (32, 4096, 11), (45056, 11, 1), 0); del buf595  # reuse
        buf619 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf598, buf619, 131072, grid=grid(131072), stream=stream0)
        buf620 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf600, buf620, 131072, grid=grid(131072), stream=stream0)
        buf621 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf602, buf621, 131072, grid=grid(131072), stream=stream0)
        buf622 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf604, buf622, 131072, grid=grid(131072), stream=stream0)
        buf623 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf606, buf623, 131072, grid=grid(131072), stream=stream0)
        buf624 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf608, buf624, 131072, grid=grid(131072), stream=stream0)
        buf625 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf610, buf625, 131072, grid=grid(131072), stream=stream0)
        buf626 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf612, buf626, 131072, grid=grid(131072), stream=stream0)
        buf627 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf614, buf627, 131072, grid=grid(131072), stream=stream0)
        buf628 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf616, buf628, 131072, grid=grid(131072), stream=stream0)
        buf629 = reinterpret_tensor(buf630, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_193], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf618, buf629, 131072, grid=grid(131072), stream=stream0)
        buf631 = reinterpret_tensor(buf585, (32, 11, 4096), (45056, 4096, 1), 0); del buf585  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_13], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf630, buf592, arg136_1, arg4_1, arg141_1, buf590, buf631, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg136_1
        del arg141_1
        del buf592
        del buf619
        del buf620
        del buf621
        del buf622
        del buf623
        del buf624
        del buf625
        del buf626
        del buf627
        del buf628
        del buf629
        buf632 = reinterpret_tensor(buf589, (352, 2048), (2048, 1), 0); del buf589  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_13], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf631, arg142_1, buf632, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg142_1
        buf634 = reinterpret_tensor(buf406, (32, 11, 2048), (22528, 2048, 1), 0); del buf406  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_95, hidden_states_103, hidden_states_111, pow_15, variance_14, add_196, rsqrt_14, hidden_states_113, hidden_states_114], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf497, buf542, buf587, buf632, arg143_1, buf634, 352, 2048, grid=grid(352), stream=stream0)
        del arg143_1
        buf635 = buf590; del buf590  # reuse
        # Topologically Sorted Source Nodes: [linear_56], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf634, arg144_1, buf635, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg144_1
        buf636 = reinterpret_tensor(buf631, (32, 4096, 11), (45056, 11, 1), 0); del buf631  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_116], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf635, arg4_1, buf636, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_116, conv1d_14], Original ATen: [aten.mul, aten.convolution]
        buf637 = extern_kernels.convolution(buf636, arg145_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf637, (32, 4096, 14), (57344, 14, 1))
        del arg145_1
        buf638 = reinterpret_tensor(buf636, (32, 11, 4096), (45056, 4096, 1), 0); del buf636  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_14], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf637, arg146_1, arg4_1, buf638, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf639 = buf594; del buf594  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_14], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf638, arg147_1, buf639, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg147_1
        buf640 = reinterpret_tensor(buf638, (352, 4096), (4096, 1), 0); del buf638  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf639, arg148_1, buf640, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg148_1
        buf641 = buf596; del buf596  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_14, deltaB_u_14], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf640, arg149_1, buf639, buf637, arg146_1, arg4_1, buf641, 23068672, grid=grid(23068672), stream=stream0)
        buf642 = buf617; del buf617  # reuse
        buf644 = buf615; del buf615  # reuse
        buf646 = buf613; del buf613  # reuse
        buf648 = buf611; del buf611  # reuse
        buf650 = buf609; del buf609  # reuse
        buf652 = buf607; del buf607  # reuse
        buf654 = buf605; del buf605  # reuse
        buf656 = buf603; del buf603  # reuse
        buf658 = buf601; del buf601  # reuse
        buf660 = buf599; del buf599  # reuse
        buf662 = buf597; del buf597  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_168, mul_287, ssm_state_169, mul_288, ssm_state_170, mul_289, ssm_state_171, mul_290, ssm_state_172, mul_291, ssm_state_173, mul_292, ssm_state_174, mul_293, ssm_state_175, mul_294, ssm_state_176, mul_295, ssm_state_177, mul_296, ssm_state_178, mul_297, ssm_state_179], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg150_1, buf640, arg149_1, buf641, buf642, buf644, buf646, buf648, buf650, buf652, buf654, buf656, buf658, buf660, buf662, 2097152, grid=grid(2097152), stream=stream0)
        del arg149_1
        del arg150_1
        buf643 = buf618; del buf618  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_168, mul_287, ssm_state_169, scan_output_196], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf642, buf639, buf643, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf645 = buf616; del buf616  # reuse
        # Topologically Sorted Source Nodes: [scan_output_197], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf644, buf639, buf645, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf647 = buf614; del buf614  # reuse
        # Topologically Sorted Source Nodes: [scan_output_198], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf646, buf639, buf647, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf649 = buf612; del buf612  # reuse
        # Topologically Sorted Source Nodes: [scan_output_199], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf648, buf639, buf649, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf651 = buf610; del buf610  # reuse
        # Topologically Sorted Source Nodes: [scan_output_200], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf650, buf639, buf651, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf653 = buf608; del buf608  # reuse
        # Topologically Sorted Source Nodes: [scan_output_201], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf652, buf639, buf653, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf655 = buf606; del buf606  # reuse
        # Topologically Sorted Source Nodes: [scan_output_202], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf654, buf639, buf655, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf657 = buf604; del buf604  # reuse
        # Topologically Sorted Source Nodes: [scan_output_203], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf656, buf639, buf657, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf659 = buf602; del buf602  # reuse
        # Topologically Sorted Source Nodes: [scan_output_204], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf658, buf639, buf659, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf661 = buf600; del buf600  # reuse
        # Topologically Sorted Source Nodes: [scan_output_205], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf660, buf639, buf661, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf663 = buf598; del buf598  # reuse
        # Topologically Sorted Source Nodes: [mul_297, ssm_state_179, scan_output_206], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf662, buf639, buf663, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf675 = reinterpret_tensor(buf640, (32, 4096, 11), (45056, 11, 1), 0); del buf640  # reuse
        buf664 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf643, buf664, 131072, grid=grid(131072), stream=stream0)
        buf665 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf645, buf665, 131072, grid=grid(131072), stream=stream0)
        buf666 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf647, buf666, 131072, grid=grid(131072), stream=stream0)
        buf667 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf649, buf667, 131072, grid=grid(131072), stream=stream0)
        buf668 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf651, buf668, 131072, grid=grid(131072), stream=stream0)
        buf669 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf653, buf669, 131072, grid=grid(131072), stream=stream0)
        buf670 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf655, buf670, 131072, grid=grid(131072), stream=stream0)
        buf671 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf657, buf671, 131072, grid=grid(131072), stream=stream0)
        buf672 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf659, buf672, 131072, grid=grid(131072), stream=stream0)
        buf673 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf661, buf673, 131072, grid=grid(131072), stream=stream0)
        buf674 = reinterpret_tensor(buf675, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_207], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf663, buf674, 131072, grid=grid(131072), stream=stream0)
        buf676 = reinterpret_tensor(buf630, (32, 11, 4096), (45056, 4096, 1), 0); del buf630  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_14], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf675, buf637, arg146_1, arg4_1, arg151_1, buf635, buf676, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg146_1
        del arg151_1
        del buf637
        del buf664
        del buf665
        del buf666
        del buf667
        del buf668
        del buf669
        del buf670
        del buf671
        del buf672
        del buf673
        del buf674
        buf677 = reinterpret_tensor(buf634, (352, 2048), (2048, 1), 0); del buf634  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_14], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf676, arg152_1, buf677, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg152_1
        buf678 = buf497; del buf497  # reuse
        buf680 = reinterpret_tensor(buf361, (32, 11, 2048), (22528, 2048, 1), 0); del buf361  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_95, hidden_states_103, hidden_states_111, hidden_states_119, pow_16, variance_15, add_210, rsqrt_15, hidden_states_121, hidden_states_122], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(buf678, buf542, buf587, buf632, buf677, arg153_1, buf680, 352, 2048, grid=grid(352), stream=stream0)
        del arg153_1
        buf681 = buf635; del buf635  # reuse
        # Topologically Sorted Source Nodes: [linear_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf680, arg154_1, buf681, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg154_1
        buf682 = reinterpret_tensor(buf676, (32, 4096, 11), (45056, 11, 1), 0); del buf676  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_124], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf681, arg4_1, buf682, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_124, conv1d_15], Original ATen: [aten.mul, aten.convolution]
        buf683 = extern_kernels.convolution(buf682, arg155_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf683, (32, 4096, 14), (57344, 14, 1))
        del arg155_1
        buf684 = reinterpret_tensor(buf682, (32, 11, 4096), (45056, 4096, 1), 0); del buf682  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_15], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf683, arg156_1, arg4_1, buf684, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf685 = buf639; del buf639  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf684, arg157_1, buf685, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg157_1
        buf686 = reinterpret_tensor(buf684, (352, 4096), (4096, 1), 0); del buf684  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf685, arg158_1, buf686, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg158_1
        buf687 = buf641; del buf641  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_15, deltaB_u_15], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf686, arg159_1, buf685, buf683, arg156_1, arg4_1, buf687, 23068672, grid=grid(23068672), stream=stream0)
        buf688 = buf662; del buf662  # reuse
        buf690 = buf660; del buf660  # reuse
        buf692 = buf658; del buf658  # reuse
        buf694 = buf656; del buf656  # reuse
        buf696 = buf654; del buf654  # reuse
        buf698 = buf652; del buf652  # reuse
        buf700 = buf650; del buf650  # reuse
        buf702 = buf648; del buf648  # reuse
        buf704 = buf646; del buf646  # reuse
        buf706 = buf644; del buf644  # reuse
        buf708 = buf642; del buf642  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_180, mul_307, ssm_state_181, mul_308, ssm_state_182, mul_309, ssm_state_183, mul_310, ssm_state_184, mul_311, ssm_state_185, mul_312, ssm_state_186, mul_313, ssm_state_187, mul_314, ssm_state_188, mul_315, ssm_state_189, mul_316, ssm_state_190, mul_317, ssm_state_191], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg160_1, buf686, arg159_1, buf687, buf688, buf690, buf692, buf694, buf696, buf698, buf700, buf702, buf704, buf706, buf708, 2097152, grid=grid(2097152), stream=stream0)
        del arg159_1
        del arg160_1
        buf689 = buf663; del buf663  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_180, mul_307, ssm_state_181, scan_output_210], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf688, buf685, buf689, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf691 = buf661; del buf661  # reuse
        # Topologically Sorted Source Nodes: [scan_output_211], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf690, buf685, buf691, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf693 = buf659; del buf659  # reuse
        # Topologically Sorted Source Nodes: [scan_output_212], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf692, buf685, buf693, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf695 = buf657; del buf657  # reuse
        # Topologically Sorted Source Nodes: [scan_output_213], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf694, buf685, buf695, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf697 = buf655; del buf655  # reuse
        # Topologically Sorted Source Nodes: [scan_output_214], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf696, buf685, buf697, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf699 = buf653; del buf653  # reuse
        # Topologically Sorted Source Nodes: [scan_output_215], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf698, buf685, buf699, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf701 = buf651; del buf651  # reuse
        # Topologically Sorted Source Nodes: [scan_output_216], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf700, buf685, buf701, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf703 = buf649; del buf649  # reuse
        # Topologically Sorted Source Nodes: [scan_output_217], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf702, buf685, buf703, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf705 = buf647; del buf647  # reuse
        # Topologically Sorted Source Nodes: [scan_output_218], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf704, buf685, buf705, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf707 = buf645; del buf645  # reuse
        # Topologically Sorted Source Nodes: [scan_output_219], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf706, buf685, buf707, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf709 = buf643; del buf643  # reuse
        # Topologically Sorted Source Nodes: [mul_317, ssm_state_191, scan_output_220], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf708, buf685, buf709, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf721 = reinterpret_tensor(buf686, (32, 4096, 11), (45056, 11, 1), 0); del buf686  # reuse
        buf710 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf689, buf710, 131072, grid=grid(131072), stream=stream0)
        buf711 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf691, buf711, 131072, grid=grid(131072), stream=stream0)
        buf712 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf693, buf712, 131072, grid=grid(131072), stream=stream0)
        buf713 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf695, buf713, 131072, grid=grid(131072), stream=stream0)
        buf714 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf697, buf714, 131072, grid=grid(131072), stream=stream0)
        buf715 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf699, buf715, 131072, grid=grid(131072), stream=stream0)
        buf716 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf701, buf716, 131072, grid=grid(131072), stream=stream0)
        buf717 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf703, buf717, 131072, grid=grid(131072), stream=stream0)
        buf718 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf705, buf718, 131072, grid=grid(131072), stream=stream0)
        buf719 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf707, buf719, 131072, grid=grid(131072), stream=stream0)
        buf720 = reinterpret_tensor(buf721, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_221], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf709, buf720, 131072, grid=grid(131072), stream=stream0)
        buf722 = reinterpret_tensor(buf675, (32, 11, 4096), (45056, 4096, 1), 0); del buf675  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_15], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf721, buf683, arg156_1, arg4_1, arg161_1, buf681, buf722, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg156_1
        del arg161_1
        del buf683
        del buf710
        del buf711
        del buf712
        del buf713
        del buf714
        del buf715
        del buf716
        del buf717
        del buf718
        del buf719
        del buf720
        buf723 = reinterpret_tensor(buf680, (352, 2048), (2048, 1), 0); del buf680  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf722, arg162_1, buf723, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg162_1
        buf725 = reinterpret_tensor(buf677, (32, 11, 2048), (22528, 2048, 1), 0); del buf677  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_127, pow_17, variance_16, add_224, rsqrt_16, hidden_states_129, hidden_states_130], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf678, buf723, arg163_1, buf725, 352, 2048, grid=grid(352), stream=stream0)
        del arg163_1
        buf726 = buf681; del buf681  # reuse
        # Topologically Sorted Source Nodes: [linear_64], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf725, arg164_1, buf726, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg164_1
        buf727 = reinterpret_tensor(buf722, (32, 4096, 11), (45056, 11, 1), 0); del buf722  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_132], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf726, arg4_1, buf727, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_132, conv1d_16], Original ATen: [aten.mul, aten.convolution]
        buf728 = extern_kernels.convolution(buf727, arg165_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf728, (32, 4096, 14), (57344, 14, 1))
        del arg165_1
        buf729 = reinterpret_tensor(buf727, (32, 11, 4096), (45056, 4096, 1), 0); del buf727  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_16], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf728, arg166_1, arg4_1, buf729, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf730 = buf685; del buf685  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf729, arg167_1, buf730, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg167_1
        buf731 = reinterpret_tensor(buf729, (352, 4096), (4096, 1), 0); del buf729  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf730, arg168_1, buf731, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg168_1
        buf732 = buf687; del buf687  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_16, deltaB_u_16], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf731, arg169_1, buf730, buf728, arg166_1, arg4_1, buf732, 23068672, grid=grid(23068672), stream=stream0)
        buf733 = buf708; del buf708  # reuse
        buf735 = buf706; del buf706  # reuse
        buf737 = buf704; del buf704  # reuse
        buf739 = buf702; del buf702  # reuse
        buf741 = buf700; del buf700  # reuse
        buf743 = buf698; del buf698  # reuse
        buf745 = buf696; del buf696  # reuse
        buf747 = buf694; del buf694  # reuse
        buf749 = buf692; del buf692  # reuse
        buf751 = buf690; del buf690  # reuse
        buf753 = buf688; del buf688  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_192, mul_327, ssm_state_193, mul_328, ssm_state_194, mul_329, ssm_state_195, mul_330, ssm_state_196, mul_331, ssm_state_197, mul_332, ssm_state_198, mul_333, ssm_state_199, mul_334, ssm_state_200, mul_335, ssm_state_201, mul_336, ssm_state_202, mul_337, ssm_state_203], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg170_1, buf731, arg169_1, buf732, buf733, buf735, buf737, buf739, buf741, buf743, buf745, buf747, buf749, buf751, buf753, 2097152, grid=grid(2097152), stream=stream0)
        del arg169_1
        del arg170_1
        buf734 = buf709; del buf709  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_192, mul_327, ssm_state_193, scan_output_224], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf733, buf730, buf734, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf736 = buf707; del buf707  # reuse
        # Topologically Sorted Source Nodes: [scan_output_225], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf735, buf730, buf736, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf738 = buf705; del buf705  # reuse
        # Topologically Sorted Source Nodes: [scan_output_226], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf737, buf730, buf738, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf740 = buf703; del buf703  # reuse
        # Topologically Sorted Source Nodes: [scan_output_227], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf739, buf730, buf740, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf742 = buf701; del buf701  # reuse
        # Topologically Sorted Source Nodes: [scan_output_228], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf741, buf730, buf742, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf744 = buf699; del buf699  # reuse
        # Topologically Sorted Source Nodes: [scan_output_229], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf743, buf730, buf744, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf746 = buf697; del buf697  # reuse
        # Topologically Sorted Source Nodes: [scan_output_230], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf745, buf730, buf746, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf748 = buf695; del buf695  # reuse
        # Topologically Sorted Source Nodes: [scan_output_231], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf747, buf730, buf748, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf750 = buf693; del buf693  # reuse
        # Topologically Sorted Source Nodes: [scan_output_232], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf749, buf730, buf750, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf752 = buf691; del buf691  # reuse
        # Topologically Sorted Source Nodes: [scan_output_233], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf751, buf730, buf752, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf754 = buf689; del buf689  # reuse
        # Topologically Sorted Source Nodes: [mul_337, ssm_state_203, scan_output_234], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf753, buf730, buf754, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf766 = reinterpret_tensor(buf731, (32, 4096, 11), (45056, 11, 1), 0); del buf731  # reuse
        buf755 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf734, buf755, 131072, grid=grid(131072), stream=stream0)
        buf756 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf736, buf756, 131072, grid=grid(131072), stream=stream0)
        buf757 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf738, buf757, 131072, grid=grid(131072), stream=stream0)
        buf758 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf740, buf758, 131072, grid=grid(131072), stream=stream0)
        buf759 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf742, buf759, 131072, grid=grid(131072), stream=stream0)
        buf760 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf744, buf760, 131072, grid=grid(131072), stream=stream0)
        buf761 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf746, buf761, 131072, grid=grid(131072), stream=stream0)
        buf762 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf748, buf762, 131072, grid=grid(131072), stream=stream0)
        buf763 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf750, buf763, 131072, grid=grid(131072), stream=stream0)
        buf764 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf752, buf764, 131072, grid=grid(131072), stream=stream0)
        buf765 = reinterpret_tensor(buf766, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_235], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf754, buf765, 131072, grid=grid(131072), stream=stream0)
        buf767 = reinterpret_tensor(buf721, (32, 11, 4096), (45056, 4096, 1), 0); del buf721  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_16], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf766, buf728, arg166_1, arg4_1, arg171_1, buf726, buf767, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg166_1
        del arg171_1
        del buf728
        del buf755
        del buf756
        del buf757
        del buf758
        del buf759
        del buf760
        del buf761
        del buf762
        del buf763
        del buf764
        del buf765
        buf768 = reinterpret_tensor(buf725, (352, 2048), (2048, 1), 0); del buf725  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf767, arg172_1, buf768, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg172_1
        buf770 = reinterpret_tensor(buf632, (32, 11, 2048), (22528, 2048, 1), 0); del buf632  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_127, hidden_states_135, pow_18, variance_17, add_238, rsqrt_17, hidden_states_137, hidden_states_138], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf678, buf723, buf768, arg173_1, buf770, 352, 2048, grid=grid(352), stream=stream0)
        del arg173_1
        buf771 = buf726; del buf726  # reuse
        # Topologically Sorted Source Nodes: [linear_68], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf770, arg174_1, buf771, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg174_1
        buf772 = reinterpret_tensor(buf767, (32, 4096, 11), (45056, 11, 1), 0); del buf767  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_140], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf771, arg4_1, buf772, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_140, conv1d_17], Original ATen: [aten.mul, aten.convolution]
        buf773 = extern_kernels.convolution(buf772, arg175_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf773, (32, 4096, 14), (57344, 14, 1))
        del arg175_1
        buf774 = reinterpret_tensor(buf772, (32, 11, 4096), (45056, 4096, 1), 0); del buf772  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_17], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf773, arg176_1, arg4_1, buf774, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf775 = buf730; del buf730  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_17], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf774, arg177_1, buf775, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg177_1
        buf776 = reinterpret_tensor(buf774, (352, 4096), (4096, 1), 0); del buf774  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_34], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf775, arg178_1, buf776, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg178_1
        buf777 = buf732; del buf732  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_17, deltaB_u_17], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf776, arg179_1, buf775, buf773, arg176_1, arg4_1, buf777, 23068672, grid=grid(23068672), stream=stream0)
        buf778 = buf753; del buf753  # reuse
        buf780 = buf751; del buf751  # reuse
        buf782 = buf749; del buf749  # reuse
        buf784 = buf747; del buf747  # reuse
        buf786 = buf745; del buf745  # reuse
        buf788 = buf743; del buf743  # reuse
        buf790 = buf741; del buf741  # reuse
        buf792 = buf739; del buf739  # reuse
        buf794 = buf737; del buf737  # reuse
        buf796 = buf735; del buf735  # reuse
        buf798 = buf733; del buf733  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_204, mul_347, ssm_state_205, mul_348, ssm_state_206, mul_349, ssm_state_207, mul_350, ssm_state_208, mul_351, ssm_state_209, mul_352, ssm_state_210, mul_353, ssm_state_211, mul_354, ssm_state_212, mul_355, ssm_state_213, mul_356, ssm_state_214, mul_357, ssm_state_215], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg180_1, buf776, arg179_1, buf777, buf778, buf780, buf782, buf784, buf786, buf788, buf790, buf792, buf794, buf796, buf798, 2097152, grid=grid(2097152), stream=stream0)
        del arg179_1
        del arg180_1
        buf779 = buf754; del buf754  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_204, mul_347, ssm_state_205, scan_output_238], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf778, buf775, buf779, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf781 = buf752; del buf752  # reuse
        # Topologically Sorted Source Nodes: [scan_output_239], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf780, buf775, buf781, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf783 = buf750; del buf750  # reuse
        # Topologically Sorted Source Nodes: [scan_output_240], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf782, buf775, buf783, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf785 = buf748; del buf748  # reuse
        # Topologically Sorted Source Nodes: [scan_output_241], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf784, buf775, buf785, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf787 = buf746; del buf746  # reuse
        # Topologically Sorted Source Nodes: [scan_output_242], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf786, buf775, buf787, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf789 = buf744; del buf744  # reuse
        # Topologically Sorted Source Nodes: [scan_output_243], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf788, buf775, buf789, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf791 = buf742; del buf742  # reuse
        # Topologically Sorted Source Nodes: [scan_output_244], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf790, buf775, buf791, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf793 = buf740; del buf740  # reuse
        # Topologically Sorted Source Nodes: [scan_output_245], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf792, buf775, buf793, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf795 = buf738; del buf738  # reuse
        # Topologically Sorted Source Nodes: [scan_output_246], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf794, buf775, buf795, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf797 = buf736; del buf736  # reuse
        # Topologically Sorted Source Nodes: [scan_output_247], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf796, buf775, buf797, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf799 = buf734; del buf734  # reuse
        # Topologically Sorted Source Nodes: [mul_357, ssm_state_215, scan_output_248], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf798, buf775, buf799, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf811 = reinterpret_tensor(buf776, (32, 4096, 11), (45056, 11, 1), 0); del buf776  # reuse
        buf800 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf779, buf800, 131072, grid=grid(131072), stream=stream0)
        buf801 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf781, buf801, 131072, grid=grid(131072), stream=stream0)
        buf802 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf783, buf802, 131072, grid=grid(131072), stream=stream0)
        buf803 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf785, buf803, 131072, grid=grid(131072), stream=stream0)
        buf804 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf787, buf804, 131072, grid=grid(131072), stream=stream0)
        buf805 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf789, buf805, 131072, grid=grid(131072), stream=stream0)
        buf806 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf791, buf806, 131072, grid=grid(131072), stream=stream0)
        buf807 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf793, buf807, 131072, grid=grid(131072), stream=stream0)
        buf808 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf795, buf808, 131072, grid=grid(131072), stream=stream0)
        buf809 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf797, buf809, 131072, grid=grid(131072), stream=stream0)
        buf810 = reinterpret_tensor(buf811, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_249], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf799, buf810, 131072, grid=grid(131072), stream=stream0)
        buf812 = reinterpret_tensor(buf766, (32, 11, 4096), (45056, 4096, 1), 0); del buf766  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_17], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf811, buf773, arg176_1, arg4_1, arg181_1, buf771, buf812, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg176_1
        del arg181_1
        del buf773
        del buf800
        del buf801
        del buf802
        del buf803
        del buf804
        del buf805
        del buf806
        del buf807
        del buf808
        del buf809
        del buf810
        buf813 = reinterpret_tensor(buf770, (352, 2048), (2048, 1), 0); del buf770  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_17], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf812, arg182_1, buf813, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg182_1
        buf815 = reinterpret_tensor(buf587, (32, 11, 2048), (22528, 2048, 1), 0); del buf587  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_127, hidden_states_135, hidden_states_143, pow_19, variance_18, add_252, rsqrt_18, hidden_states_145, hidden_states_146], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf678, buf723, buf768, buf813, arg183_1, buf815, 352, 2048, grid=grid(352), stream=stream0)
        del arg183_1
        buf816 = buf771; del buf771  # reuse
        # Topologically Sorted Source Nodes: [linear_72], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf815, arg184_1, buf816, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg184_1
        buf817 = reinterpret_tensor(buf812, (32, 4096, 11), (45056, 11, 1), 0); del buf812  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_148], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf816, arg4_1, buf817, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_148, conv1d_18], Original ATen: [aten.mul, aten.convolution]
        buf818 = extern_kernels.convolution(buf817, arg185_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf818, (32, 4096, 14), (57344, 14, 1))
        del arg185_1
        buf819 = reinterpret_tensor(buf817, (32, 11, 4096), (45056, 4096, 1), 0); del buf817  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_18], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf818, arg186_1, arg4_1, buf819, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf820 = buf775; del buf775  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf819, arg187_1, buf820, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg187_1
        buf821 = reinterpret_tensor(buf819, (352, 4096), (4096, 1), 0); del buf819  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf820, arg188_1, buf821, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg188_1
        buf822 = buf777; del buf777  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_18, deltaB_u_18], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf821, arg189_1, buf820, buf818, arg186_1, arg4_1, buf822, 23068672, grid=grid(23068672), stream=stream0)
        buf823 = buf798; del buf798  # reuse
        buf825 = buf796; del buf796  # reuse
        buf827 = buf794; del buf794  # reuse
        buf829 = buf792; del buf792  # reuse
        buf831 = buf790; del buf790  # reuse
        buf833 = buf788; del buf788  # reuse
        buf835 = buf786; del buf786  # reuse
        buf837 = buf784; del buf784  # reuse
        buf839 = buf782; del buf782  # reuse
        buf841 = buf780; del buf780  # reuse
        buf843 = buf778; del buf778  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_216, mul_367, ssm_state_217, mul_368, ssm_state_218, mul_369, ssm_state_219, mul_370, ssm_state_220, mul_371, ssm_state_221, mul_372, ssm_state_222, mul_373, ssm_state_223, mul_374, ssm_state_224, mul_375, ssm_state_225, mul_376, ssm_state_226, mul_377, ssm_state_227], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg190_1, buf821, arg189_1, buf822, buf823, buf825, buf827, buf829, buf831, buf833, buf835, buf837, buf839, buf841, buf843, 2097152, grid=grid(2097152), stream=stream0)
        del arg189_1
        del arg190_1
        buf824 = buf799; del buf799  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_216, mul_367, ssm_state_217, scan_output_252], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf823, buf820, buf824, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf826 = buf797; del buf797  # reuse
        # Topologically Sorted Source Nodes: [scan_output_253], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf825, buf820, buf826, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf828 = buf795; del buf795  # reuse
        # Topologically Sorted Source Nodes: [scan_output_254], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf827, buf820, buf828, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf830 = buf793; del buf793  # reuse
        # Topologically Sorted Source Nodes: [scan_output_255], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf829, buf820, buf830, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf832 = buf791; del buf791  # reuse
        # Topologically Sorted Source Nodes: [scan_output_256], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf831, buf820, buf832, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf834 = buf789; del buf789  # reuse
        # Topologically Sorted Source Nodes: [scan_output_257], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf833, buf820, buf834, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf836 = buf787; del buf787  # reuse
        # Topologically Sorted Source Nodes: [scan_output_258], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf835, buf820, buf836, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf838 = buf785; del buf785  # reuse
        # Topologically Sorted Source Nodes: [scan_output_259], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf837, buf820, buf838, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf840 = buf783; del buf783  # reuse
        # Topologically Sorted Source Nodes: [scan_output_260], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf839, buf820, buf840, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf842 = buf781; del buf781  # reuse
        # Topologically Sorted Source Nodes: [scan_output_261], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf841, buf820, buf842, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf844 = buf779; del buf779  # reuse
        # Topologically Sorted Source Nodes: [mul_377, ssm_state_227, scan_output_262], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf843, buf820, buf844, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf856 = reinterpret_tensor(buf821, (32, 4096, 11), (45056, 11, 1), 0); del buf821  # reuse
        buf845 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf824, buf845, 131072, grid=grid(131072), stream=stream0)
        buf846 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf826, buf846, 131072, grid=grid(131072), stream=stream0)
        buf847 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf828, buf847, 131072, grid=grid(131072), stream=stream0)
        buf848 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf830, buf848, 131072, grid=grid(131072), stream=stream0)
        buf849 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf832, buf849, 131072, grid=grid(131072), stream=stream0)
        buf850 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf834, buf850, 131072, grid=grid(131072), stream=stream0)
        buf851 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf836, buf851, 131072, grid=grid(131072), stream=stream0)
        buf852 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf838, buf852, 131072, grid=grid(131072), stream=stream0)
        buf853 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf840, buf853, 131072, grid=grid(131072), stream=stream0)
        buf854 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf842, buf854, 131072, grid=grid(131072), stream=stream0)
        buf855 = reinterpret_tensor(buf856, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_263], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf844, buf855, 131072, grid=grid(131072), stream=stream0)
        buf857 = reinterpret_tensor(buf811, (32, 11, 4096), (45056, 4096, 1), 0); del buf811  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_18], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf856, buf818, arg186_1, arg4_1, arg191_1, buf816, buf857, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg186_1
        del arg191_1
        del buf818
        del buf845
        del buf846
        del buf847
        del buf848
        del buf849
        del buf850
        del buf851
        del buf852
        del buf853
        del buf854
        del buf855
        buf858 = reinterpret_tensor(buf815, (352, 2048), (2048, 1), 0); del buf815  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf857, arg192_1, buf858, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg192_1
        buf859 = buf678; del buf678  # reuse
        buf861 = reinterpret_tensor(buf542, (32, 11, 2048), (22528, 2048, 1), 0); del buf542  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_127, hidden_states_135, hidden_states_143, hidden_states_151, pow_20, variance_19, add_266, rsqrt_19, hidden_states_153, hidden_states_154], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(buf859, buf723, buf768, buf813, buf858, arg193_1, buf861, 352, 2048, grid=grid(352), stream=stream0)
        del arg193_1
        buf862 = buf816; del buf816  # reuse
        # Topologically Sorted Source Nodes: [linear_76], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf861, arg194_1, buf862, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg194_1
        buf863 = reinterpret_tensor(buf857, (32, 4096, 11), (45056, 11, 1), 0); del buf857  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_156], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf862, arg4_1, buf863, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_156, conv1d_19], Original ATen: [aten.mul, aten.convolution]
        buf864 = extern_kernels.convolution(buf863, arg195_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf864, (32, 4096, 14), (57344, 14, 1))
        del arg195_1
        buf865 = reinterpret_tensor(buf863, (32, 11, 4096), (45056, 4096, 1), 0); del buf863  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_19], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf864, arg196_1, arg4_1, buf865, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf866 = buf820; del buf820  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf865, arg197_1, buf866, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg197_1
        buf867 = reinterpret_tensor(buf865, (352, 4096), (4096, 1), 0); del buf865  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_38], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf866, arg198_1, buf867, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg198_1
        buf868 = buf822; del buf822  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_19, deltaB_u_19], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf867, arg199_1, buf866, buf864, arg196_1, arg4_1, buf868, 23068672, grid=grid(23068672), stream=stream0)
        buf869 = buf843; del buf843  # reuse
        buf871 = buf841; del buf841  # reuse
        buf873 = buf839; del buf839  # reuse
        buf875 = buf837; del buf837  # reuse
        buf877 = buf835; del buf835  # reuse
        buf879 = buf833; del buf833  # reuse
        buf881 = buf831; del buf831  # reuse
        buf883 = buf829; del buf829  # reuse
        buf885 = buf827; del buf827  # reuse
        buf887 = buf825; del buf825  # reuse
        buf889 = buf823; del buf823  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_228, mul_387, ssm_state_229, mul_388, ssm_state_230, mul_389, ssm_state_231, mul_390, ssm_state_232, mul_391, ssm_state_233, mul_392, ssm_state_234, mul_393, ssm_state_235, mul_394, ssm_state_236, mul_395, ssm_state_237, mul_396, ssm_state_238, mul_397, ssm_state_239], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg200_1, buf867, arg199_1, buf868, buf869, buf871, buf873, buf875, buf877, buf879, buf881, buf883, buf885, buf887, buf889, 2097152, grid=grid(2097152), stream=stream0)
        del arg199_1
        del arg200_1
        buf870 = buf844; del buf844  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_228, mul_387, ssm_state_229, scan_output_266], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf869, buf866, buf870, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf872 = buf842; del buf842  # reuse
        # Topologically Sorted Source Nodes: [scan_output_267], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf871, buf866, buf872, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf874 = buf840; del buf840  # reuse
        # Topologically Sorted Source Nodes: [scan_output_268], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf873, buf866, buf874, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf876 = buf838; del buf838  # reuse
        # Topologically Sorted Source Nodes: [scan_output_269], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf875, buf866, buf876, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf878 = buf836; del buf836  # reuse
        # Topologically Sorted Source Nodes: [scan_output_270], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf877, buf866, buf878, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf880 = buf834; del buf834  # reuse
        # Topologically Sorted Source Nodes: [scan_output_271], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf879, buf866, buf880, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf882 = buf832; del buf832  # reuse
        # Topologically Sorted Source Nodes: [scan_output_272], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf881, buf866, buf882, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf884 = buf830; del buf830  # reuse
        # Topologically Sorted Source Nodes: [scan_output_273], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf883, buf866, buf884, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf886 = buf828; del buf828  # reuse
        # Topologically Sorted Source Nodes: [scan_output_274], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf885, buf866, buf886, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf888 = buf826; del buf826  # reuse
        # Topologically Sorted Source Nodes: [scan_output_275], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf887, buf866, buf888, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf890 = buf824; del buf824  # reuse
        # Topologically Sorted Source Nodes: [mul_397, ssm_state_239, scan_output_276], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf889, buf866, buf890, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf902 = reinterpret_tensor(buf867, (32, 4096, 11), (45056, 11, 1), 0); del buf867  # reuse
        buf891 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf870, buf891, 131072, grid=grid(131072), stream=stream0)
        buf892 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf872, buf892, 131072, grid=grid(131072), stream=stream0)
        buf893 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf874, buf893, 131072, grid=grid(131072), stream=stream0)
        buf894 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf876, buf894, 131072, grid=grid(131072), stream=stream0)
        buf895 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf878, buf895, 131072, grid=grid(131072), stream=stream0)
        buf896 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf880, buf896, 131072, grid=grid(131072), stream=stream0)
        buf897 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf882, buf897, 131072, grid=grid(131072), stream=stream0)
        buf898 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf884, buf898, 131072, grid=grid(131072), stream=stream0)
        buf899 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf886, buf899, 131072, grid=grid(131072), stream=stream0)
        buf900 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf888, buf900, 131072, grid=grid(131072), stream=stream0)
        buf901 = reinterpret_tensor(buf902, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_277], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf890, buf901, 131072, grid=grid(131072), stream=stream0)
        buf903 = reinterpret_tensor(buf856, (32, 11, 4096), (45056, 4096, 1), 0); del buf856  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_19], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf902, buf864, arg196_1, arg4_1, arg201_1, buf862, buf903, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg196_1
        del arg201_1
        del buf864
        del buf891
        del buf892
        del buf893
        del buf894
        del buf895
        del buf896
        del buf897
        del buf898
        del buf899
        del buf900
        del buf901
        buf904 = reinterpret_tensor(buf861, (352, 2048), (2048, 1), 0); del buf861  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf903, arg202_1, buf904, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg202_1
        buf906 = reinterpret_tensor(buf858, (32, 11, 2048), (22528, 2048, 1), 0); del buf858  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, pow_21, variance_20, add_280, rsqrt_20, hidden_states_161, hidden_states_162], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf859, buf904, arg203_1, buf906, 352, 2048, grid=grid(352), stream=stream0)
        del arg203_1
        buf907 = buf862; del buf862  # reuse
        # Topologically Sorted Source Nodes: [linear_80], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf906, arg204_1, buf907, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg204_1
        buf908 = reinterpret_tensor(buf903, (32, 4096, 11), (45056, 11, 1), 0); del buf903  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_164], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf907, arg4_1, buf908, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_164, conv1d_20], Original ATen: [aten.mul, aten.convolution]
        buf909 = extern_kernels.convolution(buf908, arg205_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf909, (32, 4096, 14), (57344, 14, 1))
        del arg205_1
        buf910 = reinterpret_tensor(buf908, (32, 11, 4096), (45056, 4096, 1), 0); del buf908  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_20], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf909, arg206_1, arg4_1, buf910, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf911 = buf866; del buf866  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf910, arg207_1, buf911, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg207_1
        buf912 = reinterpret_tensor(buf910, (352, 4096), (4096, 1), 0); del buf910  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf911, arg208_1, buf912, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg208_1
        buf913 = buf868; del buf868  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_20, deltaB_u_20], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf912, arg209_1, buf911, buf909, arg206_1, arg4_1, buf913, 23068672, grid=grid(23068672), stream=stream0)
        buf914 = buf889; del buf889  # reuse
        buf916 = buf887; del buf887  # reuse
        buf918 = buf885; del buf885  # reuse
        buf920 = buf883; del buf883  # reuse
        buf922 = buf881; del buf881  # reuse
        buf924 = buf879; del buf879  # reuse
        buf926 = buf877; del buf877  # reuse
        buf928 = buf875; del buf875  # reuse
        buf930 = buf873; del buf873  # reuse
        buf932 = buf871; del buf871  # reuse
        buf934 = buf869; del buf869  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_240, mul_407, ssm_state_241, mul_408, ssm_state_242, mul_409, ssm_state_243, mul_410, ssm_state_244, mul_411, ssm_state_245, mul_412, ssm_state_246, mul_413, ssm_state_247, mul_414, ssm_state_248, mul_415, ssm_state_249, mul_416, ssm_state_250, mul_417, ssm_state_251], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg210_1, buf912, arg209_1, buf913, buf914, buf916, buf918, buf920, buf922, buf924, buf926, buf928, buf930, buf932, buf934, 2097152, grid=grid(2097152), stream=stream0)
        del arg209_1
        del arg210_1
        buf915 = buf890; del buf890  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_240, mul_407, ssm_state_241, scan_output_280], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf914, buf911, buf915, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf917 = buf888; del buf888  # reuse
        # Topologically Sorted Source Nodes: [scan_output_281], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf916, buf911, buf917, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf919 = buf886; del buf886  # reuse
        # Topologically Sorted Source Nodes: [scan_output_282], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf918, buf911, buf919, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf921 = buf884; del buf884  # reuse
        # Topologically Sorted Source Nodes: [scan_output_283], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf920, buf911, buf921, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf923 = buf882; del buf882  # reuse
        # Topologically Sorted Source Nodes: [scan_output_284], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf922, buf911, buf923, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf925 = buf880; del buf880  # reuse
        # Topologically Sorted Source Nodes: [scan_output_285], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf924, buf911, buf925, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf927 = buf878; del buf878  # reuse
        # Topologically Sorted Source Nodes: [scan_output_286], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf926, buf911, buf927, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf929 = buf876; del buf876  # reuse
        # Topologically Sorted Source Nodes: [scan_output_287], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf928, buf911, buf929, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf931 = buf874; del buf874  # reuse
        # Topologically Sorted Source Nodes: [scan_output_288], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf930, buf911, buf931, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf933 = buf872; del buf872  # reuse
        # Topologically Sorted Source Nodes: [scan_output_289], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf932, buf911, buf933, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf935 = buf870; del buf870  # reuse
        # Topologically Sorted Source Nodes: [mul_417, ssm_state_251, scan_output_290], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf934, buf911, buf935, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf947 = reinterpret_tensor(buf912, (32, 4096, 11), (45056, 11, 1), 0); del buf912  # reuse
        buf936 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf915, buf936, 131072, grid=grid(131072), stream=stream0)
        buf937 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf917, buf937, 131072, grid=grid(131072), stream=stream0)
        buf938 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf919, buf938, 131072, grid=grid(131072), stream=stream0)
        buf939 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf921, buf939, 131072, grid=grid(131072), stream=stream0)
        buf940 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf923, buf940, 131072, grid=grid(131072), stream=stream0)
        buf941 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf925, buf941, 131072, grid=grid(131072), stream=stream0)
        buf942 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf927, buf942, 131072, grid=grid(131072), stream=stream0)
        buf943 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf929, buf943, 131072, grid=grid(131072), stream=stream0)
        buf944 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf931, buf944, 131072, grid=grid(131072), stream=stream0)
        buf945 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf933, buf945, 131072, grid=grid(131072), stream=stream0)
        buf946 = reinterpret_tensor(buf947, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_291], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf935, buf946, 131072, grid=grid(131072), stream=stream0)
        buf948 = reinterpret_tensor(buf902, (32, 11, 4096), (45056, 4096, 1), 0); del buf902  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_20], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf947, buf909, arg206_1, arg4_1, arg211_1, buf907, buf948, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg206_1
        del arg211_1
        del buf909
        del buf936
        del buf937
        del buf938
        del buf939
        del buf940
        del buf941
        del buf942
        del buf943
        del buf944
        del buf945
        del buf946
        buf949 = reinterpret_tensor(buf906, (352, 2048), (2048, 1), 0); del buf906  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf948, arg212_1, buf949, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg212_1
        buf951 = reinterpret_tensor(buf813, (32, 11, 2048), (22528, 2048, 1), 0); del buf813  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_167, pow_22, variance_21, add_294, rsqrt_21, hidden_states_169, hidden_states_170], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf859, buf904, buf949, arg213_1, buf951, 352, 2048, grid=grid(352), stream=stream0)
        del arg213_1
        buf952 = buf907; del buf907  # reuse
        # Topologically Sorted Source Nodes: [linear_84], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf951, arg214_1, buf952, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg214_1
        buf953 = reinterpret_tensor(buf948, (32, 4096, 11), (45056, 11, 1), 0); del buf948  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_172], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf952, arg4_1, buf953, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_172, conv1d_21], Original ATen: [aten.mul, aten.convolution]
        buf954 = extern_kernels.convolution(buf953, arg215_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf954, (32, 4096, 14), (57344, 14, 1))
        del arg215_1
        buf955 = reinterpret_tensor(buf953, (32, 11, 4096), (45056, 4096, 1), 0); del buf953  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_21], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf954, arg216_1, arg4_1, buf955, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf956 = buf911; del buf911  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_21], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf955, arg217_1, buf956, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg217_1
        buf957 = reinterpret_tensor(buf955, (352, 4096), (4096, 1), 0); del buf955  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_42], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf956, arg218_1, buf957, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg218_1
        buf958 = buf913; del buf913  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_21, deltaB_u_21], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf957, arg219_1, buf956, buf954, arg216_1, arg4_1, buf958, 23068672, grid=grid(23068672), stream=stream0)
        buf959 = buf934; del buf934  # reuse
        buf961 = buf932; del buf932  # reuse
        buf963 = buf930; del buf930  # reuse
        buf965 = buf928; del buf928  # reuse
        buf967 = buf926; del buf926  # reuse
        buf969 = buf924; del buf924  # reuse
        buf971 = buf922; del buf922  # reuse
        buf973 = buf920; del buf920  # reuse
        buf975 = buf918; del buf918  # reuse
        buf977 = buf916; del buf916  # reuse
        buf979 = buf914; del buf914  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_252, mul_427, ssm_state_253, mul_428, ssm_state_254, mul_429, ssm_state_255, mul_430, ssm_state_256, mul_431, ssm_state_257, mul_432, ssm_state_258, mul_433, ssm_state_259, mul_434, ssm_state_260, mul_435, ssm_state_261, mul_436, ssm_state_262, mul_437, ssm_state_263], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg220_1, buf957, arg219_1, buf958, buf959, buf961, buf963, buf965, buf967, buf969, buf971, buf973, buf975, buf977, buf979, 2097152, grid=grid(2097152), stream=stream0)
        del arg219_1
        del arg220_1
        buf960 = buf935; del buf935  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_252, mul_427, ssm_state_253, scan_output_294], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf959, buf956, buf960, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf962 = buf933; del buf933  # reuse
        # Topologically Sorted Source Nodes: [scan_output_295], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf961, buf956, buf962, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf964 = buf931; del buf931  # reuse
        # Topologically Sorted Source Nodes: [scan_output_296], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf963, buf956, buf964, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf966 = buf929; del buf929  # reuse
        # Topologically Sorted Source Nodes: [scan_output_297], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf965, buf956, buf966, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf968 = buf927; del buf927  # reuse
        # Topologically Sorted Source Nodes: [scan_output_298], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf967, buf956, buf968, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf970 = buf925; del buf925  # reuse
        # Topologically Sorted Source Nodes: [scan_output_299], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf969, buf956, buf970, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf972 = buf923; del buf923  # reuse
        # Topologically Sorted Source Nodes: [scan_output_300], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf971, buf956, buf972, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf974 = buf921; del buf921  # reuse
        # Topologically Sorted Source Nodes: [scan_output_301], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf973, buf956, buf974, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf976 = buf919; del buf919  # reuse
        # Topologically Sorted Source Nodes: [scan_output_302], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf975, buf956, buf976, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf978 = buf917; del buf917  # reuse
        # Topologically Sorted Source Nodes: [scan_output_303], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf977, buf956, buf978, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf980 = buf915; del buf915  # reuse
        # Topologically Sorted Source Nodes: [mul_437, ssm_state_263, scan_output_304], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf979, buf956, buf980, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf992 = reinterpret_tensor(buf957, (32, 4096, 11), (45056, 11, 1), 0); del buf957  # reuse
        buf981 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf960, buf981, 131072, grid=grid(131072), stream=stream0)
        buf982 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf962, buf982, 131072, grid=grid(131072), stream=stream0)
        buf983 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf964, buf983, 131072, grid=grid(131072), stream=stream0)
        buf984 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf966, buf984, 131072, grid=grid(131072), stream=stream0)
        buf985 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf968, buf985, 131072, grid=grid(131072), stream=stream0)
        buf986 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf970, buf986, 131072, grid=grid(131072), stream=stream0)
        buf987 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf972, buf987, 131072, grid=grid(131072), stream=stream0)
        buf988 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf974, buf988, 131072, grid=grid(131072), stream=stream0)
        buf989 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf976, buf989, 131072, grid=grid(131072), stream=stream0)
        buf990 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf978, buf990, 131072, grid=grid(131072), stream=stream0)
        buf991 = reinterpret_tensor(buf992, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_305], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf980, buf991, 131072, grid=grid(131072), stream=stream0)
        buf993 = reinterpret_tensor(buf947, (32, 11, 4096), (45056, 4096, 1), 0); del buf947  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_21], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf992, buf954, arg216_1, arg4_1, arg221_1, buf952, buf993, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg216_1
        del arg221_1
        del buf954
        del buf981
        del buf982
        del buf983
        del buf984
        del buf985
        del buf986
        del buf987
        del buf988
        del buf989
        del buf990
        del buf991
        buf994 = reinterpret_tensor(buf951, (352, 2048), (2048, 1), 0); del buf951  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_21], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf993, arg222_1, buf994, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg222_1
        buf996 = reinterpret_tensor(buf768, (32, 11, 2048), (22528, 2048, 1), 0); del buf768  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_167, hidden_states_175, pow_23, variance_22, add_308, rsqrt_22, hidden_states_177, hidden_states_178], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf859, buf904, buf949, buf994, arg223_1, buf996, 352, 2048, grid=grid(352), stream=stream0)
        del arg223_1
        buf997 = buf952; del buf952  # reuse
        # Topologically Sorted Source Nodes: [linear_88], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf996, arg224_1, buf997, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg224_1
        buf998 = reinterpret_tensor(buf993, (32, 4096, 11), (45056, 11, 1), 0); del buf993  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_180], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf997, arg4_1, buf998, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_180, conv1d_22], Original ATen: [aten.mul, aten.convolution]
        buf999 = extern_kernels.convolution(buf998, arg225_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf999, (32, 4096, 14), (57344, 14, 1))
        del arg225_1
        buf1000 = reinterpret_tensor(buf998, (32, 11, 4096), (45056, 4096, 1), 0); del buf998  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_22], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf999, arg226_1, arg4_1, buf1000, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1001 = buf956; del buf956  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_22], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1000, arg227_1, buf1001, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg227_1
        buf1002 = reinterpret_tensor(buf1000, (352, 4096), (4096, 1), 0); del buf1000  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1001, arg228_1, buf1002, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg228_1
        buf1003 = buf958; del buf958  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_22, deltaB_u_22], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1002, arg229_1, buf1001, buf999, arg226_1, arg4_1, buf1003, 23068672, grid=grid(23068672), stream=stream0)
        buf1004 = buf979; del buf979  # reuse
        buf1006 = buf977; del buf977  # reuse
        buf1008 = buf975; del buf975  # reuse
        buf1010 = buf973; del buf973  # reuse
        buf1012 = buf971; del buf971  # reuse
        buf1014 = buf969; del buf969  # reuse
        buf1016 = buf967; del buf967  # reuse
        buf1018 = buf965; del buf965  # reuse
        buf1020 = buf963; del buf963  # reuse
        buf1022 = buf961; del buf961  # reuse
        buf1024 = buf959; del buf959  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_264, mul_447, ssm_state_265, mul_448, ssm_state_266, mul_449, ssm_state_267, mul_450, ssm_state_268, mul_451, ssm_state_269, mul_452, ssm_state_270, mul_453, ssm_state_271, mul_454, ssm_state_272, mul_455, ssm_state_273, mul_456, ssm_state_274, mul_457, ssm_state_275], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg230_1, buf1002, arg229_1, buf1003, buf1004, buf1006, buf1008, buf1010, buf1012, buf1014, buf1016, buf1018, buf1020, buf1022, buf1024, 2097152, grid=grid(2097152), stream=stream0)
        del arg229_1
        del arg230_1
        buf1005 = buf980; del buf980  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_264, mul_447, ssm_state_265, scan_output_308], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1004, buf1001, buf1005, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1007 = buf978; del buf978  # reuse
        # Topologically Sorted Source Nodes: [scan_output_309], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1006, buf1001, buf1007, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1009 = buf976; del buf976  # reuse
        # Topologically Sorted Source Nodes: [scan_output_310], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1008, buf1001, buf1009, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1011 = buf974; del buf974  # reuse
        # Topologically Sorted Source Nodes: [scan_output_311], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1010, buf1001, buf1011, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1013 = buf972; del buf972  # reuse
        # Topologically Sorted Source Nodes: [scan_output_312], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1012, buf1001, buf1013, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1015 = buf970; del buf970  # reuse
        # Topologically Sorted Source Nodes: [scan_output_313], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1014, buf1001, buf1015, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1017 = buf968; del buf968  # reuse
        # Topologically Sorted Source Nodes: [scan_output_314], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1016, buf1001, buf1017, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1019 = buf966; del buf966  # reuse
        # Topologically Sorted Source Nodes: [scan_output_315], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1018, buf1001, buf1019, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1021 = buf964; del buf964  # reuse
        # Topologically Sorted Source Nodes: [scan_output_316], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1020, buf1001, buf1021, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1023 = buf962; del buf962  # reuse
        # Topologically Sorted Source Nodes: [scan_output_317], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1022, buf1001, buf1023, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1025 = buf960; del buf960  # reuse
        # Topologically Sorted Source Nodes: [mul_457, ssm_state_275, scan_output_318], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1024, buf1001, buf1025, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1037 = reinterpret_tensor(buf1002, (32, 4096, 11), (45056, 11, 1), 0); del buf1002  # reuse
        buf1026 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1005, buf1026, 131072, grid=grid(131072), stream=stream0)
        buf1027 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1007, buf1027, 131072, grid=grid(131072), stream=stream0)
        buf1028 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1009, buf1028, 131072, grid=grid(131072), stream=stream0)
        buf1029 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1011, buf1029, 131072, grid=grid(131072), stream=stream0)
        buf1030 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1013, buf1030, 131072, grid=grid(131072), stream=stream0)
        buf1031 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1015, buf1031, 131072, grid=grid(131072), stream=stream0)
        buf1032 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1017, buf1032, 131072, grid=grid(131072), stream=stream0)
        buf1033 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1019, buf1033, 131072, grid=grid(131072), stream=stream0)
        buf1034 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1021, buf1034, 131072, grid=grid(131072), stream=stream0)
        buf1035 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1023, buf1035, 131072, grid=grid(131072), stream=stream0)
        buf1036 = reinterpret_tensor(buf1037, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_319], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1025, buf1036, 131072, grid=grid(131072), stream=stream0)
        buf1038 = reinterpret_tensor(buf992, (32, 11, 4096), (45056, 4096, 1), 0); del buf992  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_22], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1037, buf999, arg226_1, arg4_1, arg231_1, buf997, buf1038, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg226_1
        del arg231_1
        del buf1026
        del buf1027
        del buf1028
        del buf1029
        del buf1030
        del buf1031
        del buf1032
        del buf1033
        del buf1034
        del buf1035
        del buf1036
        del buf999
        buf1039 = reinterpret_tensor(buf996, (352, 2048), (2048, 1), 0); del buf996  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_22], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1038, arg232_1, buf1039, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg232_1
        buf1040 = reinterpret_tensor(buf1039, (32, 11, 2048), (22528, 2048, 1), 0); del buf1039  # reuse
        buf1042 = reinterpret_tensor(buf723, (32, 11, 2048), (22528, 2048, 1), 0); del buf723  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_167, hidden_states_175, hidden_states_183, pow_24, variance_23, add_322, rsqrt_23, hidden_states_185, hidden_states_186], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_30.run(buf1040, buf859, buf904, buf949, buf994, arg233_1, buf1042, 352, 2048, grid=grid(352), stream=stream0)
        del arg233_1
        buf1043 = buf997; del buf997  # reuse
        # Topologically Sorted Source Nodes: [linear_92], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1042, arg234_1, buf1043, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg234_1
        buf1044 = reinterpret_tensor(buf1038, (32, 4096, 11), (45056, 11, 1), 0); del buf1038  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_188], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1043, arg4_1, buf1044, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_188, conv1d_23], Original ATen: [aten.mul, aten.convolution]
        buf1045 = extern_kernels.convolution(buf1044, arg235_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1045, (32, 4096, 14), (57344, 14, 1))
        del arg235_1
        buf1046 = reinterpret_tensor(buf1044, (32, 11, 4096), (45056, 4096, 1), 0); del buf1044  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_23], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1045, arg236_1, arg4_1, buf1046, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1047 = buf1001; del buf1001  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_23], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1046, arg237_1, buf1047, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg237_1
        buf1048 = reinterpret_tensor(buf1046, (352, 4096), (4096, 1), 0); del buf1046  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_46], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1047, arg238_1, buf1048, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg238_1
        buf1049 = buf1003; del buf1003  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_23, deltaB_u_23], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1048, arg239_1, buf1047, buf1045, arg236_1, arg4_1, buf1049, 23068672, grid=grid(23068672), stream=stream0)
        buf1050 = buf1024; del buf1024  # reuse
        buf1052 = buf1022; del buf1022  # reuse
        buf1054 = buf1020; del buf1020  # reuse
        buf1056 = buf1018; del buf1018  # reuse
        buf1058 = buf1016; del buf1016  # reuse
        buf1060 = buf1014; del buf1014  # reuse
        buf1062 = buf1012; del buf1012  # reuse
        buf1064 = buf1010; del buf1010  # reuse
        buf1066 = buf1008; del buf1008  # reuse
        buf1068 = buf1006; del buf1006  # reuse
        buf1070 = buf1004; del buf1004  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_276, mul_467, ssm_state_277, mul_468, ssm_state_278, mul_469, ssm_state_279, mul_470, ssm_state_280, mul_471, ssm_state_281, mul_472, ssm_state_282, mul_473, ssm_state_283, mul_474, ssm_state_284, mul_475, ssm_state_285, mul_476, ssm_state_286, mul_477, ssm_state_287], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg240_1, buf1048, arg239_1, buf1049, buf1050, buf1052, buf1054, buf1056, buf1058, buf1060, buf1062, buf1064, buf1066, buf1068, buf1070, 2097152, grid=grid(2097152), stream=stream0)
        del arg239_1
        del arg240_1
        buf1051 = buf1025; del buf1025  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_276, mul_467, ssm_state_277, scan_output_322], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1050, buf1047, buf1051, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1053 = buf1023; del buf1023  # reuse
        # Topologically Sorted Source Nodes: [scan_output_323], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1052, buf1047, buf1053, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1055 = buf1021; del buf1021  # reuse
        # Topologically Sorted Source Nodes: [scan_output_324], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1054, buf1047, buf1055, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1057 = buf1019; del buf1019  # reuse
        # Topologically Sorted Source Nodes: [scan_output_325], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1056, buf1047, buf1057, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1059 = buf1017; del buf1017  # reuse
        # Topologically Sorted Source Nodes: [scan_output_326], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1058, buf1047, buf1059, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1061 = buf1015; del buf1015  # reuse
        # Topologically Sorted Source Nodes: [scan_output_327], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1060, buf1047, buf1061, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1063 = buf1013; del buf1013  # reuse
        # Topologically Sorted Source Nodes: [scan_output_328], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1062, buf1047, buf1063, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1065 = buf1011; del buf1011  # reuse
        # Topologically Sorted Source Nodes: [scan_output_329], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1064, buf1047, buf1065, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1067 = buf1009; del buf1009  # reuse
        # Topologically Sorted Source Nodes: [scan_output_330], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1066, buf1047, buf1067, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1069 = buf1007; del buf1007  # reuse
        # Topologically Sorted Source Nodes: [scan_output_331], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1068, buf1047, buf1069, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1071 = buf1005; del buf1005  # reuse
        # Topologically Sorted Source Nodes: [mul_477, ssm_state_287, scan_output_332], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1070, buf1047, buf1071, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1083 = reinterpret_tensor(buf1048, (32, 4096, 11), (45056, 11, 1), 0); del buf1048  # reuse
        buf1072 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1051, buf1072, 131072, grid=grid(131072), stream=stream0)
        buf1073 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1053, buf1073, 131072, grid=grid(131072), stream=stream0)
        buf1074 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1055, buf1074, 131072, grid=grid(131072), stream=stream0)
        buf1075 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1057, buf1075, 131072, grid=grid(131072), stream=stream0)
        buf1076 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1059, buf1076, 131072, grid=grid(131072), stream=stream0)
        buf1077 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1061, buf1077, 131072, grid=grid(131072), stream=stream0)
        buf1078 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1063, buf1078, 131072, grid=grid(131072), stream=stream0)
        buf1079 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1065, buf1079, 131072, grid=grid(131072), stream=stream0)
        buf1080 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1067, buf1080, 131072, grid=grid(131072), stream=stream0)
        buf1081 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1069, buf1081, 131072, grid=grid(131072), stream=stream0)
        buf1082 = reinterpret_tensor(buf1083, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_333], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1071, buf1082, 131072, grid=grid(131072), stream=stream0)
        buf1084 = reinterpret_tensor(buf1037, (32, 11, 4096), (45056, 4096, 1), 0); del buf1037  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_23], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1083, buf1045, arg236_1, arg4_1, arg241_1, buf1043, buf1084, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg236_1
        del arg241_1
        del buf1045
        del buf1072
        del buf1073
        del buf1074
        del buf1075
        del buf1076
        del buf1077
        del buf1078
        del buf1079
        del buf1080
        del buf1081
        del buf1082
        buf1085 = reinterpret_tensor(buf1042, (352, 2048), (2048, 1), 0); del buf1042  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_23], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1084, arg242_1, buf1085, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg242_1
        buf1087 = reinterpret_tensor(buf994, (32, 11, 2048), (22528, 2048, 1), 0); del buf994  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_191, pow_25, variance_24, add_336, rsqrt_24, hidden_states_193, hidden_states_194], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf1040, buf1085, arg243_1, buf1087, 352, 2048, grid=grid(352), stream=stream0)
        del arg243_1
        buf1088 = buf1043; del buf1043  # reuse
        # Topologically Sorted Source Nodes: [linear_96], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1087, arg244_1, buf1088, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg244_1
        buf1089 = reinterpret_tensor(buf1084, (32, 4096, 11), (45056, 11, 1), 0); del buf1084  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_196], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1088, arg4_1, buf1089, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_196, conv1d_24], Original ATen: [aten.mul, aten.convolution]
        buf1090 = extern_kernels.convolution(buf1089, arg245_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1090, (32, 4096, 14), (57344, 14, 1))
        del arg245_1
        buf1091 = reinterpret_tensor(buf1089, (32, 11, 4096), (45056, 4096, 1), 0); del buf1089  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_24], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1090, arg246_1, arg4_1, buf1091, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1092 = buf1047; del buf1047  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1091, arg247_1, buf1092, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg247_1
        buf1093 = reinterpret_tensor(buf1091, (352, 4096), (4096, 1), 0); del buf1091  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_48], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1092, arg248_1, buf1093, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg248_1
        buf1094 = buf1049; del buf1049  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_24, deltaB_u_24], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1093, arg249_1, buf1092, buf1090, arg246_1, arg4_1, buf1094, 23068672, grid=grid(23068672), stream=stream0)
        buf1095 = buf1070; del buf1070  # reuse
        buf1097 = buf1068; del buf1068  # reuse
        buf1099 = buf1066; del buf1066  # reuse
        buf1101 = buf1064; del buf1064  # reuse
        buf1103 = buf1062; del buf1062  # reuse
        buf1105 = buf1060; del buf1060  # reuse
        buf1107 = buf1058; del buf1058  # reuse
        buf1109 = buf1056; del buf1056  # reuse
        buf1111 = buf1054; del buf1054  # reuse
        buf1113 = buf1052; del buf1052  # reuse
        buf1115 = buf1050; del buf1050  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_288, mul_487, ssm_state_289, mul_488, ssm_state_290, mul_489, ssm_state_291, mul_490, ssm_state_292, mul_491, ssm_state_293, mul_492, ssm_state_294, mul_493, ssm_state_295, mul_494, ssm_state_296, mul_495, ssm_state_297, mul_496, ssm_state_298, mul_497, ssm_state_299], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg250_1, buf1093, arg249_1, buf1094, buf1095, buf1097, buf1099, buf1101, buf1103, buf1105, buf1107, buf1109, buf1111, buf1113, buf1115, 2097152, grid=grid(2097152), stream=stream0)
        del arg249_1
        del arg250_1
        buf1096 = buf1071; del buf1071  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_288, mul_487, ssm_state_289, scan_output_336], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1095, buf1092, buf1096, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1098 = buf1069; del buf1069  # reuse
        # Topologically Sorted Source Nodes: [scan_output_337], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1097, buf1092, buf1098, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1100 = buf1067; del buf1067  # reuse
        # Topologically Sorted Source Nodes: [scan_output_338], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1099, buf1092, buf1100, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1102 = buf1065; del buf1065  # reuse
        # Topologically Sorted Source Nodes: [scan_output_339], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1101, buf1092, buf1102, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1104 = buf1063; del buf1063  # reuse
        # Topologically Sorted Source Nodes: [scan_output_340], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1103, buf1092, buf1104, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1106 = buf1061; del buf1061  # reuse
        # Topologically Sorted Source Nodes: [scan_output_341], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1105, buf1092, buf1106, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1108 = buf1059; del buf1059  # reuse
        # Topologically Sorted Source Nodes: [scan_output_342], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1107, buf1092, buf1108, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1110 = buf1057; del buf1057  # reuse
        # Topologically Sorted Source Nodes: [scan_output_343], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1109, buf1092, buf1110, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1112 = buf1055; del buf1055  # reuse
        # Topologically Sorted Source Nodes: [scan_output_344], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1111, buf1092, buf1112, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1114 = buf1053; del buf1053  # reuse
        # Topologically Sorted Source Nodes: [scan_output_345], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1113, buf1092, buf1114, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1116 = buf1051; del buf1051  # reuse
        # Topologically Sorted Source Nodes: [mul_497, ssm_state_299, scan_output_346], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1115, buf1092, buf1116, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1128 = reinterpret_tensor(buf1093, (32, 4096, 11), (45056, 11, 1), 0); del buf1093  # reuse
        buf1117 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1096, buf1117, 131072, grid=grid(131072), stream=stream0)
        buf1118 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1098, buf1118, 131072, grid=grid(131072), stream=stream0)
        buf1119 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1100, buf1119, 131072, grid=grid(131072), stream=stream0)
        buf1120 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1102, buf1120, 131072, grid=grid(131072), stream=stream0)
        buf1121 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1104, buf1121, 131072, grid=grid(131072), stream=stream0)
        buf1122 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1106, buf1122, 131072, grid=grid(131072), stream=stream0)
        buf1123 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1108, buf1123, 131072, grid=grid(131072), stream=stream0)
        buf1124 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1110, buf1124, 131072, grid=grid(131072), stream=stream0)
        buf1125 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1112, buf1125, 131072, grid=grid(131072), stream=stream0)
        buf1126 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1114, buf1126, 131072, grid=grid(131072), stream=stream0)
        buf1127 = reinterpret_tensor(buf1128, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_347], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1116, buf1127, 131072, grid=grid(131072), stream=stream0)
        buf1129 = reinterpret_tensor(buf1083, (32, 11, 4096), (45056, 4096, 1), 0); del buf1083  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_24], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1128, buf1090, arg246_1, arg4_1, arg251_1, buf1088, buf1129, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg246_1
        del arg251_1
        del buf1090
        del buf1117
        del buf1118
        del buf1119
        del buf1120
        del buf1121
        del buf1122
        del buf1123
        del buf1124
        del buf1125
        del buf1126
        del buf1127
        buf1130 = reinterpret_tensor(buf1087, (352, 2048), (2048, 1), 0); del buf1087  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1129, arg252_1, buf1130, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg252_1
        buf1132 = reinterpret_tensor(buf949, (32, 11, 2048), (22528, 2048, 1), 0); del buf949  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_191, hidden_states_199, pow_26, variance_25, add_350, rsqrt_25, hidden_states_201, hidden_states_202], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf1040, buf1085, buf1130, arg253_1, buf1132, 352, 2048, grid=grid(352), stream=stream0)
        del arg253_1
        buf1133 = buf1088; del buf1088  # reuse
        # Topologically Sorted Source Nodes: [linear_100], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1132, arg254_1, buf1133, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg254_1
        buf1134 = reinterpret_tensor(buf1129, (32, 4096, 11), (45056, 11, 1), 0); del buf1129  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_204], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1133, arg4_1, buf1134, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_204, conv1d_25], Original ATen: [aten.mul, aten.convolution]
        buf1135 = extern_kernels.convolution(buf1134, arg255_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1135, (32, 4096, 14), (57344, 14, 1))
        del arg255_1
        buf1136 = reinterpret_tensor(buf1134, (32, 11, 4096), (45056, 4096, 1), 0); del buf1134  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_25], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1135, arg256_1, arg4_1, buf1136, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1137 = buf1092; del buf1092  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1136, arg257_1, buf1137, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg257_1
        buf1138 = reinterpret_tensor(buf1136, (352, 4096), (4096, 1), 0); del buf1136  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_50], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1137, arg258_1, buf1138, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg258_1
        buf1139 = buf1094; del buf1094  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_25, deltaB_u_25], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1138, arg259_1, buf1137, buf1135, arg256_1, arg4_1, buf1139, 23068672, grid=grid(23068672), stream=stream0)
        buf1140 = buf1115; del buf1115  # reuse
        buf1142 = buf1113; del buf1113  # reuse
        buf1144 = buf1111; del buf1111  # reuse
        buf1146 = buf1109; del buf1109  # reuse
        buf1148 = buf1107; del buf1107  # reuse
        buf1150 = buf1105; del buf1105  # reuse
        buf1152 = buf1103; del buf1103  # reuse
        buf1154 = buf1101; del buf1101  # reuse
        buf1156 = buf1099; del buf1099  # reuse
        buf1158 = buf1097; del buf1097  # reuse
        buf1160 = buf1095; del buf1095  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_300, mul_507, ssm_state_301, mul_508, ssm_state_302, mul_509, ssm_state_303, mul_510, ssm_state_304, mul_511, ssm_state_305, mul_512, ssm_state_306, mul_513, ssm_state_307, mul_514, ssm_state_308, mul_515, ssm_state_309, mul_516, ssm_state_310, mul_517, ssm_state_311], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg260_1, buf1138, arg259_1, buf1139, buf1140, buf1142, buf1144, buf1146, buf1148, buf1150, buf1152, buf1154, buf1156, buf1158, buf1160, 2097152, grid=grid(2097152), stream=stream0)
        del arg259_1
        del arg260_1
        buf1141 = buf1116; del buf1116  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_300, mul_507, ssm_state_301, scan_output_350], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1140, buf1137, buf1141, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1143 = buf1114; del buf1114  # reuse
        # Topologically Sorted Source Nodes: [scan_output_351], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1142, buf1137, buf1143, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1145 = buf1112; del buf1112  # reuse
        # Topologically Sorted Source Nodes: [scan_output_352], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1144, buf1137, buf1145, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1147 = buf1110; del buf1110  # reuse
        # Topologically Sorted Source Nodes: [scan_output_353], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1146, buf1137, buf1147, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1149 = buf1108; del buf1108  # reuse
        # Topologically Sorted Source Nodes: [scan_output_354], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1148, buf1137, buf1149, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1151 = buf1106; del buf1106  # reuse
        # Topologically Sorted Source Nodes: [scan_output_355], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1150, buf1137, buf1151, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1153 = buf1104; del buf1104  # reuse
        # Topologically Sorted Source Nodes: [scan_output_356], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1152, buf1137, buf1153, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1155 = buf1102; del buf1102  # reuse
        # Topologically Sorted Source Nodes: [scan_output_357], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1154, buf1137, buf1155, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1157 = buf1100; del buf1100  # reuse
        # Topologically Sorted Source Nodes: [scan_output_358], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1156, buf1137, buf1157, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1159 = buf1098; del buf1098  # reuse
        # Topologically Sorted Source Nodes: [scan_output_359], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1158, buf1137, buf1159, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1161 = buf1096; del buf1096  # reuse
        # Topologically Sorted Source Nodes: [mul_517, ssm_state_311, scan_output_360], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1160, buf1137, buf1161, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1173 = reinterpret_tensor(buf1138, (32, 4096, 11), (45056, 11, 1), 0); del buf1138  # reuse
        buf1162 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1141, buf1162, 131072, grid=grid(131072), stream=stream0)
        buf1163 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1143, buf1163, 131072, grid=grid(131072), stream=stream0)
        buf1164 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1145, buf1164, 131072, grid=grid(131072), stream=stream0)
        buf1165 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1147, buf1165, 131072, grid=grid(131072), stream=stream0)
        buf1166 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1149, buf1166, 131072, grid=grid(131072), stream=stream0)
        buf1167 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1151, buf1167, 131072, grid=grid(131072), stream=stream0)
        buf1168 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1153, buf1168, 131072, grid=grid(131072), stream=stream0)
        buf1169 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1155, buf1169, 131072, grid=grid(131072), stream=stream0)
        buf1170 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1157, buf1170, 131072, grid=grid(131072), stream=stream0)
        buf1171 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1159, buf1171, 131072, grid=grid(131072), stream=stream0)
        buf1172 = reinterpret_tensor(buf1173, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_361], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1161, buf1172, 131072, grid=grid(131072), stream=stream0)
        buf1174 = reinterpret_tensor(buf1128, (32, 11, 4096), (45056, 4096, 1), 0); del buf1128  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_25], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1173, buf1135, arg256_1, arg4_1, arg261_1, buf1133, buf1174, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg256_1
        del arg261_1
        del buf1135
        del buf1162
        del buf1163
        del buf1164
        del buf1165
        del buf1166
        del buf1167
        del buf1168
        del buf1169
        del buf1170
        del buf1171
        del buf1172
        buf1175 = reinterpret_tensor(buf1132, (352, 2048), (2048, 1), 0); del buf1132  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1174, arg262_1, buf1175, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg262_1
        buf1177 = reinterpret_tensor(buf904, (32, 11, 2048), (22528, 2048, 1), 0); del buf904  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_191, hidden_states_199, hidden_states_207, pow_27, variance_26, add_364, rsqrt_26, hidden_states_209, hidden_states_210], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf1040, buf1085, buf1130, buf1175, arg263_1, buf1177, 352, 2048, grid=grid(352), stream=stream0)
        del arg263_1
        buf1178 = buf1133; del buf1133  # reuse
        # Topologically Sorted Source Nodes: [linear_104], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1177, arg264_1, buf1178, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg264_1
        buf1179 = reinterpret_tensor(buf1174, (32, 4096, 11), (45056, 11, 1), 0); del buf1174  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_212], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1178, arg4_1, buf1179, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_212, conv1d_26], Original ATen: [aten.mul, aten.convolution]
        buf1180 = extern_kernels.convolution(buf1179, arg265_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1180, (32, 4096, 14), (57344, 14, 1))
        del arg265_1
        buf1181 = reinterpret_tensor(buf1179, (32, 11, 4096), (45056, 4096, 1), 0); del buf1179  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_26], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1180, arg266_1, arg4_1, buf1181, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1182 = buf1137; del buf1137  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_26], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1181, arg267_1, buf1182, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg267_1
        buf1183 = reinterpret_tensor(buf1181, (352, 4096), (4096, 1), 0); del buf1181  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_52], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1182, arg268_1, buf1183, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg268_1
        buf1184 = buf1139; del buf1139  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_26, deltaB_u_26], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1183, arg269_1, buf1182, buf1180, arg266_1, arg4_1, buf1184, 23068672, grid=grid(23068672), stream=stream0)
        buf1185 = buf1160; del buf1160  # reuse
        buf1187 = buf1158; del buf1158  # reuse
        buf1189 = buf1156; del buf1156  # reuse
        buf1191 = buf1154; del buf1154  # reuse
        buf1193 = buf1152; del buf1152  # reuse
        buf1195 = buf1150; del buf1150  # reuse
        buf1197 = buf1148; del buf1148  # reuse
        buf1199 = buf1146; del buf1146  # reuse
        buf1201 = buf1144; del buf1144  # reuse
        buf1203 = buf1142; del buf1142  # reuse
        buf1205 = buf1140; del buf1140  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_312, mul_527, ssm_state_313, mul_528, ssm_state_314, mul_529, ssm_state_315, mul_530, ssm_state_316, mul_531, ssm_state_317, mul_532, ssm_state_318, mul_533, ssm_state_319, mul_534, ssm_state_320, mul_535, ssm_state_321, mul_536, ssm_state_322, mul_537, ssm_state_323], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg270_1, buf1183, arg269_1, buf1184, buf1185, buf1187, buf1189, buf1191, buf1193, buf1195, buf1197, buf1199, buf1201, buf1203, buf1205, 2097152, grid=grid(2097152), stream=stream0)
        del arg269_1
        del arg270_1
        buf1186 = buf1161; del buf1161  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_312, mul_527, ssm_state_313, scan_output_364], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1185, buf1182, buf1186, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1188 = buf1159; del buf1159  # reuse
        # Topologically Sorted Source Nodes: [scan_output_365], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1187, buf1182, buf1188, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1190 = buf1157; del buf1157  # reuse
        # Topologically Sorted Source Nodes: [scan_output_366], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1189, buf1182, buf1190, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1192 = buf1155; del buf1155  # reuse
        # Topologically Sorted Source Nodes: [scan_output_367], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1191, buf1182, buf1192, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1194 = buf1153; del buf1153  # reuse
        # Topologically Sorted Source Nodes: [scan_output_368], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1193, buf1182, buf1194, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1196 = buf1151; del buf1151  # reuse
        # Topologically Sorted Source Nodes: [scan_output_369], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1195, buf1182, buf1196, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1198 = buf1149; del buf1149  # reuse
        # Topologically Sorted Source Nodes: [scan_output_370], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1197, buf1182, buf1198, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1200 = buf1147; del buf1147  # reuse
        # Topologically Sorted Source Nodes: [scan_output_371], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1199, buf1182, buf1200, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1202 = buf1145; del buf1145  # reuse
        # Topologically Sorted Source Nodes: [scan_output_372], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1201, buf1182, buf1202, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1204 = buf1143; del buf1143  # reuse
        # Topologically Sorted Source Nodes: [scan_output_373], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1203, buf1182, buf1204, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1206 = buf1141; del buf1141  # reuse
        # Topologically Sorted Source Nodes: [mul_537, ssm_state_323, scan_output_374], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1205, buf1182, buf1206, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1218 = reinterpret_tensor(buf1183, (32, 4096, 11), (45056, 11, 1), 0); del buf1183  # reuse
        buf1207 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1186, buf1207, 131072, grid=grid(131072), stream=stream0)
        buf1208 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1188, buf1208, 131072, grid=grid(131072), stream=stream0)
        buf1209 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1190, buf1209, 131072, grid=grid(131072), stream=stream0)
        buf1210 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1192, buf1210, 131072, grid=grid(131072), stream=stream0)
        buf1211 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1194, buf1211, 131072, grid=grid(131072), stream=stream0)
        buf1212 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1196, buf1212, 131072, grid=grid(131072), stream=stream0)
        buf1213 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1198, buf1213, 131072, grid=grid(131072), stream=stream0)
        buf1214 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1200, buf1214, 131072, grid=grid(131072), stream=stream0)
        buf1215 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1202, buf1215, 131072, grid=grid(131072), stream=stream0)
        buf1216 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1204, buf1216, 131072, grid=grid(131072), stream=stream0)
        buf1217 = reinterpret_tensor(buf1218, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_375], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1206, buf1217, 131072, grid=grid(131072), stream=stream0)
        buf1219 = reinterpret_tensor(buf1173, (32, 11, 4096), (45056, 4096, 1), 0); del buf1173  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_26], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1218, buf1180, arg266_1, arg4_1, arg271_1, buf1178, buf1219, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg266_1
        del arg271_1
        del buf1180
        del buf1207
        del buf1208
        del buf1209
        del buf1210
        del buf1211
        del buf1212
        del buf1213
        del buf1214
        del buf1215
        del buf1216
        del buf1217
        buf1220 = reinterpret_tensor(buf1177, (352, 2048), (2048, 1), 0); del buf1177  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_26], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1219, arg272_1, buf1220, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg272_1
        buf1221 = buf1040; del buf1040  # reuse
        buf1223 = buf859; del buf859  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_191, hidden_states_199, hidden_states_207, hidden_states_215, pow_28, variance_27, add_378, rsqrt_27, hidden_states_217, hidden_states_218], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(buf1221, buf1085, buf1130, buf1175, buf1220, arg273_1, buf1223, 352, 2048, grid=grid(352), stream=stream0)
        del arg273_1
        buf1224 = buf1178; del buf1178  # reuse
        # Topologically Sorted Source Nodes: [linear_108], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1223, arg274_1, buf1224, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg274_1
        buf1225 = reinterpret_tensor(buf1219, (32, 4096, 11), (45056, 11, 1), 0); del buf1219  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_220], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1224, arg4_1, buf1225, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_220, conv1d_27], Original ATen: [aten.mul, aten.convolution]
        buf1226 = extern_kernels.convolution(buf1225, arg275_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1226, (32, 4096, 14), (57344, 14, 1))
        del arg275_1
        buf1227 = reinterpret_tensor(buf1225, (32, 11, 4096), (45056, 4096, 1), 0); del buf1225  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_27], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1226, arg276_1, arg4_1, buf1227, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1228 = buf1182; del buf1182  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1227, arg277_1, buf1228, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg277_1
        buf1229 = reinterpret_tensor(buf1227, (352, 4096), (4096, 1), 0); del buf1227  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_54], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1228, arg278_1, buf1229, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg278_1
        buf1230 = buf1184; del buf1184  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_27, deltaB_u_27], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1229, arg279_1, buf1228, buf1226, arg276_1, arg4_1, buf1230, 23068672, grid=grid(23068672), stream=stream0)
        buf1231 = buf1205; del buf1205  # reuse
        buf1233 = buf1203; del buf1203  # reuse
        buf1235 = buf1201; del buf1201  # reuse
        buf1237 = buf1199; del buf1199  # reuse
        buf1239 = buf1197; del buf1197  # reuse
        buf1241 = buf1195; del buf1195  # reuse
        buf1243 = buf1193; del buf1193  # reuse
        buf1245 = buf1191; del buf1191  # reuse
        buf1247 = buf1189; del buf1189  # reuse
        buf1249 = buf1187; del buf1187  # reuse
        buf1251 = buf1185; del buf1185  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_324, mul_547, ssm_state_325, mul_548, ssm_state_326, mul_549, ssm_state_327, mul_550, ssm_state_328, mul_551, ssm_state_329, mul_552, ssm_state_330, mul_553, ssm_state_331, mul_554, ssm_state_332, mul_555, ssm_state_333, mul_556, ssm_state_334, mul_557, ssm_state_335], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg280_1, buf1229, arg279_1, buf1230, buf1231, buf1233, buf1235, buf1237, buf1239, buf1241, buf1243, buf1245, buf1247, buf1249, buf1251, 2097152, grid=grid(2097152), stream=stream0)
        del arg279_1
        del arg280_1
        buf1232 = buf1206; del buf1206  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_324, mul_547, ssm_state_325, scan_output_378], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1231, buf1228, buf1232, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1234 = buf1204; del buf1204  # reuse
        # Topologically Sorted Source Nodes: [scan_output_379], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1233, buf1228, buf1234, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1236 = buf1202; del buf1202  # reuse
        # Topologically Sorted Source Nodes: [scan_output_380], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1235, buf1228, buf1236, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1238 = buf1200; del buf1200  # reuse
        # Topologically Sorted Source Nodes: [scan_output_381], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1237, buf1228, buf1238, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1240 = buf1198; del buf1198  # reuse
        # Topologically Sorted Source Nodes: [scan_output_382], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1239, buf1228, buf1240, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1242 = buf1196; del buf1196  # reuse
        # Topologically Sorted Source Nodes: [scan_output_383], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1241, buf1228, buf1242, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1244 = buf1194; del buf1194  # reuse
        # Topologically Sorted Source Nodes: [scan_output_384], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1243, buf1228, buf1244, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1246 = buf1192; del buf1192  # reuse
        # Topologically Sorted Source Nodes: [scan_output_385], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1245, buf1228, buf1246, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1248 = buf1190; del buf1190  # reuse
        # Topologically Sorted Source Nodes: [scan_output_386], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1247, buf1228, buf1248, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1250 = buf1188; del buf1188  # reuse
        # Topologically Sorted Source Nodes: [scan_output_387], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1249, buf1228, buf1250, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1252 = buf1186; del buf1186  # reuse
        # Topologically Sorted Source Nodes: [mul_557, ssm_state_335, scan_output_388], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1251, buf1228, buf1252, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1264 = reinterpret_tensor(buf1229, (32, 4096, 11), (45056, 11, 1), 0); del buf1229  # reuse
        buf1253 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1232, buf1253, 131072, grid=grid(131072), stream=stream0)
        buf1254 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1234, buf1254, 131072, grid=grid(131072), stream=stream0)
        buf1255 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1236, buf1255, 131072, grid=grid(131072), stream=stream0)
        buf1256 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1238, buf1256, 131072, grid=grid(131072), stream=stream0)
        buf1257 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1240, buf1257, 131072, grid=grid(131072), stream=stream0)
        buf1258 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1242, buf1258, 131072, grid=grid(131072), stream=stream0)
        buf1259 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1244, buf1259, 131072, grid=grid(131072), stream=stream0)
        buf1260 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1246, buf1260, 131072, grid=grid(131072), stream=stream0)
        buf1261 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1248, buf1261, 131072, grid=grid(131072), stream=stream0)
        buf1262 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1250, buf1262, 131072, grid=grid(131072), stream=stream0)
        buf1263 = reinterpret_tensor(buf1264, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_389], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1252, buf1263, 131072, grid=grid(131072), stream=stream0)
        buf1265 = reinterpret_tensor(buf1218, (32, 11, 4096), (45056, 4096, 1), 0); del buf1218  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_27], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1264, buf1226, arg276_1, arg4_1, arg281_1, buf1224, buf1265, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg276_1
        del arg281_1
        del buf1226
        del buf1253
        del buf1254
        del buf1255
        del buf1256
        del buf1257
        del buf1258
        del buf1259
        del buf1260
        del buf1261
        del buf1262
        del buf1263
        buf1266 = reinterpret_tensor(buf1223, (352, 2048), (2048, 1), 0); del buf1223  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1265, arg282_1, buf1266, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg282_1
        buf1268 = reinterpret_tensor(buf1220, (32, 11, 2048), (22528, 2048, 1), 0); del buf1220  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_223, pow_29, variance_28, add_392, rsqrt_28, hidden_states_225, hidden_states_226], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf1221, buf1266, arg283_1, buf1268, 352, 2048, grid=grid(352), stream=stream0)
        del arg283_1
        buf1269 = buf1224; del buf1224  # reuse
        # Topologically Sorted Source Nodes: [linear_112], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1268, arg284_1, buf1269, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg284_1
        buf1270 = reinterpret_tensor(buf1265, (32, 4096, 11), (45056, 11, 1), 0); del buf1265  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_228], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1269, arg4_1, buf1270, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_228, conv1d_28], Original ATen: [aten.mul, aten.convolution]
        buf1271 = extern_kernels.convolution(buf1270, arg285_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1271, (32, 4096, 14), (57344, 14, 1))
        del arg285_1
        buf1272 = reinterpret_tensor(buf1270, (32, 11, 4096), (45056, 4096, 1), 0); del buf1270  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_28], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1271, arg286_1, arg4_1, buf1272, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1273 = buf1228; del buf1228  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1272, arg287_1, buf1273, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg287_1
        buf1274 = reinterpret_tensor(buf1272, (352, 4096), (4096, 1), 0); del buf1272  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_56], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1273, arg288_1, buf1274, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg288_1
        buf1275 = buf1230; del buf1230  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_28, deltaB_u_28], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1274, arg289_1, buf1273, buf1271, arg286_1, arg4_1, buf1275, 23068672, grid=grid(23068672), stream=stream0)
        buf1276 = buf1251; del buf1251  # reuse
        buf1278 = buf1249; del buf1249  # reuse
        buf1280 = buf1247; del buf1247  # reuse
        buf1282 = buf1245; del buf1245  # reuse
        buf1284 = buf1243; del buf1243  # reuse
        buf1286 = buf1241; del buf1241  # reuse
        buf1288 = buf1239; del buf1239  # reuse
        buf1290 = buf1237; del buf1237  # reuse
        buf1292 = buf1235; del buf1235  # reuse
        buf1294 = buf1233; del buf1233  # reuse
        buf1296 = buf1231; del buf1231  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_336, mul_567, ssm_state_337, mul_568, ssm_state_338, mul_569, ssm_state_339, mul_570, ssm_state_340, mul_571, ssm_state_341, mul_572, ssm_state_342, mul_573, ssm_state_343, mul_574, ssm_state_344, mul_575, ssm_state_345, mul_576, ssm_state_346, mul_577, ssm_state_347], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg290_1, buf1274, arg289_1, buf1275, buf1276, buf1278, buf1280, buf1282, buf1284, buf1286, buf1288, buf1290, buf1292, buf1294, buf1296, 2097152, grid=grid(2097152), stream=stream0)
        del arg289_1
        del arg290_1
        buf1277 = buf1252; del buf1252  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_336, mul_567, ssm_state_337, scan_output_392], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1276, buf1273, buf1277, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1279 = buf1250; del buf1250  # reuse
        # Topologically Sorted Source Nodes: [scan_output_393], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1278, buf1273, buf1279, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1281 = buf1248; del buf1248  # reuse
        # Topologically Sorted Source Nodes: [scan_output_394], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1280, buf1273, buf1281, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1283 = buf1246; del buf1246  # reuse
        # Topologically Sorted Source Nodes: [scan_output_395], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1282, buf1273, buf1283, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1285 = buf1244; del buf1244  # reuse
        # Topologically Sorted Source Nodes: [scan_output_396], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1284, buf1273, buf1285, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1287 = buf1242; del buf1242  # reuse
        # Topologically Sorted Source Nodes: [scan_output_397], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1286, buf1273, buf1287, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1289 = buf1240; del buf1240  # reuse
        # Topologically Sorted Source Nodes: [scan_output_398], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1288, buf1273, buf1289, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1291 = buf1238; del buf1238  # reuse
        # Topologically Sorted Source Nodes: [scan_output_399], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1290, buf1273, buf1291, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1293 = buf1236; del buf1236  # reuse
        # Topologically Sorted Source Nodes: [scan_output_400], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1292, buf1273, buf1293, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1295 = buf1234; del buf1234  # reuse
        # Topologically Sorted Source Nodes: [scan_output_401], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1294, buf1273, buf1295, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1297 = buf1232; del buf1232  # reuse
        # Topologically Sorted Source Nodes: [mul_577, ssm_state_347, scan_output_402], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1296, buf1273, buf1297, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1309 = reinterpret_tensor(buf1274, (32, 4096, 11), (45056, 11, 1), 0); del buf1274  # reuse
        buf1298 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1277, buf1298, 131072, grid=grid(131072), stream=stream0)
        buf1299 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1279, buf1299, 131072, grid=grid(131072), stream=stream0)
        buf1300 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1281, buf1300, 131072, grid=grid(131072), stream=stream0)
        buf1301 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1283, buf1301, 131072, grid=grid(131072), stream=stream0)
        buf1302 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1285, buf1302, 131072, grid=grid(131072), stream=stream0)
        buf1303 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1287, buf1303, 131072, grid=grid(131072), stream=stream0)
        buf1304 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1289, buf1304, 131072, grid=grid(131072), stream=stream0)
        buf1305 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1291, buf1305, 131072, grid=grid(131072), stream=stream0)
        buf1306 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1293, buf1306, 131072, grid=grid(131072), stream=stream0)
        buf1307 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1295, buf1307, 131072, grid=grid(131072), stream=stream0)
        buf1308 = reinterpret_tensor(buf1309, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_403], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1297, buf1308, 131072, grid=grid(131072), stream=stream0)
        buf1310 = reinterpret_tensor(buf1264, (32, 11, 4096), (45056, 4096, 1), 0); del buf1264  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_28], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1309, buf1271, arg286_1, arg4_1, arg291_1, buf1269, buf1310, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg286_1
        del arg291_1
        del buf1271
        del buf1298
        del buf1299
        del buf1300
        del buf1301
        del buf1302
        del buf1303
        del buf1304
        del buf1305
        del buf1306
        del buf1307
        del buf1308
        buf1311 = reinterpret_tensor(buf1268, (352, 2048), (2048, 1), 0); del buf1268  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1310, arg292_1, buf1311, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg292_1
        buf1313 = reinterpret_tensor(buf1175, (32, 11, 2048), (22528, 2048, 1), 0); del buf1175  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_223, hidden_states_231, pow_30, variance_29, add_406, rsqrt_29, hidden_states_233, hidden_states_234], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf1221, buf1266, buf1311, arg293_1, buf1313, 352, 2048, grid=grid(352), stream=stream0)
        del arg293_1
        buf1314 = buf1269; del buf1269  # reuse
        # Topologically Sorted Source Nodes: [linear_116], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1313, arg294_1, buf1314, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg294_1
        buf1315 = reinterpret_tensor(buf1310, (32, 4096, 11), (45056, 11, 1), 0); del buf1310  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_236], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1314, arg4_1, buf1315, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_236, conv1d_29], Original ATen: [aten.mul, aten.convolution]
        buf1316 = extern_kernels.convolution(buf1315, arg295_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1316, (32, 4096, 14), (57344, 14, 1))
        del arg295_1
        buf1317 = reinterpret_tensor(buf1315, (32, 11, 4096), (45056, 4096, 1), 0); del buf1315  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_29], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1316, arg296_1, arg4_1, buf1317, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1318 = buf1273; del buf1273  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_29], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1317, arg297_1, buf1318, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg297_1
        buf1319 = reinterpret_tensor(buf1317, (352, 4096), (4096, 1), 0); del buf1317  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_58], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1318, arg298_1, buf1319, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg298_1
        buf1320 = buf1275; del buf1275  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_29, deltaB_u_29], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1319, arg299_1, buf1318, buf1316, arg296_1, arg4_1, buf1320, 23068672, grid=grid(23068672), stream=stream0)
        buf1321 = buf1296; del buf1296  # reuse
        buf1323 = buf1294; del buf1294  # reuse
        buf1325 = buf1292; del buf1292  # reuse
        buf1327 = buf1290; del buf1290  # reuse
        buf1329 = buf1288; del buf1288  # reuse
        buf1331 = buf1286; del buf1286  # reuse
        buf1333 = buf1284; del buf1284  # reuse
        buf1335 = buf1282; del buf1282  # reuse
        buf1337 = buf1280; del buf1280  # reuse
        buf1339 = buf1278; del buf1278  # reuse
        buf1341 = buf1276; del buf1276  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_348, mul_587, ssm_state_349, mul_588, ssm_state_350, mul_589, ssm_state_351, mul_590, ssm_state_352, mul_591, ssm_state_353, mul_592, ssm_state_354, mul_593, ssm_state_355, mul_594, ssm_state_356, mul_595, ssm_state_357, mul_596, ssm_state_358, mul_597, ssm_state_359], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg300_1, buf1319, arg299_1, buf1320, buf1321, buf1323, buf1325, buf1327, buf1329, buf1331, buf1333, buf1335, buf1337, buf1339, buf1341, 2097152, grid=grid(2097152), stream=stream0)
        del arg299_1
        del arg300_1
        buf1322 = buf1297; del buf1297  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_348, mul_587, ssm_state_349, scan_output_406], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1321, buf1318, buf1322, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1324 = buf1295; del buf1295  # reuse
        # Topologically Sorted Source Nodes: [scan_output_407], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1323, buf1318, buf1324, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1326 = buf1293; del buf1293  # reuse
        # Topologically Sorted Source Nodes: [scan_output_408], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1325, buf1318, buf1326, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1328 = buf1291; del buf1291  # reuse
        # Topologically Sorted Source Nodes: [scan_output_409], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1327, buf1318, buf1328, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1330 = buf1289; del buf1289  # reuse
        # Topologically Sorted Source Nodes: [scan_output_410], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1329, buf1318, buf1330, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1332 = buf1287; del buf1287  # reuse
        # Topologically Sorted Source Nodes: [scan_output_411], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1331, buf1318, buf1332, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1334 = buf1285; del buf1285  # reuse
        # Topologically Sorted Source Nodes: [scan_output_412], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1333, buf1318, buf1334, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1336 = buf1283; del buf1283  # reuse
        # Topologically Sorted Source Nodes: [scan_output_413], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1335, buf1318, buf1336, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1338 = buf1281; del buf1281  # reuse
        # Topologically Sorted Source Nodes: [scan_output_414], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1337, buf1318, buf1338, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1340 = buf1279; del buf1279  # reuse
        # Topologically Sorted Source Nodes: [scan_output_415], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1339, buf1318, buf1340, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1342 = buf1277; del buf1277  # reuse
        # Topologically Sorted Source Nodes: [mul_597, ssm_state_359, scan_output_416], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1341, buf1318, buf1342, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1354 = reinterpret_tensor(buf1319, (32, 4096, 11), (45056, 11, 1), 0); del buf1319  # reuse
        buf1343 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1322, buf1343, 131072, grid=grid(131072), stream=stream0)
        buf1344 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1324, buf1344, 131072, grid=grid(131072), stream=stream0)
        buf1345 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1326, buf1345, 131072, grid=grid(131072), stream=stream0)
        buf1346 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1328, buf1346, 131072, grid=grid(131072), stream=stream0)
        buf1347 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1330, buf1347, 131072, grid=grid(131072), stream=stream0)
        buf1348 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1332, buf1348, 131072, grid=grid(131072), stream=stream0)
        buf1349 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1334, buf1349, 131072, grid=grid(131072), stream=stream0)
        buf1350 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1336, buf1350, 131072, grid=grid(131072), stream=stream0)
        buf1351 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1338, buf1351, 131072, grid=grid(131072), stream=stream0)
        buf1352 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1340, buf1352, 131072, grid=grid(131072), stream=stream0)
        buf1353 = reinterpret_tensor(buf1354, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_417], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1342, buf1353, 131072, grid=grid(131072), stream=stream0)
        buf1355 = reinterpret_tensor(buf1309, (32, 11, 4096), (45056, 4096, 1), 0); del buf1309  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_29], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1354, buf1316, arg296_1, arg4_1, arg301_1, buf1314, buf1355, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg296_1
        del arg301_1
        del buf1316
        del buf1343
        del buf1344
        del buf1345
        del buf1346
        del buf1347
        del buf1348
        del buf1349
        del buf1350
        del buf1351
        del buf1352
        del buf1353
        buf1356 = reinterpret_tensor(buf1313, (352, 2048), (2048, 1), 0); del buf1313  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_29], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1355, arg302_1, buf1356, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg302_1
        buf1358 = reinterpret_tensor(buf1130, (32, 11, 2048), (22528, 2048, 1), 0); del buf1130  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_223, hidden_states_231, hidden_states_239, pow_31, variance_30, add_420, rsqrt_30, hidden_states_241, hidden_states_242], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf1221, buf1266, buf1311, buf1356, arg303_1, buf1358, 352, 2048, grid=grid(352), stream=stream0)
        del arg303_1
        buf1359 = buf1314; del buf1314  # reuse
        # Topologically Sorted Source Nodes: [linear_120], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1358, arg304_1, buf1359, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg304_1
        buf1360 = reinterpret_tensor(buf1355, (32, 4096, 11), (45056, 11, 1), 0); del buf1355  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_244], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1359, arg4_1, buf1360, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_244, conv1d_30], Original ATen: [aten.mul, aten.convolution]
        buf1361 = extern_kernels.convolution(buf1360, arg305_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1361, (32, 4096, 14), (57344, 14, 1))
        del arg305_1
        buf1362 = reinterpret_tensor(buf1360, (32, 11, 4096), (45056, 4096, 1), 0); del buf1360  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_30], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1361, arg306_1, arg4_1, buf1362, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1363 = buf1318; del buf1318  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1362, arg307_1, buf1363, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg307_1
        buf1364 = reinterpret_tensor(buf1362, (352, 4096), (4096, 1), 0); del buf1362  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1363, arg308_1, buf1364, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg308_1
        buf1365 = buf1320; del buf1320  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_30, deltaB_u_30], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1364, arg309_1, buf1363, buf1361, arg306_1, arg4_1, buf1365, 23068672, grid=grid(23068672), stream=stream0)
        buf1366 = buf1341; del buf1341  # reuse
        buf1368 = buf1339; del buf1339  # reuse
        buf1370 = buf1337; del buf1337  # reuse
        buf1372 = buf1335; del buf1335  # reuse
        buf1374 = buf1333; del buf1333  # reuse
        buf1376 = buf1331; del buf1331  # reuse
        buf1378 = buf1329; del buf1329  # reuse
        buf1380 = buf1327; del buf1327  # reuse
        buf1382 = buf1325; del buf1325  # reuse
        buf1384 = buf1323; del buf1323  # reuse
        buf1386 = buf1321; del buf1321  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_360, mul_607, ssm_state_361, mul_608, ssm_state_362, mul_609, ssm_state_363, mul_610, ssm_state_364, mul_611, ssm_state_365, mul_612, ssm_state_366, mul_613, ssm_state_367, mul_614, ssm_state_368, mul_615, ssm_state_369, mul_616, ssm_state_370, mul_617, ssm_state_371], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg310_1, buf1364, arg309_1, buf1365, buf1366, buf1368, buf1370, buf1372, buf1374, buf1376, buf1378, buf1380, buf1382, buf1384, buf1386, 2097152, grid=grid(2097152), stream=stream0)
        del arg309_1
        del arg310_1
        buf1367 = buf1342; del buf1342  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_360, mul_607, ssm_state_361, scan_output_420], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1366, buf1363, buf1367, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1369 = buf1340; del buf1340  # reuse
        # Topologically Sorted Source Nodes: [scan_output_421], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1368, buf1363, buf1369, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1371 = buf1338; del buf1338  # reuse
        # Topologically Sorted Source Nodes: [scan_output_422], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1370, buf1363, buf1371, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1373 = buf1336; del buf1336  # reuse
        # Topologically Sorted Source Nodes: [scan_output_423], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1372, buf1363, buf1373, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1375 = buf1334; del buf1334  # reuse
        # Topologically Sorted Source Nodes: [scan_output_424], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1374, buf1363, buf1375, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1377 = buf1332; del buf1332  # reuse
        # Topologically Sorted Source Nodes: [scan_output_425], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1376, buf1363, buf1377, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1379 = buf1330; del buf1330  # reuse
        # Topologically Sorted Source Nodes: [scan_output_426], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1378, buf1363, buf1379, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1381 = buf1328; del buf1328  # reuse
        # Topologically Sorted Source Nodes: [scan_output_427], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1380, buf1363, buf1381, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1383 = buf1326; del buf1326  # reuse
        # Topologically Sorted Source Nodes: [scan_output_428], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1382, buf1363, buf1383, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1385 = buf1324; del buf1324  # reuse
        # Topologically Sorted Source Nodes: [scan_output_429], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1384, buf1363, buf1385, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1387 = buf1322; del buf1322  # reuse
        # Topologically Sorted Source Nodes: [mul_617, ssm_state_371, scan_output_430], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1386, buf1363, buf1387, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1399 = reinterpret_tensor(buf1364, (32, 4096, 11), (45056, 11, 1), 0); del buf1364  # reuse
        buf1388 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1367, buf1388, 131072, grid=grid(131072), stream=stream0)
        buf1389 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1369, buf1389, 131072, grid=grid(131072), stream=stream0)
        buf1390 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1371, buf1390, 131072, grid=grid(131072), stream=stream0)
        buf1391 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1373, buf1391, 131072, grid=grid(131072), stream=stream0)
        buf1392 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1375, buf1392, 131072, grid=grid(131072), stream=stream0)
        buf1393 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1377, buf1393, 131072, grid=grid(131072), stream=stream0)
        buf1394 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1379, buf1394, 131072, grid=grid(131072), stream=stream0)
        buf1395 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1381, buf1395, 131072, grid=grid(131072), stream=stream0)
        buf1396 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1383, buf1396, 131072, grid=grid(131072), stream=stream0)
        buf1397 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1385, buf1397, 131072, grid=grid(131072), stream=stream0)
        buf1398 = reinterpret_tensor(buf1399, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_431], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1387, buf1398, 131072, grid=grid(131072), stream=stream0)
        buf1400 = reinterpret_tensor(buf1354, (32, 11, 4096), (45056, 4096, 1), 0); del buf1354  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_30], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1399, buf1361, arg306_1, arg4_1, arg311_1, buf1359, buf1400, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg306_1
        del arg311_1
        del buf1361
        del buf1388
        del buf1389
        del buf1390
        del buf1391
        del buf1392
        del buf1393
        del buf1394
        del buf1395
        del buf1396
        del buf1397
        del buf1398
        buf1401 = reinterpret_tensor(buf1358, (352, 2048), (2048, 1), 0); del buf1358  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1400, arg312_1, buf1401, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg312_1
        buf1402 = buf1221; del buf1221  # reuse
        buf1404 = reinterpret_tensor(buf1085, (32, 11, 2048), (22528, 2048, 1), 0); del buf1085  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_223, hidden_states_231, hidden_states_239, hidden_states_247, pow_32, variance_31, add_434, rsqrt_31, hidden_states_249, hidden_states_250], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(buf1402, buf1266, buf1311, buf1356, buf1401, arg313_1, buf1404, 352, 2048, grid=grid(352), stream=stream0)
        del arg313_1
        buf1405 = buf1359; del buf1359  # reuse
        # Topologically Sorted Source Nodes: [linear_124], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1404, arg314_1, buf1405, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg314_1
        buf1406 = reinterpret_tensor(buf1400, (32, 4096, 11), (45056, 11, 1), 0); del buf1400  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_252], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1405, arg4_1, buf1406, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_252, conv1d_31], Original ATen: [aten.mul, aten.convolution]
        buf1407 = extern_kernels.convolution(buf1406, arg315_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1407, (32, 4096, 14), (57344, 14, 1))
        del arg315_1
        buf1408 = reinterpret_tensor(buf1406, (32, 11, 4096), (45056, 4096, 1), 0); del buf1406  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_31], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1407, arg316_1, arg4_1, buf1408, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1409 = buf1363; del buf1363  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_31], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1408, arg317_1, buf1409, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg317_1
        buf1410 = reinterpret_tensor(buf1408, (352, 4096), (4096, 1), 0); del buf1408  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_62], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1409, arg318_1, buf1410, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg318_1
        buf1411 = buf1365; del buf1365  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_31, deltaB_u_31], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1410, arg319_1, buf1409, buf1407, arg316_1, arg4_1, buf1411, 23068672, grid=grid(23068672), stream=stream0)
        buf1412 = buf1386; del buf1386  # reuse
        buf1414 = buf1384; del buf1384  # reuse
        buf1416 = buf1382; del buf1382  # reuse
        buf1418 = buf1380; del buf1380  # reuse
        buf1420 = buf1378; del buf1378  # reuse
        buf1422 = buf1376; del buf1376  # reuse
        buf1424 = buf1374; del buf1374  # reuse
        buf1426 = buf1372; del buf1372  # reuse
        buf1428 = buf1370; del buf1370  # reuse
        buf1430 = buf1368; del buf1368  # reuse
        buf1432 = buf1366; del buf1366  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_372, mul_627, ssm_state_373, mul_628, ssm_state_374, mul_629, ssm_state_375, mul_630, ssm_state_376, mul_631, ssm_state_377, mul_632, ssm_state_378, mul_633, ssm_state_379, mul_634, ssm_state_380, mul_635, ssm_state_381, mul_636, ssm_state_382, mul_637, ssm_state_383], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg320_1, buf1410, arg319_1, buf1411, buf1412, buf1414, buf1416, buf1418, buf1420, buf1422, buf1424, buf1426, buf1428, buf1430, buf1432, 2097152, grid=grid(2097152), stream=stream0)
        del arg319_1
        del arg320_1
        buf1413 = buf1387; del buf1387  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_372, mul_627, ssm_state_373, scan_output_434], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1412, buf1409, buf1413, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1415 = buf1385; del buf1385  # reuse
        # Topologically Sorted Source Nodes: [scan_output_435], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1414, buf1409, buf1415, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1417 = buf1383; del buf1383  # reuse
        # Topologically Sorted Source Nodes: [scan_output_436], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1416, buf1409, buf1417, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1419 = buf1381; del buf1381  # reuse
        # Topologically Sorted Source Nodes: [scan_output_437], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1418, buf1409, buf1419, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1421 = buf1379; del buf1379  # reuse
        # Topologically Sorted Source Nodes: [scan_output_438], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1420, buf1409, buf1421, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1423 = buf1377; del buf1377  # reuse
        # Topologically Sorted Source Nodes: [scan_output_439], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1422, buf1409, buf1423, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1425 = buf1375; del buf1375  # reuse
        # Topologically Sorted Source Nodes: [scan_output_440], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1424, buf1409, buf1425, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1427 = buf1373; del buf1373  # reuse
        # Topologically Sorted Source Nodes: [scan_output_441], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1426, buf1409, buf1427, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1429 = buf1371; del buf1371  # reuse
        # Topologically Sorted Source Nodes: [scan_output_442], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1428, buf1409, buf1429, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1431 = buf1369; del buf1369  # reuse
        # Topologically Sorted Source Nodes: [scan_output_443], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1430, buf1409, buf1431, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1433 = buf1367; del buf1367  # reuse
        # Topologically Sorted Source Nodes: [mul_637, ssm_state_383, scan_output_444], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1432, buf1409, buf1433, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1445 = reinterpret_tensor(buf1410, (32, 4096, 11), (45056, 11, 1), 0); del buf1410  # reuse
        buf1434 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1413, buf1434, 131072, grid=grid(131072), stream=stream0)
        buf1435 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1415, buf1435, 131072, grid=grid(131072), stream=stream0)
        buf1436 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1417, buf1436, 131072, grid=grid(131072), stream=stream0)
        buf1437 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1419, buf1437, 131072, grid=grid(131072), stream=stream0)
        buf1438 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1421, buf1438, 131072, grid=grid(131072), stream=stream0)
        buf1439 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1423, buf1439, 131072, grid=grid(131072), stream=stream0)
        buf1440 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1425, buf1440, 131072, grid=grid(131072), stream=stream0)
        buf1441 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1427, buf1441, 131072, grid=grid(131072), stream=stream0)
        buf1442 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1429, buf1442, 131072, grid=grid(131072), stream=stream0)
        buf1443 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1431, buf1443, 131072, grid=grid(131072), stream=stream0)
        buf1444 = reinterpret_tensor(buf1445, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_445], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1433, buf1444, 131072, grid=grid(131072), stream=stream0)
        buf1446 = reinterpret_tensor(buf1399, (32, 11, 4096), (45056, 4096, 1), 0); del buf1399  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_31], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1445, buf1407, arg316_1, arg4_1, arg321_1, buf1405, buf1446, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg316_1
        del arg321_1
        del buf1407
        del buf1434
        del buf1435
        del buf1436
        del buf1437
        del buf1438
        del buf1439
        del buf1440
        del buf1441
        del buf1442
        del buf1443
        del buf1444
        buf1447 = reinterpret_tensor(buf1404, (352, 2048), (2048, 1), 0); del buf1404  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_31], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1446, arg322_1, buf1447, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg322_1
        buf1449 = reinterpret_tensor(buf1401, (32, 11, 2048), (22528, 2048, 1), 0); del buf1401  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_255, pow_33, variance_32, add_448, rsqrt_32, hidden_states_257, hidden_states_258], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf1402, buf1447, arg323_1, buf1449, 352, 2048, grid=grid(352), stream=stream0)
        del arg323_1
        buf1450 = buf1405; del buf1405  # reuse
        # Topologically Sorted Source Nodes: [linear_128], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1449, arg324_1, buf1450, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg324_1
        buf1451 = reinterpret_tensor(buf1446, (32, 4096, 11), (45056, 11, 1), 0); del buf1446  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_260], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1450, arg4_1, buf1451, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_260, conv1d_32], Original ATen: [aten.mul, aten.convolution]
        buf1452 = extern_kernels.convolution(buf1451, arg325_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1452, (32, 4096, 14), (57344, 14, 1))
        del arg325_1
        buf1453 = reinterpret_tensor(buf1451, (32, 11, 4096), (45056, 4096, 1), 0); del buf1451  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_32], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1452, arg326_1, arg4_1, buf1453, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1454 = buf1409; del buf1409  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1453, arg327_1, buf1454, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg327_1
        buf1455 = reinterpret_tensor(buf1453, (352, 4096), (4096, 1), 0); del buf1453  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_64], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1454, arg328_1, buf1455, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg328_1
        buf1456 = buf1411; del buf1411  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_32, deltaB_u_32], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1455, arg329_1, buf1454, buf1452, arg326_1, arg4_1, buf1456, 23068672, grid=grid(23068672), stream=stream0)
        buf1457 = buf1432; del buf1432  # reuse
        buf1459 = buf1430; del buf1430  # reuse
        buf1461 = buf1428; del buf1428  # reuse
        buf1463 = buf1426; del buf1426  # reuse
        buf1465 = buf1424; del buf1424  # reuse
        buf1467 = buf1422; del buf1422  # reuse
        buf1469 = buf1420; del buf1420  # reuse
        buf1471 = buf1418; del buf1418  # reuse
        buf1473 = buf1416; del buf1416  # reuse
        buf1475 = buf1414; del buf1414  # reuse
        buf1477 = buf1412; del buf1412  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_384, mul_647, ssm_state_385, mul_648, ssm_state_386, mul_649, ssm_state_387, mul_650, ssm_state_388, mul_651, ssm_state_389, mul_652, ssm_state_390, mul_653, ssm_state_391, mul_654, ssm_state_392, mul_655, ssm_state_393, mul_656, ssm_state_394, mul_657, ssm_state_395], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg330_1, buf1455, arg329_1, buf1456, buf1457, buf1459, buf1461, buf1463, buf1465, buf1467, buf1469, buf1471, buf1473, buf1475, buf1477, 2097152, grid=grid(2097152), stream=stream0)
        del arg329_1
        del arg330_1
        buf1458 = buf1433; del buf1433  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_384, mul_647, ssm_state_385, scan_output_448], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1457, buf1454, buf1458, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1460 = buf1431; del buf1431  # reuse
        # Topologically Sorted Source Nodes: [scan_output_449], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1459, buf1454, buf1460, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1462 = buf1429; del buf1429  # reuse
        # Topologically Sorted Source Nodes: [scan_output_450], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1461, buf1454, buf1462, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1464 = buf1427; del buf1427  # reuse
        # Topologically Sorted Source Nodes: [scan_output_451], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1463, buf1454, buf1464, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1466 = buf1425; del buf1425  # reuse
        # Topologically Sorted Source Nodes: [scan_output_452], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1465, buf1454, buf1466, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1468 = buf1423; del buf1423  # reuse
        # Topologically Sorted Source Nodes: [scan_output_453], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1467, buf1454, buf1468, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1470 = buf1421; del buf1421  # reuse
        # Topologically Sorted Source Nodes: [scan_output_454], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1469, buf1454, buf1470, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1472 = buf1419; del buf1419  # reuse
        # Topologically Sorted Source Nodes: [scan_output_455], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1471, buf1454, buf1472, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1474 = buf1417; del buf1417  # reuse
        # Topologically Sorted Source Nodes: [scan_output_456], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1473, buf1454, buf1474, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1476 = buf1415; del buf1415  # reuse
        # Topologically Sorted Source Nodes: [scan_output_457], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1475, buf1454, buf1476, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1478 = buf1413; del buf1413  # reuse
        # Topologically Sorted Source Nodes: [mul_657, ssm_state_395, scan_output_458], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1477, buf1454, buf1478, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1490 = reinterpret_tensor(buf1455, (32, 4096, 11), (45056, 11, 1), 0); del buf1455  # reuse
        buf1479 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1458, buf1479, 131072, grid=grid(131072), stream=stream0)
        buf1480 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1460, buf1480, 131072, grid=grid(131072), stream=stream0)
        buf1481 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1462, buf1481, 131072, grid=grid(131072), stream=stream0)
        buf1482 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1464, buf1482, 131072, grid=grid(131072), stream=stream0)
        buf1483 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1466, buf1483, 131072, grid=grid(131072), stream=stream0)
        buf1484 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1468, buf1484, 131072, grid=grid(131072), stream=stream0)
        buf1485 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1470, buf1485, 131072, grid=grid(131072), stream=stream0)
        buf1486 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1472, buf1486, 131072, grid=grid(131072), stream=stream0)
        buf1487 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1474, buf1487, 131072, grid=grid(131072), stream=stream0)
        buf1488 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1476, buf1488, 131072, grid=grid(131072), stream=stream0)
        buf1489 = reinterpret_tensor(buf1490, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_459], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1478, buf1489, 131072, grid=grid(131072), stream=stream0)
        buf1491 = reinterpret_tensor(buf1445, (32, 11, 4096), (45056, 4096, 1), 0); del buf1445  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_32], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1490, buf1452, arg326_1, arg4_1, arg331_1, buf1450, buf1491, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg326_1
        del arg331_1
        del buf1452
        del buf1479
        del buf1480
        del buf1481
        del buf1482
        del buf1483
        del buf1484
        del buf1485
        del buf1486
        del buf1487
        del buf1488
        del buf1489
        buf1492 = reinterpret_tensor(buf1449, (352, 2048), (2048, 1), 0); del buf1449  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1491, arg332_1, buf1492, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg332_1
        buf1494 = reinterpret_tensor(buf1356, (32, 11, 2048), (22528, 2048, 1), 0); del buf1356  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_255, hidden_states_263, pow_34, variance_33, add_462, rsqrt_33, hidden_states_265, hidden_states_266], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf1402, buf1447, buf1492, arg333_1, buf1494, 352, 2048, grid=grid(352), stream=stream0)
        del arg333_1
        buf1495 = buf1450; del buf1450  # reuse
        # Topologically Sorted Source Nodes: [linear_132], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1494, arg334_1, buf1495, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg334_1
        buf1496 = reinterpret_tensor(buf1491, (32, 4096, 11), (45056, 11, 1), 0); del buf1491  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_268], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1495, arg4_1, buf1496, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_268, conv1d_33], Original ATen: [aten.mul, aten.convolution]
        buf1497 = extern_kernels.convolution(buf1496, arg335_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1497, (32, 4096, 14), (57344, 14, 1))
        del arg335_1
        buf1498 = reinterpret_tensor(buf1496, (32, 11, 4096), (45056, 4096, 1), 0); del buf1496  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_33], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1497, arg336_1, arg4_1, buf1498, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1499 = buf1454; del buf1454  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_33], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1498, arg337_1, buf1499, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg337_1
        buf1500 = reinterpret_tensor(buf1498, (352, 4096), (4096, 1), 0); del buf1498  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_66], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1499, arg338_1, buf1500, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg338_1
        buf1501 = buf1456; del buf1456  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_33, deltaB_u_33], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1500, arg339_1, buf1499, buf1497, arg336_1, arg4_1, buf1501, 23068672, grid=grid(23068672), stream=stream0)
        buf1502 = buf1477; del buf1477  # reuse
        buf1504 = buf1475; del buf1475  # reuse
        buf1506 = buf1473; del buf1473  # reuse
        buf1508 = buf1471; del buf1471  # reuse
        buf1510 = buf1469; del buf1469  # reuse
        buf1512 = buf1467; del buf1467  # reuse
        buf1514 = buf1465; del buf1465  # reuse
        buf1516 = buf1463; del buf1463  # reuse
        buf1518 = buf1461; del buf1461  # reuse
        buf1520 = buf1459; del buf1459  # reuse
        buf1522 = buf1457; del buf1457  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_396, mul_667, ssm_state_397, mul_668, ssm_state_398, mul_669, ssm_state_399, mul_670, ssm_state_400, mul_671, ssm_state_401, mul_672, ssm_state_402, mul_673, ssm_state_403, mul_674, ssm_state_404, mul_675, ssm_state_405, mul_676, ssm_state_406, mul_677, ssm_state_407], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg340_1, buf1500, arg339_1, buf1501, buf1502, buf1504, buf1506, buf1508, buf1510, buf1512, buf1514, buf1516, buf1518, buf1520, buf1522, 2097152, grid=grid(2097152), stream=stream0)
        del arg339_1
        del arg340_1
        buf1503 = buf1478; del buf1478  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_396, mul_667, ssm_state_397, scan_output_462], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1502, buf1499, buf1503, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1505 = buf1476; del buf1476  # reuse
        # Topologically Sorted Source Nodes: [scan_output_463], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1504, buf1499, buf1505, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1507 = buf1474; del buf1474  # reuse
        # Topologically Sorted Source Nodes: [scan_output_464], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1506, buf1499, buf1507, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1509 = buf1472; del buf1472  # reuse
        # Topologically Sorted Source Nodes: [scan_output_465], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1508, buf1499, buf1509, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1511 = buf1470; del buf1470  # reuse
        # Topologically Sorted Source Nodes: [scan_output_466], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1510, buf1499, buf1511, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1513 = buf1468; del buf1468  # reuse
        # Topologically Sorted Source Nodes: [scan_output_467], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1512, buf1499, buf1513, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1515 = buf1466; del buf1466  # reuse
        # Topologically Sorted Source Nodes: [scan_output_468], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1514, buf1499, buf1515, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1517 = buf1464; del buf1464  # reuse
        # Topologically Sorted Source Nodes: [scan_output_469], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1516, buf1499, buf1517, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1519 = buf1462; del buf1462  # reuse
        # Topologically Sorted Source Nodes: [scan_output_470], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1518, buf1499, buf1519, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1521 = buf1460; del buf1460  # reuse
        # Topologically Sorted Source Nodes: [scan_output_471], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1520, buf1499, buf1521, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1523 = buf1458; del buf1458  # reuse
        # Topologically Sorted Source Nodes: [mul_677, ssm_state_407, scan_output_472], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1522, buf1499, buf1523, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1535 = reinterpret_tensor(buf1500, (32, 4096, 11), (45056, 11, 1), 0); del buf1500  # reuse
        buf1524 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1503, buf1524, 131072, grid=grid(131072), stream=stream0)
        buf1525 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1505, buf1525, 131072, grid=grid(131072), stream=stream0)
        buf1526 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1507, buf1526, 131072, grid=grid(131072), stream=stream0)
        buf1527 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1509, buf1527, 131072, grid=grid(131072), stream=stream0)
        buf1528 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1511, buf1528, 131072, grid=grid(131072), stream=stream0)
        buf1529 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1513, buf1529, 131072, grid=grid(131072), stream=stream0)
        buf1530 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1515, buf1530, 131072, grid=grid(131072), stream=stream0)
        buf1531 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1517, buf1531, 131072, grid=grid(131072), stream=stream0)
        buf1532 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1519, buf1532, 131072, grid=grid(131072), stream=stream0)
        buf1533 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1521, buf1533, 131072, grid=grid(131072), stream=stream0)
        buf1534 = reinterpret_tensor(buf1535, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_473], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1523, buf1534, 131072, grid=grid(131072), stream=stream0)
        buf1536 = reinterpret_tensor(buf1490, (32, 11, 4096), (45056, 4096, 1), 0); del buf1490  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_33], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1535, buf1497, arg336_1, arg4_1, arg341_1, buf1495, buf1536, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg336_1
        del arg341_1
        del buf1497
        del buf1524
        del buf1525
        del buf1526
        del buf1527
        del buf1528
        del buf1529
        del buf1530
        del buf1531
        del buf1532
        del buf1533
        del buf1534
        buf1537 = reinterpret_tensor(buf1494, (352, 2048), (2048, 1), 0); del buf1494  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_33], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1536, arg342_1, buf1537, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg342_1
        buf1539 = reinterpret_tensor(buf1311, (32, 11, 2048), (22528, 2048, 1), 0); del buf1311  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_255, hidden_states_263, hidden_states_271, pow_35, variance_34, add_476, rsqrt_34, hidden_states_273, hidden_states_274], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf1402, buf1447, buf1492, buf1537, arg343_1, buf1539, 352, 2048, grid=grid(352), stream=stream0)
        del arg343_1
        buf1540 = buf1495; del buf1495  # reuse
        # Topologically Sorted Source Nodes: [linear_136], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1539, arg344_1, buf1540, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg344_1
        buf1541 = reinterpret_tensor(buf1536, (32, 4096, 11), (45056, 11, 1), 0); del buf1536  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_276], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1540, arg4_1, buf1541, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_276, conv1d_34], Original ATen: [aten.mul, aten.convolution]
        buf1542 = extern_kernels.convolution(buf1541, arg345_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1542, (32, 4096, 14), (57344, 14, 1))
        del arg345_1
        buf1543 = reinterpret_tensor(buf1541, (32, 11, 4096), (45056, 4096, 1), 0); del buf1541  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_34], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1542, arg346_1, arg4_1, buf1543, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1544 = buf1499; del buf1499  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_34], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1543, arg347_1, buf1544, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg347_1
        buf1545 = reinterpret_tensor(buf1543, (352, 4096), (4096, 1), 0); del buf1543  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_68], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1544, arg348_1, buf1545, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg348_1
        buf1546 = buf1501; del buf1501  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_34, deltaB_u_34], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1545, arg349_1, buf1544, buf1542, arg346_1, arg4_1, buf1546, 23068672, grid=grid(23068672), stream=stream0)
        buf1547 = buf1522; del buf1522  # reuse
        buf1549 = buf1520; del buf1520  # reuse
        buf1551 = buf1518; del buf1518  # reuse
        buf1553 = buf1516; del buf1516  # reuse
        buf1555 = buf1514; del buf1514  # reuse
        buf1557 = buf1512; del buf1512  # reuse
        buf1559 = buf1510; del buf1510  # reuse
        buf1561 = buf1508; del buf1508  # reuse
        buf1563 = buf1506; del buf1506  # reuse
        buf1565 = buf1504; del buf1504  # reuse
        buf1567 = buf1502; del buf1502  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_408, mul_687, ssm_state_409, mul_688, ssm_state_410, mul_689, ssm_state_411, mul_690, ssm_state_412, mul_691, ssm_state_413, mul_692, ssm_state_414, mul_693, ssm_state_415, mul_694, ssm_state_416, mul_695, ssm_state_417, mul_696, ssm_state_418, mul_697, ssm_state_419], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg350_1, buf1545, arg349_1, buf1546, buf1547, buf1549, buf1551, buf1553, buf1555, buf1557, buf1559, buf1561, buf1563, buf1565, buf1567, 2097152, grid=grid(2097152), stream=stream0)
        del arg349_1
        del arg350_1
        buf1548 = buf1523; del buf1523  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_408, mul_687, ssm_state_409, scan_output_476], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1547, buf1544, buf1548, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1550 = buf1521; del buf1521  # reuse
        # Topologically Sorted Source Nodes: [scan_output_477], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1549, buf1544, buf1550, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1552 = buf1519; del buf1519  # reuse
        # Topologically Sorted Source Nodes: [scan_output_478], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1551, buf1544, buf1552, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1554 = buf1517; del buf1517  # reuse
        # Topologically Sorted Source Nodes: [scan_output_479], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1553, buf1544, buf1554, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1556 = buf1515; del buf1515  # reuse
        # Topologically Sorted Source Nodes: [scan_output_480], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1555, buf1544, buf1556, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1558 = buf1513; del buf1513  # reuse
        # Topologically Sorted Source Nodes: [scan_output_481], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1557, buf1544, buf1558, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1560 = buf1511; del buf1511  # reuse
        # Topologically Sorted Source Nodes: [scan_output_482], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1559, buf1544, buf1560, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1562 = buf1509; del buf1509  # reuse
        # Topologically Sorted Source Nodes: [scan_output_483], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1561, buf1544, buf1562, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1564 = buf1507; del buf1507  # reuse
        # Topologically Sorted Source Nodes: [scan_output_484], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1563, buf1544, buf1564, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1566 = buf1505; del buf1505  # reuse
        # Topologically Sorted Source Nodes: [scan_output_485], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1565, buf1544, buf1566, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1568 = buf1503; del buf1503  # reuse
        # Topologically Sorted Source Nodes: [mul_697, ssm_state_419, scan_output_486], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1567, buf1544, buf1568, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1580 = reinterpret_tensor(buf1545, (32, 4096, 11), (45056, 11, 1), 0); del buf1545  # reuse
        buf1569 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1548, buf1569, 131072, grid=grid(131072), stream=stream0)
        buf1570 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1550, buf1570, 131072, grid=grid(131072), stream=stream0)
        buf1571 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1552, buf1571, 131072, grid=grid(131072), stream=stream0)
        buf1572 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1554, buf1572, 131072, grid=grid(131072), stream=stream0)
        buf1573 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1556, buf1573, 131072, grid=grid(131072), stream=stream0)
        buf1574 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1558, buf1574, 131072, grid=grid(131072), stream=stream0)
        buf1575 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1560, buf1575, 131072, grid=grid(131072), stream=stream0)
        buf1576 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1562, buf1576, 131072, grid=grid(131072), stream=stream0)
        buf1577 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1564, buf1577, 131072, grid=grid(131072), stream=stream0)
        buf1578 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1566, buf1578, 131072, grid=grid(131072), stream=stream0)
        buf1579 = reinterpret_tensor(buf1580, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_487], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1568, buf1579, 131072, grid=grid(131072), stream=stream0)
        buf1581 = reinterpret_tensor(buf1535, (32, 11, 4096), (45056, 4096, 1), 0); del buf1535  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_34], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1580, buf1542, arg346_1, arg4_1, arg351_1, buf1540, buf1581, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg346_1
        del arg351_1
        del buf1542
        del buf1569
        del buf1570
        del buf1571
        del buf1572
        del buf1573
        del buf1574
        del buf1575
        del buf1576
        del buf1577
        del buf1578
        del buf1579
        buf1582 = reinterpret_tensor(buf1539, (352, 2048), (2048, 1), 0); del buf1539  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_34], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1581, arg352_1, buf1582, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg352_1
        buf1583 = buf1402; del buf1402  # reuse
        buf1585 = reinterpret_tensor(buf1266, (32, 11, 2048), (22528, 2048, 1), 0); del buf1266  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_255, hidden_states_263, hidden_states_271, hidden_states_279, pow_36, variance_35, add_490, rsqrt_35, hidden_states_281, hidden_states_282], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(buf1583, buf1447, buf1492, buf1537, buf1582, arg353_1, buf1585, 352, 2048, grid=grid(352), stream=stream0)
        del arg353_1
        buf1586 = buf1540; del buf1540  # reuse
        # Topologically Sorted Source Nodes: [linear_140], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1585, arg354_1, buf1586, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg354_1
        buf1587 = reinterpret_tensor(buf1581, (32, 4096, 11), (45056, 11, 1), 0); del buf1581  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_284], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1586, arg4_1, buf1587, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_284, conv1d_35], Original ATen: [aten.mul, aten.convolution]
        buf1588 = extern_kernels.convolution(buf1587, arg355_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1588, (32, 4096, 14), (57344, 14, 1))
        del arg355_1
        buf1589 = reinterpret_tensor(buf1587, (32, 11, 4096), (45056, 4096, 1), 0); del buf1587  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_35], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1588, arg356_1, arg4_1, buf1589, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1590 = buf1544; del buf1544  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1589, arg357_1, buf1590, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg357_1
        buf1591 = reinterpret_tensor(buf1589, (352, 4096), (4096, 1), 0); del buf1589  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_70], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1590, arg358_1, buf1591, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg358_1
        buf1592 = buf1546; del buf1546  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_35, deltaB_u_35], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1591, arg359_1, buf1590, buf1588, arg356_1, arg4_1, buf1592, 23068672, grid=grid(23068672), stream=stream0)
        buf1593 = buf1567; del buf1567  # reuse
        buf1595 = buf1565; del buf1565  # reuse
        buf1597 = buf1563; del buf1563  # reuse
        buf1599 = buf1561; del buf1561  # reuse
        buf1601 = buf1559; del buf1559  # reuse
        buf1603 = buf1557; del buf1557  # reuse
        buf1605 = buf1555; del buf1555  # reuse
        buf1607 = buf1553; del buf1553  # reuse
        buf1609 = buf1551; del buf1551  # reuse
        buf1611 = buf1549; del buf1549  # reuse
        buf1613 = buf1547; del buf1547  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_420, mul_707, ssm_state_421, mul_708, ssm_state_422, mul_709, ssm_state_423, mul_710, ssm_state_424, mul_711, ssm_state_425, mul_712, ssm_state_426, mul_713, ssm_state_427, mul_714, ssm_state_428, mul_715, ssm_state_429, mul_716, ssm_state_430, mul_717, ssm_state_431], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg360_1, buf1591, arg359_1, buf1592, buf1593, buf1595, buf1597, buf1599, buf1601, buf1603, buf1605, buf1607, buf1609, buf1611, buf1613, 2097152, grid=grid(2097152), stream=stream0)
        del arg359_1
        del arg360_1
        buf1594 = buf1568; del buf1568  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_420, mul_707, ssm_state_421, scan_output_490], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1593, buf1590, buf1594, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1596 = buf1566; del buf1566  # reuse
        # Topologically Sorted Source Nodes: [scan_output_491], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1595, buf1590, buf1596, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1598 = buf1564; del buf1564  # reuse
        # Topologically Sorted Source Nodes: [scan_output_492], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1597, buf1590, buf1598, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1600 = buf1562; del buf1562  # reuse
        # Topologically Sorted Source Nodes: [scan_output_493], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1599, buf1590, buf1600, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1602 = buf1560; del buf1560  # reuse
        # Topologically Sorted Source Nodes: [scan_output_494], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1601, buf1590, buf1602, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1604 = buf1558; del buf1558  # reuse
        # Topologically Sorted Source Nodes: [scan_output_495], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1603, buf1590, buf1604, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1606 = buf1556; del buf1556  # reuse
        # Topologically Sorted Source Nodes: [scan_output_496], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1605, buf1590, buf1606, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1608 = buf1554; del buf1554  # reuse
        # Topologically Sorted Source Nodes: [scan_output_497], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1607, buf1590, buf1608, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1610 = buf1552; del buf1552  # reuse
        # Topologically Sorted Source Nodes: [scan_output_498], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1609, buf1590, buf1610, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1612 = buf1550; del buf1550  # reuse
        # Topologically Sorted Source Nodes: [scan_output_499], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1611, buf1590, buf1612, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1614 = buf1548; del buf1548  # reuse
        # Topologically Sorted Source Nodes: [mul_717, ssm_state_431, scan_output_500], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1613, buf1590, buf1614, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1626 = reinterpret_tensor(buf1591, (32, 4096, 11), (45056, 11, 1), 0); del buf1591  # reuse
        buf1615 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1594, buf1615, 131072, grid=grid(131072), stream=stream0)
        buf1616 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1596, buf1616, 131072, grid=grid(131072), stream=stream0)
        buf1617 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1598, buf1617, 131072, grid=grid(131072), stream=stream0)
        buf1618 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1600, buf1618, 131072, grid=grid(131072), stream=stream0)
        buf1619 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1602, buf1619, 131072, grid=grid(131072), stream=stream0)
        buf1620 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1604, buf1620, 131072, grid=grid(131072), stream=stream0)
        buf1621 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1606, buf1621, 131072, grid=grid(131072), stream=stream0)
        buf1622 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1608, buf1622, 131072, grid=grid(131072), stream=stream0)
        buf1623 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1610, buf1623, 131072, grid=grid(131072), stream=stream0)
        buf1624 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1612, buf1624, 131072, grid=grid(131072), stream=stream0)
        buf1625 = reinterpret_tensor(buf1626, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_501], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1614, buf1625, 131072, grid=grid(131072), stream=stream0)
        buf1627 = reinterpret_tensor(buf1580, (32, 11, 4096), (45056, 4096, 1), 0); del buf1580  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_35], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1626, buf1588, arg356_1, arg4_1, arg361_1, buf1586, buf1627, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg356_1
        del arg361_1
        del buf1588
        del buf1615
        del buf1616
        del buf1617
        del buf1618
        del buf1619
        del buf1620
        del buf1621
        del buf1622
        del buf1623
        del buf1624
        del buf1625
        buf1628 = reinterpret_tensor(buf1585, (352, 2048), (2048, 1), 0); del buf1585  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1627, arg362_1, buf1628, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg362_1
        buf1630 = reinterpret_tensor(buf1582, (32, 11, 2048), (22528, 2048, 1), 0); del buf1582  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_287, pow_37, variance_36, add_504, rsqrt_36, hidden_states_289, hidden_states_290], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf1583, buf1628, arg363_1, buf1630, 352, 2048, grid=grid(352), stream=stream0)
        del arg363_1
        buf1631 = buf1586; del buf1586  # reuse
        # Topologically Sorted Source Nodes: [linear_144], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1630, arg364_1, buf1631, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg364_1
        buf1632 = reinterpret_tensor(buf1627, (32, 4096, 11), (45056, 11, 1), 0); del buf1627  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_292], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1631, arg4_1, buf1632, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_292, conv1d_36], Original ATen: [aten.mul, aten.convolution]
        buf1633 = extern_kernels.convolution(buf1632, arg365_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1633, (32, 4096, 14), (57344, 14, 1))
        del arg365_1
        buf1634 = reinterpret_tensor(buf1632, (32, 11, 4096), (45056, 4096, 1), 0); del buf1632  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_36], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1633, arg366_1, arg4_1, buf1634, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1635 = buf1590; del buf1590  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1634, arg367_1, buf1635, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg367_1
        buf1636 = reinterpret_tensor(buf1634, (352, 4096), (4096, 1), 0); del buf1634  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_72], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1635, arg368_1, buf1636, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg368_1
        buf1637 = buf1592; del buf1592  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_36, deltaB_u_36], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1636, arg369_1, buf1635, buf1633, arg366_1, arg4_1, buf1637, 23068672, grid=grid(23068672), stream=stream0)
        buf1638 = buf1613; del buf1613  # reuse
        buf1640 = buf1611; del buf1611  # reuse
        buf1642 = buf1609; del buf1609  # reuse
        buf1644 = buf1607; del buf1607  # reuse
        buf1646 = buf1605; del buf1605  # reuse
        buf1648 = buf1603; del buf1603  # reuse
        buf1650 = buf1601; del buf1601  # reuse
        buf1652 = buf1599; del buf1599  # reuse
        buf1654 = buf1597; del buf1597  # reuse
        buf1656 = buf1595; del buf1595  # reuse
        buf1658 = buf1593; del buf1593  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_432, mul_727, ssm_state_433, mul_728, ssm_state_434, mul_729, ssm_state_435, mul_730, ssm_state_436, mul_731, ssm_state_437, mul_732, ssm_state_438, mul_733, ssm_state_439, mul_734, ssm_state_440, mul_735, ssm_state_441, mul_736, ssm_state_442, mul_737, ssm_state_443], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg370_1, buf1636, arg369_1, buf1637, buf1638, buf1640, buf1642, buf1644, buf1646, buf1648, buf1650, buf1652, buf1654, buf1656, buf1658, 2097152, grid=grid(2097152), stream=stream0)
        del arg369_1
        del arg370_1
        buf1639 = buf1614; del buf1614  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_432, mul_727, ssm_state_433, scan_output_504], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1638, buf1635, buf1639, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1641 = buf1612; del buf1612  # reuse
        # Topologically Sorted Source Nodes: [scan_output_505], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1640, buf1635, buf1641, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1643 = buf1610; del buf1610  # reuse
        # Topologically Sorted Source Nodes: [scan_output_506], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1642, buf1635, buf1643, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1645 = buf1608; del buf1608  # reuse
        # Topologically Sorted Source Nodes: [scan_output_507], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1644, buf1635, buf1645, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1647 = buf1606; del buf1606  # reuse
        # Topologically Sorted Source Nodes: [scan_output_508], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1646, buf1635, buf1647, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1649 = buf1604; del buf1604  # reuse
        # Topologically Sorted Source Nodes: [scan_output_509], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1648, buf1635, buf1649, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1651 = buf1602; del buf1602  # reuse
        # Topologically Sorted Source Nodes: [scan_output_510], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1650, buf1635, buf1651, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1653 = buf1600; del buf1600  # reuse
        # Topologically Sorted Source Nodes: [scan_output_511], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1652, buf1635, buf1653, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1655 = buf1598; del buf1598  # reuse
        # Topologically Sorted Source Nodes: [scan_output_512], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1654, buf1635, buf1655, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1657 = buf1596; del buf1596  # reuse
        # Topologically Sorted Source Nodes: [scan_output_513], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1656, buf1635, buf1657, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1659 = buf1594; del buf1594  # reuse
        # Topologically Sorted Source Nodes: [mul_737, ssm_state_443, scan_output_514], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1658, buf1635, buf1659, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1671 = reinterpret_tensor(buf1636, (32, 4096, 11), (45056, 11, 1), 0); del buf1636  # reuse
        buf1660 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1639, buf1660, 131072, grid=grid(131072), stream=stream0)
        buf1661 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1641, buf1661, 131072, grid=grid(131072), stream=stream0)
        buf1662 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1643, buf1662, 131072, grid=grid(131072), stream=stream0)
        buf1663 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1645, buf1663, 131072, grid=grid(131072), stream=stream0)
        buf1664 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1647, buf1664, 131072, grid=grid(131072), stream=stream0)
        buf1665 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1649, buf1665, 131072, grid=grid(131072), stream=stream0)
        buf1666 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1651, buf1666, 131072, grid=grid(131072), stream=stream0)
        buf1667 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1653, buf1667, 131072, grid=grid(131072), stream=stream0)
        buf1668 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1655, buf1668, 131072, grid=grid(131072), stream=stream0)
        buf1669 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1657, buf1669, 131072, grid=grid(131072), stream=stream0)
        buf1670 = reinterpret_tensor(buf1671, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_515], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1659, buf1670, 131072, grid=grid(131072), stream=stream0)
        buf1672 = reinterpret_tensor(buf1626, (32, 11, 4096), (45056, 4096, 1), 0); del buf1626  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_36], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1671, buf1633, arg366_1, arg4_1, arg371_1, buf1631, buf1672, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg366_1
        del arg371_1
        del buf1633
        del buf1660
        del buf1661
        del buf1662
        del buf1663
        del buf1664
        del buf1665
        del buf1666
        del buf1667
        del buf1668
        del buf1669
        del buf1670
        buf1673 = reinterpret_tensor(buf1630, (352, 2048), (2048, 1), 0); del buf1630  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1672, arg372_1, buf1673, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg372_1
        buf1675 = reinterpret_tensor(buf1537, (32, 11, 2048), (22528, 2048, 1), 0); del buf1537  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_287, hidden_states_295, pow_38, variance_37, add_518, rsqrt_37, hidden_states_297, hidden_states_298], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf1583, buf1628, buf1673, arg373_1, buf1675, 352, 2048, grid=grid(352), stream=stream0)
        del arg373_1
        buf1676 = buf1631; del buf1631  # reuse
        # Topologically Sorted Source Nodes: [linear_148], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1675, arg374_1, buf1676, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg374_1
        buf1677 = reinterpret_tensor(buf1672, (32, 4096, 11), (45056, 11, 1), 0); del buf1672  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_300], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1676, arg4_1, buf1677, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_300, conv1d_37], Original ATen: [aten.mul, aten.convolution]
        buf1678 = extern_kernels.convolution(buf1677, arg375_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1678, (32, 4096, 14), (57344, 14, 1))
        del arg375_1
        buf1679 = reinterpret_tensor(buf1677, (32, 11, 4096), (45056, 4096, 1), 0); del buf1677  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_37], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1678, arg376_1, arg4_1, buf1679, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1680 = buf1635; del buf1635  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_37], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1679, arg377_1, buf1680, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg377_1
        buf1681 = reinterpret_tensor(buf1679, (352, 4096), (4096, 1), 0); del buf1679  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_74], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1680, arg378_1, buf1681, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg378_1
        buf1682 = buf1637; del buf1637  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_37, deltaB_u_37], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1681, arg379_1, buf1680, buf1678, arg376_1, arg4_1, buf1682, 23068672, grid=grid(23068672), stream=stream0)
        buf1683 = buf1658; del buf1658  # reuse
        buf1685 = buf1656; del buf1656  # reuse
        buf1687 = buf1654; del buf1654  # reuse
        buf1689 = buf1652; del buf1652  # reuse
        buf1691 = buf1650; del buf1650  # reuse
        buf1693 = buf1648; del buf1648  # reuse
        buf1695 = buf1646; del buf1646  # reuse
        buf1697 = buf1644; del buf1644  # reuse
        buf1699 = buf1642; del buf1642  # reuse
        buf1701 = buf1640; del buf1640  # reuse
        buf1703 = buf1638; del buf1638  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_444, mul_747, ssm_state_445, mul_748, ssm_state_446, mul_749, ssm_state_447, mul_750, ssm_state_448, mul_751, ssm_state_449, mul_752, ssm_state_450, mul_753, ssm_state_451, mul_754, ssm_state_452, mul_755, ssm_state_453, mul_756, ssm_state_454, mul_757, ssm_state_455], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg380_1, buf1681, arg379_1, buf1682, buf1683, buf1685, buf1687, buf1689, buf1691, buf1693, buf1695, buf1697, buf1699, buf1701, buf1703, 2097152, grid=grid(2097152), stream=stream0)
        del arg379_1
        del arg380_1
        buf1684 = buf1659; del buf1659  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_444, mul_747, ssm_state_445, scan_output_518], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1683, buf1680, buf1684, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1686 = buf1657; del buf1657  # reuse
        # Topologically Sorted Source Nodes: [scan_output_519], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1685, buf1680, buf1686, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1688 = buf1655; del buf1655  # reuse
        # Topologically Sorted Source Nodes: [scan_output_520], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1687, buf1680, buf1688, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1690 = buf1653; del buf1653  # reuse
        # Topologically Sorted Source Nodes: [scan_output_521], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1689, buf1680, buf1690, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1692 = buf1651; del buf1651  # reuse
        # Topologically Sorted Source Nodes: [scan_output_522], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1691, buf1680, buf1692, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1694 = buf1649; del buf1649  # reuse
        # Topologically Sorted Source Nodes: [scan_output_523], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1693, buf1680, buf1694, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1696 = buf1647; del buf1647  # reuse
        # Topologically Sorted Source Nodes: [scan_output_524], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1695, buf1680, buf1696, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1698 = buf1645; del buf1645  # reuse
        # Topologically Sorted Source Nodes: [scan_output_525], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1697, buf1680, buf1698, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1700 = buf1643; del buf1643  # reuse
        # Topologically Sorted Source Nodes: [scan_output_526], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1699, buf1680, buf1700, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1702 = buf1641; del buf1641  # reuse
        # Topologically Sorted Source Nodes: [scan_output_527], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1701, buf1680, buf1702, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1704 = buf1639; del buf1639  # reuse
        # Topologically Sorted Source Nodes: [mul_757, ssm_state_455, scan_output_528], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1703, buf1680, buf1704, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1716 = reinterpret_tensor(buf1681, (32, 4096, 11), (45056, 11, 1), 0); del buf1681  # reuse
        buf1705 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1684, buf1705, 131072, grid=grid(131072), stream=stream0)
        buf1706 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1686, buf1706, 131072, grid=grid(131072), stream=stream0)
        buf1707 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1688, buf1707, 131072, grid=grid(131072), stream=stream0)
        buf1708 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1690, buf1708, 131072, grid=grid(131072), stream=stream0)
        buf1709 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1692, buf1709, 131072, grid=grid(131072), stream=stream0)
        buf1710 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1694, buf1710, 131072, grid=grid(131072), stream=stream0)
        buf1711 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1696, buf1711, 131072, grid=grid(131072), stream=stream0)
        buf1712 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1698, buf1712, 131072, grid=grid(131072), stream=stream0)
        buf1713 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1700, buf1713, 131072, grid=grid(131072), stream=stream0)
        buf1714 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1702, buf1714, 131072, grid=grid(131072), stream=stream0)
        buf1715 = reinterpret_tensor(buf1716, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_529], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1704, buf1715, 131072, grid=grid(131072), stream=stream0)
        buf1717 = reinterpret_tensor(buf1671, (32, 11, 4096), (45056, 4096, 1), 0); del buf1671  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_37], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1716, buf1678, arg376_1, arg4_1, arg381_1, buf1676, buf1717, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg376_1
        del arg381_1
        del buf1678
        del buf1705
        del buf1706
        del buf1707
        del buf1708
        del buf1709
        del buf1710
        del buf1711
        del buf1712
        del buf1713
        del buf1714
        del buf1715
        buf1718 = reinterpret_tensor(buf1675, (352, 2048), (2048, 1), 0); del buf1675  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_37], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1717, arg382_1, buf1718, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg382_1
        buf1720 = reinterpret_tensor(buf1492, (32, 11, 2048), (22528, 2048, 1), 0); del buf1492  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_287, hidden_states_295, hidden_states_303, pow_39, variance_38, add_532, rsqrt_38, hidden_states_305, hidden_states_306], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf1583, buf1628, buf1673, buf1718, arg383_1, buf1720, 352, 2048, grid=grid(352), stream=stream0)
        del arg383_1
        buf1721 = buf1676; del buf1676  # reuse
        # Topologically Sorted Source Nodes: [linear_152], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1720, arg384_1, buf1721, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg384_1
        buf1722 = reinterpret_tensor(buf1717, (32, 4096, 11), (45056, 11, 1), 0); del buf1717  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_308], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1721, arg4_1, buf1722, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_308, conv1d_38], Original ATen: [aten.mul, aten.convolution]
        buf1723 = extern_kernels.convolution(buf1722, arg385_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1723, (32, 4096, 14), (57344, 14, 1))
        del arg385_1
        buf1724 = reinterpret_tensor(buf1722, (32, 11, 4096), (45056, 4096, 1), 0); del buf1722  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_38], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1723, arg386_1, arg4_1, buf1724, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1725 = buf1680; del buf1680  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_38], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1724, arg387_1, buf1725, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg387_1
        buf1726 = reinterpret_tensor(buf1724, (352, 4096), (4096, 1), 0); del buf1724  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_76], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1725, arg388_1, buf1726, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg388_1
        buf1727 = buf1682; del buf1682  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_38, deltaB_u_38], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1726, arg389_1, buf1725, buf1723, arg386_1, arg4_1, buf1727, 23068672, grid=grid(23068672), stream=stream0)
        buf1728 = buf1703; del buf1703  # reuse
        buf1730 = buf1701; del buf1701  # reuse
        buf1732 = buf1699; del buf1699  # reuse
        buf1734 = buf1697; del buf1697  # reuse
        buf1736 = buf1695; del buf1695  # reuse
        buf1738 = buf1693; del buf1693  # reuse
        buf1740 = buf1691; del buf1691  # reuse
        buf1742 = buf1689; del buf1689  # reuse
        buf1744 = buf1687; del buf1687  # reuse
        buf1746 = buf1685; del buf1685  # reuse
        buf1748 = buf1683; del buf1683  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_456, mul_767, ssm_state_457, mul_768, ssm_state_458, mul_769, ssm_state_459, mul_770, ssm_state_460, mul_771, ssm_state_461, mul_772, ssm_state_462, mul_773, ssm_state_463, mul_774, ssm_state_464, mul_775, ssm_state_465, mul_776, ssm_state_466, mul_777, ssm_state_467], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg390_1, buf1726, arg389_1, buf1727, buf1728, buf1730, buf1732, buf1734, buf1736, buf1738, buf1740, buf1742, buf1744, buf1746, buf1748, 2097152, grid=grid(2097152), stream=stream0)
        del arg389_1
        del arg390_1
        buf1729 = buf1704; del buf1704  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_456, mul_767, ssm_state_457, scan_output_532], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1728, buf1725, buf1729, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1731 = buf1702; del buf1702  # reuse
        # Topologically Sorted Source Nodes: [scan_output_533], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1730, buf1725, buf1731, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1733 = buf1700; del buf1700  # reuse
        # Topologically Sorted Source Nodes: [scan_output_534], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1732, buf1725, buf1733, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1735 = buf1698; del buf1698  # reuse
        # Topologically Sorted Source Nodes: [scan_output_535], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1734, buf1725, buf1735, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1737 = buf1696; del buf1696  # reuse
        # Topologically Sorted Source Nodes: [scan_output_536], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1736, buf1725, buf1737, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1739 = buf1694; del buf1694  # reuse
        # Topologically Sorted Source Nodes: [scan_output_537], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1738, buf1725, buf1739, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1741 = buf1692; del buf1692  # reuse
        # Topologically Sorted Source Nodes: [scan_output_538], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1740, buf1725, buf1741, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1743 = buf1690; del buf1690  # reuse
        # Topologically Sorted Source Nodes: [scan_output_539], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1742, buf1725, buf1743, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1745 = buf1688; del buf1688  # reuse
        # Topologically Sorted Source Nodes: [scan_output_540], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1744, buf1725, buf1745, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1747 = buf1686; del buf1686  # reuse
        # Topologically Sorted Source Nodes: [scan_output_541], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1746, buf1725, buf1747, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1749 = buf1684; del buf1684  # reuse
        # Topologically Sorted Source Nodes: [mul_777, ssm_state_467, scan_output_542], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1748, buf1725, buf1749, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1761 = reinterpret_tensor(buf1726, (32, 4096, 11), (45056, 11, 1), 0); del buf1726  # reuse
        buf1750 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1729, buf1750, 131072, grid=grid(131072), stream=stream0)
        buf1751 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1731, buf1751, 131072, grid=grid(131072), stream=stream0)
        buf1752 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1733, buf1752, 131072, grid=grid(131072), stream=stream0)
        buf1753 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1735, buf1753, 131072, grid=grid(131072), stream=stream0)
        buf1754 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1737, buf1754, 131072, grid=grid(131072), stream=stream0)
        buf1755 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1739, buf1755, 131072, grid=grid(131072), stream=stream0)
        buf1756 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1741, buf1756, 131072, grid=grid(131072), stream=stream0)
        buf1757 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1743, buf1757, 131072, grid=grid(131072), stream=stream0)
        buf1758 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1745, buf1758, 131072, grid=grid(131072), stream=stream0)
        buf1759 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1747, buf1759, 131072, grid=grid(131072), stream=stream0)
        buf1760 = reinterpret_tensor(buf1761, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_543], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1749, buf1760, 131072, grid=grid(131072), stream=stream0)
        buf1762 = reinterpret_tensor(buf1716, (32, 11, 4096), (45056, 4096, 1), 0); del buf1716  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_38], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1761, buf1723, arg386_1, arg4_1, arg391_1, buf1721, buf1762, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg386_1
        del arg391_1
        del buf1723
        del buf1750
        del buf1751
        del buf1752
        del buf1753
        del buf1754
        del buf1755
        del buf1756
        del buf1757
        del buf1758
        del buf1759
        del buf1760
        buf1763 = reinterpret_tensor(buf1720, (352, 2048), (2048, 1), 0); del buf1720  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_38], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1762, arg392_1, buf1763, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg392_1
        buf1764 = buf1583; del buf1583  # reuse
        buf1766 = reinterpret_tensor(buf1447, (32, 11, 2048), (22528, 2048, 1), 0); del buf1447  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_287, hidden_states_295, hidden_states_303, hidden_states_311, pow_40, variance_39, add_546, rsqrt_39, hidden_states_313, hidden_states_314], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(buf1764, buf1628, buf1673, buf1718, buf1763, arg393_1, buf1766, 352, 2048, grid=grid(352), stream=stream0)
        del arg393_1
        buf1767 = buf1721; del buf1721  # reuse
        # Topologically Sorted Source Nodes: [linear_156], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1766, arg394_1, buf1767, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg394_1
        buf1768 = reinterpret_tensor(buf1762, (32, 4096, 11), (45056, 11, 1), 0); del buf1762  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_316], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1767, arg4_1, buf1768, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_316, conv1d_39], Original ATen: [aten.mul, aten.convolution]
        buf1769 = extern_kernels.convolution(buf1768, arg395_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1769, (32, 4096, 14), (57344, 14, 1))
        del arg395_1
        buf1770 = reinterpret_tensor(buf1768, (32, 11, 4096), (45056, 4096, 1), 0); del buf1768  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_39], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1769, arg396_1, arg4_1, buf1770, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1771 = buf1725; del buf1725  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1770, arg397_1, buf1771, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg397_1
        buf1772 = reinterpret_tensor(buf1770, (352, 4096), (4096, 1), 0); del buf1770  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_78], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1771, arg398_1, buf1772, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg398_1
        buf1773 = buf1727; del buf1727  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_39, deltaB_u_39], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1772, arg399_1, buf1771, buf1769, arg396_1, arg4_1, buf1773, 23068672, grid=grid(23068672), stream=stream0)
        buf1774 = buf1748; del buf1748  # reuse
        buf1776 = buf1746; del buf1746  # reuse
        buf1778 = buf1744; del buf1744  # reuse
        buf1780 = buf1742; del buf1742  # reuse
        buf1782 = buf1740; del buf1740  # reuse
        buf1784 = buf1738; del buf1738  # reuse
        buf1786 = buf1736; del buf1736  # reuse
        buf1788 = buf1734; del buf1734  # reuse
        buf1790 = buf1732; del buf1732  # reuse
        buf1792 = buf1730; del buf1730  # reuse
        buf1794 = buf1728; del buf1728  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_468, mul_787, ssm_state_469, mul_788, ssm_state_470, mul_789, ssm_state_471, mul_790, ssm_state_472, mul_791, ssm_state_473, mul_792, ssm_state_474, mul_793, ssm_state_475, mul_794, ssm_state_476, mul_795, ssm_state_477, mul_796, ssm_state_478, mul_797, ssm_state_479], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg400_1, buf1772, arg399_1, buf1773, buf1774, buf1776, buf1778, buf1780, buf1782, buf1784, buf1786, buf1788, buf1790, buf1792, buf1794, 2097152, grid=grid(2097152), stream=stream0)
        del arg399_1
        del arg400_1
        buf1775 = buf1749; del buf1749  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_468, mul_787, ssm_state_469, scan_output_546], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1774, buf1771, buf1775, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1777 = buf1747; del buf1747  # reuse
        # Topologically Sorted Source Nodes: [scan_output_547], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1776, buf1771, buf1777, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1779 = buf1745; del buf1745  # reuse
        # Topologically Sorted Source Nodes: [scan_output_548], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1778, buf1771, buf1779, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1781 = buf1743; del buf1743  # reuse
        # Topologically Sorted Source Nodes: [scan_output_549], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1780, buf1771, buf1781, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1783 = buf1741; del buf1741  # reuse
        # Topologically Sorted Source Nodes: [scan_output_550], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1782, buf1771, buf1783, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1785 = buf1739; del buf1739  # reuse
        # Topologically Sorted Source Nodes: [scan_output_551], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1784, buf1771, buf1785, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1787 = buf1737; del buf1737  # reuse
        # Topologically Sorted Source Nodes: [scan_output_552], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1786, buf1771, buf1787, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1789 = buf1735; del buf1735  # reuse
        # Topologically Sorted Source Nodes: [scan_output_553], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1788, buf1771, buf1789, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1791 = buf1733; del buf1733  # reuse
        # Topologically Sorted Source Nodes: [scan_output_554], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1790, buf1771, buf1791, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1793 = buf1731; del buf1731  # reuse
        # Topologically Sorted Source Nodes: [scan_output_555], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1792, buf1771, buf1793, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1795 = buf1729; del buf1729  # reuse
        # Topologically Sorted Source Nodes: [mul_797, ssm_state_479, scan_output_556], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1794, buf1771, buf1795, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1807 = reinterpret_tensor(buf1772, (32, 4096, 11), (45056, 11, 1), 0); del buf1772  # reuse
        buf1796 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1775, buf1796, 131072, grid=grid(131072), stream=stream0)
        buf1797 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1777, buf1797, 131072, grid=grid(131072), stream=stream0)
        buf1798 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1779, buf1798, 131072, grid=grid(131072), stream=stream0)
        buf1799 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1781, buf1799, 131072, grid=grid(131072), stream=stream0)
        buf1800 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1783, buf1800, 131072, grid=grid(131072), stream=stream0)
        buf1801 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1785, buf1801, 131072, grid=grid(131072), stream=stream0)
        buf1802 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1787, buf1802, 131072, grid=grid(131072), stream=stream0)
        buf1803 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1789, buf1803, 131072, grid=grid(131072), stream=stream0)
        buf1804 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1791, buf1804, 131072, grid=grid(131072), stream=stream0)
        buf1805 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1793, buf1805, 131072, grid=grid(131072), stream=stream0)
        buf1806 = reinterpret_tensor(buf1807, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_557], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1795, buf1806, 131072, grid=grid(131072), stream=stream0)
        buf1808 = reinterpret_tensor(buf1761, (32, 11, 4096), (45056, 4096, 1), 0); del buf1761  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_39], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1807, buf1769, arg396_1, arg4_1, arg401_1, buf1767, buf1808, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg396_1
        del arg401_1
        del buf1769
        del buf1796
        del buf1797
        del buf1798
        del buf1799
        del buf1800
        del buf1801
        del buf1802
        del buf1803
        del buf1804
        del buf1805
        del buf1806
        buf1809 = reinterpret_tensor(buf1766, (352, 2048), (2048, 1), 0); del buf1766  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1808, arg402_1, buf1809, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg402_1
        buf1811 = reinterpret_tensor(buf1763, (32, 11, 2048), (22528, 2048, 1), 0); del buf1763  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_319, pow_41, variance_40, add_560, rsqrt_40, hidden_states_321, hidden_states_322], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf1764, buf1809, arg403_1, buf1811, 352, 2048, grid=grid(352), stream=stream0)
        del arg403_1
        buf1812 = buf1767; del buf1767  # reuse
        # Topologically Sorted Source Nodes: [linear_160], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1811, arg404_1, buf1812, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg404_1
        buf1813 = reinterpret_tensor(buf1808, (32, 4096, 11), (45056, 11, 1), 0); del buf1808  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_324], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1812, arg4_1, buf1813, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_324, conv1d_40], Original ATen: [aten.mul, aten.convolution]
        buf1814 = extern_kernels.convolution(buf1813, arg405_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1814, (32, 4096, 14), (57344, 14, 1))
        del arg405_1
        buf1815 = reinterpret_tensor(buf1813, (32, 11, 4096), (45056, 4096, 1), 0); del buf1813  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_40], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1814, arg406_1, arg4_1, buf1815, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1816 = buf1771; del buf1771  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1815, arg407_1, buf1816, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg407_1
        buf1817 = reinterpret_tensor(buf1815, (352, 4096), (4096, 1), 0); del buf1815  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_80], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1816, arg408_1, buf1817, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg408_1
        buf1818 = buf1773; del buf1773  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_40, deltaB_u_40], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1817, arg409_1, buf1816, buf1814, arg406_1, arg4_1, buf1818, 23068672, grid=grid(23068672), stream=stream0)
        buf1819 = buf1794; del buf1794  # reuse
        buf1821 = buf1792; del buf1792  # reuse
        buf1823 = buf1790; del buf1790  # reuse
        buf1825 = buf1788; del buf1788  # reuse
        buf1827 = buf1786; del buf1786  # reuse
        buf1829 = buf1784; del buf1784  # reuse
        buf1831 = buf1782; del buf1782  # reuse
        buf1833 = buf1780; del buf1780  # reuse
        buf1835 = buf1778; del buf1778  # reuse
        buf1837 = buf1776; del buf1776  # reuse
        buf1839 = buf1774; del buf1774  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_480, mul_807, ssm_state_481, mul_808, ssm_state_482, mul_809, ssm_state_483, mul_810, ssm_state_484, mul_811, ssm_state_485, mul_812, ssm_state_486, mul_813, ssm_state_487, mul_814, ssm_state_488, mul_815, ssm_state_489, mul_816, ssm_state_490, mul_817, ssm_state_491], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg410_1, buf1817, arg409_1, buf1818, buf1819, buf1821, buf1823, buf1825, buf1827, buf1829, buf1831, buf1833, buf1835, buf1837, buf1839, 2097152, grid=grid(2097152), stream=stream0)
        del arg409_1
        del arg410_1
        buf1820 = buf1795; del buf1795  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_480, mul_807, ssm_state_481, scan_output_560], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1819, buf1816, buf1820, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1822 = buf1793; del buf1793  # reuse
        # Topologically Sorted Source Nodes: [scan_output_561], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1821, buf1816, buf1822, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1824 = buf1791; del buf1791  # reuse
        # Topologically Sorted Source Nodes: [scan_output_562], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1823, buf1816, buf1824, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1826 = buf1789; del buf1789  # reuse
        # Topologically Sorted Source Nodes: [scan_output_563], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1825, buf1816, buf1826, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1828 = buf1787; del buf1787  # reuse
        # Topologically Sorted Source Nodes: [scan_output_564], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1827, buf1816, buf1828, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1830 = buf1785; del buf1785  # reuse
        # Topologically Sorted Source Nodes: [scan_output_565], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1829, buf1816, buf1830, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1832 = buf1783; del buf1783  # reuse
        # Topologically Sorted Source Nodes: [scan_output_566], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1831, buf1816, buf1832, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1834 = buf1781; del buf1781  # reuse
        # Topologically Sorted Source Nodes: [scan_output_567], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1833, buf1816, buf1834, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1836 = buf1779; del buf1779  # reuse
        # Topologically Sorted Source Nodes: [scan_output_568], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1835, buf1816, buf1836, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1838 = buf1777; del buf1777  # reuse
        # Topologically Sorted Source Nodes: [scan_output_569], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1837, buf1816, buf1838, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1840 = buf1775; del buf1775  # reuse
        # Topologically Sorted Source Nodes: [mul_817, ssm_state_491, scan_output_570], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1839, buf1816, buf1840, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1852 = reinterpret_tensor(buf1817, (32, 4096, 11), (45056, 11, 1), 0); del buf1817  # reuse
        buf1841 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1820, buf1841, 131072, grid=grid(131072), stream=stream0)
        buf1842 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1822, buf1842, 131072, grid=grid(131072), stream=stream0)
        buf1843 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1824, buf1843, 131072, grid=grid(131072), stream=stream0)
        buf1844 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1826, buf1844, 131072, grid=grid(131072), stream=stream0)
        buf1845 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1828, buf1845, 131072, grid=grid(131072), stream=stream0)
        buf1846 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1830, buf1846, 131072, grid=grid(131072), stream=stream0)
        buf1847 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1832, buf1847, 131072, grid=grid(131072), stream=stream0)
        buf1848 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1834, buf1848, 131072, grid=grid(131072), stream=stream0)
        buf1849 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1836, buf1849, 131072, grid=grid(131072), stream=stream0)
        buf1850 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1838, buf1850, 131072, grid=grid(131072), stream=stream0)
        buf1851 = reinterpret_tensor(buf1852, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_571], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1840, buf1851, 131072, grid=grid(131072), stream=stream0)
        buf1853 = reinterpret_tensor(buf1807, (32, 11, 4096), (45056, 4096, 1), 0); del buf1807  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_40], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1852, buf1814, arg406_1, arg4_1, arg411_1, buf1812, buf1853, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg406_1
        del arg411_1
        del buf1814
        del buf1841
        del buf1842
        del buf1843
        del buf1844
        del buf1845
        del buf1846
        del buf1847
        del buf1848
        del buf1849
        del buf1850
        del buf1851
        buf1854 = reinterpret_tensor(buf1811, (352, 2048), (2048, 1), 0); del buf1811  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1853, arg412_1, buf1854, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg412_1
        buf1856 = reinterpret_tensor(buf1718, (32, 11, 2048), (22528, 2048, 1), 0); del buf1718  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_319, hidden_states_327, pow_42, variance_41, add_574, rsqrt_41, hidden_states_329, hidden_states_330], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf1764, buf1809, buf1854, arg413_1, buf1856, 352, 2048, grid=grid(352), stream=stream0)
        del arg413_1
        buf1857 = buf1812; del buf1812  # reuse
        # Topologically Sorted Source Nodes: [linear_164], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1856, arg414_1, buf1857, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg414_1
        buf1858 = reinterpret_tensor(buf1853, (32, 4096, 11), (45056, 11, 1), 0); del buf1853  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_332], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1857, arg4_1, buf1858, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_332, conv1d_41], Original ATen: [aten.mul, aten.convolution]
        buf1859 = extern_kernels.convolution(buf1858, arg415_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1859, (32, 4096, 14), (57344, 14, 1))
        del arg415_1
        buf1860 = reinterpret_tensor(buf1858, (32, 11, 4096), (45056, 4096, 1), 0); del buf1858  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_41], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1859, arg416_1, arg4_1, buf1860, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1861 = buf1816; del buf1816  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_41], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1860, arg417_1, buf1861, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg417_1
        buf1862 = reinterpret_tensor(buf1860, (352, 4096), (4096, 1), 0); del buf1860  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_82], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1861, arg418_1, buf1862, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg418_1
        buf1863 = buf1818; del buf1818  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_41, deltaB_u_41], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1862, arg419_1, buf1861, buf1859, arg416_1, arg4_1, buf1863, 23068672, grid=grid(23068672), stream=stream0)
        buf1864 = buf1839; del buf1839  # reuse
        buf1866 = buf1837; del buf1837  # reuse
        buf1868 = buf1835; del buf1835  # reuse
        buf1870 = buf1833; del buf1833  # reuse
        buf1872 = buf1831; del buf1831  # reuse
        buf1874 = buf1829; del buf1829  # reuse
        buf1876 = buf1827; del buf1827  # reuse
        buf1878 = buf1825; del buf1825  # reuse
        buf1880 = buf1823; del buf1823  # reuse
        buf1882 = buf1821; del buf1821  # reuse
        buf1884 = buf1819; del buf1819  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_492, mul_827, ssm_state_493, mul_828, ssm_state_494, mul_829, ssm_state_495, mul_830, ssm_state_496, mul_831, ssm_state_497, mul_832, ssm_state_498, mul_833, ssm_state_499, mul_834, ssm_state_500, mul_835, ssm_state_501, mul_836, ssm_state_502, mul_837, ssm_state_503], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg420_1, buf1862, arg419_1, buf1863, buf1864, buf1866, buf1868, buf1870, buf1872, buf1874, buf1876, buf1878, buf1880, buf1882, buf1884, 2097152, grid=grid(2097152), stream=stream0)
        del arg419_1
        del arg420_1
        buf1865 = buf1840; del buf1840  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_492, mul_827, ssm_state_493, scan_output_574], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1864, buf1861, buf1865, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1867 = buf1838; del buf1838  # reuse
        # Topologically Sorted Source Nodes: [scan_output_575], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1866, buf1861, buf1867, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1869 = buf1836; del buf1836  # reuse
        # Topologically Sorted Source Nodes: [scan_output_576], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1868, buf1861, buf1869, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1871 = buf1834; del buf1834  # reuse
        # Topologically Sorted Source Nodes: [scan_output_577], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1870, buf1861, buf1871, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1873 = buf1832; del buf1832  # reuse
        # Topologically Sorted Source Nodes: [scan_output_578], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1872, buf1861, buf1873, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1875 = buf1830; del buf1830  # reuse
        # Topologically Sorted Source Nodes: [scan_output_579], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1874, buf1861, buf1875, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1877 = buf1828; del buf1828  # reuse
        # Topologically Sorted Source Nodes: [scan_output_580], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1876, buf1861, buf1877, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1879 = buf1826; del buf1826  # reuse
        # Topologically Sorted Source Nodes: [scan_output_581], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1878, buf1861, buf1879, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1881 = buf1824; del buf1824  # reuse
        # Topologically Sorted Source Nodes: [scan_output_582], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1880, buf1861, buf1881, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1883 = buf1822; del buf1822  # reuse
        # Topologically Sorted Source Nodes: [scan_output_583], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1882, buf1861, buf1883, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1885 = buf1820; del buf1820  # reuse
        # Topologically Sorted Source Nodes: [mul_837, ssm_state_503, scan_output_584], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1884, buf1861, buf1885, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1897 = reinterpret_tensor(buf1862, (32, 4096, 11), (45056, 11, 1), 0); del buf1862  # reuse
        buf1886 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1865, buf1886, 131072, grid=grid(131072), stream=stream0)
        buf1887 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1867, buf1887, 131072, grid=grid(131072), stream=stream0)
        buf1888 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1869, buf1888, 131072, grid=grid(131072), stream=stream0)
        buf1889 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1871, buf1889, 131072, grid=grid(131072), stream=stream0)
        buf1890 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1873, buf1890, 131072, grid=grid(131072), stream=stream0)
        buf1891 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1875, buf1891, 131072, grid=grid(131072), stream=stream0)
        buf1892 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1877, buf1892, 131072, grid=grid(131072), stream=stream0)
        buf1893 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1879, buf1893, 131072, grid=grid(131072), stream=stream0)
        buf1894 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1881, buf1894, 131072, grid=grid(131072), stream=stream0)
        buf1895 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1883, buf1895, 131072, grid=grid(131072), stream=stream0)
        buf1896 = reinterpret_tensor(buf1897, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_585], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1885, buf1896, 131072, grid=grid(131072), stream=stream0)
        buf1898 = reinterpret_tensor(buf1852, (32, 11, 4096), (45056, 4096, 1), 0); del buf1852  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_41], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1897, buf1859, arg416_1, arg4_1, arg421_1, buf1857, buf1898, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg416_1
        del arg421_1
        del buf1859
        del buf1886
        del buf1887
        del buf1888
        del buf1889
        del buf1890
        del buf1891
        del buf1892
        del buf1893
        del buf1894
        del buf1895
        del buf1896
        buf1899 = reinterpret_tensor(buf1856, (352, 2048), (2048, 1), 0); del buf1856  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_41], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1898, arg422_1, buf1899, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg422_1
        buf1901 = reinterpret_tensor(buf1673, (32, 11, 2048), (22528, 2048, 1), 0); del buf1673  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_319, hidden_states_327, hidden_states_335, pow_43, variance_42, add_588, rsqrt_42, hidden_states_337, hidden_states_338], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf1764, buf1809, buf1854, buf1899, arg423_1, buf1901, 352, 2048, grid=grid(352), stream=stream0)
        del arg423_1
        buf1902 = buf1857; del buf1857  # reuse
        # Topologically Sorted Source Nodes: [linear_168], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1901, arg424_1, buf1902, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg424_1
        buf1903 = reinterpret_tensor(buf1898, (32, 4096, 11), (45056, 11, 1), 0); del buf1898  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_340], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1902, arg4_1, buf1903, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_340, conv1d_42], Original ATen: [aten.mul, aten.convolution]
        buf1904 = extern_kernels.convolution(buf1903, arg425_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1904, (32, 4096, 14), (57344, 14, 1))
        del arg425_1
        buf1905 = reinterpret_tensor(buf1903, (32, 11, 4096), (45056, 4096, 1), 0); del buf1903  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_42], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1904, arg426_1, arg4_1, buf1905, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1906 = buf1861; del buf1861  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_42], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1905, arg427_1, buf1906, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg427_1
        buf1907 = reinterpret_tensor(buf1905, (352, 4096), (4096, 1), 0); del buf1905  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_84], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1906, arg428_1, buf1907, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg428_1
        buf1908 = buf1863; del buf1863  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_42, deltaB_u_42], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1907, arg429_1, buf1906, buf1904, arg426_1, arg4_1, buf1908, 23068672, grid=grid(23068672), stream=stream0)
        buf1909 = buf1884; del buf1884  # reuse
        buf1911 = buf1882; del buf1882  # reuse
        buf1913 = buf1880; del buf1880  # reuse
        buf1915 = buf1878; del buf1878  # reuse
        buf1917 = buf1876; del buf1876  # reuse
        buf1919 = buf1874; del buf1874  # reuse
        buf1921 = buf1872; del buf1872  # reuse
        buf1923 = buf1870; del buf1870  # reuse
        buf1925 = buf1868; del buf1868  # reuse
        buf1927 = buf1866; del buf1866  # reuse
        buf1929 = buf1864; del buf1864  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_504, mul_847, ssm_state_505, mul_848, ssm_state_506, mul_849, ssm_state_507, mul_850, ssm_state_508, mul_851, ssm_state_509, mul_852, ssm_state_510, mul_853, ssm_state_511, mul_854, ssm_state_512, mul_855, ssm_state_513, mul_856, ssm_state_514, mul_857, ssm_state_515], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg430_1, buf1907, arg429_1, buf1908, buf1909, buf1911, buf1913, buf1915, buf1917, buf1919, buf1921, buf1923, buf1925, buf1927, buf1929, 2097152, grid=grid(2097152), stream=stream0)
        del arg429_1
        del arg430_1
        buf1910 = buf1885; del buf1885  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_504, mul_847, ssm_state_505, scan_output_588], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1909, buf1906, buf1910, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1912 = buf1883; del buf1883  # reuse
        # Topologically Sorted Source Nodes: [scan_output_589], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1911, buf1906, buf1912, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1914 = buf1881; del buf1881  # reuse
        # Topologically Sorted Source Nodes: [scan_output_590], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1913, buf1906, buf1914, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1916 = buf1879; del buf1879  # reuse
        # Topologically Sorted Source Nodes: [scan_output_591], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1915, buf1906, buf1916, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1918 = buf1877; del buf1877  # reuse
        # Topologically Sorted Source Nodes: [scan_output_592], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1917, buf1906, buf1918, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1920 = buf1875; del buf1875  # reuse
        # Topologically Sorted Source Nodes: [scan_output_593], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1919, buf1906, buf1920, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1922 = buf1873; del buf1873  # reuse
        # Topologically Sorted Source Nodes: [scan_output_594], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1921, buf1906, buf1922, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1924 = buf1871; del buf1871  # reuse
        # Topologically Sorted Source Nodes: [scan_output_595], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1923, buf1906, buf1924, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1926 = buf1869; del buf1869  # reuse
        # Topologically Sorted Source Nodes: [scan_output_596], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1925, buf1906, buf1926, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1928 = buf1867; del buf1867  # reuse
        # Topologically Sorted Source Nodes: [scan_output_597], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1927, buf1906, buf1928, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1930 = buf1865; del buf1865  # reuse
        # Topologically Sorted Source Nodes: [mul_857, ssm_state_515, scan_output_598], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1929, buf1906, buf1930, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1942 = reinterpret_tensor(buf1907, (32, 4096, 11), (45056, 11, 1), 0); del buf1907  # reuse
        buf1931 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1910, buf1931, 131072, grid=grid(131072), stream=stream0)
        buf1932 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1912, buf1932, 131072, grid=grid(131072), stream=stream0)
        buf1933 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1914, buf1933, 131072, grid=grid(131072), stream=stream0)
        buf1934 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1916, buf1934, 131072, grid=grid(131072), stream=stream0)
        buf1935 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1918, buf1935, 131072, grid=grid(131072), stream=stream0)
        buf1936 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1920, buf1936, 131072, grid=grid(131072), stream=stream0)
        buf1937 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1922, buf1937, 131072, grid=grid(131072), stream=stream0)
        buf1938 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1924, buf1938, 131072, grid=grid(131072), stream=stream0)
        buf1939 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1926, buf1939, 131072, grid=grid(131072), stream=stream0)
        buf1940 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1928, buf1940, 131072, grid=grid(131072), stream=stream0)
        buf1941 = reinterpret_tensor(buf1942, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_599], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1930, buf1941, 131072, grid=grid(131072), stream=stream0)
        buf1943 = reinterpret_tensor(buf1897, (32, 11, 4096), (45056, 4096, 1), 0); del buf1897  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_42], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1942, buf1904, arg426_1, arg4_1, arg431_1, buf1902, buf1943, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg426_1
        del arg431_1
        del buf1904
        del buf1931
        del buf1932
        del buf1933
        del buf1934
        del buf1935
        del buf1936
        del buf1937
        del buf1938
        del buf1939
        del buf1940
        del buf1941
        buf1944 = reinterpret_tensor(buf1901, (352, 2048), (2048, 1), 0); del buf1901  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_42], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1943, arg432_1, buf1944, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg432_1
        buf1945 = buf1764; del buf1764  # reuse
        buf1947 = reinterpret_tensor(buf1628, (32, 11, 2048), (22528, 2048, 1), 0); del buf1628  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_319, hidden_states_327, hidden_states_335, hidden_states_343, pow_44, variance_43, add_602, rsqrt_43, hidden_states_345, hidden_states_346], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(buf1945, buf1809, buf1854, buf1899, buf1944, arg433_1, buf1947, 352, 2048, grid=grid(352), stream=stream0)
        del arg433_1
        buf1948 = buf1902; del buf1902  # reuse
        # Topologically Sorted Source Nodes: [linear_172], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1947, arg434_1, buf1948, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg434_1
        buf1949 = reinterpret_tensor(buf1943, (32, 4096, 11), (45056, 11, 1), 0); del buf1943  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_348], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1948, arg4_1, buf1949, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_348, conv1d_43], Original ATen: [aten.mul, aten.convolution]
        buf1950 = extern_kernels.convolution(buf1949, arg435_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1950, (32, 4096, 14), (57344, 14, 1))
        del arg435_1
        buf1951 = reinterpret_tensor(buf1949, (32, 11, 4096), (45056, 4096, 1), 0); del buf1949  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_43], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1950, arg436_1, arg4_1, buf1951, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1952 = buf1906; del buf1906  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_43], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1951, arg437_1, buf1952, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg437_1
        buf1953 = reinterpret_tensor(buf1951, (352, 4096), (4096, 1), 0); del buf1951  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_86], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1952, arg438_1, buf1953, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg438_1
        buf1954 = buf1908; del buf1908  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_43, deltaB_u_43], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1953, arg439_1, buf1952, buf1950, arg436_1, arg4_1, buf1954, 23068672, grid=grid(23068672), stream=stream0)
        buf1955 = buf1929; del buf1929  # reuse
        buf1957 = buf1927; del buf1927  # reuse
        buf1959 = buf1925; del buf1925  # reuse
        buf1961 = buf1923; del buf1923  # reuse
        buf1963 = buf1921; del buf1921  # reuse
        buf1965 = buf1919; del buf1919  # reuse
        buf1967 = buf1917; del buf1917  # reuse
        buf1969 = buf1915; del buf1915  # reuse
        buf1971 = buf1913; del buf1913  # reuse
        buf1973 = buf1911; del buf1911  # reuse
        buf1975 = buf1909; del buf1909  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_516, mul_867, ssm_state_517, mul_868, ssm_state_518, mul_869, ssm_state_519, mul_870, ssm_state_520, mul_871, ssm_state_521, mul_872, ssm_state_522, mul_873, ssm_state_523, mul_874, ssm_state_524, mul_875, ssm_state_525, mul_876, ssm_state_526, mul_877, ssm_state_527], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg440_1, buf1953, arg439_1, buf1954, buf1955, buf1957, buf1959, buf1961, buf1963, buf1965, buf1967, buf1969, buf1971, buf1973, buf1975, 2097152, grid=grid(2097152), stream=stream0)
        del arg439_1
        del arg440_1
        buf1956 = buf1930; del buf1930  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_516, mul_867, ssm_state_517, scan_output_602], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf1955, buf1952, buf1956, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1958 = buf1928; del buf1928  # reuse
        # Topologically Sorted Source Nodes: [scan_output_603], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf1957, buf1952, buf1958, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1960 = buf1926; del buf1926  # reuse
        # Topologically Sorted Source Nodes: [scan_output_604], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf1959, buf1952, buf1960, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1962 = buf1924; del buf1924  # reuse
        # Topologically Sorted Source Nodes: [scan_output_605], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf1961, buf1952, buf1962, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1964 = buf1922; del buf1922  # reuse
        # Topologically Sorted Source Nodes: [scan_output_606], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf1963, buf1952, buf1964, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1966 = buf1920; del buf1920  # reuse
        # Topologically Sorted Source Nodes: [scan_output_607], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf1965, buf1952, buf1966, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1968 = buf1918; del buf1918  # reuse
        # Topologically Sorted Source Nodes: [scan_output_608], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf1967, buf1952, buf1968, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1970 = buf1916; del buf1916  # reuse
        # Topologically Sorted Source Nodes: [scan_output_609], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf1969, buf1952, buf1970, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1972 = buf1914; del buf1914  # reuse
        # Topologically Sorted Source Nodes: [scan_output_610], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf1971, buf1952, buf1972, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1974 = buf1912; del buf1912  # reuse
        # Topologically Sorted Source Nodes: [scan_output_611], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf1973, buf1952, buf1974, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1976 = buf1910; del buf1910  # reuse
        # Topologically Sorted Source Nodes: [mul_877, ssm_state_527, scan_output_612], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf1975, buf1952, buf1976, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf1988 = reinterpret_tensor(buf1953, (32, 4096, 11), (45056, 11, 1), 0); del buf1953  # reuse
        buf1977 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf1956, buf1977, 131072, grid=grid(131072), stream=stream0)
        buf1978 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1958, buf1978, 131072, grid=grid(131072), stream=stream0)
        buf1979 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1960, buf1979, 131072, grid=grid(131072), stream=stream0)
        buf1980 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1962, buf1980, 131072, grid=grid(131072), stream=stream0)
        buf1981 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1964, buf1981, 131072, grid=grid(131072), stream=stream0)
        buf1982 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1966, buf1982, 131072, grid=grid(131072), stream=stream0)
        buf1983 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1968, buf1983, 131072, grid=grid(131072), stream=stream0)
        buf1984 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1970, buf1984, 131072, grid=grid(131072), stream=stream0)
        buf1985 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1972, buf1985, 131072, grid=grid(131072), stream=stream0)
        buf1986 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1974, buf1986, 131072, grid=grid(131072), stream=stream0)
        buf1987 = reinterpret_tensor(buf1988, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_613], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf1976, buf1987, 131072, grid=grid(131072), stream=stream0)
        buf1989 = reinterpret_tensor(buf1942, (32, 11, 4096), (45056, 4096, 1), 0); del buf1942  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_43], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf1988, buf1950, arg436_1, arg4_1, arg441_1, buf1948, buf1989, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg436_1
        del arg441_1
        del buf1950
        del buf1977
        del buf1978
        del buf1979
        del buf1980
        del buf1981
        del buf1982
        del buf1983
        del buf1984
        del buf1985
        del buf1986
        del buf1987
        buf1990 = reinterpret_tensor(buf1947, (352, 2048), (2048, 1), 0); del buf1947  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_43], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf1989, arg442_1, buf1990, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg442_1
        buf1992 = reinterpret_tensor(buf1944, (32, 11, 2048), (22528, 2048, 1), 0); del buf1944  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_351, pow_45, variance_44, add_616, rsqrt_44, hidden_states_353, hidden_states_354], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf1945, buf1990, arg443_1, buf1992, 352, 2048, grid=grid(352), stream=stream0)
        del arg443_1
        buf1993 = buf1948; del buf1948  # reuse
        # Topologically Sorted Source Nodes: [linear_176], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1992, arg444_1, buf1993, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg444_1
        buf1994 = reinterpret_tensor(buf1989, (32, 4096, 11), (45056, 11, 1), 0); del buf1989  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_356], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf1993, arg4_1, buf1994, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_356, conv1d_44], Original ATen: [aten.mul, aten.convolution]
        buf1995 = extern_kernels.convolution(buf1994, arg445_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf1995, (32, 4096, 14), (57344, 14, 1))
        del arg445_1
        buf1996 = reinterpret_tensor(buf1994, (32, 11, 4096), (45056, 4096, 1), 0); del buf1994  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_44], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf1995, arg446_1, arg4_1, buf1996, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf1997 = buf1952; del buf1952  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1996, arg447_1, buf1997, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg447_1
        buf1998 = reinterpret_tensor(buf1996, (352, 4096), (4096, 1), 0); del buf1996  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_88], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf1997, arg448_1, buf1998, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg448_1
        buf1999 = buf1954; del buf1954  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_44, deltaB_u_44], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf1998, arg449_1, buf1997, buf1995, arg446_1, arg4_1, buf1999, 23068672, grid=grid(23068672), stream=stream0)
        buf2000 = buf1975; del buf1975  # reuse
        buf2002 = buf1973; del buf1973  # reuse
        buf2004 = buf1971; del buf1971  # reuse
        buf2006 = buf1969; del buf1969  # reuse
        buf2008 = buf1967; del buf1967  # reuse
        buf2010 = buf1965; del buf1965  # reuse
        buf2012 = buf1963; del buf1963  # reuse
        buf2014 = buf1961; del buf1961  # reuse
        buf2016 = buf1959; del buf1959  # reuse
        buf2018 = buf1957; del buf1957  # reuse
        buf2020 = buf1955; del buf1955  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_528, mul_887, ssm_state_529, mul_888, ssm_state_530, mul_889, ssm_state_531, mul_890, ssm_state_532, mul_891, ssm_state_533, mul_892, ssm_state_534, mul_893, ssm_state_535, mul_894, ssm_state_536, mul_895, ssm_state_537, mul_896, ssm_state_538, mul_897, ssm_state_539], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg450_1, buf1998, arg449_1, buf1999, buf2000, buf2002, buf2004, buf2006, buf2008, buf2010, buf2012, buf2014, buf2016, buf2018, buf2020, 2097152, grid=grid(2097152), stream=stream0)
        del arg449_1
        del arg450_1
        buf2001 = buf1976; del buf1976  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_528, mul_887, ssm_state_529, scan_output_616], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf2000, buf1997, buf2001, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2003 = buf1974; del buf1974  # reuse
        # Topologically Sorted Source Nodes: [scan_output_617], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf2002, buf1997, buf2003, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2005 = buf1972; del buf1972  # reuse
        # Topologically Sorted Source Nodes: [scan_output_618], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf2004, buf1997, buf2005, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2007 = buf1970; del buf1970  # reuse
        # Topologically Sorted Source Nodes: [scan_output_619], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf2006, buf1997, buf2007, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2009 = buf1968; del buf1968  # reuse
        # Topologically Sorted Source Nodes: [scan_output_620], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf2008, buf1997, buf2009, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2011 = buf1966; del buf1966  # reuse
        # Topologically Sorted Source Nodes: [scan_output_621], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf2010, buf1997, buf2011, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2013 = buf1964; del buf1964  # reuse
        # Topologically Sorted Source Nodes: [scan_output_622], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf2012, buf1997, buf2013, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2015 = buf1962; del buf1962  # reuse
        # Topologically Sorted Source Nodes: [scan_output_623], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf2014, buf1997, buf2015, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2017 = buf1960; del buf1960  # reuse
        # Topologically Sorted Source Nodes: [scan_output_624], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf2016, buf1997, buf2017, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2019 = buf1958; del buf1958  # reuse
        # Topologically Sorted Source Nodes: [scan_output_625], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf2018, buf1997, buf2019, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2021 = buf1956; del buf1956  # reuse
        # Topologically Sorted Source Nodes: [mul_897, ssm_state_539, scan_output_626], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf2020, buf1997, buf2021, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2033 = reinterpret_tensor(buf1998, (32, 4096, 11), (45056, 11, 1), 0); del buf1998  # reuse
        buf2022 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf2001, buf2022, 131072, grid=grid(131072), stream=stream0)
        buf2023 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2003, buf2023, 131072, grid=grid(131072), stream=stream0)
        buf2024 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2005, buf2024, 131072, grid=grid(131072), stream=stream0)
        buf2025 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2007, buf2025, 131072, grid=grid(131072), stream=stream0)
        buf2026 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2009, buf2026, 131072, grid=grid(131072), stream=stream0)
        buf2027 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2011, buf2027, 131072, grid=grid(131072), stream=stream0)
        buf2028 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2013, buf2028, 131072, grid=grid(131072), stream=stream0)
        buf2029 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2015, buf2029, 131072, grid=grid(131072), stream=stream0)
        buf2030 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2017, buf2030, 131072, grid=grid(131072), stream=stream0)
        buf2031 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2019, buf2031, 131072, grid=grid(131072), stream=stream0)
        buf2032 = reinterpret_tensor(buf2033, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_627], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2021, buf2032, 131072, grid=grid(131072), stream=stream0)
        buf2034 = reinterpret_tensor(buf1988, (32, 11, 4096), (45056, 4096, 1), 0); del buf1988  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_44], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf2033, buf1995, arg446_1, arg4_1, arg451_1, buf1993, buf2034, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg446_1
        del arg451_1
        del buf1995
        del buf2022
        del buf2023
        del buf2024
        del buf2025
        del buf2026
        del buf2027
        del buf2028
        del buf2029
        del buf2030
        del buf2031
        del buf2032
        buf2035 = reinterpret_tensor(buf1992, (352, 2048), (2048, 1), 0); del buf1992  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf2034, arg452_1, buf2035, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg452_1
        buf2037 = reinterpret_tensor(buf1899, (32, 11, 2048), (22528, 2048, 1), 0); del buf1899  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_351, hidden_states_359, pow_46, variance_45, add_630, rsqrt_45, hidden_states_361, hidden_states_362], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_27.run(buf1945, buf1990, buf2035, arg453_1, buf2037, 352, 2048, grid=grid(352), stream=stream0)
        del arg453_1
        buf2038 = buf1993; del buf1993  # reuse
        # Topologically Sorted Source Nodes: [linear_180], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf2037, arg454_1, buf2038, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg454_1
        buf2039 = reinterpret_tensor(buf2034, (32, 4096, 11), (45056, 11, 1), 0); del buf2034  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_364], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf2038, arg4_1, buf2039, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_364, conv1d_45], Original ATen: [aten.mul, aten.convolution]
        buf2040 = extern_kernels.convolution(buf2039, arg455_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf2040, (32, 4096, 14), (57344, 14, 1))
        del arg455_1
        buf2041 = reinterpret_tensor(buf2039, (32, 11, 4096), (45056, 4096, 1), 0); del buf2039  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_45], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf2040, arg456_1, arg4_1, buf2041, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf2042 = buf1997; del buf1997  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf2041, arg457_1, buf2042, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg457_1
        buf2043 = reinterpret_tensor(buf2041, (352, 4096), (4096, 1), 0); del buf2041  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_90], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf2042, arg458_1, buf2043, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg458_1
        buf2044 = buf1999; del buf1999  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_45, deltaB_u_45], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf2043, arg459_1, buf2042, buf2040, arg456_1, arg4_1, buf2044, 23068672, grid=grid(23068672), stream=stream0)
        buf2045 = buf2020; del buf2020  # reuse
        buf2047 = buf2018; del buf2018  # reuse
        buf2049 = buf2016; del buf2016  # reuse
        buf2051 = buf2014; del buf2014  # reuse
        buf2053 = buf2012; del buf2012  # reuse
        buf2055 = buf2010; del buf2010  # reuse
        buf2057 = buf2008; del buf2008  # reuse
        buf2059 = buf2006; del buf2006  # reuse
        buf2061 = buf2004; del buf2004  # reuse
        buf2063 = buf2002; del buf2002  # reuse
        buf2065 = buf2000; del buf2000  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_540, mul_907, ssm_state_541, mul_908, ssm_state_542, mul_909, ssm_state_543, mul_910, ssm_state_544, mul_911, ssm_state_545, mul_912, ssm_state_546, mul_913, ssm_state_547, mul_914, ssm_state_548, mul_915, ssm_state_549, mul_916, ssm_state_550, mul_917, ssm_state_551], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg460_1, buf2043, arg459_1, buf2044, buf2045, buf2047, buf2049, buf2051, buf2053, buf2055, buf2057, buf2059, buf2061, buf2063, buf2065, 2097152, grid=grid(2097152), stream=stream0)
        del arg459_1
        del arg460_1
        buf2046 = buf2021; del buf2021  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_540, mul_907, ssm_state_541, scan_output_630], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf2045, buf2042, buf2046, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2048 = buf2019; del buf2019  # reuse
        # Topologically Sorted Source Nodes: [scan_output_631], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf2047, buf2042, buf2048, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2050 = buf2017; del buf2017  # reuse
        # Topologically Sorted Source Nodes: [scan_output_632], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf2049, buf2042, buf2050, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2052 = buf2015; del buf2015  # reuse
        # Topologically Sorted Source Nodes: [scan_output_633], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf2051, buf2042, buf2052, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2054 = buf2013; del buf2013  # reuse
        # Topologically Sorted Source Nodes: [scan_output_634], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf2053, buf2042, buf2054, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2056 = buf2011; del buf2011  # reuse
        # Topologically Sorted Source Nodes: [scan_output_635], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf2055, buf2042, buf2056, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2058 = buf2009; del buf2009  # reuse
        # Topologically Sorted Source Nodes: [scan_output_636], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf2057, buf2042, buf2058, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2060 = buf2007; del buf2007  # reuse
        # Topologically Sorted Source Nodes: [scan_output_637], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf2059, buf2042, buf2060, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2062 = buf2005; del buf2005  # reuse
        # Topologically Sorted Source Nodes: [scan_output_638], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf2061, buf2042, buf2062, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2064 = buf2003; del buf2003  # reuse
        # Topologically Sorted Source Nodes: [scan_output_639], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf2063, buf2042, buf2064, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2066 = buf2001; del buf2001  # reuse
        # Topologically Sorted Source Nodes: [mul_917, ssm_state_551, scan_output_640], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf2065, buf2042, buf2066, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2078 = reinterpret_tensor(buf2043, (32, 4096, 11), (45056, 11, 1), 0); del buf2043  # reuse
        buf2067 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf2046, buf2067, 131072, grid=grid(131072), stream=stream0)
        buf2068 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2048, buf2068, 131072, grid=grid(131072), stream=stream0)
        buf2069 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2050, buf2069, 131072, grid=grid(131072), stream=stream0)
        buf2070 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2052, buf2070, 131072, grid=grid(131072), stream=stream0)
        buf2071 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2054, buf2071, 131072, grid=grid(131072), stream=stream0)
        buf2072 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2056, buf2072, 131072, grid=grid(131072), stream=stream0)
        buf2073 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2058, buf2073, 131072, grid=grid(131072), stream=stream0)
        buf2074 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2060, buf2074, 131072, grid=grid(131072), stream=stream0)
        buf2075 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2062, buf2075, 131072, grid=grid(131072), stream=stream0)
        buf2076 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2064, buf2076, 131072, grid=grid(131072), stream=stream0)
        buf2077 = reinterpret_tensor(buf2078, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_641], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2066, buf2077, 131072, grid=grid(131072), stream=stream0)
        buf2079 = reinterpret_tensor(buf2033, (32, 11, 4096), (45056, 4096, 1), 0); del buf2033  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_45], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf2078, buf2040, arg456_1, arg4_1, arg461_1, buf2038, buf2079, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg456_1
        del arg461_1
        del buf2040
        del buf2067
        del buf2068
        del buf2069
        del buf2070
        del buf2071
        del buf2072
        del buf2073
        del buf2074
        del buf2075
        del buf2076
        del buf2077
        buf2080 = reinterpret_tensor(buf2037, (352, 2048), (2048, 1), 0); del buf2037  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf2079, arg462_1, buf2080, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg462_1
        buf2082 = reinterpret_tensor(buf1854, (32, 11, 2048), (22528, 2048, 1), 0); del buf1854  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_351, hidden_states_359, hidden_states_367, pow_47, variance_46, add_644, rsqrt_46, hidden_states_369, hidden_states_370], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_28.run(buf1945, buf1990, buf2035, buf2080, arg463_1, buf2082, 352, 2048, grid=grid(352), stream=stream0)
        del arg463_1
        buf2083 = buf2038; del buf2038  # reuse
        # Topologically Sorted Source Nodes: [linear_184], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf2082, arg464_1, buf2083, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg464_1
        buf2084 = reinterpret_tensor(buf2079, (32, 4096, 11), (45056, 11, 1), 0); del buf2079  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_372], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf2083, arg4_1, buf2084, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_372, conv1d_46], Original ATen: [aten.mul, aten.convolution]
        buf2085 = extern_kernels.convolution(buf2084, arg465_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf2085, (32, 4096, 14), (57344, 14, 1))
        del arg465_1
        buf2086 = reinterpret_tensor(buf2084, (32, 11, 4096), (45056, 4096, 1), 0); del buf2084  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_46], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf2085, arg466_1, arg4_1, buf2086, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf2087 = buf2042; del buf2042  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_46], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf2086, arg467_1, buf2087, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg467_1
        buf2088 = reinterpret_tensor(buf2086, (352, 4096), (4096, 1), 0); del buf2086  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_92], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf2087, arg468_1, buf2088, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg468_1
        buf2089 = buf2044; del buf2044  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_46, deltaB_u_46], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf2088, arg469_1, buf2087, buf2085, arg466_1, arg4_1, buf2089, 23068672, grid=grid(23068672), stream=stream0)
        buf2090 = buf2065; del buf2065  # reuse
        buf2092 = buf2063; del buf2063  # reuse
        buf2094 = buf2061; del buf2061  # reuse
        buf2096 = buf2059; del buf2059  # reuse
        buf2098 = buf2057; del buf2057  # reuse
        buf2100 = buf2055; del buf2055  # reuse
        buf2102 = buf2053; del buf2053  # reuse
        buf2104 = buf2051; del buf2051  # reuse
        buf2106 = buf2049; del buf2049  # reuse
        buf2108 = buf2047; del buf2047  # reuse
        buf2110 = buf2045; del buf2045  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_552, mul_927, ssm_state_553, mul_928, ssm_state_554, mul_929, ssm_state_555, mul_930, ssm_state_556, mul_931, ssm_state_557, mul_932, ssm_state_558, mul_933, ssm_state_559, mul_934, ssm_state_560, mul_935, ssm_state_561, mul_936, ssm_state_562, mul_937, ssm_state_563], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg470_1, buf2088, arg469_1, buf2089, buf2090, buf2092, buf2094, buf2096, buf2098, buf2100, buf2102, buf2104, buf2106, buf2108, buf2110, 2097152, grid=grid(2097152), stream=stream0)
        del arg469_1
        del arg470_1
        buf2091 = buf2066; del buf2066  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_552, mul_927, ssm_state_553, scan_output_644], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf2090, buf2087, buf2091, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2093 = buf2064; del buf2064  # reuse
        # Topologically Sorted Source Nodes: [scan_output_645], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf2092, buf2087, buf2093, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2095 = buf2062; del buf2062  # reuse
        # Topologically Sorted Source Nodes: [scan_output_646], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf2094, buf2087, buf2095, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2097 = buf2060; del buf2060  # reuse
        # Topologically Sorted Source Nodes: [scan_output_647], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf2096, buf2087, buf2097, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2099 = buf2058; del buf2058  # reuse
        # Topologically Sorted Source Nodes: [scan_output_648], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf2098, buf2087, buf2099, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2101 = buf2056; del buf2056  # reuse
        # Topologically Sorted Source Nodes: [scan_output_649], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf2100, buf2087, buf2101, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2103 = buf2054; del buf2054  # reuse
        # Topologically Sorted Source Nodes: [scan_output_650], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf2102, buf2087, buf2103, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2105 = buf2052; del buf2052  # reuse
        # Topologically Sorted Source Nodes: [scan_output_651], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf2104, buf2087, buf2105, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2107 = buf2050; del buf2050  # reuse
        # Topologically Sorted Source Nodes: [scan_output_652], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf2106, buf2087, buf2107, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2109 = buf2048; del buf2048  # reuse
        # Topologically Sorted Source Nodes: [scan_output_653], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf2108, buf2087, buf2109, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2111 = buf2046; del buf2046  # reuse
        # Topologically Sorted Source Nodes: [mul_937, ssm_state_563, scan_output_654], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf2110, buf2087, buf2111, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        buf2123 = reinterpret_tensor(buf2088, (32, 4096, 11), (45056, 11, 1), 0); del buf2088  # reuse
        buf2112 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf2091, buf2112, 131072, grid=grid(131072), stream=stream0)
        buf2113 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2093, buf2113, 131072, grid=grid(131072), stream=stream0)
        buf2114 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2095, buf2114, 131072, grid=grid(131072), stream=stream0)
        buf2115 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2097, buf2115, 131072, grid=grid(131072), stream=stream0)
        buf2116 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2099, buf2116, 131072, grid=grid(131072), stream=stream0)
        buf2117 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2101, buf2117, 131072, grid=grid(131072), stream=stream0)
        buf2118 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2103, buf2118, 131072, grid=grid(131072), stream=stream0)
        buf2119 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2105, buf2119, 131072, grid=grid(131072), stream=stream0)
        buf2120 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2107, buf2120, 131072, grid=grid(131072), stream=stream0)
        buf2121 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2109, buf2121, 131072, grid=grid(131072), stream=stream0)
        buf2122 = reinterpret_tensor(buf2123, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_655], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2111, buf2122, 131072, grid=grid(131072), stream=stream0)
        buf2124 = reinterpret_tensor(buf2078, (32, 11, 4096), (45056, 4096, 1), 0); del buf2078  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_46], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf2123, buf2085, arg466_1, arg4_1, arg471_1, buf2083, buf2124, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg466_1
        del arg471_1
        del buf2085
        del buf2112
        del buf2113
        del buf2114
        del buf2115
        del buf2116
        del buf2117
        del buf2118
        del buf2119
        del buf2120
        del buf2121
        del buf2122
        buf2125 = reinterpret_tensor(buf2082, (352, 2048), (2048, 1), 0); del buf2082  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_46], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf2124, arg472_1, buf2125, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg472_1
        buf2126 = buf1945; del buf1945  # reuse
        buf2128 = reinterpret_tensor(buf1809, (32, 11, 2048), (22528, 2048, 1), 0); del buf1809  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_351, hidden_states_359, hidden_states_367, hidden_states_375, pow_48, variance_47, add_658, rsqrt_47, hidden_states_377, hidden_states_378], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_29.run(buf2126, buf1990, buf2035, buf2080, buf2125, arg473_1, buf2128, 352, 2048, grid=grid(352), stream=stream0)
        del arg473_1
        del buf1990
        del buf2035
        del buf2080
        buf2129 = buf2083; del buf2083  # reuse
        # Topologically Sorted Source Nodes: [linear_188], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf2128, arg474_1, buf2129, grid=torch._inductor.kernel.mm_common.mm_grid(352, 8192, meta0), stream=stream0)
        del arg474_1
        buf2130 = reinterpret_tensor(buf2124, (32, 4096, 11), (45056, 11, 1), 0); del buf2124  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_380], Original ATen: [aten.mul]
        triton_poi_fused_mul_2.run(buf2129, arg4_1, buf2130, 131072, 11, grid=grid(131072, 11), stream=stream0)
        # Topologically Sorted Source Nodes: [hidden_states_380, conv1d_47], Original ATen: [aten.mul, aten.convolution]
        buf2131 = extern_kernels.convolution(buf2130, arg475_1, stride=(1,), padding=(3,), dilation=(1,), transposed=False, output_padding=(0,), groups=4096, bias=None)
        assert_size_stride(buf2131, (32, 4096, 14), (57344, 14, 1))
        del arg475_1
        buf2132 = reinterpret_tensor(buf2130, (32, 11, 4096), (45056, 4096, 1), 0); del buf2130  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_47], Original ATen: [aten.clone]
        triton_poi_fused_clone_3.run(buf2131, arg476_1, arg4_1, buf2132, 131072, 11, grid=grid(131072, 11), stream=stream0)
        buf2133 = buf2087; del buf2087  # reuse
        # Topologically Sorted Source Nodes: [ssm_parameters_47], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf2132, arg477_1, buf2133, grid=torch._inductor.kernel.mm_common.mm_grid(352, 160, meta1), stream=stream0)
        del arg477_1
        buf2134 = reinterpret_tensor(buf2132, (352, 4096), (4096, 1), 0); del buf2132  # reuse
        # Topologically Sorted Source Nodes: [discrete_time_step_94], Original ATen: [aten.mm]
        triton_tem_fused_mm_5.run(buf2133, arg478_1, buf2134, grid=torch._inductor.kernel.mm_common.mm_grid(352, 4096, meta2), stream=stream0)
        del arg478_1
        buf2135 = buf2089; del buf2089  # reuse
        # Topologically Sorted Source Nodes: [discrete_B_47, deltaB_u_47], Original ATen: [aten.mul]
        triton_poi_fused_mul_6.run(buf2134, arg479_1, buf2133, buf2131, arg476_1, arg4_1, buf2135, 23068672, grid=grid(23068672), stream=stream0)
        buf2136 = buf2110; del buf2110  # reuse
        buf2138 = buf2108; del buf2108  # reuse
        buf2140 = buf2106; del buf2106  # reuse
        buf2142 = buf2104; del buf2104  # reuse
        buf2144 = buf2102; del buf2102  # reuse
        buf2146 = buf2100; del buf2100  # reuse
        buf2148 = buf2098; del buf2098  # reuse
        buf2150 = buf2096; del buf2096  # reuse
        buf2152 = buf2094; del buf2094  # reuse
        buf2154 = buf2092; del buf2092  # reuse
        buf2156 = buf2090; del buf2090  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_564, mul_947, ssm_state_565, mul_948, ssm_state_566, mul_949, ssm_state_567, mul_950, ssm_state_568, mul_951, ssm_state_569, mul_952, ssm_state_570, mul_953, ssm_state_571, mul_954, ssm_state_572, mul_955, ssm_state_573, mul_956, ssm_state_574, mul_957, ssm_state_575], Original ATen: [aten.zeros, aten.mul, aten.add]
        triton_poi_fused_add_mul_zeros_7.run(arg480_1, buf2134, arg479_1, buf2135, buf2136, buf2138, buf2140, buf2142, buf2144, buf2146, buf2148, buf2150, buf2152, buf2154, buf2156, 2097152, grid=grid(2097152), stream=stream0)
        del arg479_1
        del arg480_1
        del buf2135
        buf2137 = buf2111; del buf2111  # reuse
        # Topologically Sorted Source Nodes: [ssm_state_564, mul_947, ssm_state_565, scan_output_658], Original ATen: [aten.zeros, aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_zeros_8.run(buf2136, buf2133, buf2137, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2136
        buf2139 = buf2109; del buf2109  # reuse
        # Topologically Sorted Source Nodes: [scan_output_659], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_9.run(buf2138, buf2133, buf2139, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2138
        buf2141 = buf2107; del buf2107  # reuse
        # Topologically Sorted Source Nodes: [scan_output_660], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_10.run(buf2140, buf2133, buf2141, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2140
        buf2143 = buf2105; del buf2105  # reuse
        # Topologically Sorted Source Nodes: [scan_output_661], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_11.run(buf2142, buf2133, buf2143, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2142
        buf2145 = buf2103; del buf2103  # reuse
        # Topologically Sorted Source Nodes: [scan_output_662], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_12.run(buf2144, buf2133, buf2145, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2144
        buf2147 = buf2101; del buf2101  # reuse
        # Topologically Sorted Source Nodes: [scan_output_663], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_13.run(buf2146, buf2133, buf2147, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2146
        buf2149 = buf2099; del buf2099  # reuse
        # Topologically Sorted Source Nodes: [scan_output_664], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_14.run(buf2148, buf2133, buf2149, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2148
        buf2151 = buf2097; del buf2097  # reuse
        # Topologically Sorted Source Nodes: [scan_output_665], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_15.run(buf2150, buf2133, buf2151, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2150
        buf2153 = buf2095; del buf2095  # reuse
        # Topologically Sorted Source Nodes: [scan_output_666], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_16.run(buf2152, buf2133, buf2153, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2152
        buf2155 = buf2093; del buf2093  # reuse
        # Topologically Sorted Source Nodes: [scan_output_667], Original ATen: [aten.bmm]
        triton_tem_fused_bmm_17.run(buf2154, buf2133, buf2155, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2154
        buf2157 = buf2091; del buf2091  # reuse
        # Topologically Sorted Source Nodes: [mul_957, ssm_state_575, scan_output_668], Original ATen: [aten.mul, aten.add, aten.bmm]
        triton_tem_fused_add_bmm_mul_18.run(buf2156, buf2133, buf2157, grid=torch._inductor.kernel.bmm.bmm_grid(32, 4096, 1, meta3), stream=stream0)
        del buf2133
        del buf2156
        buf2169 = reinterpret_tensor(buf2134, (32, 4096, 11), (45056, 11, 1), 0); del buf2134  # reuse
        buf2158 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 0)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_19.run(buf2137, buf2158, 131072, grid=grid(131072), stream=stream0)
        del buf2137
        buf2159 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 1)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2139, buf2159, 131072, grid=grid(131072), stream=stream0)
        del buf2139
        buf2160 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 2)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2141, buf2160, 131072, grid=grid(131072), stream=stream0)
        del buf2141
        buf2161 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 3)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2143, buf2161, 131072, grid=grid(131072), stream=stream0)
        del buf2143
        buf2162 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 4)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2145, buf2162, 131072, grid=grid(131072), stream=stream0)
        del buf2145
        buf2163 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 5)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2147, buf2163, 131072, grid=grid(131072), stream=stream0)
        del buf2147
        buf2164 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 6)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2149, buf2164, 131072, grid=grid(131072), stream=stream0)
        del buf2149
        buf2165 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 7)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2151, buf2165, 131072, grid=grid(131072), stream=stream0)
        del buf2151
        buf2166 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 8)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2153, buf2166, 131072, grid=grid(131072), stream=stream0)
        del buf2153
        buf2167 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 9)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2155, buf2167, 131072, grid=grid(131072), stream=stream0)
        del buf2155
        buf2168 = reinterpret_tensor(buf2169, (32, 4096, 1), (45056, 11, 1), 10)  # alias
        # Topologically Sorted Source Nodes: [scan_output_669], Original ATen: [aten.stack]
        triton_poi_fused_stack_20.run(buf2157, buf2168, 131072, grid=grid(131072), stream=stream0)
        del buf2157
        buf2170 = reinterpret_tensor(buf2123, (32, 11, 4096), (45056, 4096, 1), 0); del buf2123  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_47], Original ATen: [aten.clone]
        triton_poi_fused_clone_21.run(buf2169, buf2131, arg476_1, arg4_1, arg481_1, buf2129, buf2170, 352, 4096, grid=grid(352, 4096), stream=stream0)
        del arg476_1
        del arg481_1
        del arg4_1
        del buf2129
        del buf2131
        del buf2158
        del buf2159
        del buf2160
        del buf2161
        del buf2162
        del buf2163
        del buf2164
        del buf2165
        del buf2166
        del buf2167
        del buf2168
        del buf2169
        buf2171 = reinterpret_tensor(buf2128, (352, 2048), (2048, 1), 0); del buf2128  # reuse
        # Topologically Sorted Source Nodes: [contextualized_states_47], Original ATen: [aten.mm]
        triton_tem_fused_mm_22.run(buf2170, arg482_1, buf2171, grid=torch._inductor.kernel.mm_common.mm_grid(352, 2048, meta2), stream=stream0)
        del arg482_1
        del buf2170
        buf2173 = reinterpret_tensor(buf2125, (32, 11, 2048), (22528, 2048, 1), 0); del buf2125  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_383, pow_49, variance_48, add_672, rsqrt_48, hidden_states_385, hidden_states_386], Original ATen: [aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused_add_mean_mul_pow_rsqrt_26.run(buf2126, buf2171, arg483_1, buf2173, 352, 2048, grid=grid(352), stream=stream0)
        del arg483_1
        del buf2126
        del buf2171
        buf2174 = empty_strided_cuda((352, 50280), (50280, 1), torch.float32)
        # Topologically Sorted Source Nodes: [linear_192], Original ATen: [aten.mm]
        triton_tem_fused_mm_31.run(buf2173, arg1_1, buf2174, grid=torch._inductor.kernel.mm_common.mm_grid(352, 50280, meta0), stream=stream0)
        del arg1_1
        del buf2173
    return (reinterpret_tensor(buf2174, (32, 11, 50280), (553080, 50280, 1), 0), )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((32, 11), (11, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((50280, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((32, 11), (11, 1), device='cuda:0', dtype=torch.int64)
    arg5_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg287_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg288_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg289_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg290_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg291_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg293_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg294_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg295_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg296_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg297_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg298_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg299_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg300_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg301_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg302_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg303_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg304_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg305_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg306_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg307_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg308_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg309_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg310_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg311_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg312_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg313_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg314_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg315_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg316_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg317_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg318_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg319_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg320_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg321_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg322_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg323_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg324_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg325_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg326_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg327_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg328_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg329_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg330_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg331_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg332_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg333_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg334_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg335_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg336_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg337_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg338_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg339_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg340_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg341_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg342_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg343_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg344_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg345_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg346_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg347_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg348_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg349_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg350_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg351_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg352_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg353_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg354_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg355_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg356_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg357_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg358_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg359_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg360_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg361_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg362_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg363_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg364_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg365_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg366_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg367_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg368_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg369_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg370_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg371_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg372_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg373_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg374_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg375_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg376_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg377_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg378_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg379_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg380_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg381_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg382_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg383_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg384_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg385_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg386_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg387_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg388_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg389_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg390_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg391_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg392_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg393_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg394_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg395_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg396_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg397_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg398_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg399_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg400_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg401_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg402_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg403_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg404_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg405_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg406_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg407_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg408_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg409_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg410_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg411_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg412_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg413_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg414_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg415_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg416_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg417_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg418_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg419_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg420_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg421_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg422_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg423_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg424_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg425_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg426_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg427_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg428_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg429_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg430_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg431_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg432_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg433_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg434_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg435_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg436_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg437_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg438_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg439_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg440_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg441_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg442_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg443_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg444_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg445_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg446_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg447_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg448_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg449_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg450_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg451_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg452_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg453_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg454_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg455_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg456_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg457_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg458_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg459_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg460_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg461_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg462_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg463_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg464_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg465_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg466_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg467_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg468_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg469_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg470_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg471_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg472_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg473_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg474_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.float32)
    arg475_1 = rand_strided((4096, 1, 4), (4, 4, 1), device='cuda:0', dtype=torch.float32)
    arg476_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg477_1 = rand_strided((160, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg478_1 = rand_strided((4096, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg479_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg480_1 = rand_strided((4096, 16), (16, 1), device='cuda:0', dtype=torch.float32)
    arg481_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg482_1 = rand_strided((2048, 4096), (4096, 1), device='cuda:0', dtype=torch.float32)
    arg483_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float32)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1])
    return print_performance(fn, times=1, repeat=1)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
    print(f"max memory: {torch.cuda.max_memory_allocated(device=None)}")

