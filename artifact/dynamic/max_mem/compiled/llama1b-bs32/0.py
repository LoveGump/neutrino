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

# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/xa/cxadtucwkqemoj66ocqjviflg7fwevsy3nkpjjxk3qvqt2dhyuhy.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states, pow_1, variance, add_1, rsqrt, hidden_states_1, to_3, hidden_states_2], Original ATen: [aten.embedding, aten._to_copy, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_1 => add_1
#   hidden_states => convert_element_type_3
#   hidden_states_1 => mul_4
#   hidden_states_2 => mul_5
#   inputs_embeds => embedding
#   pow_1 => pow_1
#   rsqrt => rsqrt
#   to_3 => convert_element_type_4
#   variance => mean
# Graph fragment:
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %convert_element_type_3 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%embedding, torch.float32), kwargs = {})
#   %pow_1 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_3, 2), kwargs = {})
#   %mean : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_1, [-1], True), kwargs = {})
#   %add_1 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean, 1e-05), kwargs = {})
#   %rsqrt : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_1,), kwargs = {})
#   %mul_4 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_3, %rsqrt), kwargs = {})
#   %convert_element_type_4 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_4, torch.bfloat16), kwargs = {})
#   %mul_5 : [num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg6_1, %convert_element_type_4), kwargs = {})
triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0 = async_compile.triton('triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0', '''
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
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.003152896}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 384
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    _tmp10 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp1 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 128256")
        tmp6 = tl.load(in_ptr1 + (r1 + (2048*tmp4)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tmp7 * tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, RBLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(rmask & xmask, tmp11, _tmp10)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp12 = tl.load(in_ptr2 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp13 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp14 = tmp0 + tmp13
        tmp15 = tmp0 < 0
        tmp16 = tl.where(tmp15, tmp14, tmp0)
        tl.device_assert(((0 <= tmp16) & (tmp16 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp16 < 128256")
        tmp18 = tl.load(in_ptr1 + (r1 + (2048*tmp16)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp19 = tmp18.to(tl.float32)
        tmp20 = 2048.0
        tmp21 = tmp10 / tmp20
        tmp22 = 1e-05
        tmp23 = tmp21 + tmp22
        tmp24 = libdevice.rsqrt(tmp23)
        tmp25 = tmp19 * tmp24
        tmp26 = tmp25.to(tl.float32)
        tmp27 = tmp12 * tmp26
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp27, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.run(*args, 384, 2048, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.benchmark_all_configs(*args, 384, 2048, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.003152896
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/wy/cwykjm75h4r43e7qv3sm22s3arh4lybbcwdj5yqkxa6qyvvqeuoq.py
# Topologically Sorted Source Nodes: [query_states], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   query_states => mm
# Graph fragment:
#   %mm : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_5, %permute_1), kwargs = {})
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
    num_stages=4,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_1', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.011534336},
)
@triton.jit
def triton_tem_fused_mm_1(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 128
    A = arg_A
    B = arg_B

    M = 384
    N = 2048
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
    xindex = idx_n + (2048*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_1.run(*args, grid=(96, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_1.benchmark_all_configs(*args, grid=(96, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.011534336
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta0 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 128}


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/gd/cgdkpzxhj4ybvnoo4wkkntelbq4bzytutaxxf6yfjjrwadgoethk.py
# Topologically Sorted Source Nodes: [position_ids_expanded], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   position_ids_expanded => convert_element_type
# Graph fragment:
#   %convert_element_type : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_10, torch.float32), kwargs = {})
triton_poi_fused__to_copy_2 = async_compile.triton('triton_poi_fused__to_copy_2', '''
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
    size_hints=[512], 
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*fp32', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_2', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 4.608e-06},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


def get_args():
    arg_0 = rand_strided((32, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((32, 1, 12), (12, 384, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_2.run(*args, 384, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__to_copy_2.benchmark_all_configs(*args, 384, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 4.608e-06
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/6a/c6amcbovqqr75jdb4n4ouugk6zp6zyhbkwkd26j4ycnc4vex2wms.py
# Topologically Sorted Source Nodes: [position_ids_expanded, matmul], Original ATen: [aten._to_copy, aten.bmm]
# Source node to ATen node mapping:
#   matmul => bmm
#   position_ids_expanded => convert_element_type
# Graph fragment:
#   %convert_element_type : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_10, torch.float32), kwargs = {})
#   %bmm : [num_users=1] = call_function[target=torch.ops.aten.bmm.default](args = (%expand_3, %expand_4), kwargs = {})
triton_tem_fused__to_copy_bmm_3 = async_compile.triton('triton_tem_fused__to_copy_bmm_3', '''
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
    num_stages=1,
    num_warps=2,
    triton_meta={'signature': {0: '*fp32', 1: '*fp32', 2: '*fp32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__to_copy_bmm_3', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 5.4784e-05},
)
@triton.jit
def triton_tem_fused__to_copy_bmm_3(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = False
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 32
    BLOCK_N : tl.constexpr = 16
    BLOCK_K : tl.constexpr = 16
    A = arg_A
    B = arg_B

    M = 32
    N = 12
    K = 1

    stride_aq = 0
    stride_am = 1
    stride_ak = 0

    stride_bq = 12
    stride_bk = 384
    stride_bn = 1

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
    xindex = idx_n + (12*idx_m) + (384*idx_q)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32,), (1,), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 1, 12), (12, 384, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 32, 12), (384, 12, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__to_copy_bmm_3.run(*args, grid=(1, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__to_copy_bmm_3.benchmark_all_configs(*args, grid=(1, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 5.4784e-05
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta1 = {'GROUP_M': 8, 'EVEN_K': False, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 16, 'BLOCK_K': 16}


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/rq/crqr7qkma7r4jlf4ewez6hajgctjqa4yr74wm6tyqgrzhem6s6ad.py
# Topologically Sorted Source Nodes: [key_states], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   key_states => mm_1
# Graph fragment:
#   %mm_1 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_7, %permute_2), kwargs = {})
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
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_4', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.004063232},
)
@triton.jit
def triton_tem_fused_mm_4(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 32
    BLOCK_K : tl.constexpr = 128
    A = arg_A
    B = arg_B

    M = 384
    N = 512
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
    xindex = idx_n + (512*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 512), (512, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_4.run(*args, grid=(96, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_4.benchmark_all_configs(*args, grid=(96, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.004063232
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta2 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 64, 'BLOCK_N': 32, 'BLOCK_K': 128}


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/oe/coepgbe6fdsoltgqamhkqe46gqgr3cpwir352ohelc34hc75niag.py
# Topologically Sorted Source Nodes: [mul_7, cat_2, mul_8, k_embed], Original ATen: [aten.mul, aten.cat, aten.add]
# Source node to ATen node mapping:
#   cat_2 => cat_1
#   k_embed => add_3
#   mul_7 => mul_8
#   mul_8 => mul_9
# Graph fragment:
#   %mul_8 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_5, %unsqueeze_12), kwargs = {})
#   %cat_1 : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg_1, %slice_26], -1), kwargs = {})
#   %mul_9 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_1, %unsqueeze_13), kwargs = {})
#   %add_3 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %mul_9), kwargs = {})
triton_poi_fused_add_cat_mul_5 = async_compile.triton('triton_poi_fused_add_cat_mul_5', '''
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
    size_hints=[262144], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*fp32', 2: '*bf16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_mul_5', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000835584},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_mul_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x4 = xindex
    x0 = xindex % 64
    x2 = (xindex // 512) % 12
    x3 = (xindex // 6144)
    x5 = (xindex // 64)
    tmp0 = tl.load(in_ptr0 + (x4), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x2 + (12*(x0 % 32)) + (384*x3)), None, eviction_policy='evict_last')
    tmp2 = tl_math.cos(tmp1)
    tmp3 = 1.0
    tmp4 = tmp2 * tmp3
    tmp5 = tmp4.to(tl.float32)
    tmp6 = tmp0 * tmp5
    tmp7 = x0
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tl.full([1], 32, tl.int64)
    tmp11 = tmp7 < tmp10
    tmp12 = tl.load(in_ptr0 + (32 + (64*x5) + x0), tmp11, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp13 = -tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp11, tmp13, tmp14)
    tmp16 = tmp7 >= tmp10
    tmp17 = tl.full([1], 64, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tl.load(in_ptr0 + ((64*x5) + ((-32) + x0)), tmp16, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp20 = tl.where(tmp11, tmp15, tmp19)
    tmp21 = tl_math.sin(tmp1)
    tmp22 = tmp21 * tmp3
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tmp20 * tmp23
    tmp25 = tmp6 + tmp24
    tl.store(out_ptr0 + (x4), tmp25, None)


def get_args():
    arg_0 = rand_strided((384, 512), (512, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 32, 12), (384, 12, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 8, 12, 64), (6144, 64, 512, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_cat_mul_5.run(*args, 196608, grid=grid(196608), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_add_cat_mul_5.benchmark_all_configs(*args, 196608, grid=grid(196608))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000835584
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/pp/cppsbfj2klj5k3mvtmmys4x7mormrwhwx6ny43b7iwl7t45zvtvk.py
# Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, eq_1, all_1], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all]
# Source node to ATen node mapping:
#   all_1 => any_1, logical_not
#   causal_mask_4 => clone
#   eq_1 => eq_1
#   masked_fill => full_default_2, where_1
#   padding_mask => add
#   padding_mask_1 => eq
# Graph fragment:
#   %clone : [num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%expand_1,), kwargs = {})
#   %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%clone, %unsqueeze_7), kwargs = {})
#   %eq : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%add, 0), kwargs = {})
#   %full_default_2 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.3895313892515355e+38), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : [num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%eq, %full_default_2, %clone), kwargs = {})
#   %eq_1 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%where_1, -3.3895313892515355e+38), kwargs = {})
#   %logical_not : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%eq_1,), kwargs = {})
#   %any_1 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not, -1, True), kwargs = {})
triton_per_fused_add_all_clone_eq_masked_fill_6 = async_compile.triton('triton_per_fused_add_all_clone_eq_masked_fill_6', '''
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

@triton_heuristics.persistent_reduction(
    size_hints=[512, 16],
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*i64', 2: '*i1', 3: 'i32', 4: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_all_clone_eq_masked_fill_6', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 3.552e-06}
)
@triton.jit
def triton_per_fused_add_all_clone_eq_masked_fill_6(in_ptr0, in_ptr1, out_ptr0, xnumel, rnumel, XBLOCK : tl.constexpr):
    xnumel = 384
    rnumel = 12
    RBLOCK: tl.constexpr = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rindex = tl.arange(0, RBLOCK)[None, :]
    roffset = 0
    rmask = rindex < rnumel
    r2 = rindex
    x0 = xindex % 12
    x1 = (xindex // 12)
    x3 = xindex
    tmp6 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr1 + (r2 + (12*x1)), rmask & xmask, eviction_policy='evict_last', other=0.0)
    tmp0 = r2 + ((-1)*x0)
    tmp1 = tl.full([1, 1], 1, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = -3.3895313892515355e+38
    tmp4 = 0.0
    tmp5 = tl.where(tmp2, tmp3, tmp4)
    tmp7 = r2
    tmp8 = tmp7 > tmp6
    tmp9 = tmp8.to(tl.float32)
    tmp10 = tmp5 * tmp9
    tmp12 = tmp11.to(tl.float32)
    tmp13 = tmp10 + tmp12
    tmp14 = tmp13 == tmp4
    tmp15 = tl.where(tmp14, tmp3, tmp10)
    tmp16 = tmp15 == tmp3
    tmp17 = tmp16 == 0
    tmp18 = tmp17.to(tl.int64)
    tmp19 = (tmp18 != 0)
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, RBLOCK])
    tmp22 = tl.where(rmask & xmask, tmp20, 0)
    tmp23 = triton_helpers.any(tmp22, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp23, xmask)


def get_args():
    arg_0 = rand_strided((12,), (1,), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((32, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((32, 1, 12, 1), (12, 384, 1, 384), device='cuda:0', dtype=torch.bool)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_per_fused_add_all_clone_eq_masked_fill_6.run(*args, 384, 12, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_per_fused_add_all_clone_eq_masked_fill_6.benchmark_all_configs(*args, 384, 12, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 3.552e-06
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/ho/cholsc4a35zcsqnhpoynjxf6tforjo27v4p6wkpa5alxaicyggoj.py
# Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attn_output => _scaled_dot_product_efficient_attention
#   cat_1 => cat
#   mul_5 => mul_6
#   mul_6 => mul_7
#   q_embed => add_2
#   query_states_2 => clone_5
# Graph fragment:
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_4, %unsqueeze_12), kwargs = {})
#   %cat : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg, %slice_24], -1), kwargs = {})
#   %mul_7 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat, %unsqueeze_13), kwargs = {})
#   %add_2 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %mul_7), kwargs = {})
#   %clone_5 : [num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%add_2,), kwargs = {memory_format: torch.contiguous_format})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%clone_5, %view_14, %view_15, %expand_8, False), kwargs = {})
triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7', '''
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
    size_hints=[1048576], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*fp32', 2: '*bf16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00319488},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 786432
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x4 = xindex
    x0 = xindex % 64
    x2 = (xindex // 2048) % 12
    x3 = (xindex // 24576)
    x5 = (xindex // 64)
    x1 = (xindex // 64) % 32
    tmp0 = tl.load(in_ptr0 + (x4), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x2 + (12*(x0 % 32)) + (384*x3)), None, eviction_policy='evict_last')
    tmp2 = tl_math.cos(tmp1)
    tmp3 = 1.0
    tmp4 = tmp2 * tmp3
    tmp5 = tmp4.to(tl.float32)
    tmp6 = tmp0 * tmp5
    tmp7 = x0
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tl.full([1], 32, tl.int64)
    tmp11 = tmp7 < tmp10
    tmp12 = tl.load(in_ptr0 + (32 + (64*x5) + x0), tmp11, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp13 = -tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp11, tmp13, tmp14)
    tmp16 = tmp7 >= tmp10
    tmp17 = tl.full([1], 64, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tl.load(in_ptr0 + ((64*x5) + ((-32) + x0)), tmp16, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp20 = tl.where(tmp11, tmp15, tmp19)
    tmp21 = tl_math.sin(tmp1)
    tmp22 = tmp21 * tmp3
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tmp20 * tmp23
    tmp25 = tmp6 + tmp24
    tl.store(out_ptr0 + (x0 + (64*x2) + (768*x1) + (24576*x3)), tmp25, None)


def get_args():
    arg_0 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 32, 12), (384, 12, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 32, 12, 64), (24576, 768, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(*args, 786432, grid=grid(786432), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.benchmark_all_configs(*args, 786432, grid=grid(786432))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00319488
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/dl/cdldlp546jpeb3cqnnxj4yvagncivngi5mhfft6d5p2ta3yj2gpk.py
# Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attn_output => _scaled_dot_product_efficient_attention
#   cat_1 => cat
#   mul_5 => mul_6
#   mul_6 => mul_7
#   q_embed => add_2
#   query_states_2 => clone_5
# Graph fragment:
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_4, %unsqueeze_12), kwargs = {})
#   %cat : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg, %slice_24], -1), kwargs = {})
#   %mul_7 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat, %unsqueeze_13), kwargs = {})
#   %add_2 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %mul_7), kwargs = {})
#   %clone_5 : [num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%add_2,), kwargs = {memory_format: torch.contiguous_format})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%clone_5, %view_14, %view_15, %expand_8, False), kwargs = {})
triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8', '''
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
    size_hints=[1048576], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00196608},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 786432
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex % 64
    x1 = (xindex // 64) % 12
    x2 = (xindex // 768) % 32
    x3 = (xindex // 24576)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + (64*(x2 // 4)) + (512*x1) + (6144*x3)), None).to(tl.float32)
    tl.store(out_ptr0 + (x4), tmp0, None)


def get_args():
    arg_0 = rand_strided((32, 8, 12, 64), (6144, 64, 512, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 32, 12, 64), (24576, 768, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(*args, 786432, grid=grid(786432), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.benchmark_all_configs(*args, 786432, grid=grid(786432))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00196608
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/5y/c5yr4mj475amwguhj2dv3s7hijbt6ng22lzjarpwhglaogro6brd.py
# Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attn_output => _scaled_dot_product_efficient_attention
#   cat_1 => cat
#   mul_5 => mul_6
#   mul_6 => mul_7
#   q_embed => add_2
#   query_states_2 => clone_5
# Graph fragment:
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_4, %unsqueeze_12), kwargs = {})
#   %cat : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg, %slice_24], -1), kwargs = {})
#   %mul_7 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat, %unsqueeze_13), kwargs = {})
#   %add_2 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %mul_7), kwargs = {})
#   %clone_5 : [num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%add_2,), kwargs = {memory_format: torch.contiguous_format})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%clone_5, %view_14, %view_15, %expand_8, False), kwargs = {})
triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9', '''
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
    size_hints=[1048576], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00196608},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 786432
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex % 64
    x1 = (xindex // 64) % 12
    x2 = (xindex // 768) % 32
    x3 = (xindex // 24576)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + (64*(x2 // 4)) + (512*x1) + (6144*x3)), None).to(tl.float32)
    tl.store(out_ptr0 + (x4), tmp0, None)


def get_args():
    arg_0 = rand_strided((384, 512), (512, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 32, 12, 64), (24576, 768, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(*args, 786432, grid=grid(786432), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.benchmark_all_configs(*args, 786432, grid=grid(786432))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00196608
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/ut/cuth77h7ywefmqxsuwecxc3hba52dwafu7mx2lm2qd4akojegprm.py
# Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output, attn_output_4, attn_output_8, attn_output_12], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   all_1 => logical_not_1
#   attn_output => constant_pad_nd
#   attn_output_12 => constant_pad_nd_3
#   attn_output_4 => constant_pad_nd_1
#   attn_output_8 => constant_pad_nd_2
#   causal_mask_4 => clone
#   causal_mask_5 => mul_1
#   invert => bitwise_not
#   masked_fill => full_default_2, where_1
#   padding_mask => add
#   padding_mask_1 => eq
# Graph fragment:
#   %clone : [num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%expand_1,), kwargs = {})
#   %add : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%clone, %unsqueeze_7), kwargs = {})
#   %eq : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%add, 0), kwargs = {})
#   %full_default_2 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.3895313892515355e+38), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_1 : [num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%eq, %full_default_2, %clone), kwargs = {})
#   %logical_not_1 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %bitwise_not : [num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%logical_not_1,), kwargs = {})
#   %mul_1 : [num_users=16] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_1, %bitwise_not), kwargs = {})
#   %constant_pad_nd : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_1, [0, 4], 0.0), kwargs = {})
#   %constant_pad_nd_1 : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_1, [0, 4], 0.0), kwargs = {})
#   %constant_pad_nd_2 : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_1, [0, 4], 0.0), kwargs = {})
#   %constant_pad_nd_3 : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_1, [0, 4], 0.0), kwargs = {})
triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10 = async_compile.triton('triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10', '''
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
    size_hints=[8192], 
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*i64', 2: '*i1', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 3, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 5.2704e-05},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex % 16
    x1 = (xindex // 16) % 12
    x2 = (xindex // 192)
    x3 = (xindex // 16)
    x4 = xindex
    tmp0 = x0
    tmp1 = tl.full([1], 12, tl.int64)
    tmp2 = tmp0 < tmp1
    tmp3 = x0 + ((-1)*x1)
    tmp4 = tl.full([1], 1, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = -3.3895313892515355e+38
    tmp7 = 0.0
    tmp8 = tl.where(tmp5, tmp6, tmp7)
    tmp9 = tl.load(in_ptr0 + (x1), tmp2, eviction_policy='evict_last', other=0.0)
    tmp10 = tmp0 > tmp9
    tmp11 = tmp10.to(tl.float32)
    tmp12 = tmp8 * tmp11
    tmp13 = tl.load(in_ptr1 + (x0 + (12*x2)), tmp2, eviction_policy='evict_last', other=0.0)
    tmp14 = tmp13.to(tl.float32)
    tmp15 = tmp12 + tmp14
    tmp16 = tmp15 == tmp7
    tmp17 = tl.where(tmp16, tmp6, tmp12)
    tmp18 = tl.load(in_ptr2 + (x3), tmp2, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tmp19 = tmp18 == 0
    tmp20 = tmp19 == 0
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tmp17 * tmp21
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp2, tmp22, tmp23)
    tl.store(out_ptr0 + (x4), tmp24, None)
    tl.store(out_ptr1 + (x4), tmp24, None)
    tl.store(out_ptr2 + (x4), tmp24, None)
    tl.store(out_ptr3 + (x4), tmp24, None)


def get_args():
    arg_0 = rand_strided((12,), (1,), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((32, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((32, 1, 12, 1), (12, 384, 1, 384), device='cuda:0', dtype=torch.bool)
    arg_3 = rand_strided((32, 1, 12, 16), (192, 1, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((32, 1, 12, 16), (192, 1, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((32, 1, 12, 16), (192, 1, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((32, 1, 12, 16), (192, 1, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(*args, 6144, grid=grid(6144), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.benchmark_all_configs(*args, 6144, grid=grid(6144))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 5.2704e-05
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/55/c55ipp6ro4zpbzmr3xj5e7fun4smavqjfr2taeuc2w4r4mbc3fji.py
# Topologically Sorted Source Nodes: [attn_output_3], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   attn_output_3 => mm_3
# Graph fragment:
#   %mm_3 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_17, %permute_8), kwargs = {})
triton_tem_fused_mm_11 = async_compile.triton('triton_tem_fused_mm_11', '''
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
    num_stages=4,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_11', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.011534336},
)
@triton.jit
def triton_tem_fused_mm_11(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 128
    A = arg_A
    B = arg_B

    M = 384
    N = 2048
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
    xindex = idx_n + (2048*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32, 32, 12, 64), (24576, 64, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_11.run(*args, grid=(96, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_11.benchmark_all_configs(*args, grid=(96, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.011534336
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/xo/cxowboopl5orvc6rdtbex46fvuvomnp6omcfr4okmxg4y7nu5x25.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_6, pow_2, variance_1, add_5, rsqrt_1, hidden_states_7, to_5, hidden_states_8], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_5 => add_5
#   hidden_states_5 => add_4
#   hidden_states_6 => convert_element_type_13
#   hidden_states_7 => mul_10
#   hidden_states_8 => mul_11
#   inputs_embeds => embedding
#   pow_2 => pow_2
#   rsqrt_1 => rsqrt_1
#   to_5 => convert_element_type_14
#   variance_1 => mean_1
# Graph fragment:
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %add_4 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_18), kwargs = {})
#   %convert_element_type_13 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_4, torch.float32), kwargs = {})
#   %pow_2 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_13, 2), kwargs = {})
#   %mean_1 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_2, [-1], True), kwargs = {})
#   %add_5 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_1, 1e-05), kwargs = {})
#   %rsqrt_1 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_5,), kwargs = {})
#   %mul_10 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_13, %rsqrt_1), kwargs = {})
#   %convert_element_type_14 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_10, torch.bfloat16), kwargs = {})
#   %mul_11 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg11_1, %convert_element_type_14), kwargs = {})
triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12 = async_compile.triton('triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12', '''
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
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00472576}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 384
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    _tmp12 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp7 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 128256")
        tmp6 = tl.load(in_ptr1 + (r1 + (2048*tmp4)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp8 = tmp6 + tmp7
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tmp9 * tmp9
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, RBLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(rmask & xmask, tmp13, _tmp12)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp14 = tl.load(in_ptr3 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp21 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp15 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp16 = tmp0 + tmp15
        tmp17 = tmp0 < 0
        tmp18 = tl.where(tmp17, tmp16, tmp0)
        tl.device_assert(((0 <= tmp18) & (tmp18 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp18 < 128256")
        tmp20 = tl.load(in_ptr1 + (r1 + (2048*tmp18)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp22 = tmp20 + tmp21
        tmp23 = tmp22.to(tl.float32)
        tmp24 = 2048.0
        tmp25 = tmp12 / tmp24
        tmp26 = 1e-05
        tmp27 = tmp25 + tmp26
        tmp28 = libdevice.rsqrt(tmp27)
        tmp29 = tmp23 * tmp28
        tmp30 = tmp29.to(tl.float32)
        tmp31 = tmp14 * tmp30
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp31, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.run(*args, 384, 2048, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.benchmark_all_configs(*args, 384, 2048, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00472576
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/pc/cpc2wg665guiaxsjv363qq3kxh726trfh7ezugwsfmxwryjzdrbq.py
# Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   linear_4 => mm_4
# Graph fragment:
#   %mm_4 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_19, %permute_9), kwargs = {})
triton_tem_fused_mm_13 = async_compile.triton('triton_tem_fused_mm_13', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_13', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.041418752},
)
@triton.jit
def triton_tem_fused_mm_13(arg_A, arg_B, out_ptr0):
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

    M = 384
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
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_13.run(*args, grid=(192, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_13.benchmark_all_configs(*args, grid=(192, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.041418752
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta3 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/gv/cgvyqz3bhuu4nolmhaxbkwytdxkjuhxf6t5xycqvlpkqgzjkdaqf.py
# Topologically Sorted Source Nodes: [silu, linear_5, mul_11], Original ATen: [aten.silu, aten.mm, aten.mul]
# Source node to ATen node mapping:
#   linear_5 => mm_5
#   mul_11 => mul_13
#   silu => convert_element_type_17, convert_element_type_18, mul_12, sigmoid
# Graph fragment:
#   %convert_element_type_17 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_20, torch.float32), kwargs = {})
#   %sigmoid : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convert_element_type_17,), kwargs = {})
#   %mul_12 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_17, %sigmoid), kwargs = {})
#   %convert_element_type_18 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_12, torch.bfloat16), kwargs = {})
#   %mm_5 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_21, %permute_10), kwargs = {})
#   %mul_13 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_18, %view_22), kwargs = {})
triton_tem_fused_mm_mul_silu_14 = async_compile.triton('triton_tem_fused_mm_mul_silu_14', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_mul_silu_14', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.041418752},
)
@triton.jit
def triton_tem_fused_mm_mul_silu_14(arg_A, arg_B, in_ptr2, out_ptr1):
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

    M = 384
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
    tmp0 = tl.load(in_ptr2 + (tl.broadcast_to(xindex, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.sigmoid(tmp1)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp3.to(tl.float32)
    tmp5 = tmp4 * acc
    tl.store(out_ptr1 + (tl.broadcast_to(xindex, acc.shape)), tmp5, mask)


def get_args():
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 12, 8192), (98304, 8192, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_mul_silu_14.run(*args, grid=(192, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_mul_silu_14.benchmark_all_configs(*args, grid=(192, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.041418752
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/td/ctdacjxmcsromc5657yu6gsqfichn3szk7fdvaq7zmkilupflyw2.py
# Topologically Sorted Source Nodes: [down_proj], Original ATen: [aten.mm]
# Source node to ATen node mapping:
#   down_proj => mm_6
# Graph fragment:
#   %mm_6 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_23, %permute_11), kwargs = {})
triton_tem_fused_mm_15 = async_compile.triton('triton_tem_fused_mm_15', '''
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
    num_stages=4,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_15', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.041418752},
)
@triton.jit
def triton_tem_fused_mm_15(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 128
    A = arg_A
    B = arg_B

    M = 384
    N = 2048
    K = 8192
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    stride_am = 8192
    stride_ak = 1
    stride_bk = 1
    stride_bn = 8192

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
    arg_0 = rand_strided((32, 12, 8192), (98304, 8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_15.run(*args, grid=(96, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_15.benchmark_all_configs(*args, grid=(96, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.041418752
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/4y/c4y6moyyla734e7xq7627w67ol5dcjyjkzzxrubc5mprbgxvatjl.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_10, pow_3, variance_2, add_7, rsqrt_2, hidden_states_11, to_7, hidden_states_12], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_7 => add_7
#   hidden_states_10 => convert_element_type_23
#   hidden_states_11 => mul_14
#   hidden_states_12 => mul_15
#   hidden_states_5 => add_4
#   hidden_states_9 => add_6
#   inputs_embeds => embedding
#   pow_3 => pow_3
#   rsqrt_2 => rsqrt_2
#   to_7 => convert_element_type_24
#   variance_2 => mean_2
# Graph fragment:
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %add_4 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_18), kwargs = {})
#   %add_6 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, %view_24), kwargs = {})
#   %convert_element_type_23 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_6, torch.float32), kwargs = {})
#   %pow_3 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_23, 2), kwargs = {})
#   %mean_2 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_3, [-1], True), kwargs = {})
#   %add_7 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_2, 1e-05), kwargs = {})
#   %rsqrt_2 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %mul_14 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_23, %rsqrt_2), kwargs = {})
#   %convert_element_type_24 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_14, torch.bfloat16), kwargs = {})
#   %mul_15 : [num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, %convert_element_type_24), kwargs = {})
triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16 = async_compile.triton('triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16', '''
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
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.006298624}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 384
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    _tmp14 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp7 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp9 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 128256")
        tmp6 = tl.load(in_ptr1 + (r1 + (2048*tmp4)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp8 = tmp6 + tmp7
        tmp10 = tmp8 + tmp9
        tmp11 = tmp10.to(tl.float32)
        tmp12 = tmp11 * tmp11
        tmp13 = tl.broadcast_to(tmp12, [XBLOCK, RBLOCK])
        tmp15 = _tmp14 + tmp13
        _tmp14 = tl.where(rmask & xmask, tmp15, _tmp14)
    tmp14 = tl.sum(_tmp14, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp16 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp23 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp25 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp17 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp18 = tmp0 + tmp17
        tmp19 = tmp0 < 0
        tmp20 = tl.where(tmp19, tmp18, tmp0)
        tl.device_assert(((0 <= tmp20) & (tmp20 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp20 < 128256")
        tmp22 = tl.load(in_ptr1 + (r1 + (2048*tmp20)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp24 = tmp22 + tmp23
        tmp26 = tmp24 + tmp25
        tmp27 = tmp26.to(tl.float32)
        tmp28 = 2048.0
        tmp29 = tmp14 / tmp28
        tmp30 = 1e-05
        tmp31 = tmp29 + tmp30
        tmp32 = libdevice.rsqrt(tmp31)
        tmp33 = tmp27 * tmp32
        tmp34 = tmp33.to(tl.float32)
        tmp35 = tmp16 * tmp34
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp35, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.run(*args, 384, 2048, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.benchmark_all_configs(*args, 384, 2048, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.006298624
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/jh/cjh5twik3tisn34tsavqqkjwsnygblmaqnqh6k5h45t5mv3zwith.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_15, hidden_states_16, pow_4, variance_3, add_11, rsqrt_3, hidden_states_17, to_9, hidden_states_18], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_11 => add_11
#   hidden_states_15 => add_10
#   hidden_states_16 => convert_element_type_33
#   hidden_states_17 => mul_20
#   hidden_states_18 => mul_21
#   hidden_states_5 => add_4
#   hidden_states_9 => add_6
#   inputs_embeds => embedding
#   pow_4 => pow_4
#   rsqrt_3 => rsqrt_3
#   to_9 => convert_element_type_34
#   variance_3 => mean_3
# Graph fragment:
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %add_4 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_18), kwargs = {})
#   %add_6 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, %view_24), kwargs = {})
#   %add_10 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %view_38), kwargs = {})
#   %convert_element_type_33 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_10, torch.float32), kwargs = {})
#   %pow_4 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_33, 2), kwargs = {})
#   %mean_3 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_4, [-1], True), kwargs = {})
#   %add_11 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_3, 1e-05), kwargs = {})
#   %rsqrt_3 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %mul_20 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_33, %rsqrt_3), kwargs = {})
#   %convert_element_type_34 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_20, torch.bfloat16), kwargs = {})
#   %mul_21 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg20_1, %convert_element_type_34), kwargs = {})
triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17 = async_compile.triton('triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*i64', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.009444352}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 384
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    _tmp16 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp7 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp9 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp11 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp1 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 128256")
        tmp6 = tl.load(in_ptr1 + (r1 + (2048*tmp4)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp8 = tmp6 + tmp7
        tmp10 = tmp8 + tmp9
        tmp12 = tmp10 + tmp11
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp13 * tmp13
        tmp15 = tl.broadcast_to(tmp14, [XBLOCK, RBLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(rmask & xmask, tmp17, _tmp16)
        tl.store(in_out_ptr0 + (r1 + (2048*x0)), tmp12, rmask & xmask)
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp18 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp19 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp20 = tmp19.to(tl.float32)
        tmp21 = 2048.0
        tmp22 = tmp16 / tmp21
        tmp23 = 1e-05
        tmp24 = tmp22 + tmp23
        tmp25 = libdevice.rsqrt(tmp24)
        tmp26 = tmp20 * tmp25
        tmp27 = tmp26.to(tl.float32)
        tmp28 = tmp18 * tmp27
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp28, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.run(*args, 384, 2048, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.benchmark_all_configs(*args, 384, 2048, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.009444352
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/vy/cvyimqkgcyo5s7qmojgy3732jwvtk73xjyoujcv3u3xfhepluouj.py
# Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20, pow_5, variance_4, add_13, rsqrt_4, hidden_states_21, to_11, hidden_states_22], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_13 => add_13
#   hidden_states_19 => add_12
#   hidden_states_20 => convert_element_type_43
#   hidden_states_21 => mul_24
#   hidden_states_22 => mul_25
#   pow_5 => pow_5
#   rsqrt_4 => rsqrt_4
#   to_11 => convert_element_type_44
#   variance_4 => mean_4
# Graph fragment:
#   %add_12 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %view_44), kwargs = {})
#   %convert_element_type_43 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_12, torch.float32), kwargs = {})
#   %pow_5 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_43, 2), kwargs = {})
#   %mean_4 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_5, [-1], True), kwargs = {})
#   %add_13 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_4, 1e-05), kwargs = {})
#   %rsqrt_4 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_13,), kwargs = {})
#   %mul_24 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_43, %rsqrt_4), kwargs = {})
#   %convert_element_type_44 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_24, torch.bfloat16), kwargs = {})
#   %mul_25 : [num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg24_1, %convert_element_type_44), kwargs = {})
triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18 = async_compile.triton('triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.004722688}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 384
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp6 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp2.to(tl.float32)
        tmp4 = tmp3 * tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, RBLOCK])
        tmp7 = _tmp6 + tmp5
        _tmp6 = tl.where(rmask & xmask, tmp7, _tmp6)
    tmp6 = tl.sum(_tmp6, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp8 = tl.load(in_ptr2 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp9 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp10 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = tmp11.to(tl.float32)
        tmp13 = 2048.0
        tmp14 = tmp6 / tmp13
        tmp15 = 1e-05
        tmp16 = tmp14 + tmp15
        tmp17 = libdevice.rsqrt(tmp16)
        tmp18 = tmp12 * tmp17
        tmp19 = tmp18.to(tl.float32)
        tmp20 = tmp8 * tmp19
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp20, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(*args, 384, 2048, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.benchmark_all_configs(*args, 384, 2048, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.004722688
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/42/c42guwjhm7bvjfpdlmaftbfe34zgq7ko6oa5gvtkoh4zdbxtwyue.py
# Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_26, pow_6, variance_5, add_17, rsqrt_5, hidden_states_27, to_13, hidden_states_28], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_17 => add_17
#   hidden_states_19 => add_12
#   hidden_states_25 => add_16
#   hidden_states_26 => convert_element_type_53
#   hidden_states_27 => mul_30
#   hidden_states_28 => mul_31
#   pow_6 => pow_6
#   rsqrt_5 => rsqrt_5
#   to_13 => convert_element_type_54
#   variance_5 => mean_5
# Graph fragment:
#   %add_12 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %view_44), kwargs = {})
#   %add_16 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_12, %view_58), kwargs = {})
#   %convert_element_type_53 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_16, torch.float32), kwargs = {})
#   %pow_6 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_53, 2), kwargs = {})
#   %mean_5 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_6, [-1], True), kwargs = {})
#   %add_17 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_5, 1e-05), kwargs = {})
#   %rsqrt_5 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_17,), kwargs = {})
#   %mul_30 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_53, %rsqrt_5), kwargs = {})
#   %convert_element_type_54 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_30, torch.bfloat16), kwargs = {})
#   %mul_31 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg29_1, %convert_element_type_54), kwargs = {})
triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19 = async_compile.triton('triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.006295552}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 384
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp8 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp3 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tmp5 * tmp5
        tmp7 = tl.broadcast_to(tmp6, [XBLOCK, RBLOCK])
        tmp9 = _tmp8 + tmp7
        _tmp8 = tl.where(rmask & xmask, tmp9, _tmp8)
    tmp8 = tl.sum(_tmp8, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp10 = tl.load(in_ptr3 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp11 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp12 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp14 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp13 = tmp11 + tmp12
        tmp15 = tmp13 + tmp14
        tmp16 = tmp15.to(tl.float32)
        tmp17 = 2048.0
        tmp18 = tmp8 / tmp17
        tmp19 = 1e-05
        tmp20 = tmp18 + tmp19
        tmp21 = libdevice.rsqrt(tmp20)
        tmp22 = tmp16 * tmp21
        tmp23 = tmp22.to(tl.float32)
        tmp24 = tmp10 * tmp23
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp24, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(*args, 384, 2048, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.benchmark_all_configs(*args, 384, 2048, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.006295552
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/oh/cohkaneoqnl5ppjqq7h7gqqm7lkv3asxjykspdjpz3meh4qry4c7.py
# Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_30, pow_7, variance_6, add_19, rsqrt_6, hidden_states_31, to_15, hidden_states_32], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_19 => add_19
#   hidden_states_19 => add_12
#   hidden_states_25 => add_16
#   hidden_states_29 => add_18
#   hidden_states_30 => convert_element_type_63
#   hidden_states_31 => mul_34
#   hidden_states_32 => mul_35
#   pow_7 => pow_7
#   rsqrt_6 => rsqrt_6
#   to_15 => convert_element_type_64
#   variance_6 => mean_6
# Graph fragment:
#   %add_12 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %view_44), kwargs = {})
#   %add_16 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_12, %view_58), kwargs = {})
#   %add_18 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_16, %view_64), kwargs = {})
#   %convert_element_type_63 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_18, torch.float32), kwargs = {})
#   %pow_7 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_63, 2), kwargs = {})
#   %mean_6 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_7, [-1], True), kwargs = {})
#   %add_19 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_6, 1e-05), kwargs = {})
#   %rsqrt_6 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_19,), kwargs = {})
#   %mul_34 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_63, %rsqrt_6), kwargs = {})
#   %convert_element_type_64 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_34, torch.bfloat16), kwargs = {})
#   %mul_35 : [num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg33_1, %convert_element_type_64), kwargs = {})
triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20 = async_compile.triton('triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 9, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.007868416}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 384
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp10 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp3 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp5 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp6 = tmp4 + tmp5
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tmp7 * tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, RBLOCK])
        tmp11 = _tmp10 + tmp9
        _tmp10 = tl.where(rmask & xmask, tmp11, _tmp10)
    tmp10 = tl.sum(_tmp10, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp12 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp13 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp14 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp16 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp18 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp15 = tmp13 + tmp14
        tmp17 = tmp15 + tmp16
        tmp19 = tmp17 + tmp18
        tmp20 = tmp19.to(tl.float32)
        tmp21 = 2048.0
        tmp22 = tmp10 / tmp21
        tmp23 = 1e-05
        tmp24 = tmp22 + tmp23
        tmp25 = libdevice.rsqrt(tmp24)
        tmp26 = tmp20 * tmp25
        tmp27 = tmp26.to(tl.float32)
        tmp28 = tmp12 * tmp27
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp28, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(*args, 384, 2048, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.benchmark_all_configs(*args, 384, 2048, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.007868416
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/yk/cykovcd4jlfmgajyzsieupixmnto73olfqprorxzsml7j6m7bsvw.py
# Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_35, hidden_states_36, pow_8, variance_7, add_23, rsqrt_7, hidden_states_37, to_17, hidden_states_38], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_23 => add_23
#   hidden_states_19 => add_12
#   hidden_states_25 => add_16
#   hidden_states_29 => add_18
#   hidden_states_35 => add_22
#   hidden_states_36 => convert_element_type_73
#   hidden_states_37 => mul_40
#   hidden_states_38 => mul_41
#   pow_8 => pow_8
#   rsqrt_7 => rsqrt_7
#   to_17 => convert_element_type_74
#   variance_7 => mean_7
# Graph fragment:
#   %add_12 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %view_44), kwargs = {})
#   %add_16 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_12, %view_58), kwargs = {})
#   %add_18 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_16, %view_64), kwargs = {})
#   %add_22 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_18, %view_78), kwargs = {})
#   %convert_element_type_73 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_22, torch.float32), kwargs = {})
#   %pow_8 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_73, 2), kwargs = {})
#   %mean_7 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_8, [-1], True), kwargs = {})
#   %add_23 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_7, 1e-05), kwargs = {})
#   %rsqrt_7 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_23,), kwargs = {})
#   %mul_40 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_73, %rsqrt_7), kwargs = {})
#   %convert_element_type_74 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_40, torch.bfloat16), kwargs = {})
#   %mul_41 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg38_1, %convert_element_type_74), kwargs = {})
triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21 = async_compile.triton('triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.011014144}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 384
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp12 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp1 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp3 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp5 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp7 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp6 = tmp4 + tmp5
        tmp8 = tmp6 + tmp7
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tmp9 * tmp9
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, RBLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(rmask & xmask, tmp13, _tmp12)
        tl.store(in_out_ptr0 + (r1 + (2048*x0)), tmp8, rmask & xmask)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp14 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp15 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp16 = tmp15.to(tl.float32)
        tmp17 = 2048.0
        tmp18 = tmp12 / tmp17
        tmp19 = 1e-05
        tmp20 = tmp18 + tmp19
        tmp21 = libdevice.rsqrt(tmp20)
        tmp22 = tmp16 * tmp21
        tmp23 = tmp22.to(tl.float32)
        tmp24 = tmp14 * tmp23
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp24, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(*args, 384, 2048, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.benchmark_all_configs(*args, 384, 2048, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.011014144
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/vs/cvspqwdtowusk2jpyy336diyaus4xqbhianky6brgyxw7jvgqirc.py
# Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_49, hidden_states_55, hidden_states_56, pow_12, variance_11, add_35, rsqrt_11, hidden_states_57, to_25, hidden_states_58], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_35 => add_35
#   hidden_states_39 => add_24
#   hidden_states_45 => add_28
#   hidden_states_49 => add_30
#   hidden_states_55 => add_34
#   hidden_states_56 => convert_element_type_113
#   hidden_states_57 => mul_60
#   hidden_states_58 => mul_61
#   pow_12 => pow_12
#   rsqrt_11 => rsqrt_11
#   to_25 => convert_element_type_114
#   variance_11 => mean_11
# Graph fragment:
#   %add_24 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_22, %view_84), kwargs = {})
#   %add_28 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_24, %view_98), kwargs = {})
#   %add_30 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_28, %view_104), kwargs = {})
#   %add_34 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_30, %view_118), kwargs = {})
#   %convert_element_type_113 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_34, torch.float32), kwargs = {})
#   %pow_12 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_113, 2), kwargs = {})
#   %mean_11 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_12, [-1], True), kwargs = {})
#   %add_35 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_11, 1e-05), kwargs = {})
#   %rsqrt_11 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_35,), kwargs = {})
#   %mul_60 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_113, %rsqrt_11), kwargs = {})
#   %convert_element_type_114 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_60, torch.bfloat16), kwargs = {})
#   %mul_61 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg56_1, %convert_element_type_114), kwargs = {})
triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22 = async_compile.triton('triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.011014144}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 384
    rnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    x0 = xindex
    _tmp12 = tl.full([XBLOCK, RBLOCK], 0, tl.float32)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp0 = tl.load(in_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp1 = tl.load(in_ptr1 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp3 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp5 = tl.load(in_ptr2 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp7 = tl.load(in_ptr3 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp6 = tmp4 + tmp5
        tmp8 = tmp6 + tmp7
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tmp9 * tmp9
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, RBLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(rmask & xmask, tmp13, _tmp12)
        tl.store(in_out_ptr0 + (r1 + (2048*x0)), tmp8, rmask & xmask)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp14 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp15 = tl.load(in_out_ptr0 + (r1 + (2048*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp16 = tmp15.to(tl.float32)
        tmp17 = 2048.0
        tmp18 = tmp12 / tmp17
        tmp19 = 1e-05
        tmp20 = tmp18 + tmp19
        tmp21 = libdevice.rsqrt(tmp20)
        tmp22 = tmp16 * tmp21
        tmp23 = tmp22.to(tl.float32)
        tmp24 = tmp14 * tmp23
        tl.store(out_ptr1 + (r1 + (2048*x0)), tmp24, rmask & xmask)


def get_args():
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((384, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.run(*args, 384, 2048, grid=grid(384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.benchmark_all_configs(*args, 384, 2048, grid=grid(384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.011014144
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmp2ub_5iu2/j2/cj2ccbvj2htf7fzszx7aohywtxvbtlg5r2v2j3q2sz43vvjhwkb4.py
# Topologically Sorted Source Nodes: [linear_112, logits], Original ATen: [aten.mm, aten._to_copy]
# Source node to ATen node mapping:
#   linear_112 => mm_112
#   logits => convert_element_type_327
# Graph fragment:
#   %mm_112 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_325, %permute_177), kwargs = {})
#   %convert_element_type_327 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_326, torch.float32), kwargs = {})
triton_tem_fused__to_copy_mm_23 = async_compile.triton('triton_tem_fused__to_copy_mm_23', '''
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
    num_stages=4,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*fp32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__to_copy_mm_23', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.533676032},
)
@triton.jit
def triton_tem_fused__to_copy_mm_23(arg_A, arg_B, out_ptr1):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 32
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 128
    A = arg_A + 22528
    B = arg_B

    M = 32
    N = 128256
    K = 2048
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    stride_am = 24576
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
    xindex = idx_n + (128256*idx_m)
    tmp0 = acc.to(tl.float32)
    tl.store(out_ptr1 + (tl.broadcast_to(xindex, acc.shape)), tmp0, mask)


def get_args():
    arg_0 = rand_strided((32, 12, 2048), (24576, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 1, 128256), (128256, 128256, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__to_copy_mm_23.run(*args, grid=(1002, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__to_copy_mm_23.benchmark_all_configs(*args, grid=(1002, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.533676032
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta4 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 128, 'BLOCK_K': 128}


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1 = args
    args.clear()
    assert_size_stride(arg0_1, (32, 12), (12, 1))
    assert_size_stride(arg1_1, (128256, 2048), (2048, 1))
    assert_size_stride(arg2_1, (12, ), (1, ))
    assert_size_stride(arg3_1, (32, 12), (12, 1))
    assert_size_stride(arg4_1, (32, 12), (12, 1))
    assert_size_stride(arg5_1, (32, ), (1, ))
    assert_size_stride(arg6_1, (2048, ), (1, ))
    assert_size_stride(arg7_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg8_1, (512, 2048), (2048, 1))
    assert_size_stride(arg9_1, (512, 2048), (2048, 1))
    assert_size_stride(arg10_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg11_1, (2048, ), (1, ))
    assert_size_stride(arg12_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg13_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg14_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg15_1, (2048, ), (1, ))
    assert_size_stride(arg16_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg17_1, (512, 2048), (2048, 1))
    assert_size_stride(arg18_1, (512, 2048), (2048, 1))
    assert_size_stride(arg19_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg20_1, (2048, ), (1, ))
    assert_size_stride(arg21_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg22_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg23_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg24_1, (2048, ), (1, ))
    assert_size_stride(arg25_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg26_1, (512, 2048), (2048, 1))
    assert_size_stride(arg27_1, (512, 2048), (2048, 1))
    assert_size_stride(arg28_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg29_1, (2048, ), (1, ))
    assert_size_stride(arg30_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg31_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg32_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg33_1, (2048, ), (1, ))
    assert_size_stride(arg34_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg35_1, (512, 2048), (2048, 1))
    assert_size_stride(arg36_1, (512, 2048), (2048, 1))
    assert_size_stride(arg37_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg38_1, (2048, ), (1, ))
    assert_size_stride(arg39_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg40_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg41_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg42_1, (2048, ), (1, ))
    assert_size_stride(arg43_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg44_1, (512, 2048), (2048, 1))
    assert_size_stride(arg45_1, (512, 2048), (2048, 1))
    assert_size_stride(arg46_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg47_1, (2048, ), (1, ))
    assert_size_stride(arg48_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg49_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg50_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg51_1, (2048, ), (1, ))
    assert_size_stride(arg52_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg53_1, (512, 2048), (2048, 1))
    assert_size_stride(arg54_1, (512, 2048), (2048, 1))
    assert_size_stride(arg55_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg56_1, (2048, ), (1, ))
    assert_size_stride(arg57_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg58_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg59_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg60_1, (2048, ), (1, ))
    assert_size_stride(arg61_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg62_1, (512, 2048), (2048, 1))
    assert_size_stride(arg63_1, (512, 2048), (2048, 1))
    assert_size_stride(arg64_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg65_1, (2048, ), (1, ))
    assert_size_stride(arg66_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg67_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg68_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg69_1, (2048, ), (1, ))
    assert_size_stride(arg70_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg71_1, (512, 2048), (2048, 1))
    assert_size_stride(arg72_1, (512, 2048), (2048, 1))
    assert_size_stride(arg73_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg74_1, (2048, ), (1, ))
    assert_size_stride(arg75_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg76_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg77_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg78_1, (2048, ), (1, ))
    assert_size_stride(arg79_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg80_1, (512, 2048), (2048, 1))
    assert_size_stride(arg81_1, (512, 2048), (2048, 1))
    assert_size_stride(arg82_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg83_1, (2048, ), (1, ))
    assert_size_stride(arg84_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg85_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg86_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg87_1, (2048, ), (1, ))
    assert_size_stride(arg88_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg89_1, (512, 2048), (2048, 1))
    assert_size_stride(arg90_1, (512, 2048), (2048, 1))
    assert_size_stride(arg91_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg92_1, (2048, ), (1, ))
    assert_size_stride(arg93_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg94_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg95_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg96_1, (2048, ), (1, ))
    assert_size_stride(arg97_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg98_1, (512, 2048), (2048, 1))
    assert_size_stride(arg99_1, (512, 2048), (2048, 1))
    assert_size_stride(arg100_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg101_1, (2048, ), (1, ))
    assert_size_stride(arg102_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg103_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg104_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg105_1, (2048, ), (1, ))
    assert_size_stride(arg106_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg107_1, (512, 2048), (2048, 1))
    assert_size_stride(arg108_1, (512, 2048), (2048, 1))
    assert_size_stride(arg109_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg110_1, (2048, ), (1, ))
    assert_size_stride(arg111_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg112_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg113_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg114_1, (2048, ), (1, ))
    assert_size_stride(arg115_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg116_1, (512, 2048), (2048, 1))
    assert_size_stride(arg117_1, (512, 2048), (2048, 1))
    assert_size_stride(arg118_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg119_1, (2048, ), (1, ))
    assert_size_stride(arg120_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg121_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg122_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg123_1, (2048, ), (1, ))
    assert_size_stride(arg124_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg125_1, (512, 2048), (2048, 1))
    assert_size_stride(arg126_1, (512, 2048), (2048, 1))
    assert_size_stride(arg127_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg128_1, (2048, ), (1, ))
    assert_size_stride(arg129_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg130_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg131_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg132_1, (2048, ), (1, ))
    assert_size_stride(arg133_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg134_1, (512, 2048), (2048, 1))
    assert_size_stride(arg135_1, (512, 2048), (2048, 1))
    assert_size_stride(arg136_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg137_1, (2048, ), (1, ))
    assert_size_stride(arg138_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg139_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg140_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg141_1, (2048, ), (1, ))
    assert_size_stride(arg142_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg143_1, (512, 2048), (2048, 1))
    assert_size_stride(arg144_1, (512, 2048), (2048, 1))
    assert_size_stride(arg145_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg146_1, (2048, ), (1, ))
    assert_size_stride(arg147_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg148_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg149_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg150_1, (2048, ), (1, ))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf1 = empty_strided_cuda((32, 12, 2048), (24576, 2048, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states, pow_1, variance, add_1, rsqrt, hidden_states_1, to_3, hidden_states_2], Original ATen: [aten.embedding, aten._to_copy, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.run(arg0_1, arg1_1, arg6_1, buf1, 384, 2048, grid=grid(384), stream=stream0)
        del arg6_1
        buf2 = empty_strided_cuda((384, 2048), (2048, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [query_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1, arg7_1, buf2, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg7_1
        buf3 = empty_strided_cuda((32, 1, 12), (12, 384, 1), torch.float32)
        # Topologically Sorted Source Nodes: [position_ids_expanded], Original ATen: [aten._to_copy]
        triton_poi_fused__to_copy_2.run(arg3_1, buf3, 384, grid=grid(384), stream=stream0)
        del arg3_1
        buf4 = empty_strided_cuda((32, 32, 12), (384, 12, 1), torch.float32)
        # Topologically Sorted Source Nodes: [position_ids_expanded, matmul], Original ATen: [aten._to_copy, aten.bmm]
        triton_tem_fused__to_copy_bmm_3.run(arg5_1, buf3, buf4, grid=torch._inductor.kernel.bmm.bmm_grid(32, 32, 12, meta1), stream=stream0)
        del arg5_1
        del buf3
        buf5 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1, arg8_1, buf5, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg8_1
        buf6 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_7, cat_2, mul_8, k_embed], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf5, buf4, buf6, 196608, grid=grid(196608), stream=stream0)
        buf7 = buf5; del buf5  # reuse
        # Topologically Sorted Source Nodes: [value_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1, arg9_1, buf7, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg9_1
        buf8 = empty_strided_cuda((32, 1, 12, 1), (12, 384, 1, 384), torch.bool)
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, eq_1, all_1], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all]
        triton_per_fused_add_all_clone_eq_masked_fill_6.run(arg2_1, arg4_1, buf8, 384, 12, grid=grid(384), stream=stream0)
        buf9 = reinterpret_tensor(buf1, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf1  # reuse
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf2, buf4, buf9, 786432, grid=grid(786432), stream=stream0)
        buf10 = reinterpret_tensor(buf2, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf2  # reuse
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf6, buf10, 786432, grid=grid(786432), stream=stream0)
        buf11 = empty_strided_cuda((32, 32, 12, 64), (24576, 768, 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf7, buf11, 786432, grid=grid(786432), stream=stream0)
        buf12 = empty_strided_cuda((32, 1, 12, 16), (192, 1, 16, 1), torch.bfloat16)
        buf34 = empty_strided_cuda((32, 1, 12, 16), (192, 1, 16, 1), torch.bfloat16)
        buf57 = empty_strided_cuda((32, 1, 12, 16), (192, 1, 16, 1), torch.bfloat16)
        buf79 = empty_strided_cuda((32, 1, 12, 16), (192, 1, 16, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output, attn_output_4, attn_output_8, attn_output_12], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf12, buf34, buf57, buf79, 6144, grid=grid(6144), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf13 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf9, buf10, buf11, reinterpret_tensor(buf12, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf14 = buf13[0]
        del buf13
        buf18 = reinterpret_tensor(buf9, (384, 2048), (2048, 1), 0); del buf9  # reuse
        # Topologically Sorted Source Nodes: [attn_output_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf14, arg10_1, buf18, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg10_1
        buf20 = reinterpret_tensor(buf14, (32, 12, 2048), (24576, 2048, 1), 0); del buf14  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_6, pow_2, variance_1, add_5, rsqrt_1, hidden_states_7, to_5, hidden_states_8], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.run(arg0_1, arg1_1, buf18, arg11_1, buf20, 384, 2048, grid=grid(384), stream=stream0)
        del arg11_1
        buf21 = empty_strided_cuda((384, 8192), (8192, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf20, arg12_1, buf21, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg12_1
        buf23 = empty_strided_cuda((32, 12, 8192), (98304, 8192, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [silu, linear_5, mul_11], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf20, arg13_1, buf21, buf23, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg13_1
        buf24 = reinterpret_tensor(buf20, (384, 2048), (2048, 1), 0); del buf20  # reuse
        # Topologically Sorted Source Nodes: [down_proj], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf23, arg14_1, buf24, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg14_1
        buf26 = reinterpret_tensor(buf11, (32, 12, 2048), (24576, 2048, 1), 0); del buf11  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_10, pow_3, variance_2, add_7, rsqrt_2, hidden_states_11, to_7, hidden_states_12], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.run(arg0_1, arg1_1, buf18, buf24, arg15_1, buf26, 384, 2048, grid=grid(384), stream=stream0)
        del arg15_1
        buf27 = reinterpret_tensor(buf10, (384, 2048), (2048, 1), 0); del buf10  # reuse
        # Topologically Sorted Source Nodes: [query_states_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf26, arg16_1, buf27, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg16_1
        buf28 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf26, arg17_1, buf28, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg17_1
        buf29 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_16, cat_4, mul_17, k_embed_1], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf28, buf4, buf29, 196608, grid=grid(196608), stream=stream0)
        buf30 = buf28; del buf28  # reuse
        # Topologically Sorted Source Nodes: [value_states_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf26, arg18_1, buf30, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg18_1
        buf31 = reinterpret_tensor(buf26, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf26  # reuse
        # Topologically Sorted Source Nodes: [mul_14, cat_3, mul_15, q_embed_1, query_states_5, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf27, buf4, buf31, 786432, grid=grid(786432), stream=stream0)
        buf32 = reinterpret_tensor(buf27, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf27  # reuse
        # Topologically Sorted Source Nodes: [mul_14, cat_3, mul_15, q_embed_1, query_states_5, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf29, buf32, 786432, grid=grid(786432), stream=stream0)
        buf33 = empty_strided_cuda((32, 32, 12, 64), (24576, 768, 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_14, cat_3, mul_15, q_embed_1, query_states_5, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf30, buf33, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_14, cat_3, mul_15, q_embed_1, query_states_5, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf35 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf31, buf32, buf33, reinterpret_tensor(buf34, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf36 = buf35[0]
        del buf35
        buf40 = reinterpret_tensor(buf33, (384, 2048), (2048, 1), 0); del buf33  # reuse
        # Topologically Sorted Source Nodes: [attn_output_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf36, arg19_1, buf40, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg19_1
        buf41 = reinterpret_tensor(buf18, (32, 12, 2048), (24576, 2048, 1), 0); del buf18  # reuse
        buf43 = reinterpret_tensor(buf36, (32, 12, 2048), (24576, 2048, 1), 0); del buf36  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_15, hidden_states_16, pow_4, variance_3, add_11, rsqrt_3, hidden_states_17, to_9, hidden_states_18], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.run(buf41, arg0_1, arg1_1, buf24, buf40, arg20_1, buf43, 384, 2048, grid=grid(384), stream=stream0)
        del arg0_1
        del arg20_1
        buf44 = reinterpret_tensor(buf23, (384, 8192), (8192, 1), 0); del buf23  # reuse
        # Topologically Sorted Source Nodes: [linear_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf43, arg21_1, buf44, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg21_1
        buf46 = reinterpret_tensor(buf21, (32, 12, 8192), (98304, 8192, 1), 0); del buf21  # reuse
        # Topologically Sorted Source Nodes: [silu_1, linear_12, mul_20], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf43, arg22_1, buf44, buf46, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg22_1
        buf47 = reinterpret_tensor(buf43, (384, 2048), (2048, 1), 0); del buf43  # reuse
        # Topologically Sorted Source Nodes: [down_proj_1], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf46, arg23_1, buf47, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg23_1
        buf49 = reinterpret_tensor(buf40, (32, 12, 2048), (24576, 2048, 1), 0); del buf40  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20, pow_5, variance_4, add_13, rsqrt_4, hidden_states_21, to_11, hidden_states_22], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf41, buf47, arg24_1, buf49, 384, 2048, grid=grid(384), stream=stream0)
        del arg24_1
        buf50 = buf24; del buf24  # reuse
        # Topologically Sorted Source Nodes: [query_states_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf49, arg25_1, buf50, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg25_1
        buf51 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf49, arg26_1, buf51, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg26_1
        buf52 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_25, cat_6, mul_26, k_embed_2], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf51, buf4, buf52, 196608, grid=grid(196608), stream=stream0)
        buf53 = buf51; del buf51  # reuse
        # Topologically Sorted Source Nodes: [value_states_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf49, arg27_1, buf53, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg27_1
        buf54 = reinterpret_tensor(buf49, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf49  # reuse
        # Topologically Sorted Source Nodes: [mul_23, cat_5, mul_24, q_embed_2, query_states_8, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf50, buf4, buf54, 786432, grid=grid(786432), stream=stream0)
        buf55 = reinterpret_tensor(buf50, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf50  # reuse
        # Topologically Sorted Source Nodes: [mul_23, cat_5, mul_24, q_embed_2, query_states_8, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf52, buf55, 786432, grid=grid(786432), stream=stream0)
        buf56 = buf32; del buf32  # reuse
        # Topologically Sorted Source Nodes: [mul_23, cat_5, mul_24, q_embed_2, query_states_8, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf53, buf56, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_23, cat_5, mul_24, q_embed_2, query_states_8, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf58 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf54, buf55, buf56, reinterpret_tensor(buf57, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf59 = buf58[0]
        del buf58
        buf63 = reinterpret_tensor(buf56, (384, 2048), (2048, 1), 0); del buf56  # reuse
        # Topologically Sorted Source Nodes: [attn_output_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf59, arg28_1, buf63, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg28_1
        buf65 = reinterpret_tensor(buf59, (32, 12, 2048), (24576, 2048, 1), 0); del buf59  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_26, pow_6, variance_5, add_17, rsqrt_5, hidden_states_27, to_13, hidden_states_28], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf41, buf47, buf63, arg29_1, buf65, 384, 2048, grid=grid(384), stream=stream0)
        del arg29_1
        buf66 = reinterpret_tensor(buf46, (384, 8192), (8192, 1), 0); del buf46  # reuse
        # Topologically Sorted Source Nodes: [linear_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf65, arg30_1, buf66, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg30_1
        buf68 = reinterpret_tensor(buf44, (32, 12, 8192), (98304, 8192, 1), 0); del buf44  # reuse
        # Topologically Sorted Source Nodes: [silu_2, linear_19, mul_29], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf65, arg31_1, buf66, buf68, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg31_1
        buf69 = reinterpret_tensor(buf65, (384, 2048), (2048, 1), 0); del buf65  # reuse
        # Topologically Sorted Source Nodes: [down_proj_2], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf68, arg32_1, buf69, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg32_1
        buf71 = reinterpret_tensor(buf55, (32, 12, 2048), (24576, 2048, 1), 0); del buf55  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_30, pow_7, variance_6, add_19, rsqrt_6, hidden_states_31, to_15, hidden_states_32], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf41, buf47, buf63, buf69, arg33_1, buf71, 384, 2048, grid=grid(384), stream=stream0)
        del arg33_1
        buf72 = reinterpret_tensor(buf54, (384, 2048), (2048, 1), 0); del buf54  # reuse
        # Topologically Sorted Source Nodes: [query_states_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf71, arg34_1, buf72, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg34_1
        buf73 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf71, arg35_1, buf73, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg35_1
        buf74 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_34, cat_8, mul_35, k_embed_3], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf73, buf4, buf74, 196608, grid=grid(196608), stream=stream0)
        buf75 = buf73; del buf73  # reuse
        # Topologically Sorted Source Nodes: [value_states_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf71, arg36_1, buf75, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg36_1
        buf76 = reinterpret_tensor(buf71, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf71  # reuse
        # Topologically Sorted Source Nodes: [mul_32, cat_7, mul_33, q_embed_3, query_states_11, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf72, buf4, buf76, 786432, grid=grid(786432), stream=stream0)
        buf77 = reinterpret_tensor(buf72, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf72  # reuse
        # Topologically Sorted Source Nodes: [mul_32, cat_7, mul_33, q_embed_3, query_states_11, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf74, buf77, 786432, grid=grid(786432), stream=stream0)
        buf78 = buf31; del buf31  # reuse
        # Topologically Sorted Source Nodes: [mul_32, cat_7, mul_33, q_embed_3, query_states_11, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf75, buf78, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_32, cat_7, mul_33, q_embed_3, query_states_11, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf80 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf76, buf77, buf78, reinterpret_tensor(buf79, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf76
        del buf77
        buf81 = buf80[0]
        del buf80
        buf85 = reinterpret_tensor(buf78, (384, 2048), (2048, 1), 0); del buf78  # reuse
        # Topologically Sorted Source Nodes: [attn_output_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf81, arg37_1, buf85, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg37_1
        buf86 = buf41; del buf41  # reuse
        buf88 = reinterpret_tensor(buf81, (32, 12, 2048), (24576, 2048, 1), 0); del buf81  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_35, hidden_states_36, pow_8, variance_7, add_23, rsqrt_7, hidden_states_37, to_17, hidden_states_38], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf86, buf47, buf63, buf69, buf85, arg38_1, buf88, 384, 2048, grid=grid(384), stream=stream0)
        del arg38_1
        buf89 = reinterpret_tensor(buf68, (384, 8192), (8192, 1), 0); del buf68  # reuse
        # Topologically Sorted Source Nodes: [linear_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf88, arg39_1, buf89, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg39_1
        buf91 = reinterpret_tensor(buf66, (32, 12, 8192), (98304, 8192, 1), 0); del buf66  # reuse
        # Topologically Sorted Source Nodes: [silu_3, linear_26, mul_38], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf88, arg40_1, buf89, buf91, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg40_1
        buf92 = reinterpret_tensor(buf88, (384, 2048), (2048, 1), 0); del buf88  # reuse
        # Topologically Sorted Source Nodes: [down_proj_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf91, arg41_1, buf92, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg41_1
        buf94 = reinterpret_tensor(buf85, (32, 12, 2048), (24576, 2048, 1), 0); del buf85  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_40, pow_9, variance_8, add_25, rsqrt_8, hidden_states_41, to_19, hidden_states_42], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf86, buf92, arg42_1, buf94, 384, 2048, grid=grid(384), stream=stream0)
        del arg42_1
        buf95 = buf69; del buf69  # reuse
        # Topologically Sorted Source Nodes: [query_states_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf94, arg43_1, buf95, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg43_1
        buf96 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf94, arg44_1, buf96, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg44_1
        buf97 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_43, cat_10, mul_44, k_embed_4], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf96, buf4, buf97, 196608, grid=grid(196608), stream=stream0)
        buf98 = buf96; del buf96  # reuse
        # Topologically Sorted Source Nodes: [value_states_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf94, arg45_1, buf98, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg45_1
        buf99 = reinterpret_tensor(buf94, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf94  # reuse
        # Topologically Sorted Source Nodes: [mul_41, cat_9, mul_42, q_embed_4, query_states_14, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf95, buf4, buf99, 786432, grid=grid(786432), stream=stream0)
        buf100 = reinterpret_tensor(buf95, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf95  # reuse
        # Topologically Sorted Source Nodes: [mul_41, cat_9, mul_42, q_embed_4, query_states_14, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf97, buf100, 786432, grid=grid(786432), stream=stream0)
        buf101 = reinterpret_tensor(buf63, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf63  # reuse
        # Topologically Sorted Source Nodes: [mul_41, cat_9, mul_42, q_embed_4, query_states_14, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf98, buf101, 786432, grid=grid(786432), stream=stream0)
        buf102 = buf79; del buf79  # reuse
        buf124 = buf57; del buf57  # reuse
        buf147 = buf34; del buf34  # reuse
        buf169 = buf12; del buf12  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output_16, attn_output_20, attn_output_24, attn_output_28], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf102, buf124, buf147, buf169, 6144, grid=grid(6144), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_41, cat_9, mul_42, q_embed_4, query_states_14, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf103 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf99, buf100, buf101, reinterpret_tensor(buf102, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf104 = buf103[0]
        del buf103
        buf108 = reinterpret_tensor(buf99, (384, 2048), (2048, 1), 0); del buf99  # reuse
        # Topologically Sorted Source Nodes: [attn_output_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf104, arg46_1, buf108, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg46_1
        buf110 = reinterpret_tensor(buf104, (32, 12, 2048), (24576, 2048, 1), 0); del buf104  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_46, pow_10, variance_9, add_29, rsqrt_9, hidden_states_47, to_21, hidden_states_48], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf86, buf92, buf108, arg47_1, buf110, 384, 2048, grid=grid(384), stream=stream0)
        del arg47_1
        buf111 = reinterpret_tensor(buf91, (384, 8192), (8192, 1), 0); del buf91  # reuse
        # Topologically Sorted Source Nodes: [linear_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf110, arg48_1, buf111, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg48_1
        buf113 = reinterpret_tensor(buf89, (32, 12, 8192), (98304, 8192, 1), 0); del buf89  # reuse
        # Topologically Sorted Source Nodes: [silu_4, linear_33, mul_47], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf110, arg49_1, buf111, buf113, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg49_1
        buf114 = reinterpret_tensor(buf110, (384, 2048), (2048, 1), 0); del buf110  # reuse
        # Topologically Sorted Source Nodes: [down_proj_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf113, arg50_1, buf114, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg50_1
        buf116 = reinterpret_tensor(buf101, (32, 12, 2048), (24576, 2048, 1), 0); del buf101  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_49, hidden_states_50, pow_11, variance_10, add_31, rsqrt_10, hidden_states_51, to_23, hidden_states_52], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf86, buf92, buf108, buf114, arg51_1, buf116, 384, 2048, grid=grid(384), stream=stream0)
        del arg51_1
        buf117 = reinterpret_tensor(buf100, (384, 2048), (2048, 1), 0); del buf100  # reuse
        # Topologically Sorted Source Nodes: [query_states_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf116, arg52_1, buf117, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg52_1
        buf118 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf116, arg53_1, buf118, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg53_1
        buf119 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_52, cat_12, mul_53, k_embed_5], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf118, buf4, buf119, 196608, grid=grid(196608), stream=stream0)
        buf120 = buf118; del buf118  # reuse
        # Topologically Sorted Source Nodes: [value_states_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf116, arg54_1, buf120, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg54_1
        buf121 = reinterpret_tensor(buf116, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf116  # reuse
        # Topologically Sorted Source Nodes: [mul_50, cat_11, mul_51, q_embed_5, query_states_17, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf117, buf4, buf121, 786432, grid=grid(786432), stream=stream0)
        buf122 = reinterpret_tensor(buf117, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf117  # reuse
        # Topologically Sorted Source Nodes: [mul_50, cat_11, mul_51, q_embed_5, query_states_17, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf119, buf122, 786432, grid=grid(786432), stream=stream0)
        buf123 = reinterpret_tensor(buf47, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf47  # reuse
        # Topologically Sorted Source Nodes: [mul_50, cat_11, mul_51, q_embed_5, query_states_17, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf120, buf123, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_50, cat_11, mul_51, q_embed_5, query_states_17, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf125 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf121, buf122, buf123, reinterpret_tensor(buf124, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf121
        del buf122
        buf126 = buf125[0]
        del buf125
        buf130 = reinterpret_tensor(buf123, (384, 2048), (2048, 1), 0); del buf123  # reuse
        # Topologically Sorted Source Nodes: [attn_output_23], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf126, arg55_1, buf130, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg55_1
        buf131 = reinterpret_tensor(buf108, (32, 12, 2048), (24576, 2048, 1), 0); del buf108  # reuse
        buf133 = reinterpret_tensor(buf126, (32, 12, 2048), (24576, 2048, 1), 0); del buf126  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_49, hidden_states_55, hidden_states_56, pow_12, variance_11, add_35, rsqrt_11, hidden_states_57, to_25, hidden_states_58], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.run(buf131, buf86, buf92, buf114, buf130, arg56_1, buf133, 384, 2048, grid=grid(384), stream=stream0)
        del arg56_1
        buf134 = reinterpret_tensor(buf113, (384, 8192), (8192, 1), 0); del buf113  # reuse
        # Topologically Sorted Source Nodes: [linear_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf133, arg57_1, buf134, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg57_1
        buf136 = reinterpret_tensor(buf111, (32, 12, 8192), (98304, 8192, 1), 0); del buf111  # reuse
        # Topologically Sorted Source Nodes: [silu_5, linear_40, mul_56], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf133, arg58_1, buf134, buf136, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg58_1
        buf137 = reinterpret_tensor(buf133, (384, 2048), (2048, 1), 0); del buf133  # reuse
        # Topologically Sorted Source Nodes: [down_proj_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf136, arg59_1, buf137, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg59_1
        buf139 = reinterpret_tensor(buf92, (32, 12, 2048), (24576, 2048, 1), 0); del buf92  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_60, pow_13, variance_12, add_37, rsqrt_12, hidden_states_61, to_27, hidden_states_62], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf131, buf137, arg60_1, buf139, 384, 2048, grid=grid(384), stream=stream0)
        del arg60_1
        buf140 = reinterpret_tensor(buf86, (384, 2048), (2048, 1), 0); del buf86  # reuse
        # Topologically Sorted Source Nodes: [query_states_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf139, arg61_1, buf140, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg61_1
        buf141 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf139, arg62_1, buf141, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg62_1
        buf142 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_61, cat_14, mul_62, k_embed_6], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf141, buf4, buf142, 196608, grid=grid(196608), stream=stream0)
        buf143 = buf141; del buf141  # reuse
        # Topologically Sorted Source Nodes: [value_states_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf139, arg63_1, buf143, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg63_1
        buf144 = reinterpret_tensor(buf139, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf139  # reuse
        # Topologically Sorted Source Nodes: [mul_59, cat_13, mul_60, q_embed_6, query_states_20, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf140, buf4, buf144, 786432, grid=grid(786432), stream=stream0)
        buf145 = reinterpret_tensor(buf140, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf140  # reuse
        # Topologically Sorted Source Nodes: [mul_59, cat_13, mul_60, q_embed_6, query_states_20, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf142, buf145, 786432, grid=grid(786432), stream=stream0)
        buf146 = reinterpret_tensor(buf130, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf130  # reuse
        # Topologically Sorted Source Nodes: [mul_59, cat_13, mul_60, q_embed_6, query_states_20, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf143, buf146, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_59, cat_13, mul_60, q_embed_6, query_states_20, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf148 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf144, buf145, buf146, reinterpret_tensor(buf147, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf149 = buf148[0]
        del buf148
        buf153 = reinterpret_tensor(buf146, (384, 2048), (2048, 1), 0); del buf146  # reuse
        # Topologically Sorted Source Nodes: [attn_output_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf149, arg64_1, buf153, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg64_1
        buf155 = reinterpret_tensor(buf149, (32, 12, 2048), (24576, 2048, 1), 0); del buf149  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_66, pow_14, variance_13, add_41, rsqrt_13, hidden_states_67, to_29, hidden_states_68], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf131, buf137, buf153, arg65_1, buf155, 384, 2048, grid=grid(384), stream=stream0)
        del arg65_1
        buf156 = reinterpret_tensor(buf136, (384, 8192), (8192, 1), 0); del buf136  # reuse
        # Topologically Sorted Source Nodes: [linear_46], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf155, arg66_1, buf156, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg66_1
        buf158 = reinterpret_tensor(buf134, (32, 12, 8192), (98304, 8192, 1), 0); del buf134  # reuse
        # Topologically Sorted Source Nodes: [silu_6, linear_47, mul_65], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf155, arg67_1, buf156, buf158, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg67_1
        buf159 = reinterpret_tensor(buf155, (384, 2048), (2048, 1), 0); del buf155  # reuse
        # Topologically Sorted Source Nodes: [down_proj_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf158, arg68_1, buf159, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg68_1
        buf161 = reinterpret_tensor(buf145, (32, 12, 2048), (24576, 2048, 1), 0); del buf145  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_69, hidden_states_70, pow_15, variance_14, add_43, rsqrt_14, hidden_states_71, to_31, hidden_states_72], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf131, buf137, buf153, buf159, arg69_1, buf161, 384, 2048, grid=grid(384), stream=stream0)
        del arg69_1
        buf162 = reinterpret_tensor(buf144, (384, 2048), (2048, 1), 0); del buf144  # reuse
        # Topologically Sorted Source Nodes: [query_states_21], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf161, arg70_1, buf162, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg70_1
        buf163 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf161, arg71_1, buf163, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg71_1
        buf164 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_70, cat_16, mul_71, k_embed_7], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf163, buf4, buf164, 196608, grid=grid(196608), stream=stream0)
        buf165 = buf163; del buf163  # reuse
        # Topologically Sorted Source Nodes: [value_states_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf161, arg72_1, buf165, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg72_1
        buf166 = reinterpret_tensor(buf161, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf161  # reuse
        # Topologically Sorted Source Nodes: [mul_68, cat_15, mul_69, q_embed_7, query_states_23, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf162, buf4, buf166, 786432, grid=grid(786432), stream=stream0)
        buf167 = reinterpret_tensor(buf162, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf162  # reuse
        # Topologically Sorted Source Nodes: [mul_68, cat_15, mul_69, q_embed_7, query_states_23, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf164, buf167, 786432, grid=grid(786432), stream=stream0)
        buf168 = reinterpret_tensor(buf114, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf114  # reuse
        # Topologically Sorted Source Nodes: [mul_68, cat_15, mul_69, q_embed_7, query_states_23, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf165, buf168, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_68, cat_15, mul_69, q_embed_7, query_states_23, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf170 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf166, buf167, buf168, reinterpret_tensor(buf169, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf166
        del buf167
        buf171 = buf170[0]
        del buf170
        buf175 = reinterpret_tensor(buf168, (384, 2048), (2048, 1), 0); del buf168  # reuse
        # Topologically Sorted Source Nodes: [attn_output_31], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf171, arg73_1, buf175, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg73_1
        buf176 = buf131; del buf131  # reuse
        buf178 = reinterpret_tensor(buf171, (32, 12, 2048), (24576, 2048, 1), 0); del buf171  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_69, hidden_states_75, hidden_states_76, pow_16, variance_15, add_47, rsqrt_15, hidden_states_77, to_33, hidden_states_78], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf176, buf137, buf153, buf159, buf175, arg74_1, buf178, 384, 2048, grid=grid(384), stream=stream0)
        del arg74_1
        buf179 = reinterpret_tensor(buf158, (384, 8192), (8192, 1), 0); del buf158  # reuse
        # Topologically Sorted Source Nodes: [linear_53], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf178, arg75_1, buf179, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg75_1
        buf181 = reinterpret_tensor(buf156, (32, 12, 8192), (98304, 8192, 1), 0); del buf156  # reuse
        # Topologically Sorted Source Nodes: [silu_7, linear_54, mul_74], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf178, arg76_1, buf179, buf181, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg76_1
        buf182 = reinterpret_tensor(buf178, (384, 2048), (2048, 1), 0); del buf178  # reuse
        # Topologically Sorted Source Nodes: [down_proj_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf181, arg77_1, buf182, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg77_1
        buf184 = reinterpret_tensor(buf175, (32, 12, 2048), (24576, 2048, 1), 0); del buf175  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_80, pow_17, variance_16, add_49, rsqrt_16, hidden_states_81, to_35, hidden_states_82], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf176, buf182, arg78_1, buf184, 384, 2048, grid=grid(384), stream=stream0)
        del arg78_1
        buf185 = buf159; del buf159  # reuse
        # Topologically Sorted Source Nodes: [query_states_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf184, arg79_1, buf185, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg79_1
        buf186 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf184, arg80_1, buf186, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg80_1
        buf187 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_79, cat_18, mul_80, k_embed_8], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf186, buf4, buf187, 196608, grid=grid(196608), stream=stream0)
        buf188 = buf186; del buf186  # reuse
        # Topologically Sorted Source Nodes: [value_states_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf184, arg81_1, buf188, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg81_1
        buf189 = reinterpret_tensor(buf184, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf184  # reuse
        # Topologically Sorted Source Nodes: [mul_77, cat_17, mul_78, q_embed_8, query_states_26, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf185, buf4, buf189, 786432, grid=grid(786432), stream=stream0)
        buf190 = reinterpret_tensor(buf185, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf185  # reuse
        # Topologically Sorted Source Nodes: [mul_77, cat_17, mul_78, q_embed_8, query_states_26, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf187, buf190, 786432, grid=grid(786432), stream=stream0)
        buf191 = reinterpret_tensor(buf153, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf153  # reuse
        # Topologically Sorted Source Nodes: [mul_77, cat_17, mul_78, q_embed_8, query_states_26, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf188, buf191, 786432, grid=grid(786432), stream=stream0)
        buf192 = buf169; del buf169  # reuse
        buf214 = buf147; del buf147  # reuse
        buf237 = buf124; del buf124  # reuse
        buf259 = buf102; del buf102  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output_32, attn_output_36, attn_output_40, attn_output_44], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf192, buf214, buf237, buf259, 6144, grid=grid(6144), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_77, cat_17, mul_78, q_embed_8, query_states_26, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf193 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf189, buf190, buf191, reinterpret_tensor(buf192, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf194 = buf193[0]
        del buf193
        buf198 = reinterpret_tensor(buf191, (384, 2048), (2048, 1), 0); del buf191  # reuse
        # Topologically Sorted Source Nodes: [attn_output_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf194, arg82_1, buf198, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg82_1
        buf200 = reinterpret_tensor(buf194, (32, 12, 2048), (24576, 2048, 1), 0); del buf194  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_86, pow_18, variance_17, add_53, rsqrt_17, hidden_states_87, to_37, hidden_states_88], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf176, buf182, buf198, arg83_1, buf200, 384, 2048, grid=grid(384), stream=stream0)
        del arg83_1
        buf201 = reinterpret_tensor(buf181, (384, 8192), (8192, 1), 0); del buf181  # reuse
        # Topologically Sorted Source Nodes: [linear_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf200, arg84_1, buf201, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg84_1
        buf203 = reinterpret_tensor(buf179, (32, 12, 8192), (98304, 8192, 1), 0); del buf179  # reuse
        # Topologically Sorted Source Nodes: [silu_8, linear_61, mul_83], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf200, arg85_1, buf201, buf203, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg85_1
        buf204 = reinterpret_tensor(buf200, (384, 2048), (2048, 1), 0); del buf200  # reuse
        # Topologically Sorted Source Nodes: [down_proj_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf203, arg86_1, buf204, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg86_1
        buf206 = reinterpret_tensor(buf190, (32, 12, 2048), (24576, 2048, 1), 0); del buf190  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_89, hidden_states_90, pow_19, variance_18, add_55, rsqrt_18, hidden_states_91, to_39, hidden_states_92], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf176, buf182, buf198, buf204, arg87_1, buf206, 384, 2048, grid=grid(384), stream=stream0)
        del arg87_1
        buf207 = reinterpret_tensor(buf189, (384, 2048), (2048, 1), 0); del buf189  # reuse
        # Topologically Sorted Source Nodes: [query_states_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf206, arg88_1, buf207, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg88_1
        buf208 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf206, arg89_1, buf208, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg89_1
        buf209 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_88, cat_20, mul_89, k_embed_9], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf208, buf4, buf209, 196608, grid=grid(196608), stream=stream0)
        buf210 = buf208; del buf208  # reuse
        # Topologically Sorted Source Nodes: [value_states_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf206, arg90_1, buf210, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg90_1
        buf211 = reinterpret_tensor(buf206, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf206  # reuse
        # Topologically Sorted Source Nodes: [mul_86, cat_19, mul_87, q_embed_9, query_states_29, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf207, buf4, buf211, 786432, grid=grid(786432), stream=stream0)
        buf212 = reinterpret_tensor(buf207, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf207  # reuse
        # Topologically Sorted Source Nodes: [mul_86, cat_19, mul_87, q_embed_9, query_states_29, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf209, buf212, 786432, grid=grid(786432), stream=stream0)
        buf213 = reinterpret_tensor(buf137, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf137  # reuse
        # Topologically Sorted Source Nodes: [mul_86, cat_19, mul_87, q_embed_9, query_states_29, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf210, buf213, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_86, cat_19, mul_87, q_embed_9, query_states_29, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf215 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf211, buf212, buf213, reinterpret_tensor(buf214, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf211
        del buf212
        buf216 = buf215[0]
        del buf215
        buf220 = reinterpret_tensor(buf213, (384, 2048), (2048, 1), 0); del buf213  # reuse
        # Topologically Sorted Source Nodes: [attn_output_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf216, arg91_1, buf220, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg91_1
        buf221 = buf176; del buf176  # reuse
        buf223 = reinterpret_tensor(buf216, (32, 12, 2048), (24576, 2048, 1), 0); del buf216  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_89, hidden_states_95, hidden_states_96, pow_20, variance_19, add_59, rsqrt_19, hidden_states_97, to_41, hidden_states_98], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf221, buf182, buf198, buf204, buf220, arg92_1, buf223, 384, 2048, grid=grid(384), stream=stream0)
        del arg92_1
        buf224 = reinterpret_tensor(buf203, (384, 8192), (8192, 1), 0); del buf203  # reuse
        # Topologically Sorted Source Nodes: [linear_67], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf223, arg93_1, buf224, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg93_1
        buf226 = reinterpret_tensor(buf201, (32, 12, 8192), (98304, 8192, 1), 0); del buf201  # reuse
        # Topologically Sorted Source Nodes: [silu_9, linear_68, mul_92], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf223, arg94_1, buf224, buf226, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg94_1
        buf227 = reinterpret_tensor(buf223, (384, 2048), (2048, 1), 0); del buf223  # reuse
        # Topologically Sorted Source Nodes: [down_proj_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf226, arg95_1, buf227, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg95_1
        buf229 = reinterpret_tensor(buf220, (32, 12, 2048), (24576, 2048, 1), 0); del buf220  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_100, pow_21, variance_20, add_61, rsqrt_20, hidden_states_101, to_43, hidden_states_102], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf221, buf227, arg96_1, buf229, 384, 2048, grid=grid(384), stream=stream0)
        del arg96_1
        buf230 = buf204; del buf204  # reuse
        # Topologically Sorted Source Nodes: [query_states_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf229, arg97_1, buf230, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg97_1
        buf231 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf229, arg98_1, buf231, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg98_1
        buf232 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_97, cat_22, mul_98, k_embed_10], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf231, buf4, buf232, 196608, grid=grid(196608), stream=stream0)
        buf233 = buf231; del buf231  # reuse
        # Topologically Sorted Source Nodes: [value_states_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf229, arg99_1, buf233, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg99_1
        buf234 = reinterpret_tensor(buf229, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf229  # reuse
        # Topologically Sorted Source Nodes: [mul_95, cat_21, mul_96, q_embed_10, query_states_32, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf230, buf4, buf234, 786432, grid=grid(786432), stream=stream0)
        buf235 = reinterpret_tensor(buf230, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf230  # reuse
        # Topologically Sorted Source Nodes: [mul_95, cat_21, mul_96, q_embed_10, query_states_32, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf232, buf235, 786432, grid=grid(786432), stream=stream0)
        buf236 = reinterpret_tensor(buf198, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf198  # reuse
        # Topologically Sorted Source Nodes: [mul_95, cat_21, mul_96, q_embed_10, query_states_32, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf233, buf236, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_95, cat_21, mul_96, q_embed_10, query_states_32, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf238 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf234, buf235, buf236, reinterpret_tensor(buf237, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf239 = buf238[0]
        del buf238
        buf243 = reinterpret_tensor(buf236, (384, 2048), (2048, 1), 0); del buf236  # reuse
        # Topologically Sorted Source Nodes: [attn_output_43], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf239, arg100_1, buf243, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg100_1
        buf245 = reinterpret_tensor(buf239, (32, 12, 2048), (24576, 2048, 1), 0); del buf239  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_106, pow_22, variance_21, add_65, rsqrt_21, hidden_states_107, to_45, hidden_states_108], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf221, buf227, buf243, arg101_1, buf245, 384, 2048, grid=grid(384), stream=stream0)
        del arg101_1
        buf246 = reinterpret_tensor(buf226, (384, 8192), (8192, 1), 0); del buf226  # reuse
        # Topologically Sorted Source Nodes: [linear_74], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf245, arg102_1, buf246, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg102_1
        buf248 = reinterpret_tensor(buf224, (32, 12, 8192), (98304, 8192, 1), 0); del buf224  # reuse
        # Topologically Sorted Source Nodes: [silu_10, linear_75, mul_101], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf245, arg103_1, buf246, buf248, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg103_1
        buf249 = reinterpret_tensor(buf245, (384, 2048), (2048, 1), 0); del buf245  # reuse
        # Topologically Sorted Source Nodes: [down_proj_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf248, arg104_1, buf249, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg104_1
        buf251 = reinterpret_tensor(buf235, (32, 12, 2048), (24576, 2048, 1), 0); del buf235  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_109, hidden_states_110, pow_23, variance_22, add_67, rsqrt_22, hidden_states_111, to_47, hidden_states_112], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf221, buf227, buf243, buf249, arg105_1, buf251, 384, 2048, grid=grid(384), stream=stream0)
        del arg105_1
        buf252 = reinterpret_tensor(buf234, (384, 2048), (2048, 1), 0); del buf234  # reuse
        # Topologically Sorted Source Nodes: [query_states_33], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf251, arg106_1, buf252, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg106_1
        buf253 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf251, arg107_1, buf253, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg107_1
        buf254 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_106, cat_24, mul_107, k_embed_11], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf253, buf4, buf254, 196608, grid=grid(196608), stream=stream0)
        buf255 = buf253; del buf253  # reuse
        # Topologically Sorted Source Nodes: [value_states_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf251, arg108_1, buf255, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg108_1
        buf256 = reinterpret_tensor(buf251, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf251  # reuse
        # Topologically Sorted Source Nodes: [mul_104, cat_23, mul_105, q_embed_11, query_states_35, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf252, buf4, buf256, 786432, grid=grid(786432), stream=stream0)
        buf257 = reinterpret_tensor(buf252, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf252  # reuse
        # Topologically Sorted Source Nodes: [mul_104, cat_23, mul_105, q_embed_11, query_states_35, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf254, buf257, 786432, grid=grid(786432), stream=stream0)
        buf258 = reinterpret_tensor(buf182, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf182  # reuse
        # Topologically Sorted Source Nodes: [mul_104, cat_23, mul_105, q_embed_11, query_states_35, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf255, buf258, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_104, cat_23, mul_105, q_embed_11, query_states_35, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf260 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf256, buf257, buf258, reinterpret_tensor(buf259, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf256
        del buf257
        buf261 = buf260[0]
        del buf260
        buf265 = reinterpret_tensor(buf258, (384, 2048), (2048, 1), 0); del buf258  # reuse
        # Topologically Sorted Source Nodes: [attn_output_47], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf261, arg109_1, buf265, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg109_1
        buf266 = buf221; del buf221  # reuse
        buf268 = reinterpret_tensor(buf261, (32, 12, 2048), (24576, 2048, 1), 0); del buf261  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_109, hidden_states_115, hidden_states_116, pow_24, variance_23, add_71, rsqrt_23, hidden_states_117, to_49, hidden_states_118], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf266, buf227, buf243, buf249, buf265, arg110_1, buf268, 384, 2048, grid=grid(384), stream=stream0)
        del arg110_1
        buf269 = reinterpret_tensor(buf248, (384, 8192), (8192, 1), 0); del buf248  # reuse
        # Topologically Sorted Source Nodes: [linear_81], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf268, arg111_1, buf269, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg111_1
        buf271 = reinterpret_tensor(buf246, (32, 12, 8192), (98304, 8192, 1), 0); del buf246  # reuse
        # Topologically Sorted Source Nodes: [silu_11, linear_82, mul_110], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf268, arg112_1, buf269, buf271, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg112_1
        buf272 = reinterpret_tensor(buf268, (384, 2048), (2048, 1), 0); del buf268  # reuse
        # Topologically Sorted Source Nodes: [down_proj_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf271, arg113_1, buf272, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg113_1
        buf274 = reinterpret_tensor(buf265, (32, 12, 2048), (24576, 2048, 1), 0); del buf265  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_120, pow_25, variance_24, add_73, rsqrt_24, hidden_states_121, to_51, hidden_states_122], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf266, buf272, arg114_1, buf274, 384, 2048, grid=grid(384), stream=stream0)
        del arg114_1
        buf275 = buf249; del buf249  # reuse
        # Topologically Sorted Source Nodes: [query_states_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf274, arg115_1, buf275, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg115_1
        buf276 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_48], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf274, arg116_1, buf276, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg116_1
        buf277 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_115, cat_26, mul_116, k_embed_12], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf276, buf4, buf277, 196608, grid=grid(196608), stream=stream0)
        buf278 = buf276; del buf276  # reuse
        # Topologically Sorted Source Nodes: [value_states_48], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf274, arg117_1, buf278, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg117_1
        buf279 = reinterpret_tensor(buf274, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf274  # reuse
        # Topologically Sorted Source Nodes: [mul_113, cat_25, mul_114, q_embed_12, query_states_38, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf275, buf4, buf279, 786432, grid=grid(786432), stream=stream0)
        buf280 = reinterpret_tensor(buf275, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf275  # reuse
        # Topologically Sorted Source Nodes: [mul_113, cat_25, mul_114, q_embed_12, query_states_38, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf277, buf280, 786432, grid=grid(786432), stream=stream0)
        buf281 = reinterpret_tensor(buf243, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf243  # reuse
        # Topologically Sorted Source Nodes: [mul_113, cat_25, mul_114, q_embed_12, query_states_38, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf278, buf281, 786432, grid=grid(786432), stream=stream0)
        buf282 = buf259; del buf259  # reuse
        buf304 = buf237; del buf237  # reuse
        buf327 = buf214; del buf214  # reuse
        buf349 = buf192; del buf192  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output_48, attn_output_52, attn_output_56, attn_output_60], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf282, buf304, buf327, buf349, 6144, grid=grid(6144), stream=stream0)
        del arg2_1
        del arg4_1
        del buf8
        # Topologically Sorted Source Nodes: [mul_113, cat_25, mul_114, q_embed_12, query_states_38, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf283 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf279, buf280, buf281, reinterpret_tensor(buf282, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf282
        buf284 = buf283[0]
        del buf283
        buf288 = reinterpret_tensor(buf281, (384, 2048), (2048, 1), 0); del buf281  # reuse
        # Topologically Sorted Source Nodes: [attn_output_51], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf284, arg118_1, buf288, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg118_1
        buf290 = reinterpret_tensor(buf284, (32, 12, 2048), (24576, 2048, 1), 0); del buf284  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_126, pow_26, variance_25, add_77, rsqrt_25, hidden_states_127, to_53, hidden_states_128], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf266, buf272, buf288, arg119_1, buf290, 384, 2048, grid=grid(384), stream=stream0)
        del arg119_1
        buf291 = reinterpret_tensor(buf271, (384, 8192), (8192, 1), 0); del buf271  # reuse
        # Topologically Sorted Source Nodes: [linear_88], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf290, arg120_1, buf291, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg120_1
        buf293 = reinterpret_tensor(buf269, (32, 12, 8192), (98304, 8192, 1), 0); del buf269  # reuse
        # Topologically Sorted Source Nodes: [silu_12, linear_89, mul_119], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf290, arg121_1, buf291, buf293, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg121_1
        buf294 = reinterpret_tensor(buf290, (384, 2048), (2048, 1), 0); del buf290  # reuse
        # Topologically Sorted Source Nodes: [down_proj_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf293, arg122_1, buf294, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg122_1
        buf296 = reinterpret_tensor(buf280, (32, 12, 2048), (24576, 2048, 1), 0); del buf280  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_129, hidden_states_130, pow_27, variance_26, add_79, rsqrt_26, hidden_states_131, to_55, hidden_states_132], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf266, buf272, buf288, buf294, arg123_1, buf296, 384, 2048, grid=grid(384), stream=stream0)
        del arg123_1
        buf297 = reinterpret_tensor(buf279, (384, 2048), (2048, 1), 0); del buf279  # reuse
        # Topologically Sorted Source Nodes: [query_states_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf296, arg124_1, buf297, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg124_1
        buf298 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_52], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf296, arg125_1, buf298, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg125_1
        buf299 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_124, cat_28, mul_125, k_embed_13], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf298, buf4, buf299, 196608, grid=grid(196608), stream=stream0)
        buf300 = buf298; del buf298  # reuse
        # Topologically Sorted Source Nodes: [value_states_52], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf296, arg126_1, buf300, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg126_1
        buf301 = reinterpret_tensor(buf296, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf296  # reuse
        # Topologically Sorted Source Nodes: [mul_122, cat_27, mul_123, q_embed_13, query_states_41, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf297, buf4, buf301, 786432, grid=grid(786432), stream=stream0)
        buf302 = reinterpret_tensor(buf297, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf297  # reuse
        # Topologically Sorted Source Nodes: [mul_122, cat_27, mul_123, q_embed_13, query_states_41, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf299, buf302, 786432, grid=grid(786432), stream=stream0)
        buf303 = reinterpret_tensor(buf227, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf227  # reuse
        # Topologically Sorted Source Nodes: [mul_122, cat_27, mul_123, q_embed_13, query_states_41, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf300, buf303, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_122, cat_27, mul_123, q_embed_13, query_states_41, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf305 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf301, buf302, buf303, reinterpret_tensor(buf304, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf301
        del buf302
        del buf304
        buf306 = buf305[0]
        del buf305
        buf310 = reinterpret_tensor(buf303, (384, 2048), (2048, 1), 0); del buf303  # reuse
        # Topologically Sorted Source Nodes: [attn_output_55], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf306, arg127_1, buf310, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg127_1
        buf311 = buf266; del buf266  # reuse
        buf313 = reinterpret_tensor(buf306, (32, 12, 2048), (24576, 2048, 1), 0); del buf306  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_129, hidden_states_135, hidden_states_136, pow_28, variance_27, add_83, rsqrt_27, hidden_states_137, to_57, hidden_states_138], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf311, buf272, buf288, buf294, buf310, arg128_1, buf313, 384, 2048, grid=grid(384), stream=stream0)
        del arg128_1
        buf314 = reinterpret_tensor(buf293, (384, 8192), (8192, 1), 0); del buf293  # reuse
        # Topologically Sorted Source Nodes: [linear_95], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf313, arg129_1, buf314, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg129_1
        buf316 = reinterpret_tensor(buf291, (32, 12, 8192), (98304, 8192, 1), 0); del buf291  # reuse
        # Topologically Sorted Source Nodes: [silu_13, linear_96, mul_128], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf313, arg130_1, buf314, buf316, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg130_1
        buf317 = reinterpret_tensor(buf313, (384, 2048), (2048, 1), 0); del buf313  # reuse
        # Topologically Sorted Source Nodes: [down_proj_13], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf316, arg131_1, buf317, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg131_1
        buf319 = reinterpret_tensor(buf310, (32, 12, 2048), (24576, 2048, 1), 0); del buf310  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_140, pow_29, variance_28, add_85, rsqrt_28, hidden_states_141, to_59, hidden_states_142], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf311, buf317, arg132_1, buf319, 384, 2048, grid=grid(384), stream=stream0)
        del arg132_1
        buf320 = buf294; del buf294  # reuse
        # Topologically Sorted Source Nodes: [query_states_42], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf319, arg133_1, buf320, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg133_1
        buf321 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_56], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf319, arg134_1, buf321, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg134_1
        buf322 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_133, cat_30, mul_134, k_embed_14], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf321, buf4, buf322, 196608, grid=grid(196608), stream=stream0)
        buf323 = buf321; del buf321  # reuse
        # Topologically Sorted Source Nodes: [value_states_56], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf319, arg135_1, buf323, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg135_1
        buf324 = reinterpret_tensor(buf319, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf319  # reuse
        # Topologically Sorted Source Nodes: [mul_131, cat_29, mul_132, q_embed_14, query_states_44, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf320, buf4, buf324, 786432, grid=grid(786432), stream=stream0)
        buf325 = reinterpret_tensor(buf320, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf320  # reuse
        # Topologically Sorted Source Nodes: [mul_131, cat_29, mul_132, q_embed_14, query_states_44, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf322, buf325, 786432, grid=grid(786432), stream=stream0)
        buf326 = reinterpret_tensor(buf288, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf288  # reuse
        # Topologically Sorted Source Nodes: [mul_131, cat_29, mul_132, q_embed_14, query_states_44, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf323, buf326, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_131, cat_29, mul_132, q_embed_14, query_states_44, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf328 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf324, buf325, buf326, reinterpret_tensor(buf327, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf327
        buf329 = buf328[0]
        del buf328
        buf333 = reinterpret_tensor(buf326, (384, 2048), (2048, 1), 0); del buf326  # reuse
        # Topologically Sorted Source Nodes: [attn_output_59], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf329, arg136_1, buf333, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg136_1
        buf335 = reinterpret_tensor(buf329, (32, 12, 2048), (24576, 2048, 1), 0); del buf329  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_146, pow_30, variance_29, add_89, rsqrt_29, hidden_states_147, to_61, hidden_states_148], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf311, buf317, buf333, arg137_1, buf335, 384, 2048, grid=grid(384), stream=stream0)
        del arg137_1
        buf336 = reinterpret_tensor(buf316, (384, 8192), (8192, 1), 0); del buf316  # reuse
        # Topologically Sorted Source Nodes: [linear_102], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf335, arg138_1, buf336, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg138_1
        buf338 = reinterpret_tensor(buf314, (32, 12, 8192), (98304, 8192, 1), 0); del buf314  # reuse
        # Topologically Sorted Source Nodes: [silu_14, linear_103, mul_137], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf335, arg139_1, buf336, buf338, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg139_1
        buf339 = reinterpret_tensor(buf335, (384, 2048), (2048, 1), 0); del buf335  # reuse
        # Topologically Sorted Source Nodes: [down_proj_14], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf338, arg140_1, buf339, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg140_1
        buf341 = reinterpret_tensor(buf325, (32, 12, 2048), (24576, 2048, 1), 0); del buf325  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_149, hidden_states_150, pow_31, variance_30, add_91, rsqrt_30, hidden_states_151, to_63, hidden_states_152], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf311, buf317, buf333, buf339, arg141_1, buf341, 384, 2048, grid=grid(384), stream=stream0)
        del arg141_1
        buf342 = reinterpret_tensor(buf324, (384, 2048), (2048, 1), 0); del buf324  # reuse
        # Topologically Sorted Source Nodes: [query_states_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf341, arg142_1, buf342, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg142_1
        buf343 = empty_strided_cuda((384, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf341, arg143_1, buf343, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg143_1
        buf344 = empty_strided_cuda((32, 8, 12, 64), (6144, 64, 512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_142, cat_32, mul_143, k_embed_15], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf343, buf4, buf344, 196608, grid=grid(196608), stream=stream0)
        buf345 = buf343; del buf343  # reuse
        # Topologically Sorted Source Nodes: [value_states_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf341, arg144_1, buf345, grid=torch._inductor.kernel.mm_common.mm_grid(384, 512, meta2), stream=stream0)
        del arg144_1
        buf346 = reinterpret_tensor(buf341, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf341  # reuse
        # Topologically Sorted Source Nodes: [mul_140, cat_31, mul_141, q_embed_15, query_states_47, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf342, buf4, buf346, 786432, grid=grid(786432), stream=stream0)
        del buf4
        buf347 = reinterpret_tensor(buf342, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf342  # reuse
        # Topologically Sorted Source Nodes: [mul_140, cat_31, mul_141, q_embed_15, query_states_47, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf344, buf347, 786432, grid=grid(786432), stream=stream0)
        buf348 = reinterpret_tensor(buf272, (32, 32, 12, 64), (24576, 768, 64, 1), 0); del buf272  # reuse
        # Topologically Sorted Source Nodes: [mul_140, cat_31, mul_141, q_embed_15, query_states_47, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf345, buf348, 786432, grid=grid(786432), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_140, cat_31, mul_141, q_embed_15, query_states_47, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf350 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf346, buf347, buf348, reinterpret_tensor(buf349, (32, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf346
        del buf347
        del buf349
        buf351 = buf350[0]
        del buf350
        buf355 = reinterpret_tensor(buf348, (384, 2048), (2048, 1), 0); del buf348  # reuse
        # Topologically Sorted Source Nodes: [attn_output_63], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf351, arg145_1, buf355, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg145_1
        buf356 = buf311; del buf311  # reuse
        buf358 = reinterpret_tensor(buf351, (32, 12, 2048), (24576, 2048, 1), 0); del buf351  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_149, hidden_states_155, hidden_states_156, pow_32, variance_31, add_95, rsqrt_31, hidden_states_157, to_65, hidden_states_158], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf356, buf317, buf333, buf339, buf355, arg146_1, buf358, 384, 2048, grid=grid(384), stream=stream0)
        del arg146_1
        del buf317
        del buf333
        del buf339
        buf359 = reinterpret_tensor(buf338, (384, 8192), (8192, 1), 0); del buf338  # reuse
        # Topologically Sorted Source Nodes: [linear_109], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf358, arg147_1, buf359, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg147_1
        buf361 = reinterpret_tensor(buf336, (32, 12, 8192), (98304, 8192, 1), 0); del buf336  # reuse
        # Topologically Sorted Source Nodes: [silu_15, linear_110, mul_146], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf358, arg148_1, buf359, buf361, grid=torch._inductor.kernel.mm_common.mm_grid(384, 8192, meta3), stream=stream0)
        del arg148_1
        del buf359
        buf362 = reinterpret_tensor(buf358, (384, 2048), (2048, 1), 0); del buf358  # reuse
        # Topologically Sorted Source Nodes: [down_proj_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf361, arg149_1, buf362, grid=torch._inductor.kernel.mm_common.mm_grid(384, 2048, meta0), stream=stream0)
        del arg149_1
        del buf361
        buf364 = reinterpret_tensor(buf355, (32, 12, 2048), (24576, 2048, 1), 0); del buf355  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_160, pow_33, variance_32, add_97, rsqrt_32, hidden_states_161, to_67, hidden_states_162], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf356, buf362, arg150_1, buf364, 384, 2048, grid=grid(384), stream=stream0)
        del arg150_1
        del buf356
        del buf362
        buf366 = empty_strided_cuda((32, 1, 128256), (128256, 128256, 1), torch.float32)
        # Topologically Sorted Source Nodes: [linear_112, logits], Original ATen: [aten.mm, aten._to_copy]
        triton_tem_fused__to_copy_mm_23.run(buf364, arg1_1, buf366, grid=torch._inductor.kernel.mm_common.mm_grid(32, 128256, meta4), stream=stream0)
        del arg1_1
    return (buf366, buf364, buf6, buf29, buf52, buf74, buf97, buf119, buf142, buf164, buf187, buf209, buf232, buf254, buf277, buf299, buf322, buf344, reinterpret_tensor(buf7, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf30, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf53, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf75, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf98, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf120, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf143, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf165, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf188, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf210, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf233, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf255, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf278, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf300, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf323, (32, 8, 12, 64), (6144, 64, 512, 1), 0), reinterpret_tensor(buf345, (32, 8, 12, 64), (6144, 64, 512, 1), 0), )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((32, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg2_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((32, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg4_1 = rand_strided((32, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg5_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg7_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg8_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg9_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg10_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg11_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg12_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg13_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg14_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg15_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg16_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg17_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg18_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg19_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg20_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg21_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg22_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg23_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg24_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg25_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg26_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg27_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg28_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg29_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg30_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg31_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg32_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg33_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg34_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg35_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg36_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg37_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg38_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg39_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg40_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg41_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg42_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg43_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg44_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg45_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg46_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg47_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg48_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg49_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg50_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg51_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg52_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg53_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg54_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg55_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg56_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg57_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg58_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg59_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg60_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg61_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg62_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg63_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg64_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg65_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg66_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg67_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg68_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg69_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg70_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg71_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg72_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg73_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg74_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg75_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg76_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg77_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg78_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg79_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg80_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg81_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg82_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg83_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg84_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg85_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg86_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg87_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg88_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg89_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg90_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg91_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg92_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg93_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg94_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg95_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg96_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg97_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg98_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg99_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg100_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg101_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg102_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg103_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg104_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg105_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg106_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg107_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg108_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg109_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg110_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg111_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg112_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg113_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg114_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg115_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg116_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg117_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg118_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg119_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg120_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg121_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg122_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg123_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg124_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg125_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg126_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg127_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg128_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg129_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg130_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg131_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg132_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg133_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg134_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg135_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg136_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg137_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg138_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg139_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg140_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg141_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg142_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg143_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg144_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg145_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg146_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg147_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg148_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg149_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg150_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1])
    return print_performance(fn, times=1, repeat=1)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
    print(f"max memory: {torch.cuda.max_memory_allocated(device=None)}")
