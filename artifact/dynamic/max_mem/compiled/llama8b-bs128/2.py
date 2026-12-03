# AOT ID: ['2_inference']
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


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/ay/caydxh42thwbqirzh7osa4kfjfwkixxc3bcigmbfy6qxjeoorfiu.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states, pow_1, variance, add_2, rsqrt, hidden_states_1, to_3, hidden_states_2], Original ATen: [aten.embedding, aten._to_copy, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_2 => add_132
#   hidden_states => convert_element_type_3
#   hidden_states_1 => mul_117
#   hidden_states_2 => mul_118
#   inputs_embeds => embedding
#   pow_1 => pow_1
#   rsqrt => rsqrt
#   to_3 => convert_element_type_4
#   variance => mean
# Graph fragment:
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1, 128004), kwargs = {})
#   %convert_element_type_3 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%embedding, torch.float32), kwargs = {})
#   %pow_1 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_3, 2), kwargs = {})
#   %mean : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_1, [-1], True), kwargs = {})
#   %add_132 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean, 1e-05), kwargs = {})
#   %rsqrt : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_132,), kwargs = {})
#   %mul_117 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_3, %rsqrt), kwargs = {})
#   %convert_element_type_4 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_117, torch.bfloat16), kwargs = {})
#   %mul_118 : [num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg8_1, %convert_element_type_4), kwargs = {})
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
    size_hints=[128, 4096],
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.002106368}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 128
    rnumel = 4096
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
        tmp6 = tl.load(in_ptr1 + (r1 + (4096*tmp4)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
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
        tmp18 = tl.load(in_ptr1 + (r1 + (4096*tmp16)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp19 = tmp18.to(tl.float32)
        tmp20 = 4096.0
        tmp21 = tmp10 / tmp20
        tmp22 = 1e-05
        tmp23 = tmp21 + tmp22
        tmp24 = libdevice.rsqrt(tmp23)
        tmp25 = tmp19 * tmp24
        tmp26 = tmp25.to(tl.float32)
        tmp27 = tmp12 * tmp26
        tl.store(out_ptr1 + (r1 + (4096*x0)), tmp27, rmask & xmask)


def get_args():
    arg_0 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.run(*args, 128, 4096, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.benchmark_all_configs(*args, 128, 4096, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.002106368
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/cx/ccx4tpzp4j5dvafrkxtlepzb5qqlfgr3tzujgswyvcqcvvnywdd7.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_1', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.035651584},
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

    M = 128
    N = 4096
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
    xindex = idx_n + (4096*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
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
    num_gb = 0.035651584
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta0 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 128}


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/mw/cmwx3syl4arhvvrhuybez4bkupxfz34zhell6ycowlhafl5veida.py
# Topologically Sorted Source Nodes: [position_ids_expanded], Original ATen: [aten._to_copy]
# Source node to ATen node mapping:
#   position_ids_expanded => convert_element_type
# Graph fragment:
#   %convert_element_type : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_8, torch.float32), kwargs = {})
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
    size_hints=[128], 
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*fp32', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_2', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 1.536e-06},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


def get_args():
    arg_0 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128, 1, 1), (1, 128, 128), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_2.run(*args, 128, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__to_copy_2.benchmark_all_configs(*args, 128, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 1.536e-06
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/4h/c4hbgszgp2xnfunbuwi3idmd4hmxr5psufjd2v7ohqc7rzj6k7cu.py
# Topologically Sorted Source Nodes: [position_ids_expanded, matmul], Original ATen: [aten._to_copy, aten.bmm]
# Source node to ATen node mapping:
#   matmul => bmm
#   position_ids_expanded => convert_element_type
# Graph fragment:
#   %convert_element_type : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_8, torch.float32), kwargs = {})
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
    inductor_meta={'kernel_name': 'triton_tem_fused__to_copy_bmm_3', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 6.6048e-05},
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

    M = 64
    N = 1
    K = 1

    stride_aq = 0
    stride_am = 1
    stride_ak = 0

    stride_bq = 1
    stride_bk = 128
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
    xindex = idx_m + idx_n + (64*idx_q)
    tl.store(out_ptr0 + (tl.broadcast_to(idx_m + (64*idx_q), acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((128, 1, 1), (1, 128, 128), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((128, 64, 1), (64, 1, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__to_copy_bmm_3.run(*args, grid=(2, 128, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__to_copy_bmm_3.benchmark_all_configs(*args, grid=(2, 128, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 6.6048e-05
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta1 = {'GROUP_M': 8, 'EVEN_K': False, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 16, 'BLOCK_K': 16}


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/d5/cd5hkzeijdlgm2owza25dcuofvwap7rnxmqys5vdg3m4udqb4d43.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_4', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.009699328},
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

    M = 128
    N = 1024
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
    xindex = idx_n + (1024*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 1024), (1024, 1), device='cuda:0', dtype=torch.bfloat16)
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
    num_gb = 0.009699328
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta2 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 64, 'BLOCK_N': 32, 'BLOCK_K': 128}


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/bv/cbvbsbiq6dxlsp23kfrxy5j2drfk2vy4yiccsnbrdlj2sryaceah.py
# Topologically Sorted Source Nodes: [key_states_2], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   key_states_2 => cat_2
# Graph fragment:
#   %cat_2 : [num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%arg5_1, %add_134], -2), kwargs = {})
triton_poi_fused_cat_5 = async_compile.triton('triton_poi_fused_cat_5', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*fp32', 3: '*bf16', 4: 'i32', 5: 'i32', 6: 'i32', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_5', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.0073728},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_5(in_ptr0, in_ptr1, in_ptr2, out_ptr0, ks0, ks1, ks2, ks3, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x1 = (xindex // 128) % ks0
    x0 = xindex % 128
    x4 = (xindex // ks2)
    x3 = (xindex // ks3)
    x5 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = ks1
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + (128*x1) + (128*ks1*x4)), tmp4, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp6 = tmp0 >= tmp3
    tmp7 = ks0
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (x0 + (128*x4)), tmp6, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp10 = tl.load(in_ptr2 + ((64*x3) + (x0 % 64)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp11 = tl_math.cos(tmp10)
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp13.to(tl.float32)
    tmp15 = tmp9 * tmp14
    tmp16 = x0
    tmp17 = tmp16 >= tmp1
    tmp18 = tl.full([1], 64, tl.int64)
    tmp19 = tmp16 < tmp18
    tmp20 = tmp19 & tmp6
    tmp21 = tl.load(in_ptr1 + (64 + (128*x4) + x0), tmp20, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp22 = -tmp21
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp20, tmp22, tmp23)
    tmp25 = tmp16 >= tmp18
    tmp26 = tl.full([1], 128, tl.int64)
    tmp27 = tmp16 < tmp26
    tmp28 = tmp25 & tmp6
    tmp29 = tl.load(in_ptr1 + ((128*x4) + ((-64) + x0)), tmp28, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp30 = tl.where(tmp19, tmp24, tmp29)
    tmp31 = tl_math.sin(tmp10)
    tmp32 = tmp31 * tmp12
    tmp33 = tmp32.to(tl.float32)
    tmp34 = tmp30 * tmp33
    tmp35 = tmp15 + tmp34
    tmp36 = tl.full(tmp35.shape, 0.0, tmp35.dtype)
    tmp37 = tl.where(tmp6, tmp35, tmp36)
    tmp38 = tl.where(tmp4, tmp5, tmp37)
    tl.store(out_ptr0 + (x5), tmp38, None)


def get_args():
    arg_0 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 1024), (1024, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 64, 1), (64, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((128, 8, 14, 128), (14336, 1792, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = 14
    arg_5 = 13
    arg_6 = 1792
    arg_7 = 14336
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_5.run(*args, 1835008, grid=grid(1835008), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_cat_5.benchmark_all_configs(*args, 1835008, grid=grid(1835008))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.0073728
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/yy/cyy5f5foa63k7mr32vbewt2d2mtotwx5hzndxgh6nkdek7z5v2wh.py
# Topologically Sorted Source Nodes: [value_states_2], Original ATen: [aten.cat]
# Source node to ATen node mapping:
#   value_states_2 => cat_3
# Graph fragment:
#   %cat_3 : [num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%arg14_1, %permute_6], -2), kwargs = {})
triton_poi_fused_cat_6 = async_compile.triton('triton_poi_fused_cat_6', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: 'i32', 4: 'i32', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_6', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.007340032},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_6(in_ptr0, in_ptr1, out_ptr0, ks0, ks1, ks2, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x1 = (xindex // 128) % ks0
    x0 = xindex % 128
    x2 = (xindex // ks2)
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = ks1
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + (128*x1) + (128*ks1*x2)), tmp4, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp6 = tmp0 >= tmp3
    tmp7 = ks0
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (x0 + (128*x2)), tmp6, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tl.store(out_ptr0 + (x3), tmp10, None)


def get_args():
    arg_0 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 1024), (1024, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 8, 14, 128), (14336, 1792, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = 14
    arg_4 = 13
    arg_5 = 1792
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_6.run(*args, 1835008, grid=grid(1835008), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_cat_6.benchmark_all_configs(*args, 1835008, grid=grid(1835008))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.007340032
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/bh/cbhelhf6jdexsbvzbdwziz6bjdgadxgvtjggu745qnoeq3vhluah.py
# Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, eq_1, all_1], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all]
# Source node to ATen node mapping:
#   all_1 => any_1, logical_not
#   causal_mask_3 => clone
#   eq_1 => eq_44
#   masked_fill => full_default_1, where
#   padding_mask => add_61
#   padding_mask_1 => eq_24
# Graph fragment:
#   %clone : [num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%expand_1,), kwargs = {})
#   %add_61 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%clone, %unsqueeze_5), kwargs = {})
#   %eq_24 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%add_61, 0), kwargs = {})
#   %full_default_1 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.3895313892515355e+38), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : [num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%eq_24, %full_default_1, %clone), kwargs = {})
#   %eq_44 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%where, -3.3895313892515355e+38), kwargs = {})
#   %logical_not : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%eq_44,), kwargs = {})
#   %any_1 : [num_users=1] = call_function[target=torch.ops.aten.any.dim](args = (%logical_not, -1, True), kwargs = {})
triton_red_fused_add_all_clone_eq_masked_fill_7 = async_compile.triton('triton_red_fused_add_all_clone_eq_masked_fill_7', '''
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
    size_hints=[128, 16],
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*i64', 2: '*i1', 3: 'i32', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 4), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_all_clone_eq_masked_fill_7', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 1.4472e-05}
)
@triton.jit
def triton_red_fused_add_all_clone_eq_masked_fill_7(in_ptr0, in_ptr1, out_ptr0, ks0, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    rbase = tl.arange(0, RBLOCK)[None, :]
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, RBLOCK])
    x0 = xindex
    _tmp18 = tl.full([XBLOCK, RBLOCK], 0, tl.int1)
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp7 = tl.load(in_ptr1 + (r1 + x0 + (ks0*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = r1
        tmp3 = tmp2 > tmp1
        tmp4 = tmp3.to(tl.float32)
        tmp5 = -3.3895313892515355e+38
        tmp6 = tmp5 * tmp4
        tmp8 = tmp7.to(tl.float32)
        tmp9 = tmp6 + tmp8
        tmp10 = 0.0
        tmp11 = tmp9 == tmp10
        tmp12 = tl.where(tmp11, tmp5, tmp6)
        tmp13 = tmp12 == tmp5
        tmp14 = tmp13 == 0
        tmp15 = tmp14.to(tl.int64)
        tmp16 = (tmp15 != 0)
        tmp17 = tl.broadcast_to(tmp16, [XBLOCK, RBLOCK])
        tmp19 = _tmp18 | tmp17
        _tmp18 = tl.where(rmask & xmask, tmp19, _tmp18)
    tmp18 = triton_helpers.any(_tmp18.to(tl.int8), 1)[:, None].to(tl.int1)
    tl.store(out_ptr0 + (x0), tmp18, xmask)


def get_args():
    arg_0 = rand_strided((1,), (1,), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128, 14), (14, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((128, 1, 1, 1), (1, 128, 128, 128), device='cuda:0', dtype=torch.bool)
    arg_3 = 13
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_all_clone_eq_masked_fill_7.run(*args, 128, 14, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_all_clone_eq_masked_fill_7.benchmark_all_configs(*args, 128, 14, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 1.4472e-05
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/pz/cpz2n4qwhqrhynl3xckzia3gfbbebsyvh64n6dyvzqckooq5qqbx.py
# Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attn_output => _scaled_dot_product_efficient_attention
#   cat_1 => cat
#   mul_5 => mul_119
#   mul_6 => mul_120
#   q_embed => add_133
# Graph fragment:
#   %mul_119 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_4, %unsqueeze_10), kwargs = {})
#   %cat : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg, %slice_24], -1), kwargs = {})
#   %mul_120 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat, %unsqueeze_11), kwargs = {})
#   %add_133 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_119, %mul_120), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%add_133, %view_14, %view_15, %expand_8, False), kwargs = {})
triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8', '''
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
    size_hints=[524288], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*fp32', 2: '*bf16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00212992},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x0 = xindex % 128
    x2 = (xindex // 4096)
    x4 = (xindex // 128)
    tmp0 = tl.load(in_ptr0 + (x3), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + ((64*x2) + (x0 % 64)), None, eviction_policy='evict_last')
    tmp2 = tl_math.cos(tmp1)
    tmp3 = 1.0
    tmp4 = tmp2 * tmp3
    tmp5 = tmp4.to(tl.float32)
    tmp6 = tmp0 * tmp5
    tmp7 = x0
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = tl.full([1], 64, tl.int64)
    tmp11 = tmp7 < tmp10
    tmp12 = tl.load(in_ptr0 + (64 + (128*x4) + x0), tmp11, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp13 = -tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp11, tmp13, tmp14)
    tmp16 = tmp7 >= tmp10
    tmp17 = tl.full([1], 128, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tl.load(in_ptr0 + ((128*x4) + ((-64) + x0)), tmp16, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp20 = tl.where(tmp11, tmp15, tmp19)
    tmp21 = tl_math.sin(tmp1)
    tmp22 = tmp21 * tmp3
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tmp20 * tmp23
    tmp25 = tmp6 + tmp24
    tl.store(out_ptr0 + (x3), tmp25, None)


def get_args():
    arg_0 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 64, 1), (64, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((128, 32, 1, 128), (4096, 128, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(*args, 524288, grid=grid(524288), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.benchmark_all_configs(*args, 524288, grid=grid(524288))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00212992
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/3f/c3fmxojkozorpwxtau2q5jwlfk5adut74wojvl7nbysv4rvwoqj3.py
# Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   attn_output => _scaled_dot_product_efficient_attention
#   cat_1 => cat
#   mul_5 => mul_119
#   mul_6 => mul_120
#   q_embed => add_133
# Graph fragment:
#   %mul_119 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_4, %unsqueeze_10), kwargs = {})
#   %cat : [num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%neg, %slice_24], -1), kwargs = {})
#   %mul_120 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat, %unsqueeze_11), kwargs = {})
#   %add_133 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_119, %mul_120), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%add_133, %view_14, %view_15, %expand_8, False), kwargs = {})
triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9', '''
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
    size_hints=[8388608], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: 'i32', 3: 'i32', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.01835008},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9(in_ptr0, out_ptr0, ks0, ks1, ks2, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex % ks0
    x1 = (xindex // ks0) % 32
    x2 = (xindex // ks1)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + (128*(x1 // 4)) + (1024*x2) + (128*ks2*(x1 // 4)) + (1024*ks2*x2)), None, eviction_policy='evict_last').to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp0, None)


def get_args():
    arg_0 = rand_strided((128, 8, 14, 128), (14336, 1792, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 32, 14, 128), (57344, 1792, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = 1792
    arg_3 = 57344
    arg_4 = 13
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(*args, 7340032, grid=grid(7340032), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.benchmark_all_configs(*args, 7340032, grid=grid(7340032))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.01835008
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/6p/c6pab7xhf72opfnvrmlxrriwhmudvijusdjvglffqpzdn7r44dt3.py
# Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output, attn_output_4, attn_output_8, attn_output_12], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
# Source node to ATen node mapping:
#   all_1 => logical_not_1
#   attn_output => constant_pad_nd
#   attn_output_12 => constant_pad_nd_3
#   attn_output_4 => constant_pad_nd_1
#   attn_output_8 => constant_pad_nd_2
#   causal_mask_3 => clone
#   causal_mask_4 => mul_110
#   invert => bitwise_not
#   masked_fill => full_default_1, where
#   padding_mask => add_61
#   padding_mask_1 => eq_24
# Graph fragment:
#   %clone : [num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%expand_1,), kwargs = {})
#   %add_61 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%clone, %unsqueeze_5), kwargs = {})
#   %eq_24 : [num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%add_61, 0), kwargs = {})
#   %full_default_1 : [num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -3.3895313892515355e+38), kwargs = {dtype: torch.bfloat16, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : [num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%eq_24, %full_default_1, %clone), kwargs = {})
#   %logical_not_1 : [num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_1,), kwargs = {})
#   %bitwise_not : [num_users=1] = call_function[target=torch.ops.aten.bitwise_not.default](args = (%logical_not_1,), kwargs = {})
#   %mul_110 : [num_users=32] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where, %bitwise_not), kwargs = {})
#   %constant_pad_nd : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_110, [0, %sub_56], 0.0), kwargs = {})
#   %constant_pad_nd_1 : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_110, [0, %sub_56], 0.0), kwargs = {})
#   %constant_pad_nd_2 : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_110, [0, %sub_56], 0.0), kwargs = {})
#   %constant_pad_nd_3 : [num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%mul_110, [0, %sub_56], 0.0), kwargs = {})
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
    size_hints=[2048], 
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*i64', 2: '*i1', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32', 9: 'i32', 10: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 10), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 3, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 3.0856e-05},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, out_ptr3, ks0, ks1, ks2, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex % ks0
    x1 = (xindex // ks0)
    x2 = xindex
    tmp3 = tl.load(in_ptr0 + (0))
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK])
    tmp0 = x0
    tmp1 = ks1
    tmp2 = tmp0 < tmp1
    tmp5 = tmp0 > tmp4
    tmp6 = tmp5.to(tl.float32)
    tmp7 = -3.3895313892515355e+38
    tmp8 = tmp7 * tmp6
    tmp9 = tl.load(in_ptr1 + (x0 + x1 + (ks2*x1)), tmp2 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tmp9.to(tl.float32)
    tmp11 = tmp8 + tmp10
    tmp12 = 0.0
    tmp13 = tmp11 == tmp12
    tmp14 = tl.where(tmp13, tmp7, tmp8)
    tmp15 = tl.load(in_ptr2 + (x1), tmp2 & xmask, eviction_policy='evict_last', other=0.0).to(tl.int1)
    tmp16 = tmp15 == 0
    tmp17 = tmp16 == 0
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp14 * tmp18
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp2, tmp19, tmp20)
    tl.store(out_ptr0 + (x2), tmp21, xmask)
    tl.store(out_ptr1 + (x2), tmp21, xmask)
    tl.store(out_ptr2 + (x2), tmp21, xmask)
    tl.store(out_ptr3 + (x2), tmp21, xmask)


def get_args():
    arg_0 = rand_strided((1,), (1,), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128, 14), (14, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((128, 1, 1, 1), (1, 128, 128, 128), device='cuda:0', dtype=torch.bool)
    arg_3 = rand_strided((128, 1, 1, 16), (16, 1, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((128, 1, 1, 16), (16, 1, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((128, 1, 1, 16), (16, 1, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((128, 1, 1, 16), (16, 1, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_7 = 16
    arg_8 = 14
    arg_9 = 13
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, arg_8, arg_9,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(*args, 2048, grid=grid(2048), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.benchmark_all_configs(*args, 2048, grid=grid(2048))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 3.0856e-05
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/wt/cwtjfhdxyzop5zfbbmfxgelji2lke3niyamy3mqkeymsqrsrqoph.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_11', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.035651584},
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

    M = 128
    N = 4096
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
    xindex = idx_n + (4096*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((128, 32, 1, 128), (4096, 128, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_11.run(*args, grid=(64, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_11.benchmark_all_configs(*args, grid=(64, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.035651584
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/qp/cqppnbtzlqi37b6qtksvvypqcrqrhqvtq2i7xi5tqfktlewjgx47.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_6, pow_2, variance_1, add_7, rsqrt_1, hidden_states_7, to_5, hidden_states_8], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_7 => add_268
#   hidden_states_5 => add_267
#   hidden_states_6 => convert_element_type_13
#   hidden_states_7 => mul_280
#   hidden_states_8 => mul_281
#   inputs_embeds => embedding
#   pow_2 => pow_2
#   rsqrt_1 => rsqrt_1
#   to_5 => convert_element_type_14
#   variance_1 => mean_1
# Graph fragment:
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1, 128004), kwargs = {})
#   %add_267 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_18), kwargs = {})
#   %convert_element_type_13 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_267, torch.float32), kwargs = {})
#   %pow_2 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_13, 2), kwargs = {})
#   %mean_1 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_2, [-1], True), kwargs = {})
#   %add_268 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_1, 1e-05), kwargs = {})
#   %rsqrt_1 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_268,), kwargs = {})
#   %mul_280 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_13, %rsqrt_1), kwargs = {})
#   %convert_element_type_14 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_280, torch.bfloat16), kwargs = {})
#   %mul_281 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg16_1, %convert_element_type_14), kwargs = {})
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
    size_hints=[128, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.003154944}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 128
    rnumel = 4096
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
        tmp7 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 128256")
        tmp6 = tl.load(in_ptr1 + (r1 + (4096*tmp4)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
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
        tmp21 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp15 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp16 = tmp0 + tmp15
        tmp17 = tmp0 < 0
        tmp18 = tl.where(tmp17, tmp16, tmp0)
        tl.device_assert(((0 <= tmp18) & (tmp18 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp18 < 128256")
        tmp20 = tl.load(in_ptr1 + (r1 + (4096*tmp18)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp22 = tmp20 + tmp21
        tmp23 = tmp22.to(tl.float32)
        tmp24 = 4096.0
        tmp25 = tmp12 / tmp24
        tmp26 = 1e-05
        tmp27 = tmp25 + tmp26
        tmp28 = libdevice.rsqrt(tmp27)
        tmp29 = tmp23 * tmp28
        tmp30 = tmp29.to(tl.float32)
        tmp31 = tmp14 * tmp30
        tl.store(out_ptr1 + (r1 + (4096*x0)), tmp31, rmask & xmask)


def get_args():
    arg_0 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.run(*args, 128, 4096, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.benchmark_all_configs(*args, 128, 4096, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.003154944
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/mg/cmgpkbnfgm5bms4kqm4dk53e66sd2qwsckqxx4jsazxxjfoqt6en.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_13', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.122159104},
)
@triton.jit
def triton_tem_fused_mm_13(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 64
    A = arg_A
    B = arg_B

    M = 128
    N = 14336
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
    xindex = idx_n + (14336*idx_m)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_13.run(*args, grid=(224, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_13.benchmark_all_configs(*args, grid=(224, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.122159104
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta3 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 64}


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/wf/cwfpiwyfhmnxqtrxi67pbyxzg25sfdaiiq6dnu4ek5qj7lwvooik.py
# Topologically Sorted Source Nodes: [silu, mul_11], Original ATen: [aten.silu, aten.mul]
# Source node to ATen node mapping:
#   mul_11 => mul_283
#   silu => convert_element_type_17, convert_element_type_18, mul_282, sigmoid
# Graph fragment:
#   %convert_element_type_17 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_20, torch.float32), kwargs = {})
#   %sigmoid : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convert_element_type_17,), kwargs = {})
#   %mul_282 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_17, %sigmoid), kwargs = {})
#   %convert_element_type_18 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_282, torch.bfloat16), kwargs = {})
#   %mul_283 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_18, %view_22), kwargs = {})
triton_poi_fused_mul_silu_14 = async_compile.triton('triton_poi_fused_mul_silu_14', '''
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
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_mul_silu_14', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.011010048},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_mul_silu_14(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1835008
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), None).to(tl.float32)
    tmp5 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.sigmoid(tmp1)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp3.to(tl.float32)
    tmp6 = tmp4 * tmp5
    tl.store(in_out_ptr0 + (x0), tmp6, None)


def get_args():
    arg_0 = rand_strided((128, 1, 14336), (14336, 14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_mul_silu_14.run(*args, 1835008, grid=grid(1835008), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_mul_silu_14.benchmark_all_configs(*args, 1835008, grid=grid(1835008))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.011010048
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/uj/cujt2b22kk33o5xnpb6rtaab2mjbejwanren4z7wloowj7nfkudi.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_15', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.122159104},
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

    M = 128
    N = 4096
    K = 14336
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    stride_am = 14336
    stride_ak = 1
    stride_bk = 1
    stride_bn = 14336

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
    arg_0 = rand_strided((128, 1, 14336), (14336, 14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_15.run(*args, grid=(64, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_15.benchmark_all_configs(*args, grid=(64, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.122159104
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/m6/cm6bgk4sozc2ygxtuldy6da3w4fl3rt3gsyiy34mfor3vzep4fyl.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_10, pow_3, variance_2, add_9, rsqrt_2, hidden_states_11, to_7, hidden_states_12], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_9 => add_270
#   hidden_states_10 => convert_element_type_23
#   hidden_states_11 => mul_284
#   hidden_states_12 => mul_285
#   hidden_states_5 => add_267
#   hidden_states_9 => add_269
#   inputs_embeds => embedding
#   pow_3 => pow_3
#   rsqrt_2 => rsqrt_2
#   to_7 => convert_element_type_24
#   variance_2 => mean_2
# Graph fragment:
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1, 128004), kwargs = {})
#   %add_267 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_18), kwargs = {})
#   %add_269 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_267, %view_24), kwargs = {})
#   %convert_element_type_23 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_269, torch.float32), kwargs = {})
#   %pow_3 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_23, 2), kwargs = {})
#   %mean_2 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_3, [-1], True), kwargs = {})
#   %add_270 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_2, 1e-05), kwargs = {})
#   %rsqrt_2 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_270,), kwargs = {})
#   %mul_284 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_23, %rsqrt_2), kwargs = {})
#   %convert_element_type_24 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_284, torch.bfloat16), kwargs = {})
#   %mul_285 : [num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg20_1, %convert_element_type_24), kwargs = {})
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
    size_hints=[128, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00420352}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 128
    rnumel = 4096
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
        tmp7 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp9 = tl.load(in_ptr3 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 128256")
        tmp6 = tl.load(in_ptr1 + (r1 + (4096*tmp4)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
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
        tmp23 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp25 = tl.load(in_ptr3 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp17 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp18 = tmp0 + tmp17
        tmp19 = tmp0 < 0
        tmp20 = tl.where(tmp19, tmp18, tmp0)
        tl.device_assert(((0 <= tmp20) & (tmp20 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp20 < 128256")
        tmp22 = tl.load(in_ptr1 + (r1 + (4096*tmp20)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp24 = tmp22 + tmp23
        tmp26 = tmp24 + tmp25
        tmp27 = tmp26.to(tl.float32)
        tmp28 = 4096.0
        tmp29 = tmp14 / tmp28
        tmp30 = 1e-05
        tmp31 = tmp29 + tmp30
        tmp32 = libdevice.rsqrt(tmp31)
        tmp33 = tmp27 * tmp32
        tmp34 = tmp33.to(tl.float32)
        tmp35 = tmp16 * tmp34
        tl.store(out_ptr1 + (r1 + (4096*x0)), tmp35, rmask & xmask)


def get_args():
    arg_0 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.run(*args, 128, 4096, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.benchmark_all_configs(*args, 128, 4096, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00420352
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/g2/cg2jyeutri3rc5psgtlxb2ckgzixjxe7z7iofvjibj3tj6re5toc.py
# Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_15, hidden_states_16, pow_4, variance_3, add_13, rsqrt_3, hidden_states_17, to_9, hidden_states_18], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_13 => add_405
#   hidden_states_15 => add_404
#   hidden_states_16 => convert_element_type_33
#   hidden_states_17 => mul_447
#   hidden_states_18 => mul_448
#   hidden_states_5 => add_267
#   hidden_states_9 => add_269
#   inputs_embeds => embedding
#   pow_4 => pow_4
#   rsqrt_3 => rsqrt_3
#   to_9 => convert_element_type_34
#   variance_3 => mean_3
# Graph fragment:
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1, 128004), kwargs = {})
#   %add_267 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_18), kwargs = {})
#   %add_269 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_267, %view_24), kwargs = {})
#   %add_404 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_269, %view_38), kwargs = {})
#   %convert_element_type_33 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_404, torch.float32), kwargs = {})
#   %pow_4 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_33, 2), kwargs = {})
#   %mean_3 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_4, [-1], True), kwargs = {})
#   %add_405 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_3, 1e-05), kwargs = {})
#   %rsqrt_3 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_405,), kwargs = {})
#   %mul_447 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_33, %rsqrt_3), kwargs = {})
#   %convert_element_type_34 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_447, torch.bfloat16), kwargs = {})
#   %mul_448 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg29_1, %convert_element_type_34), kwargs = {})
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
    size_hints=[128, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*i64', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.006300672}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 128
    rnumel = 4096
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
        tmp7 = tl.load(in_out_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp9 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp11 = tl.load(in_ptr3 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp1 = tl.full([XBLOCK, RBLOCK], 128256, tl.int32)
        tmp2 = tmp0 + tmp1
        tmp3 = tmp0 < 0
        tmp4 = tl.where(tmp3, tmp2, tmp0)
        tl.device_assert(((0 <= tmp4) & (tmp4 < 128256)) | ~(xmask), "index out of bounds: 0 <= tmp4 < 128256")
        tmp6 = tl.load(in_ptr1 + (r1 + (4096*tmp4)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp8 = tmp6 + tmp7
        tmp10 = tmp8 + tmp9
        tmp12 = tmp10 + tmp11
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp13 * tmp13
        tmp15 = tl.broadcast_to(tmp14, [XBLOCK, RBLOCK])
        tmp17 = _tmp16 + tmp15
        _tmp16 = tl.where(rmask & xmask, tmp17, _tmp16)
        tl.store(in_out_ptr0 + (r1 + (4096*x0)), tmp12, rmask & xmask)
    tmp16 = tl.sum(_tmp16, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp18 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp19 = tl.load(in_out_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp20 = tmp19.to(tl.float32)
        tmp21 = 4096.0
        tmp22 = tmp16 / tmp21
        tmp23 = 1e-05
        tmp24 = tmp22 + tmp23
        tmp25 = libdevice.rsqrt(tmp24)
        tmp26 = tmp20 * tmp25
        tmp27 = tmp26.to(tl.float32)
        tmp28 = tmp18 * tmp27
        tl.store(out_ptr1 + (r1 + (4096*x0)), tmp28, rmask & xmask)


def get_args():
    arg_0 = rand_strided((128, 1, 4096), (4096, 524288, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.run(*args, 128, 4096, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.benchmark_all_configs(*args, 128, 4096, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.006300672
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/tt/cttu2cziyqdq63z6cioct2jyxct3t32aczptijxfc3j6feimhvh6.py
# Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20, pow_5, variance_4, add_15, rsqrt_4, hidden_states_21, to_11, hidden_states_22], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_15 => add_407
#   hidden_states_19 => add_406
#   hidden_states_20 => convert_element_type_43
#   hidden_states_21 => mul_451
#   hidden_states_22 => mul_452
#   pow_5 => pow_5
#   rsqrt_4 => rsqrt_4
#   to_11 => convert_element_type_44
#   variance_4 => mean_4
# Graph fragment:
#   %add_406 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_404, %view_44), kwargs = {})
#   %convert_element_type_43 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_406, torch.float32), kwargs = {})
#   %pow_5 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_43, 2), kwargs = {})
#   %mean_4 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_5, [-1], True), kwargs = {})
#   %add_407 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_4, 1e-05), kwargs = {})
#   %rsqrt_4 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_407,), kwargs = {})
#   %mul_451 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_43, %rsqrt_4), kwargs = {})
#   %convert_element_type_44 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_451, torch.bfloat16), kwargs = {})
#   %mul_452 : [num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg33_1, %convert_element_type_44), kwargs = {})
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
    size_hints=[128, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00315392}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 128
    rnumel = 4096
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
        tmp0 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.load(in_ptr1 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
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
        tmp9 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp10 = tl.load(in_ptr1 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp11 = tmp9 + tmp10
        tmp12 = tmp11.to(tl.float32)
        tmp13 = 4096.0
        tmp14 = tmp6 / tmp13
        tmp15 = 1e-05
        tmp16 = tmp14 + tmp15
        tmp17 = libdevice.rsqrt(tmp16)
        tmp18 = tmp12 * tmp17
        tmp19 = tmp18.to(tl.float32)
        tmp20 = tmp8 * tmp19
        tl.store(out_ptr1 + (r1 + (4096*x0)), tmp20, rmask & xmask)


def get_args():
    arg_0 = rand_strided((128, 1, 4096), (4096, 524288, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(*args, 128, 4096, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.benchmark_all_configs(*args, 128, 4096, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00315392
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/rl/crly4j5gct554qdqekrd7d7cvthy6ie5io6enogltapfguehwhqu.py
# Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_26, pow_6, variance_5, add_19, rsqrt_5, hidden_states_27, to_13, hidden_states_28], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_19 => add_542
#   hidden_states_19 => add_406
#   hidden_states_25 => add_541
#   hidden_states_26 => convert_element_type_53
#   hidden_states_27 => mul_614
#   hidden_states_28 => mul_615
#   pow_6 => pow_6
#   rsqrt_5 => rsqrt_5
#   to_13 => convert_element_type_54
#   variance_5 => mean_5
# Graph fragment:
#   %add_406 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_404, %view_44), kwargs = {})
#   %add_541 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_406, %view_58), kwargs = {})
#   %convert_element_type_53 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_541, torch.float32), kwargs = {})
#   %pow_6 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_53, 2), kwargs = {})
#   %mean_5 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_6, [-1], True), kwargs = {})
#   %add_542 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_5, 1e-05), kwargs = {})
#   %rsqrt_5 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_542,), kwargs = {})
#   %mul_614 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_53, %rsqrt_5), kwargs = {})
#   %convert_element_type_54 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_614, torch.bfloat16), kwargs = {})
#   %mul_615 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg41_1, %convert_element_type_54), kwargs = {})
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
    size_hints=[128, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.004202496}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 128
    rnumel = 4096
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
        tmp0 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.load(in_ptr1 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp3 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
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
        tmp11 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp12 = tl.load(in_ptr1 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp14 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp13 = tmp11 + tmp12
        tmp15 = tmp13 + tmp14
        tmp16 = tmp15.to(tl.float32)
        tmp17 = 4096.0
        tmp18 = tmp8 / tmp17
        tmp19 = 1e-05
        tmp20 = tmp18 + tmp19
        tmp21 = libdevice.rsqrt(tmp20)
        tmp22 = tmp16 * tmp21
        tmp23 = tmp22.to(tl.float32)
        tmp24 = tmp10 * tmp23
        tl.store(out_ptr1 + (r1 + (4096*x0)), tmp24, rmask & xmask)


def get_args():
    arg_0 = rand_strided((128, 1, 4096), (4096, 524288, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(*args, 128, 4096, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.benchmark_all_configs(*args, 128, 4096, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.004202496
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/gi/cgi7lpksahevsrcjldzfzfomboqbwog37k75m5qfkqj6td4za7nn.py
# Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_30, pow_7, variance_6, add_21, rsqrt_6, hidden_states_31, to_15, hidden_states_32], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_21 => add_544
#   hidden_states_19 => add_406
#   hidden_states_25 => add_541
#   hidden_states_29 => add_543
#   hidden_states_30 => convert_element_type_63
#   hidden_states_31 => mul_618
#   hidden_states_32 => mul_619
#   pow_7 => pow_7
#   rsqrt_6 => rsqrt_6
#   to_15 => convert_element_type_64
#   variance_6 => mean_6
# Graph fragment:
#   %add_406 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_404, %view_44), kwargs = {})
#   %add_541 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_406, %view_58), kwargs = {})
#   %add_543 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_541, %view_64), kwargs = {})
#   %convert_element_type_63 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_543, torch.float32), kwargs = {})
#   %pow_7 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_63, 2), kwargs = {})
#   %mean_6 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_7, [-1], True), kwargs = {})
#   %add_544 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_6, 1e-05), kwargs = {})
#   %rsqrt_6 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_544,), kwargs = {})
#   %mul_618 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_63, %rsqrt_6), kwargs = {})
#   %convert_element_type_64 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_618, torch.bfloat16), kwargs = {})
#   %mul_619 : [num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg45_1, %convert_element_type_64), kwargs = {})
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
    size_hints=[128, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 9, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.005251072}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 128
    rnumel = 4096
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
        tmp0 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp1 = tl.load(in_ptr1 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp3 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp5 = tl.load(in_ptr3 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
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
        tmp13 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp14 = tl.load(in_ptr1 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp16 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp18 = tl.load(in_ptr3 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp15 = tmp13 + tmp14
        tmp17 = tmp15 + tmp16
        tmp19 = tmp17 + tmp18
        tmp20 = tmp19.to(tl.float32)
        tmp21 = 4096.0
        tmp22 = tmp10 / tmp21
        tmp23 = 1e-05
        tmp24 = tmp22 + tmp23
        tmp25 = libdevice.rsqrt(tmp24)
        tmp26 = tmp20 * tmp25
        tmp27 = tmp26.to(tl.float32)
        tmp28 = tmp12 * tmp27
        tl.store(out_ptr1 + (r1 + (4096*x0)), tmp28, rmask & xmask)


def get_args():
    arg_0 = rand_strided((128, 1, 4096), (4096, 524288, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(*args, 128, 4096, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.benchmark_all_configs(*args, 128, 4096, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.005251072
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/cj/ccjvffao76m5cu22ygwzru4q7skawtjl6zpaicimxikb4anh7klc.py
# Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_35, hidden_states_36, pow_8, variance_7, add_25, rsqrt_7, hidden_states_37, to_17, hidden_states_38], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_25 => add_679
#   hidden_states_19 => add_406
#   hidden_states_25 => add_541
#   hidden_states_29 => add_543
#   hidden_states_35 => add_678
#   hidden_states_36 => convert_element_type_73
#   hidden_states_37 => mul_781
#   hidden_states_38 => mul_782
#   pow_8 => pow_8
#   rsqrt_7 => rsqrt_7
#   to_17 => convert_element_type_74
#   variance_7 => mean_7
# Graph fragment:
#   %add_406 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_404, %view_44), kwargs = {})
#   %add_541 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_406, %view_58), kwargs = {})
#   %add_543 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_541, %view_64), kwargs = {})
#   %add_678 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_543, %view_78), kwargs = {})
#   %convert_element_type_73 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_678, torch.float32), kwargs = {})
#   %pow_8 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_73, 2), kwargs = {})
#   %mean_7 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_8, [-1], True), kwargs = {})
#   %add_679 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_7, 1e-05), kwargs = {})
#   %rsqrt_7 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_679,), kwargs = {})
#   %mul_781 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_73, %rsqrt_7), kwargs = {})
#   %convert_element_type_74 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_781, torch.bfloat16), kwargs = {})
#   %mul_782 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg53_1, %convert_element_type_74), kwargs = {})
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
    size_hints=[128, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.007348224}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 128
    rnumel = 4096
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
        tmp0 = tl.load(in_out_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp1 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp3 = tl.load(in_ptr1 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp5 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp7 = tl.load(in_ptr3 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp6 = tmp4 + tmp5
        tmp8 = tmp6 + tmp7
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tmp9 * tmp9
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, RBLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(rmask & xmask, tmp13, _tmp12)
        tl.store(in_out_ptr0 + (r1 + (4096*x0)), tmp8, rmask & xmask)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp14 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp15 = tl.load(in_out_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp16 = tmp15.to(tl.float32)
        tmp17 = 4096.0
        tmp18 = tmp12 / tmp17
        tmp19 = 1e-05
        tmp20 = tmp18 + tmp19
        tmp21 = libdevice.rsqrt(tmp20)
        tmp22 = tmp16 * tmp21
        tmp23 = tmp22.to(tl.float32)
        tmp24 = tmp14 * tmp23
        tl.store(out_ptr1 + (r1 + (4096*x0)), tmp24, rmask & xmask)


def get_args():
    arg_0 = rand_strided((128, 1, 4096), (4096, 524288, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(*args, 128, 4096, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.benchmark_all_configs(*args, 128, 4096, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.007348224
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/iw/ciwx3cs3rlht5azckqgo34vc7uiksl4cbvpf33yb6mwcaz4tzap2.py
# Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_49, hidden_states_55, hidden_states_56, pow_12, variance_11, add_37, rsqrt_11, hidden_states_57, to_25, hidden_states_58], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_37 => add_953
#   hidden_states_39 => add_680
#   hidden_states_45 => add_815
#   hidden_states_49 => add_817
#   hidden_states_55 => add_952
#   hidden_states_56 => convert_element_type_113
#   hidden_states_57 => mul_1115
#   hidden_states_58 => mul_1116
#   pow_12 => pow_12
#   rsqrt_11 => rsqrt_11
#   to_25 => convert_element_type_114
#   variance_11 => mean_11
# Graph fragment:
#   %add_680 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_678, %view_84), kwargs = {})
#   %add_815 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_680, %view_98), kwargs = {})
#   %add_817 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_815, %view_104), kwargs = {})
#   %add_952 : [num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_817, %view_118), kwargs = {})
#   %convert_element_type_113 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_952, torch.float32), kwargs = {})
#   %pow_12 : [num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%convert_element_type_113, 2), kwargs = {})
#   %mean_11 : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_12, [-1], True), kwargs = {})
#   %add_953 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_11, 1e-05), kwargs = {})
#   %rsqrt_11 : [num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_953,), kwargs = {})
#   %mul_1115 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_113, %rsqrt_11), kwargs = {})
#   %convert_element_type_114 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_1115, torch.bfloat16), kwargs = {})
#   %mul_1116 : [num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg77_1, %convert_element_type_114), kwargs = {})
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
    size_hints=[128, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.007348224}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 128
    rnumel = 4096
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
        tmp0 = tl.load(in_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp1 = tl.load(in_ptr1 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp3 = tl.load(in_out_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp5 = tl.load(in_ptr2 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp7 = tl.load(in_ptr3 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp6 = tmp4 + tmp5
        tmp8 = tmp6 + tmp7
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tmp9 * tmp9
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, RBLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(rmask & xmask, tmp13, _tmp12)
        tl.store(in_out_ptr0 + (r1 + (4096*x0)), tmp8, rmask & xmask)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    for roffset in range(0, rnumel, RBLOCK):
        rindex = roffset + rbase
        rmask = rindex < rnumel
        r1 = rindex
        tmp14 = tl.load(in_ptr4 + (r1), rmask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp15 = tl.load(in_out_ptr0 + (r1 + (4096*x0)), rmask & xmask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp16 = tmp15.to(tl.float32)
        tmp17 = 4096.0
        tmp18 = tmp12 / tmp17
        tmp19 = 1e-05
        tmp20 = tmp18 + tmp19
        tmp21 = libdevice.rsqrt(tmp20)
        tmp22 = tmp16 * tmp21
        tmp23 = tmp22.to(tl.float32)
        tmp24 = tmp14 * tmp23
        tl.store(out_ptr1 + (r1 + (4096*x0)), tmp24, rmask & xmask)


def get_args():
    arg_0 = rand_strided((128, 1, 4096), (4096, 524288, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128, 1, 4096), (4096, 524288, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((128, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.run(*args, 128, 4096, grid=grid(128), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.benchmark_all_configs(*args, 128, 4096, grid=grid(128))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.007348224
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpooh3vq__/gf/cgf4egq2hv3npbddipog5gtka2e3mvmngprau4chbhk2nspaxanm.py
# Topologically Sorted Source Nodes: [linear_224, logits], Original ATen: [aten.mm, aten._to_copy]
# Source node to ATen node mapping:
#   linear_224 => mm_224
#   logits => convert_element_type_647
# Graph fragment:
#   %mm_224 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_645, %permute_353), kwargs = {})
#   %convert_element_type_647 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_646, torch.float32), kwargs = {})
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
    num_stages=3,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*fp32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__to_copy_mm_23', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 1.084555264},
)
@triton.jit
def triton_tem_fused__to_copy_mm_23(arg_A, arg_B, out_ptr1):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 64
    A = arg_A
    B = arg_B

    M = 128
    N = 128256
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
    xindex = idx_n + (128256*idx_m)
    tmp0 = acc.to(tl.float32)
    tl.store(out_ptr1 + (tl.broadcast_to(xindex, acc.shape)), tmp0, mask)


def get_args():
    arg_0 = rand_strided((128, 1, 4096), (4096, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((128, 1, 128256), (128256, 128256, 1), device='cuda:0', dtype=torch.float32)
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
    num_gb = 1.084555264
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta4 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64}


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1 = args
    args.clear()
    s0 = arg4_1
    s2 = arg12_1
    s3 = arg13_1
    s5 = arg26_1
    s7 = arg38_1
    s9 = arg50_1
    s11 = arg62_1
    s13 = arg74_1
    s15 = arg86_1
    s17 = arg98_1
    s19 = arg110_1
    s21 = arg122_1
    s23 = arg134_1
    s25 = arg146_1
    s27 = arg158_1
    s29 = arg170_1
    s31 = arg182_1
    s33 = arg194_1
    s35 = arg206_1
    s37 = arg218_1
    s39 = arg230_1
    s41 = arg242_1
    s43 = arg254_1
    s45 = arg266_1
    s47 = arg278_1
    s49 = arg290_1
    s51 = arg302_1
    s53 = arg314_1
    s55 = arg326_1
    s57 = arg338_1
    s59 = arg350_1
    s61 = arg362_1
    s63 = arg374_1
    s65 = arg386_1
    assert_size_stride(arg0_1, (128, 1), (1, 1))
    assert_size_stride(arg1_1, (128256, 4096), (4096, 1))
    assert_size_stride(arg2_1, (1, ), (1, ))
    assert_size_stride(arg3_1, (128, 1), (1, 1))
    assert_size_stride(arg5_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg6_1, (128, 1 + s0), (1 + s0, 1))
    assert_size_stride(arg7_1, (64, ), (1, ))
    assert_size_stride(arg8_1, (4096, ), (1, ))
    assert_size_stride(arg9_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg10_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg11_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg14_1, (128, 8, s3, 128), (1024*s3, 128*s3, 128, 1))
    assert_size_stride(arg15_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg16_1, (4096, ), (1, ))
    assert_size_stride(arg17_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg18_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg19_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg20_1, (4096, ), (1, ))
    assert_size_stride(arg21_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg22_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg23_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg25_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg27_1, (128, 8, s5, 128), (1024*s5, 128*s5, 128, 1))
    assert_size_stride(arg28_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg29_1, (4096, ), (1, ))
    assert_size_stride(arg30_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg31_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg32_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg33_1, (4096, ), (1, ))
    assert_size_stride(arg34_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg35_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg36_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg37_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg39_1, (128, 8, s7, 128), (1024*s7, 128*s7, 128, 1))
    assert_size_stride(arg40_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg41_1, (4096, ), (1, ))
    assert_size_stride(arg42_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg43_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg44_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg45_1, (4096, ), (1, ))
    assert_size_stride(arg46_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg47_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg48_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg49_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg51_1, (128, 8, s9, 128), (1024*s9, 128*s9, 128, 1))
    assert_size_stride(arg52_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg53_1, (4096, ), (1, ))
    assert_size_stride(arg54_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg55_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg56_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg57_1, (4096, ), (1, ))
    assert_size_stride(arg58_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg59_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg60_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg61_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg63_1, (128, 8, s11, 128), (1024*s11, 128*s11, 128, 1))
    assert_size_stride(arg64_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg65_1, (4096, ), (1, ))
    assert_size_stride(arg66_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg67_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg68_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg69_1, (4096, ), (1, ))
    assert_size_stride(arg70_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg71_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg72_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg73_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg75_1, (128, 8, s13, 128), (1024*s13, 128*s13, 128, 1))
    assert_size_stride(arg76_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg77_1, (4096, ), (1, ))
    assert_size_stride(arg78_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg79_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg80_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg81_1, (4096, ), (1, ))
    assert_size_stride(arg82_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg83_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg84_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg85_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg87_1, (128, 8, s15, 128), (1024*s15, 128*s15, 128, 1))
    assert_size_stride(arg88_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg89_1, (4096, ), (1, ))
    assert_size_stride(arg90_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg91_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg92_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg93_1, (4096, ), (1, ))
    assert_size_stride(arg94_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg95_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg96_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg97_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg99_1, (128, 8, s17, 128), (1024*s17, 128*s17, 128, 1))
    assert_size_stride(arg100_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg101_1, (4096, ), (1, ))
    assert_size_stride(arg102_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg103_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg104_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg105_1, (4096, ), (1, ))
    assert_size_stride(arg106_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg107_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg108_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg109_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg111_1, (128, 8, s19, 128), (1024*s19, 128*s19, 128, 1))
    assert_size_stride(arg112_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg113_1, (4096, ), (1, ))
    assert_size_stride(arg114_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg115_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg116_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg117_1, (4096, ), (1, ))
    assert_size_stride(arg118_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg119_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg120_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg121_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg123_1, (128, 8, s21, 128), (1024*s21, 128*s21, 128, 1))
    assert_size_stride(arg124_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg125_1, (4096, ), (1, ))
    assert_size_stride(arg126_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg127_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg128_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg129_1, (4096, ), (1, ))
    assert_size_stride(arg130_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg131_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg132_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg133_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg135_1, (128, 8, s23, 128), (1024*s23, 128*s23, 128, 1))
    assert_size_stride(arg136_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg137_1, (4096, ), (1, ))
    assert_size_stride(arg138_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg139_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg140_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg141_1, (4096, ), (1, ))
    assert_size_stride(arg142_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg143_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg144_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg145_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg147_1, (128, 8, s25, 128), (1024*s25, 128*s25, 128, 1))
    assert_size_stride(arg148_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg149_1, (4096, ), (1, ))
    assert_size_stride(arg150_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg151_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg152_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg153_1, (4096, ), (1, ))
    assert_size_stride(arg154_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg155_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg156_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg157_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg159_1, (128, 8, s27, 128), (1024*s27, 128*s27, 128, 1))
    assert_size_stride(arg160_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg161_1, (4096, ), (1, ))
    assert_size_stride(arg162_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg163_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg164_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg165_1, (4096, ), (1, ))
    assert_size_stride(arg166_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg167_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg168_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg169_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg171_1, (128, 8, s29, 128), (1024*s29, 128*s29, 128, 1))
    assert_size_stride(arg172_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg173_1, (4096, ), (1, ))
    assert_size_stride(arg174_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg175_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg176_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg177_1, (4096, ), (1, ))
    assert_size_stride(arg178_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg179_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg180_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg181_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg183_1, (128, 8, s31, 128), (1024*s31, 128*s31, 128, 1))
    assert_size_stride(arg184_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg185_1, (4096, ), (1, ))
    assert_size_stride(arg186_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg187_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg188_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg189_1, (4096, ), (1, ))
    assert_size_stride(arg190_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg191_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg192_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg193_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg195_1, (128, 8, s33, 128), (1024*s33, 128*s33, 128, 1))
    assert_size_stride(arg196_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg197_1, (4096, ), (1, ))
    assert_size_stride(arg198_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg199_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg200_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg201_1, (4096, ), (1, ))
    assert_size_stride(arg202_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg203_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg204_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg205_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg207_1, (128, 8, s35, 128), (1024*s35, 128*s35, 128, 1))
    assert_size_stride(arg208_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg209_1, (4096, ), (1, ))
    assert_size_stride(arg210_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg211_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg212_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg213_1, (4096, ), (1, ))
    assert_size_stride(arg214_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg215_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg216_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg217_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg219_1, (128, 8, s37, 128), (1024*s37, 128*s37, 128, 1))
    assert_size_stride(arg220_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg221_1, (4096, ), (1, ))
    assert_size_stride(arg222_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg223_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg224_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg225_1, (4096, ), (1, ))
    assert_size_stride(arg226_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg227_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg228_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg229_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg231_1, (128, 8, s39, 128), (1024*s39, 128*s39, 128, 1))
    assert_size_stride(arg232_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg233_1, (4096, ), (1, ))
    assert_size_stride(arg234_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg235_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg236_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg237_1, (4096, ), (1, ))
    assert_size_stride(arg238_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg239_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg240_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg241_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg243_1, (128, 8, s41, 128), (1024*s41, 128*s41, 128, 1))
    assert_size_stride(arg244_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg245_1, (4096, ), (1, ))
    assert_size_stride(arg246_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg247_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg248_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg249_1, (4096, ), (1, ))
    assert_size_stride(arg250_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg251_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg252_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg253_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg255_1, (128, 8, s43, 128), (1024*s43, 128*s43, 128, 1))
    assert_size_stride(arg256_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg257_1, (4096, ), (1, ))
    assert_size_stride(arg258_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg259_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg260_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg261_1, (4096, ), (1, ))
    assert_size_stride(arg262_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg263_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg264_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg265_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg267_1, (128, 8, s45, 128), (1024*s45, 128*s45, 128, 1))
    assert_size_stride(arg268_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg269_1, (4096, ), (1, ))
    assert_size_stride(arg270_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg271_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg272_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg273_1, (4096, ), (1, ))
    assert_size_stride(arg274_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg275_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg276_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg277_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg279_1, (128, 8, s47, 128), (1024*s47, 128*s47, 128, 1))
    assert_size_stride(arg280_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg281_1, (4096, ), (1, ))
    assert_size_stride(arg282_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg283_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg284_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg285_1, (4096, ), (1, ))
    assert_size_stride(arg286_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg287_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg288_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg289_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg291_1, (128, 8, s49, 128), (1024*s49, 128*s49, 128, 1))
    assert_size_stride(arg292_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg293_1, (4096, ), (1, ))
    assert_size_stride(arg294_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg295_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg296_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg297_1, (4096, ), (1, ))
    assert_size_stride(arg298_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg299_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg300_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg301_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg303_1, (128, 8, s51, 128), (1024*s51, 128*s51, 128, 1))
    assert_size_stride(arg304_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg305_1, (4096, ), (1, ))
    assert_size_stride(arg306_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg307_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg308_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg309_1, (4096, ), (1, ))
    assert_size_stride(arg310_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg311_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg312_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg313_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg315_1, (128, 8, s53, 128), (1024*s53, 128*s53, 128, 1))
    assert_size_stride(arg316_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg317_1, (4096, ), (1, ))
    assert_size_stride(arg318_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg319_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg320_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg321_1, (4096, ), (1, ))
    assert_size_stride(arg322_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg323_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg324_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg325_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg327_1, (128, 8, s55, 128), (1024*s55, 128*s55, 128, 1))
    assert_size_stride(arg328_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg329_1, (4096, ), (1, ))
    assert_size_stride(arg330_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg331_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg332_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg333_1, (4096, ), (1, ))
    assert_size_stride(arg334_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg335_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg336_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg337_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg339_1, (128, 8, s57, 128), (1024*s57, 128*s57, 128, 1))
    assert_size_stride(arg340_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg341_1, (4096, ), (1, ))
    assert_size_stride(arg342_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg343_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg344_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg345_1, (4096, ), (1, ))
    assert_size_stride(arg346_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg347_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg348_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg349_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg351_1, (128, 8, s59, 128), (1024*s59, 128*s59, 128, 1))
    assert_size_stride(arg352_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg353_1, (4096, ), (1, ))
    assert_size_stride(arg354_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg355_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg356_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg357_1, (4096, ), (1, ))
    assert_size_stride(arg358_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg359_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg360_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg361_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg363_1, (128, 8, s61, 128), (1024*s61, 128*s61, 128, 1))
    assert_size_stride(arg364_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg365_1, (4096, ), (1, ))
    assert_size_stride(arg366_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg367_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg368_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg369_1, (4096, ), (1, ))
    assert_size_stride(arg370_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg371_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg372_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg373_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg375_1, (128, 8, s63, 128), (1024*s63, 128*s63, 128, 1))
    assert_size_stride(arg376_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg377_1, (4096, ), (1, ))
    assert_size_stride(arg378_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg379_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg380_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg381_1, (4096, ), (1, ))
    assert_size_stride(arg382_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg383_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg384_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg385_1, (128, 8, s0, 128), (1024*s0, 128*s0, 128, 1))
    assert_size_stride(arg387_1, (128, 8, s65, 128), (1024*s65, 128*s65, 128, 1))
    assert_size_stride(arg388_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg389_1, (4096, ), (1, ))
    assert_size_stride(arg390_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg391_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg392_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg393_1, (4096, ), (1, ))
    assert_size_stride(arg394_1, (128256, 4096), (4096, 1))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf1 = empty_strided_cuda((128, 1, 4096), (4096, 4096, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states, pow_1, variance, add_2, rsqrt, hidden_states_1, to_3, hidden_states_2], Original ATen: [aten.embedding, aten._to_copy, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.run(arg0_1, arg1_1, arg8_1, buf1, 128, 4096, grid=grid(128), stream=stream0)
        del arg8_1
        buf2 = empty_strided_cuda((128, 4096), (4096, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [query_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1, arg9_1, buf2, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg9_1
        buf3 = empty_strided_cuda((128, 1, 1), (1, 128, 128), torch.float32)
        # Topologically Sorted Source Nodes: [position_ids_expanded], Original ATen: [aten._to_copy]
        triton_poi_fused__to_copy_2.run(arg3_1, buf3, 128, grid=grid(128), stream=stream0)
        del arg3_1
        buf4 = empty_strided_cuda((128, 64, 1), (64, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [position_ids_expanded, matmul], Original ATen: [aten._to_copy, aten.bmm]
        triton_tem_fused__to_copy_bmm_3.run(arg7_1, buf3, buf4, grid=torch._inductor.kernel.bmm.bmm_grid(128, 64, 1, meta1), stream=stream0)
        del arg7_1
        del buf3
        buf5 = empty_strided_cuda((128, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1, arg10_1, buf5, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg10_1
        ps0 = 1 + s0
        ps1 = 128 + (128*s0)
        ps2 = 1024 + (1024*s0)
        buf6 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_2], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg5_1, buf5, buf4, buf6, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg5_1
        buf7 = buf5; del buf5  # reuse
        # Topologically Sorted Source Nodes: [value_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1, arg11_1, buf7, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg11_1
        ps3 = 1 + s3
        ps4 = 128 + (128*s3)
        buf8 = empty_strided_cuda((128, 8, 1 + s3, 128), (1024 + (1024*s3), 128 + (128*s3), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_2], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s3)
        triton_poi_fused_cat_6.run(arg14_1, buf7, buf8, ps3, s3, ps4, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg14_1
        buf9 = empty_strided_cuda((128, 1, 1, 1), (1, 128, 128, 128), torch.bool)
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, eq_1, all_1], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all]
        triton_red_fused_add_all_clone_eq_masked_fill_7_rnumel = 1 + s0
        triton_red_fused_add_all_clone_eq_masked_fill_7.run(arg2_1, arg6_1, buf9, s0, 128, triton_red_fused_add_all_clone_eq_masked_fill_7_rnumel, grid=grid(128), stream=stream0)
        buf10 = reinterpret_tensor(buf1, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf1  # reuse
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf2, buf4, buf10, 524288, grid=grid(524288), stream=stream0)
        ps5 = 4096 + (4096*s0)
        buf11 = empty_strided_cuda((128, 32, 1 + s0, 128), (4096 + (4096*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf6, buf11, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps6 = 4096 + (4096*s3)
        buf12 = empty_strided_cuda((128, 32, 1 + s3, 128), (4096 + (4096*s3), 128 + (128*s3), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s3)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf8, buf12, ps4, ps6, s3, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps7 = 9 + s0 + ((-1)*((1 + s0) % 8))
        buf13 = empty_strided_cuda((128, 1, 1, 9 + s0 + ((-1)*((1 + s0) % 8))), (9 + s0 + ((-1)*((1 + s0) % 8)), 1, 1152 + ((-128)*((1 + s0) % 8)) + (128*s0), 1), torch.bfloat16)
        buf36 = empty_strided_cuda((128, 1, 1, 9 + s0 + ((-1)*((1 + s0) % 8))), (9 + s0 + ((-1)*((1 + s0) % 8)), 1, 1152 + ((-128)*((1 + s0) % 8)) + (128*s0), 1), torch.bfloat16)
        buf60 = empty_strided_cuda((128, 1, 1, 9 + s0 + ((-1)*((1 + s0) % 8))), (9 + s0 + ((-1)*((1 + s0) % 8)), 1, 1152 + ((-128)*((1 + s0) % 8)) + (128*s0), 1), torch.bfloat16)
        buf83 = empty_strided_cuda((128, 1, 1, 9 + s0 + ((-1)*((1 + s0) % 8))), (9 + s0 + ((-1)*((1 + s0) % 8)), 1, 1152 + ((-128)*((1 + s0) % 8)) + (128*s0), 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output, attn_output_4, attn_output_8, attn_output_12], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 1152 + ((-128)*((1 + s0) % 8)) + (128*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf13, buf36, buf60, buf83, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf14 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf10, buf11, buf12, reinterpret_tensor(buf13, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf12
        buf15 = buf14[0]
        del buf14
        buf19 = reinterpret_tensor(buf10, (128, 4096), (4096, 1), 0); del buf10  # reuse
        # Topologically Sorted Source Nodes: [attn_output_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf15, arg15_1, buf19, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg15_1
        buf21 = reinterpret_tensor(buf15, (128, 1, 4096), (4096, 4096, 1), 0); del buf15  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_6, pow_2, variance_1, add_7, rsqrt_1, hidden_states_7, to_5, hidden_states_8], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.run(arg0_1, arg1_1, buf19, arg16_1, buf21, 128, 4096, grid=grid(128), stream=stream0)
        del arg16_1
        buf22 = empty_strided_cuda((128, 14336), (14336, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf21, arg17_1, buf22, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg17_1
        buf23 = empty_strided_cuda((128, 14336), (14336, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [linear_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf21, arg18_1, buf23, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg18_1
        buf24 = reinterpret_tensor(buf22, (128, 1, 14336), (14336, 14336, 1), 0); del buf22  # reuse
        # Topologically Sorted Source Nodes: [silu, mul_11], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf24, buf23, 1835008, grid=grid(1835008), stream=stream0)
        buf25 = reinterpret_tensor(buf21, (128, 4096), (4096, 1), 0); del buf21  # reuse
        # Topologically Sorted Source Nodes: [down_proj], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf24, arg19_1, buf25, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg19_1
        buf27 = reinterpret_tensor(buf2, (128, 1, 4096), (4096, 4096, 1), 0); del buf2  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_10, pow_3, variance_2, add_9, rsqrt_2, hidden_states_11, to_7, hidden_states_12], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.run(arg0_1, arg1_1, buf19, buf25, arg20_1, buf27, 128, 4096, grid=grid(128), stream=stream0)
        del arg20_1
        buf28 = empty_strided_cuda((128, 4096), (4096, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [query_states_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf27, arg21_1, buf28, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg21_1
        buf29 = buf7; del buf7  # reuse
        # Topologically Sorted Source Nodes: [key_states_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf27, arg22_1, buf29, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg22_1
        buf30 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_7], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg25_1, buf29, buf4, buf30, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg25_1
        buf31 = buf29; del buf29  # reuse
        # Topologically Sorted Source Nodes: [value_states_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf27, arg23_1, buf31, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg23_1
        ps8 = 1 + s5
        ps9 = 128 + (128*s5)
        buf32 = empty_strided_cuda((128, 8, 1 + s5, 128), (1024 + (1024*s5), 128 + (128*s5), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_7], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s5)
        triton_poi_fused_cat_6.run(arg27_1, buf31, buf32, ps8, s5, ps9, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg27_1
        buf33 = reinterpret_tensor(buf27, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf27  # reuse
        # Topologically Sorted Source Nodes: [mul_14, cat_5, mul_15, q_embed_1, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf28, buf4, buf33, 524288, grid=grid(524288), stream=stream0)
        buf34 = buf11; del buf11  # reuse
        # Topologically Sorted Source Nodes: [mul_14, cat_5, mul_15, q_embed_1, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf30, buf34, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps10 = 4096 + (4096*s5)
        buf35 = empty_strided_cuda((128, 32, 1 + s5, 128), (4096 + (4096*s5), 128 + (128*s5), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_14, cat_5, mul_15, q_embed_1, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s5)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf32, buf35, ps9, ps10, s5, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_14, cat_5, mul_15, q_embed_1, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf37 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf33, buf34, buf35, reinterpret_tensor(buf36, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf35
        buf38 = buf37[0]
        del buf37
        buf42 = reinterpret_tensor(buf33, (128, 4096), (4096, 1), 0); del buf33  # reuse
        # Topologically Sorted Source Nodes: [attn_output_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf38, arg28_1, buf42, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg28_1
        buf43 = reinterpret_tensor(buf19, (128, 1, 4096), (4096, 524288, 1), 0); del buf19  # reuse
        buf45 = reinterpret_tensor(buf38, (128, 1, 4096), (4096, 4096, 1), 0); del buf38  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_15, hidden_states_16, pow_4, variance_3, add_13, rsqrt_3, hidden_states_17, to_9, hidden_states_18], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.run(buf43, arg0_1, arg1_1, buf25, buf42, arg29_1, buf45, 128, 4096, grid=grid(128), stream=stream0)
        del arg0_1
        del arg1_1
        del arg29_1
        buf46 = reinterpret_tensor(buf24, (128, 14336), (14336, 1), 0); del buf24  # reuse
        # Topologically Sorted Source Nodes: [linear_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf45, arg30_1, buf46, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg30_1
        buf47 = buf23; del buf23  # reuse
        # Topologically Sorted Source Nodes: [linear_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf45, arg31_1, buf47, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg31_1
        buf48 = reinterpret_tensor(buf46, (128, 1, 14336), (14336, 14336, 1), 0); del buf46  # reuse
        # Topologically Sorted Source Nodes: [silu_1, mul_20], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf48, buf47, 1835008, grid=grid(1835008), stream=stream0)
        buf49 = reinterpret_tensor(buf45, (128, 4096), (4096, 1), 0); del buf45  # reuse
        # Topologically Sorted Source Nodes: [down_proj_1], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf48, arg32_1, buf49, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg32_1
        buf51 = reinterpret_tensor(buf42, (128, 1, 4096), (4096, 4096, 1), 0); del buf42  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20, pow_5, variance_4, add_15, rsqrt_4, hidden_states_21, to_11, hidden_states_22], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf43, buf49, arg33_1, buf51, 128, 4096, grid=grid(128), stream=stream0)
        del arg33_1
        buf52 = buf25; del buf25  # reuse
        # Topologically Sorted Source Nodes: [query_states_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf51, arg34_1, buf52, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg34_1
        buf53 = buf31; del buf31  # reuse
        # Topologically Sorted Source Nodes: [key_states_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf51, arg35_1, buf53, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg35_1
        buf54 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_12], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg37_1, buf53, buf4, buf54, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg37_1
        buf55 = buf53; del buf53  # reuse
        # Topologically Sorted Source Nodes: [value_states_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf51, arg36_1, buf55, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg36_1
        ps11 = 1 + s7
        ps12 = 128 + (128*s7)
        buf56 = empty_strided_cuda((128, 8, 1 + s7, 128), (1024 + (1024*s7), 128 + (128*s7), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_12], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s7)
        triton_poi_fused_cat_6.run(arg39_1, buf55, buf56, ps11, s7, ps12, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg39_1
        buf57 = reinterpret_tensor(buf51, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf51  # reuse
        # Topologically Sorted Source Nodes: [mul_23, cat_9, mul_24, q_embed_2, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf52, buf4, buf57, 524288, grid=grid(524288), stream=stream0)
        buf58 = buf34; del buf34  # reuse
        # Topologically Sorted Source Nodes: [mul_23, cat_9, mul_24, q_embed_2, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf54, buf58, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps13 = 4096 + (4096*s7)
        buf59 = empty_strided_cuda((128, 32, 1 + s7, 128), (4096 + (4096*s7), 128 + (128*s7), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_23, cat_9, mul_24, q_embed_2, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s7)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf56, buf59, ps12, ps13, s7, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_23, cat_9, mul_24, q_embed_2, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf61 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf57, buf58, buf59, reinterpret_tensor(buf60, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf59
        buf62 = buf61[0]
        del buf61
        buf66 = reinterpret_tensor(buf57, (128, 4096), (4096, 1), 0); del buf57  # reuse
        # Topologically Sorted Source Nodes: [attn_output_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf62, arg40_1, buf66, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg40_1
        buf68 = reinterpret_tensor(buf62, (128, 1, 4096), (4096, 4096, 1), 0); del buf62  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_26, pow_6, variance_5, add_19, rsqrt_5, hidden_states_27, to_13, hidden_states_28], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf43, buf49, buf66, arg41_1, buf68, 128, 4096, grid=grid(128), stream=stream0)
        del arg41_1
        buf69 = reinterpret_tensor(buf48, (128, 14336), (14336, 1), 0); del buf48  # reuse
        # Topologically Sorted Source Nodes: [linear_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf68, arg42_1, buf69, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg42_1
        buf70 = buf47; del buf47  # reuse
        # Topologically Sorted Source Nodes: [linear_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf68, arg43_1, buf70, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg43_1
        buf71 = reinterpret_tensor(buf69, (128, 1, 14336), (14336, 14336, 1), 0); del buf69  # reuse
        # Topologically Sorted Source Nodes: [silu_2, mul_29], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf71, buf70, 1835008, grid=grid(1835008), stream=stream0)
        buf72 = reinterpret_tensor(buf68, (128, 4096), (4096, 1), 0); del buf68  # reuse
        # Topologically Sorted Source Nodes: [down_proj_2], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf71, arg44_1, buf72, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg44_1
        buf74 = reinterpret_tensor(buf52, (128, 1, 4096), (4096, 4096, 1), 0); del buf52  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_30, pow_7, variance_6, add_21, rsqrt_6, hidden_states_31, to_15, hidden_states_32], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf43, buf49, buf66, buf72, arg45_1, buf74, 128, 4096, grid=grid(128), stream=stream0)
        del arg45_1
        buf75 = buf28; del buf28  # reuse
        # Topologically Sorted Source Nodes: [query_states_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf74, arg46_1, buf75, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg46_1
        buf76 = buf55; del buf55  # reuse
        # Topologically Sorted Source Nodes: [key_states_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf74, arg47_1, buf76, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg47_1
        buf77 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_17], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg49_1, buf76, buf4, buf77, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg49_1
        buf78 = buf76; del buf76  # reuse
        # Topologically Sorted Source Nodes: [value_states_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf74, arg48_1, buf78, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg48_1
        ps14 = 1 + s9
        ps15 = 128 + (128*s9)
        buf79 = empty_strided_cuda((128, 8, 1 + s9, 128), (1024 + (1024*s9), 128 + (128*s9), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_17], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s9)
        triton_poi_fused_cat_6.run(arg51_1, buf78, buf79, ps14, s9, ps15, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg51_1
        buf80 = reinterpret_tensor(buf74, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf74  # reuse
        # Topologically Sorted Source Nodes: [mul_32, cat_13, mul_33, q_embed_3, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf75, buf4, buf80, 524288, grid=grid(524288), stream=stream0)
        del buf75
        buf81 = buf58; del buf58  # reuse
        # Topologically Sorted Source Nodes: [mul_32, cat_13, mul_33, q_embed_3, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf77, buf81, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps16 = 4096 + (4096*s9)
        buf82 = empty_strided_cuda((128, 32, 1 + s9, 128), (4096 + (4096*s9), 128 + (128*s9), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_32, cat_13, mul_33, q_embed_3, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s9)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf79, buf82, ps15, ps16, s9, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_32, cat_13, mul_33, q_embed_3, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf84 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf80, buf81, buf82, reinterpret_tensor(buf83, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf82
        buf85 = buf84[0]
        del buf84
        buf89 = reinterpret_tensor(buf80, (128, 4096), (4096, 1), 0); del buf80  # reuse
        # Topologically Sorted Source Nodes: [attn_output_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf85, arg52_1, buf89, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg52_1
        buf90 = buf43; del buf43  # reuse
        buf92 = reinterpret_tensor(buf85, (128, 1, 4096), (4096, 4096, 1), 0); del buf85  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_35, hidden_states_36, pow_8, variance_7, add_25, rsqrt_7, hidden_states_37, to_17, hidden_states_38], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf90, buf49, buf66, buf72, buf89, arg53_1, buf92, 128, 4096, grid=grid(128), stream=stream0)
        del arg53_1
        del buf49
        buf93 = reinterpret_tensor(buf71, (128, 14336), (14336, 1), 0); del buf71  # reuse
        # Topologically Sorted Source Nodes: [linear_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf92, arg54_1, buf93, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg54_1
        buf94 = buf70; del buf70  # reuse
        # Topologically Sorted Source Nodes: [linear_26], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf92, arg55_1, buf94, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg55_1
        buf95 = reinterpret_tensor(buf93, (128, 1, 14336), (14336, 14336, 1), 0); del buf93  # reuse
        # Topologically Sorted Source Nodes: [silu_3, mul_38], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf95, buf94, 1835008, grid=grid(1835008), stream=stream0)
        buf96 = reinterpret_tensor(buf92, (128, 4096), (4096, 1), 0); del buf92  # reuse
        # Topologically Sorted Source Nodes: [down_proj_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf95, arg56_1, buf96, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg56_1
        buf98 = reinterpret_tensor(buf89, (128, 1, 4096), (4096, 4096, 1), 0); del buf89  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_40, pow_9, variance_8, add_27, rsqrt_8, hidden_states_41, to_19, hidden_states_42], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf90, buf96, arg57_1, buf98, 128, 4096, grid=grid(128), stream=stream0)
        del arg57_1
        buf99 = buf72; del buf72  # reuse
        # Topologically Sorted Source Nodes: [query_states_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf98, arg58_1, buf99, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg58_1
        buf100 = buf78; del buf78  # reuse
        # Topologically Sorted Source Nodes: [key_states_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf98, arg59_1, buf100, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg59_1
        buf101 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_22], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg61_1, buf100, buf4, buf101, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg61_1
        buf102 = buf100; del buf100  # reuse
        # Topologically Sorted Source Nodes: [value_states_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf98, arg60_1, buf102, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg60_1
        ps17 = 1 + s11
        ps18 = 128 + (128*s11)
        buf103 = empty_strided_cuda((128, 8, 1 + s11, 128), (1024 + (1024*s11), 128 + (128*s11), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_22], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s11)
        triton_poi_fused_cat_6.run(arg63_1, buf102, buf103, ps17, s11, ps18, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg63_1
        buf104 = reinterpret_tensor(buf98, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf98  # reuse
        # Topologically Sorted Source Nodes: [mul_41, cat_17, mul_42, q_embed_4, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf99, buf4, buf104, 524288, grid=grid(524288), stream=stream0)
        buf105 = buf81; del buf81  # reuse
        # Topologically Sorted Source Nodes: [mul_41, cat_17, mul_42, q_embed_4, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf101, buf105, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps19 = 4096 + (4096*s11)
        buf106 = empty_strided_cuda((128, 32, 1 + s11, 128), (4096 + (4096*s11), 128 + (128*s11), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_41, cat_17, mul_42, q_embed_4, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s11)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf103, buf106, ps18, ps19, s11, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        buf107 = buf83; del buf83  # reuse
        buf130 = buf60; del buf60  # reuse
        buf154 = buf36; del buf36  # reuse
        buf177 = buf13; del buf13  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output_16, attn_output_20, attn_output_24, attn_output_28], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 1152 + ((-128)*((1 + s0) % 8)) + (128*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf107, buf130, buf154, buf177, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_41, cat_17, mul_42, q_embed_4, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf108 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf104, buf105, buf106, reinterpret_tensor(buf107, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf106
        buf109 = buf108[0]
        del buf108
        buf113 = reinterpret_tensor(buf104, (128, 4096), (4096, 1), 0); del buf104  # reuse
        # Topologically Sorted Source Nodes: [attn_output_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf109, arg64_1, buf113, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg64_1
        buf115 = reinterpret_tensor(buf109, (128, 1, 4096), (4096, 4096, 1), 0); del buf109  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_46, pow_10, variance_9, add_31, rsqrt_9, hidden_states_47, to_21, hidden_states_48], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf90, buf96, buf113, arg65_1, buf115, 128, 4096, grid=grid(128), stream=stream0)
        del arg65_1
        buf116 = reinterpret_tensor(buf95, (128, 14336), (14336, 1), 0); del buf95  # reuse
        # Topologically Sorted Source Nodes: [linear_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf115, arg66_1, buf116, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg66_1
        buf117 = buf94; del buf94  # reuse
        # Topologically Sorted Source Nodes: [linear_33], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf115, arg67_1, buf117, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg67_1
        buf118 = reinterpret_tensor(buf116, (128, 1, 14336), (14336, 14336, 1), 0); del buf116  # reuse
        # Topologically Sorted Source Nodes: [silu_4, mul_47], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf118, buf117, 1835008, grid=grid(1835008), stream=stream0)
        buf119 = reinterpret_tensor(buf115, (128, 4096), (4096, 1), 0); del buf115  # reuse
        # Topologically Sorted Source Nodes: [down_proj_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf118, arg68_1, buf119, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg68_1
        buf121 = reinterpret_tensor(buf99, (128, 1, 4096), (4096, 4096, 1), 0); del buf99  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_49, hidden_states_50, pow_11, variance_10, add_33, rsqrt_10, hidden_states_51, to_23, hidden_states_52], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf90, buf96, buf113, buf119, arg69_1, buf121, 128, 4096, grid=grid(128), stream=stream0)
        del arg69_1
        buf122 = buf66; del buf66  # reuse
        # Topologically Sorted Source Nodes: [query_states_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf121, arg70_1, buf122, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg70_1
        buf123 = buf102; del buf102  # reuse
        # Topologically Sorted Source Nodes: [key_states_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf121, arg71_1, buf123, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg71_1
        buf124 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_27], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg73_1, buf123, buf4, buf124, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg73_1
        buf125 = buf123; del buf123  # reuse
        # Topologically Sorted Source Nodes: [value_states_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf121, arg72_1, buf125, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg72_1
        ps20 = 1 + s13
        ps21 = 128 + (128*s13)
        buf126 = empty_strided_cuda((128, 8, 1 + s13, 128), (1024 + (1024*s13), 128 + (128*s13), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_27], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s13)
        triton_poi_fused_cat_6.run(arg75_1, buf125, buf126, ps20, s13, ps21, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg75_1
        buf127 = reinterpret_tensor(buf121, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf121  # reuse
        # Topologically Sorted Source Nodes: [mul_50, cat_21, mul_51, q_embed_5, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf122, buf4, buf127, 524288, grid=grid(524288), stream=stream0)
        del buf122
        buf128 = buf105; del buf105  # reuse
        # Topologically Sorted Source Nodes: [mul_50, cat_21, mul_51, q_embed_5, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf124, buf128, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps22 = 4096 + (4096*s13)
        buf129 = empty_strided_cuda((128, 32, 1 + s13, 128), (4096 + (4096*s13), 128 + (128*s13), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_50, cat_21, mul_51, q_embed_5, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s13)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf126, buf129, ps21, ps22, s13, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_50, cat_21, mul_51, q_embed_5, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf131 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf127, buf128, buf129, reinterpret_tensor(buf130, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf129
        buf132 = buf131[0]
        del buf131
        buf136 = reinterpret_tensor(buf127, (128, 4096), (4096, 1), 0); del buf127  # reuse
        # Topologically Sorted Source Nodes: [attn_output_23], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf132, arg76_1, buf136, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg76_1
        buf137 = reinterpret_tensor(buf113, (128, 1, 4096), (4096, 524288, 1), 0); del buf113  # reuse
        buf139 = reinterpret_tensor(buf132, (128, 1, 4096), (4096, 4096, 1), 0); del buf132  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_49, hidden_states_55, hidden_states_56, pow_12, variance_11, add_37, rsqrt_11, hidden_states_57, to_25, hidden_states_58], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.run(buf137, buf90, buf96, buf119, buf136, arg77_1, buf139, 128, 4096, grid=grid(128), stream=stream0)
        del arg77_1
        del buf119
        buf140 = reinterpret_tensor(buf118, (128, 14336), (14336, 1), 0); del buf118  # reuse
        # Topologically Sorted Source Nodes: [linear_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf139, arg78_1, buf140, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg78_1
        buf141 = buf117; del buf117  # reuse
        # Topologically Sorted Source Nodes: [linear_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf139, arg79_1, buf141, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg79_1
        buf142 = reinterpret_tensor(buf140, (128, 1, 14336), (14336, 14336, 1), 0); del buf140  # reuse
        # Topologically Sorted Source Nodes: [silu_5, mul_56], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf142, buf141, 1835008, grid=grid(1835008), stream=stream0)
        buf143 = reinterpret_tensor(buf139, (128, 4096), (4096, 1), 0); del buf139  # reuse
        # Topologically Sorted Source Nodes: [down_proj_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf142, arg80_1, buf143, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg80_1
        buf145 = reinterpret_tensor(buf96, (128, 1, 4096), (4096, 4096, 1), 0); del buf96  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_60, pow_13, variance_12, add_39, rsqrt_12, hidden_states_61, to_27, hidden_states_62], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf137, buf143, arg81_1, buf145, 128, 4096, grid=grid(128), stream=stream0)
        del arg81_1
        buf146 = reinterpret_tensor(buf90, (128, 4096), (4096, 1), 0); del buf90  # reuse
        # Topologically Sorted Source Nodes: [query_states_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf145, arg82_1, buf146, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg82_1
        buf147 = buf125; del buf125  # reuse
        # Topologically Sorted Source Nodes: [key_states_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf145, arg83_1, buf147, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg83_1
        buf148 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_32], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg85_1, buf147, buf4, buf148, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg85_1
        buf149 = buf147; del buf147  # reuse
        # Topologically Sorted Source Nodes: [value_states_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf145, arg84_1, buf149, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg84_1
        ps23 = 1 + s15
        ps24 = 128 + (128*s15)
        buf150 = empty_strided_cuda((128, 8, 1 + s15, 128), (1024 + (1024*s15), 128 + (128*s15), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_32], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s15)
        triton_poi_fused_cat_6.run(arg87_1, buf149, buf150, ps23, s15, ps24, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg87_1
        buf151 = reinterpret_tensor(buf145, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf145  # reuse
        # Topologically Sorted Source Nodes: [mul_59, cat_25, mul_60, q_embed_6, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf146, buf4, buf151, 524288, grid=grid(524288), stream=stream0)
        buf152 = buf128; del buf128  # reuse
        # Topologically Sorted Source Nodes: [mul_59, cat_25, mul_60, q_embed_6, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf148, buf152, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps25 = 4096 + (4096*s15)
        buf153 = empty_strided_cuda((128, 32, 1 + s15, 128), (4096 + (4096*s15), 128 + (128*s15), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_59, cat_25, mul_60, q_embed_6, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s15)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf150, buf153, ps24, ps25, s15, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_59, cat_25, mul_60, q_embed_6, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf155 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf151, buf152, buf153, reinterpret_tensor(buf154, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf153
        buf156 = buf155[0]
        del buf155
        buf160 = reinterpret_tensor(buf151, (128, 4096), (4096, 1), 0); del buf151  # reuse
        # Topologically Sorted Source Nodes: [attn_output_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf156, arg88_1, buf160, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg88_1
        buf162 = reinterpret_tensor(buf156, (128, 1, 4096), (4096, 4096, 1), 0); del buf156  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_66, pow_14, variance_13, add_43, rsqrt_13, hidden_states_67, to_29, hidden_states_68], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf137, buf143, buf160, arg89_1, buf162, 128, 4096, grid=grid(128), stream=stream0)
        del arg89_1
        buf163 = reinterpret_tensor(buf142, (128, 14336), (14336, 1), 0); del buf142  # reuse
        # Topologically Sorted Source Nodes: [linear_46], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf162, arg90_1, buf163, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg90_1
        buf164 = buf141; del buf141  # reuse
        # Topologically Sorted Source Nodes: [linear_47], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf162, arg91_1, buf164, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg91_1
        buf165 = reinterpret_tensor(buf163, (128, 1, 14336), (14336, 14336, 1), 0); del buf163  # reuse
        # Topologically Sorted Source Nodes: [silu_6, mul_65], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf165, buf164, 1835008, grid=grid(1835008), stream=stream0)
        buf166 = reinterpret_tensor(buf162, (128, 4096), (4096, 1), 0); del buf162  # reuse
        # Topologically Sorted Source Nodes: [down_proj_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf165, arg92_1, buf166, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg92_1
        buf168 = reinterpret_tensor(buf146, (128, 1, 4096), (4096, 4096, 1), 0); del buf146  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_69, hidden_states_70, pow_15, variance_14, add_45, rsqrt_14, hidden_states_71, to_31, hidden_states_72], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf137, buf143, buf160, buf166, arg93_1, buf168, 128, 4096, grid=grid(128), stream=stream0)
        del arg93_1
        buf169 = buf136; del buf136  # reuse
        # Topologically Sorted Source Nodes: [query_states_21], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf168, arg94_1, buf169, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg94_1
        buf170 = buf149; del buf149  # reuse
        # Topologically Sorted Source Nodes: [key_states_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf168, arg95_1, buf170, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg95_1
        buf171 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_37], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg97_1, buf170, buf4, buf171, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg97_1
        buf172 = buf170; del buf170  # reuse
        # Topologically Sorted Source Nodes: [value_states_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf168, arg96_1, buf172, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg96_1
        ps26 = 1 + s17
        ps27 = 128 + (128*s17)
        buf173 = empty_strided_cuda((128, 8, 1 + s17, 128), (1024 + (1024*s17), 128 + (128*s17), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_37], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s17)
        triton_poi_fused_cat_6.run(arg99_1, buf172, buf173, ps26, s17, ps27, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg99_1
        buf174 = reinterpret_tensor(buf168, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf168  # reuse
        # Topologically Sorted Source Nodes: [mul_68, cat_29, mul_69, q_embed_7, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf169, buf4, buf174, 524288, grid=grid(524288), stream=stream0)
        del buf169
        buf175 = buf152; del buf152  # reuse
        # Topologically Sorted Source Nodes: [mul_68, cat_29, mul_69, q_embed_7, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf171, buf175, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps28 = 4096 + (4096*s17)
        buf176 = empty_strided_cuda((128, 32, 1 + s17, 128), (4096 + (4096*s17), 128 + (128*s17), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_68, cat_29, mul_69, q_embed_7, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s17)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf173, buf176, ps27, ps28, s17, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_68, cat_29, mul_69, q_embed_7, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf178 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf174, buf175, buf176, reinterpret_tensor(buf177, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf176
        buf179 = buf178[0]
        del buf178
        buf183 = reinterpret_tensor(buf174, (128, 4096), (4096, 1), 0); del buf174  # reuse
        # Topologically Sorted Source Nodes: [attn_output_31], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf179, arg100_1, buf183, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg100_1
        buf184 = buf137; del buf137  # reuse
        buf186 = reinterpret_tensor(buf179, (128, 1, 4096), (4096, 4096, 1), 0); del buf179  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_69, hidden_states_75, hidden_states_76, pow_16, variance_15, add_49, rsqrt_15, hidden_states_77, to_33, hidden_states_78], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf184, buf143, buf160, buf166, buf183, arg101_1, buf186, 128, 4096, grid=grid(128), stream=stream0)
        del arg101_1
        del buf143
        buf187 = reinterpret_tensor(buf165, (128, 14336), (14336, 1), 0); del buf165  # reuse
        # Topologically Sorted Source Nodes: [linear_53], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf186, arg102_1, buf187, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg102_1
        buf188 = buf164; del buf164  # reuse
        # Topologically Sorted Source Nodes: [linear_54], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf186, arg103_1, buf188, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg103_1
        buf189 = reinterpret_tensor(buf187, (128, 1, 14336), (14336, 14336, 1), 0); del buf187  # reuse
        # Topologically Sorted Source Nodes: [silu_7, mul_74], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf189, buf188, 1835008, grid=grid(1835008), stream=stream0)
        buf190 = reinterpret_tensor(buf186, (128, 4096), (4096, 1), 0); del buf186  # reuse
        # Topologically Sorted Source Nodes: [down_proj_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf189, arg104_1, buf190, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg104_1
        buf192 = reinterpret_tensor(buf183, (128, 1, 4096), (4096, 4096, 1), 0); del buf183  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_80, pow_17, variance_16, add_51, rsqrt_16, hidden_states_81, to_35, hidden_states_82], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf184, buf190, arg105_1, buf192, 128, 4096, grid=grid(128), stream=stream0)
        del arg105_1
        buf193 = buf166; del buf166  # reuse
        # Topologically Sorted Source Nodes: [query_states_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf192, arg106_1, buf193, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg106_1
        buf194 = buf172; del buf172  # reuse
        # Topologically Sorted Source Nodes: [key_states_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf192, arg107_1, buf194, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg107_1
        buf195 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_42], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg109_1, buf194, buf4, buf195, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg109_1
        buf196 = buf194; del buf194  # reuse
        # Topologically Sorted Source Nodes: [value_states_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf192, arg108_1, buf196, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg108_1
        ps29 = 1 + s19
        ps30 = 128 + (128*s19)
        buf197 = empty_strided_cuda((128, 8, 1 + s19, 128), (1024 + (1024*s19), 128 + (128*s19), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_42], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s19)
        triton_poi_fused_cat_6.run(arg111_1, buf196, buf197, ps29, s19, ps30, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg111_1
        buf198 = reinterpret_tensor(buf192, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf192  # reuse
        # Topologically Sorted Source Nodes: [mul_77, cat_33, mul_78, q_embed_8, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf193, buf4, buf198, 524288, grid=grid(524288), stream=stream0)
        buf199 = buf175; del buf175  # reuse
        # Topologically Sorted Source Nodes: [mul_77, cat_33, mul_78, q_embed_8, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf195, buf199, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps31 = 4096 + (4096*s19)
        buf200 = empty_strided_cuda((128, 32, 1 + s19, 128), (4096 + (4096*s19), 128 + (128*s19), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_77, cat_33, mul_78, q_embed_8, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s19)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf197, buf200, ps30, ps31, s19, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        buf201 = buf177; del buf177  # reuse
        buf224 = buf154; del buf154  # reuse
        buf248 = buf130; del buf130  # reuse
        buf271 = buf107; del buf107  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output_32, attn_output_36, attn_output_40, attn_output_44], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 1152 + ((-128)*((1 + s0) % 8)) + (128*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf201, buf224, buf248, buf271, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_77, cat_33, mul_78, q_embed_8, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf202 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf198, buf199, buf200, reinterpret_tensor(buf201, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf200
        buf203 = buf202[0]
        del buf202
        buf207 = reinterpret_tensor(buf198, (128, 4096), (4096, 1), 0); del buf198  # reuse
        # Topologically Sorted Source Nodes: [attn_output_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf203, arg112_1, buf207, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg112_1
        buf209 = reinterpret_tensor(buf203, (128, 1, 4096), (4096, 4096, 1), 0); del buf203  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_86, pow_18, variance_17, add_55, rsqrt_17, hidden_states_87, to_37, hidden_states_88], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf184, buf190, buf207, arg113_1, buf209, 128, 4096, grid=grid(128), stream=stream0)
        del arg113_1
        buf210 = reinterpret_tensor(buf189, (128, 14336), (14336, 1), 0); del buf189  # reuse
        # Topologically Sorted Source Nodes: [linear_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf209, arg114_1, buf210, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg114_1
        buf211 = buf188; del buf188  # reuse
        # Topologically Sorted Source Nodes: [linear_61], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf209, arg115_1, buf211, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg115_1
        buf212 = reinterpret_tensor(buf210, (128, 1, 14336), (14336, 14336, 1), 0); del buf210  # reuse
        # Topologically Sorted Source Nodes: [silu_8, mul_83], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf212, buf211, 1835008, grid=grid(1835008), stream=stream0)
        buf213 = reinterpret_tensor(buf209, (128, 4096), (4096, 1), 0); del buf209  # reuse
        # Topologically Sorted Source Nodes: [down_proj_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf212, arg116_1, buf213, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg116_1
        buf215 = reinterpret_tensor(buf193, (128, 1, 4096), (4096, 4096, 1), 0); del buf193  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_89, hidden_states_90, pow_19, variance_18, add_57, rsqrt_18, hidden_states_91, to_39, hidden_states_92], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf184, buf190, buf207, buf213, arg117_1, buf215, 128, 4096, grid=grid(128), stream=stream0)
        del arg117_1
        buf216 = buf160; del buf160  # reuse
        # Topologically Sorted Source Nodes: [query_states_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf215, arg118_1, buf216, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg118_1
        buf217 = buf196; del buf196  # reuse
        # Topologically Sorted Source Nodes: [key_states_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf215, arg119_1, buf217, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg119_1
        buf218 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_47], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg121_1, buf217, buf4, buf218, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg121_1
        buf219 = buf217; del buf217  # reuse
        # Topologically Sorted Source Nodes: [value_states_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf215, arg120_1, buf219, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg120_1
        ps32 = 1 + s21
        ps33 = 128 + (128*s21)
        buf220 = empty_strided_cuda((128, 8, 1 + s21, 128), (1024 + (1024*s21), 128 + (128*s21), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_47], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s21)
        triton_poi_fused_cat_6.run(arg123_1, buf219, buf220, ps32, s21, ps33, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg123_1
        buf221 = reinterpret_tensor(buf215, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf215  # reuse
        # Topologically Sorted Source Nodes: [mul_86, cat_37, mul_87, q_embed_9, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf216, buf4, buf221, 524288, grid=grid(524288), stream=stream0)
        del buf216
        buf222 = buf199; del buf199  # reuse
        # Topologically Sorted Source Nodes: [mul_86, cat_37, mul_87, q_embed_9, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf218, buf222, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps34 = 4096 + (4096*s21)
        buf223 = empty_strided_cuda((128, 32, 1 + s21, 128), (4096 + (4096*s21), 128 + (128*s21), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_86, cat_37, mul_87, q_embed_9, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s21)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf220, buf223, ps33, ps34, s21, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_86, cat_37, mul_87, q_embed_9, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf225 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf221, buf222, buf223, reinterpret_tensor(buf224, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf223
        buf226 = buf225[0]
        del buf225
        buf230 = reinterpret_tensor(buf221, (128, 4096), (4096, 1), 0); del buf221  # reuse
        # Topologically Sorted Source Nodes: [attn_output_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf226, arg124_1, buf230, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg124_1
        buf231 = buf184; del buf184  # reuse
        buf233 = reinterpret_tensor(buf226, (128, 1, 4096), (4096, 4096, 1), 0); del buf226  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_89, hidden_states_95, hidden_states_96, pow_20, variance_19, add_61, rsqrt_19, hidden_states_97, to_41, hidden_states_98], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf231, buf190, buf207, buf213, buf230, arg125_1, buf233, 128, 4096, grid=grid(128), stream=stream0)
        del arg125_1
        del buf190
        buf234 = reinterpret_tensor(buf212, (128, 14336), (14336, 1), 0); del buf212  # reuse
        # Topologically Sorted Source Nodes: [linear_67], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf233, arg126_1, buf234, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg126_1
        buf235 = buf211; del buf211  # reuse
        # Topologically Sorted Source Nodes: [linear_68], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf233, arg127_1, buf235, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg127_1
        buf236 = reinterpret_tensor(buf234, (128, 1, 14336), (14336, 14336, 1), 0); del buf234  # reuse
        # Topologically Sorted Source Nodes: [silu_9, mul_92], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf236, buf235, 1835008, grid=grid(1835008), stream=stream0)
        buf237 = reinterpret_tensor(buf233, (128, 4096), (4096, 1), 0); del buf233  # reuse
        # Topologically Sorted Source Nodes: [down_proj_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf236, arg128_1, buf237, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg128_1
        buf239 = reinterpret_tensor(buf230, (128, 1, 4096), (4096, 4096, 1), 0); del buf230  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_100, pow_21, variance_20, add_63, rsqrt_20, hidden_states_101, to_43, hidden_states_102], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf231, buf237, arg129_1, buf239, 128, 4096, grid=grid(128), stream=stream0)
        del arg129_1
        buf240 = buf213; del buf213  # reuse
        # Topologically Sorted Source Nodes: [query_states_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf239, arg130_1, buf240, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg130_1
        buf241 = buf219; del buf219  # reuse
        # Topologically Sorted Source Nodes: [key_states_50], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf239, arg131_1, buf241, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg131_1
        buf242 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_52], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg133_1, buf241, buf4, buf242, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg133_1
        buf243 = buf241; del buf241  # reuse
        # Topologically Sorted Source Nodes: [value_states_50], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf239, arg132_1, buf243, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg132_1
        ps35 = 1 + s23
        ps36 = 128 + (128*s23)
        buf244 = empty_strided_cuda((128, 8, 1 + s23, 128), (1024 + (1024*s23), 128 + (128*s23), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_52], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s23)
        triton_poi_fused_cat_6.run(arg135_1, buf243, buf244, ps35, s23, ps36, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg135_1
        buf245 = reinterpret_tensor(buf239, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf239  # reuse
        # Topologically Sorted Source Nodes: [mul_95, cat_41, mul_96, q_embed_10, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf240, buf4, buf245, 524288, grid=grid(524288), stream=stream0)
        buf246 = buf222; del buf222  # reuse
        # Topologically Sorted Source Nodes: [mul_95, cat_41, mul_96, q_embed_10, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf242, buf246, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps37 = 4096 + (4096*s23)
        buf247 = empty_strided_cuda((128, 32, 1 + s23, 128), (4096 + (4096*s23), 128 + (128*s23), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_95, cat_41, mul_96, q_embed_10, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s23)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf244, buf247, ps36, ps37, s23, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_95, cat_41, mul_96, q_embed_10, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf249 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf245, buf246, buf247, reinterpret_tensor(buf248, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf247
        buf250 = buf249[0]
        del buf249
        buf254 = reinterpret_tensor(buf245, (128, 4096), (4096, 1), 0); del buf245  # reuse
        # Topologically Sorted Source Nodes: [attn_output_43], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf250, arg136_1, buf254, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg136_1
        buf256 = reinterpret_tensor(buf250, (128, 1, 4096), (4096, 4096, 1), 0); del buf250  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_106, pow_22, variance_21, add_67, rsqrt_21, hidden_states_107, to_45, hidden_states_108], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf231, buf237, buf254, arg137_1, buf256, 128, 4096, grid=grid(128), stream=stream0)
        del arg137_1
        buf257 = reinterpret_tensor(buf236, (128, 14336), (14336, 1), 0); del buf236  # reuse
        # Topologically Sorted Source Nodes: [linear_74], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf256, arg138_1, buf257, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg138_1
        buf258 = buf235; del buf235  # reuse
        # Topologically Sorted Source Nodes: [linear_75], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf256, arg139_1, buf258, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg139_1
        buf259 = reinterpret_tensor(buf257, (128, 1, 14336), (14336, 14336, 1), 0); del buf257  # reuse
        # Topologically Sorted Source Nodes: [silu_10, mul_101], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf259, buf258, 1835008, grid=grid(1835008), stream=stream0)
        buf260 = reinterpret_tensor(buf256, (128, 4096), (4096, 1), 0); del buf256  # reuse
        # Topologically Sorted Source Nodes: [down_proj_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf259, arg140_1, buf260, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg140_1
        buf262 = reinterpret_tensor(buf240, (128, 1, 4096), (4096, 4096, 1), 0); del buf240  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_109, hidden_states_110, pow_23, variance_22, add_69, rsqrt_22, hidden_states_111, to_47, hidden_states_112], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf231, buf237, buf254, buf260, arg141_1, buf262, 128, 4096, grid=grid(128), stream=stream0)
        del arg141_1
        buf263 = buf207; del buf207  # reuse
        # Topologically Sorted Source Nodes: [query_states_33], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf262, arg142_1, buf263, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg142_1
        buf264 = buf243; del buf243  # reuse
        # Topologically Sorted Source Nodes: [key_states_55], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf262, arg143_1, buf264, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg143_1
        buf265 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_57], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg145_1, buf264, buf4, buf265, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg145_1
        buf266 = buf264; del buf264  # reuse
        # Topologically Sorted Source Nodes: [value_states_55], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf262, arg144_1, buf266, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg144_1
        ps38 = 1 + s25
        ps39 = 128 + (128*s25)
        buf267 = empty_strided_cuda((128, 8, 1 + s25, 128), (1024 + (1024*s25), 128 + (128*s25), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_57], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s25)
        triton_poi_fused_cat_6.run(arg147_1, buf266, buf267, ps38, s25, ps39, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg147_1
        buf268 = reinterpret_tensor(buf262, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf262  # reuse
        # Topologically Sorted Source Nodes: [mul_104, cat_45, mul_105, q_embed_11, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf263, buf4, buf268, 524288, grid=grid(524288), stream=stream0)
        del buf263
        buf269 = buf246; del buf246  # reuse
        # Topologically Sorted Source Nodes: [mul_104, cat_45, mul_105, q_embed_11, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf265, buf269, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps40 = 4096 + (4096*s25)
        buf270 = empty_strided_cuda((128, 32, 1 + s25, 128), (4096 + (4096*s25), 128 + (128*s25), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_104, cat_45, mul_105, q_embed_11, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s25)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf267, buf270, ps39, ps40, s25, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_104, cat_45, mul_105, q_embed_11, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf272 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf268, buf269, buf270, reinterpret_tensor(buf271, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf270
        buf273 = buf272[0]
        del buf272
        buf277 = reinterpret_tensor(buf268, (128, 4096), (4096, 1), 0); del buf268  # reuse
        # Topologically Sorted Source Nodes: [attn_output_47], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf273, arg148_1, buf277, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg148_1
        buf278 = buf231; del buf231  # reuse
        buf280 = reinterpret_tensor(buf273, (128, 1, 4096), (4096, 4096, 1), 0); del buf273  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_109, hidden_states_115, hidden_states_116, pow_24, variance_23, add_73, rsqrt_23, hidden_states_117, to_49, hidden_states_118], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf278, buf237, buf254, buf260, buf277, arg149_1, buf280, 128, 4096, grid=grid(128), stream=stream0)
        del arg149_1
        del buf237
        buf281 = reinterpret_tensor(buf259, (128, 14336), (14336, 1), 0); del buf259  # reuse
        # Topologically Sorted Source Nodes: [linear_81], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf280, arg150_1, buf281, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg150_1
        buf282 = buf258; del buf258  # reuse
        # Topologically Sorted Source Nodes: [linear_82], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf280, arg151_1, buf282, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg151_1
        buf283 = reinterpret_tensor(buf281, (128, 1, 14336), (14336, 14336, 1), 0); del buf281  # reuse
        # Topologically Sorted Source Nodes: [silu_11, mul_110], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf283, buf282, 1835008, grid=grid(1835008), stream=stream0)
        buf284 = reinterpret_tensor(buf280, (128, 4096), (4096, 1), 0); del buf280  # reuse
        # Topologically Sorted Source Nodes: [down_proj_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf283, arg152_1, buf284, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg152_1
        buf286 = reinterpret_tensor(buf277, (128, 1, 4096), (4096, 4096, 1), 0); del buf277  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_120, pow_25, variance_24, add_75, rsqrt_24, hidden_states_121, to_51, hidden_states_122], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf278, buf284, arg153_1, buf286, 128, 4096, grid=grid(128), stream=stream0)
        del arg153_1
        buf287 = buf260; del buf260  # reuse
        # Topologically Sorted Source Nodes: [query_states_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf286, arg154_1, buf287, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg154_1
        buf288 = buf266; del buf266  # reuse
        # Topologically Sorted Source Nodes: [key_states_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf286, arg155_1, buf288, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg155_1
        buf289 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_62], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg157_1, buf288, buf4, buf289, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg157_1
        buf290 = buf288; del buf288  # reuse
        # Topologically Sorted Source Nodes: [value_states_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf286, arg156_1, buf290, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg156_1
        ps41 = 1 + s27
        ps42 = 128 + (128*s27)
        buf291 = empty_strided_cuda((128, 8, 1 + s27, 128), (1024 + (1024*s27), 128 + (128*s27), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_62], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s27)
        triton_poi_fused_cat_6.run(arg159_1, buf290, buf291, ps41, s27, ps42, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg159_1
        buf292 = reinterpret_tensor(buf286, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf286  # reuse
        # Topologically Sorted Source Nodes: [mul_113, cat_49, mul_114, q_embed_12, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf287, buf4, buf292, 524288, grid=grid(524288), stream=stream0)
        buf293 = buf269; del buf269  # reuse
        # Topologically Sorted Source Nodes: [mul_113, cat_49, mul_114, q_embed_12, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf289, buf293, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps43 = 4096 + (4096*s27)
        buf294 = empty_strided_cuda((128, 32, 1 + s27, 128), (4096 + (4096*s27), 128 + (128*s27), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_113, cat_49, mul_114, q_embed_12, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s27)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf291, buf294, ps42, ps43, s27, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        buf295 = buf271; del buf271  # reuse
        buf318 = buf248; del buf248  # reuse
        buf342 = buf224; del buf224  # reuse
        buf365 = buf201; del buf201  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output_48, attn_output_52, attn_output_56, attn_output_60], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 1152 + ((-128)*((1 + s0) % 8)) + (128*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf295, buf318, buf342, buf365, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_113, cat_49, mul_114, q_embed_12, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf296 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf292, buf293, buf294, reinterpret_tensor(buf295, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf294
        buf297 = buf296[0]
        del buf296
        buf301 = reinterpret_tensor(buf292, (128, 4096), (4096, 1), 0); del buf292  # reuse
        # Topologically Sorted Source Nodes: [attn_output_51], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf297, arg160_1, buf301, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg160_1
        buf303 = reinterpret_tensor(buf297, (128, 1, 4096), (4096, 4096, 1), 0); del buf297  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_126, pow_26, variance_25, add_79, rsqrt_25, hidden_states_127, to_53, hidden_states_128], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf278, buf284, buf301, arg161_1, buf303, 128, 4096, grid=grid(128), stream=stream0)
        del arg161_1
        buf304 = reinterpret_tensor(buf283, (128, 14336), (14336, 1), 0); del buf283  # reuse
        # Topologically Sorted Source Nodes: [linear_88], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf303, arg162_1, buf304, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg162_1
        buf305 = buf282; del buf282  # reuse
        # Topologically Sorted Source Nodes: [linear_89], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf303, arg163_1, buf305, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg163_1
        buf306 = reinterpret_tensor(buf304, (128, 1, 14336), (14336, 14336, 1), 0); del buf304  # reuse
        # Topologically Sorted Source Nodes: [silu_12, mul_119], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf306, buf305, 1835008, grid=grid(1835008), stream=stream0)
        buf307 = reinterpret_tensor(buf303, (128, 4096), (4096, 1), 0); del buf303  # reuse
        # Topologically Sorted Source Nodes: [down_proj_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf306, arg164_1, buf307, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg164_1
        buf309 = reinterpret_tensor(buf287, (128, 1, 4096), (4096, 4096, 1), 0); del buf287  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_129, hidden_states_130, pow_27, variance_26, add_81, rsqrt_26, hidden_states_131, to_55, hidden_states_132], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf278, buf284, buf301, buf307, arg165_1, buf309, 128, 4096, grid=grid(128), stream=stream0)
        del arg165_1
        buf310 = buf254; del buf254  # reuse
        # Topologically Sorted Source Nodes: [query_states_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf309, arg166_1, buf310, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg166_1
        buf311 = buf290; del buf290  # reuse
        # Topologically Sorted Source Nodes: [key_states_65], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf309, arg167_1, buf311, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg167_1
        buf312 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_67], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg169_1, buf311, buf4, buf312, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg169_1
        buf313 = buf311; del buf311  # reuse
        # Topologically Sorted Source Nodes: [value_states_65], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf309, arg168_1, buf313, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg168_1
        ps44 = 1 + s29
        ps45 = 128 + (128*s29)
        buf314 = empty_strided_cuda((128, 8, 1 + s29, 128), (1024 + (1024*s29), 128 + (128*s29), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_67], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s29)
        triton_poi_fused_cat_6.run(arg171_1, buf313, buf314, ps44, s29, ps45, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg171_1
        buf315 = reinterpret_tensor(buf309, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf309  # reuse
        # Topologically Sorted Source Nodes: [mul_122, cat_53, mul_123, q_embed_13, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf310, buf4, buf315, 524288, grid=grid(524288), stream=stream0)
        del buf310
        buf316 = buf293; del buf293  # reuse
        # Topologically Sorted Source Nodes: [mul_122, cat_53, mul_123, q_embed_13, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf312, buf316, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps46 = 4096 + (4096*s29)
        buf317 = empty_strided_cuda((128, 32, 1 + s29, 128), (4096 + (4096*s29), 128 + (128*s29), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_122, cat_53, mul_123, q_embed_13, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s29)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf314, buf317, ps45, ps46, s29, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_122, cat_53, mul_123, q_embed_13, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf319 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf315, buf316, buf317, reinterpret_tensor(buf318, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf317
        buf320 = buf319[0]
        del buf319
        buf324 = reinterpret_tensor(buf315, (128, 4096), (4096, 1), 0); del buf315  # reuse
        # Topologically Sorted Source Nodes: [attn_output_55], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf320, arg172_1, buf324, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg172_1
        buf325 = buf278; del buf278  # reuse
        buf327 = reinterpret_tensor(buf320, (128, 1, 4096), (4096, 4096, 1), 0); del buf320  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_129, hidden_states_135, hidden_states_136, pow_28, variance_27, add_85, rsqrt_27, hidden_states_137, to_57, hidden_states_138], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf325, buf284, buf301, buf307, buf324, arg173_1, buf327, 128, 4096, grid=grid(128), stream=stream0)
        del arg173_1
        del buf284
        buf328 = reinterpret_tensor(buf306, (128, 14336), (14336, 1), 0); del buf306  # reuse
        # Topologically Sorted Source Nodes: [linear_95], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf327, arg174_1, buf328, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg174_1
        buf329 = buf305; del buf305  # reuse
        # Topologically Sorted Source Nodes: [linear_96], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf327, arg175_1, buf329, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg175_1
        buf330 = reinterpret_tensor(buf328, (128, 1, 14336), (14336, 14336, 1), 0); del buf328  # reuse
        # Topologically Sorted Source Nodes: [silu_13, mul_128], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf330, buf329, 1835008, grid=grid(1835008), stream=stream0)
        buf331 = reinterpret_tensor(buf327, (128, 4096), (4096, 1), 0); del buf327  # reuse
        # Topologically Sorted Source Nodes: [down_proj_13], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf330, arg176_1, buf331, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg176_1
        buf333 = reinterpret_tensor(buf324, (128, 1, 4096), (4096, 4096, 1), 0); del buf324  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_140, pow_29, variance_28, add_87, rsqrt_28, hidden_states_141, to_59, hidden_states_142], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf325, buf331, arg177_1, buf333, 128, 4096, grid=grid(128), stream=stream0)
        del arg177_1
        buf334 = buf307; del buf307  # reuse
        # Topologically Sorted Source Nodes: [query_states_42], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf333, arg178_1, buf334, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg178_1
        buf335 = buf313; del buf313  # reuse
        # Topologically Sorted Source Nodes: [key_states_70], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf333, arg179_1, buf335, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg179_1
        buf336 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_72], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg181_1, buf335, buf4, buf336, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg181_1
        buf337 = buf335; del buf335  # reuse
        # Topologically Sorted Source Nodes: [value_states_70], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf333, arg180_1, buf337, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg180_1
        ps47 = 1 + s31
        ps48 = 128 + (128*s31)
        buf338 = empty_strided_cuda((128, 8, 1 + s31, 128), (1024 + (1024*s31), 128 + (128*s31), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_72], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s31)
        triton_poi_fused_cat_6.run(arg183_1, buf337, buf338, ps47, s31, ps48, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg183_1
        buf339 = reinterpret_tensor(buf333, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf333  # reuse
        # Topologically Sorted Source Nodes: [mul_131, cat_57, mul_132, q_embed_14, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf334, buf4, buf339, 524288, grid=grid(524288), stream=stream0)
        buf340 = buf316; del buf316  # reuse
        # Topologically Sorted Source Nodes: [mul_131, cat_57, mul_132, q_embed_14, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf336, buf340, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps49 = 4096 + (4096*s31)
        buf341 = empty_strided_cuda((128, 32, 1 + s31, 128), (4096 + (4096*s31), 128 + (128*s31), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_131, cat_57, mul_132, q_embed_14, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s31)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf338, buf341, ps48, ps49, s31, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_131, cat_57, mul_132, q_embed_14, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf343 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf339, buf340, buf341, reinterpret_tensor(buf342, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf341
        buf344 = buf343[0]
        del buf343
        buf348 = reinterpret_tensor(buf339, (128, 4096), (4096, 1), 0); del buf339  # reuse
        # Topologically Sorted Source Nodes: [attn_output_59], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf344, arg184_1, buf348, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg184_1
        buf350 = reinterpret_tensor(buf344, (128, 1, 4096), (4096, 4096, 1), 0); del buf344  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_146, pow_30, variance_29, add_91, rsqrt_29, hidden_states_147, to_61, hidden_states_148], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf325, buf331, buf348, arg185_1, buf350, 128, 4096, grid=grid(128), stream=stream0)
        del arg185_1
        buf351 = reinterpret_tensor(buf330, (128, 14336), (14336, 1), 0); del buf330  # reuse
        # Topologically Sorted Source Nodes: [linear_102], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf350, arg186_1, buf351, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg186_1
        buf352 = buf329; del buf329  # reuse
        # Topologically Sorted Source Nodes: [linear_103], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf350, arg187_1, buf352, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg187_1
        buf353 = reinterpret_tensor(buf351, (128, 1, 14336), (14336, 14336, 1), 0); del buf351  # reuse
        # Topologically Sorted Source Nodes: [silu_14, mul_137], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf353, buf352, 1835008, grid=grid(1835008), stream=stream0)
        buf354 = reinterpret_tensor(buf350, (128, 4096), (4096, 1), 0); del buf350  # reuse
        # Topologically Sorted Source Nodes: [down_proj_14], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf353, arg188_1, buf354, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg188_1
        buf356 = reinterpret_tensor(buf334, (128, 1, 4096), (4096, 4096, 1), 0); del buf334  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_149, hidden_states_150, pow_31, variance_30, add_93, rsqrt_30, hidden_states_151, to_63, hidden_states_152], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf325, buf331, buf348, buf354, arg189_1, buf356, 128, 4096, grid=grid(128), stream=stream0)
        del arg189_1
        buf357 = buf301; del buf301  # reuse
        # Topologically Sorted Source Nodes: [query_states_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf356, arg190_1, buf357, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg190_1
        buf358 = buf337; del buf337  # reuse
        # Topologically Sorted Source Nodes: [key_states_75], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf356, arg191_1, buf358, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg191_1
        buf359 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_77], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg193_1, buf358, buf4, buf359, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg193_1
        buf360 = buf358; del buf358  # reuse
        # Topologically Sorted Source Nodes: [value_states_75], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf356, arg192_1, buf360, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg192_1
        ps50 = 1 + s33
        ps51 = 128 + (128*s33)
        buf361 = empty_strided_cuda((128, 8, 1 + s33, 128), (1024 + (1024*s33), 128 + (128*s33), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_77], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s33)
        triton_poi_fused_cat_6.run(arg195_1, buf360, buf361, ps50, s33, ps51, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg195_1
        buf362 = reinterpret_tensor(buf356, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf356  # reuse
        # Topologically Sorted Source Nodes: [mul_140, cat_61, mul_141, q_embed_15, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf357, buf4, buf362, 524288, grid=grid(524288), stream=stream0)
        del buf357
        buf363 = buf340; del buf340  # reuse
        # Topologically Sorted Source Nodes: [mul_140, cat_61, mul_141, q_embed_15, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf359, buf363, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps52 = 4096 + (4096*s33)
        buf364 = empty_strided_cuda((128, 32, 1 + s33, 128), (4096 + (4096*s33), 128 + (128*s33), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_140, cat_61, mul_141, q_embed_15, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s33)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf361, buf364, ps51, ps52, s33, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_140, cat_61, mul_141, q_embed_15, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf366 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf362, buf363, buf364, reinterpret_tensor(buf365, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf364
        buf367 = buf366[0]
        del buf366
        buf371 = reinterpret_tensor(buf362, (128, 4096), (4096, 1), 0); del buf362  # reuse
        # Topologically Sorted Source Nodes: [attn_output_63], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf367, arg196_1, buf371, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg196_1
        buf372 = buf325; del buf325  # reuse
        buf374 = reinterpret_tensor(buf367, (128, 1, 4096), (4096, 4096, 1), 0); del buf367  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_149, hidden_states_155, hidden_states_156, pow_32, variance_31, add_97, rsqrt_31, hidden_states_157, to_65, hidden_states_158], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf372, buf331, buf348, buf354, buf371, arg197_1, buf374, 128, 4096, grid=grid(128), stream=stream0)
        del arg197_1
        del buf331
        buf375 = reinterpret_tensor(buf353, (128, 14336), (14336, 1), 0); del buf353  # reuse
        # Topologically Sorted Source Nodes: [linear_109], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf374, arg198_1, buf375, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg198_1
        buf376 = buf352; del buf352  # reuse
        # Topologically Sorted Source Nodes: [linear_110], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf374, arg199_1, buf376, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg199_1
        buf377 = reinterpret_tensor(buf375, (128, 1, 14336), (14336, 14336, 1), 0); del buf375  # reuse
        # Topologically Sorted Source Nodes: [silu_15, mul_146], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf377, buf376, 1835008, grid=grid(1835008), stream=stream0)
        buf378 = reinterpret_tensor(buf374, (128, 4096), (4096, 1), 0); del buf374  # reuse
        # Topologically Sorted Source Nodes: [down_proj_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf377, arg200_1, buf378, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg200_1
        buf380 = reinterpret_tensor(buf371, (128, 1, 4096), (4096, 4096, 1), 0); del buf371  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_160, pow_33, variance_32, add_99, rsqrt_32, hidden_states_161, to_67, hidden_states_162], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf372, buf378, arg201_1, buf380, 128, 4096, grid=grid(128), stream=stream0)
        del arg201_1
        buf381 = buf354; del buf354  # reuse
        # Topologically Sorted Source Nodes: [query_states_48], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf380, arg202_1, buf381, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg202_1
        buf382 = buf360; del buf360  # reuse
        # Topologically Sorted Source Nodes: [key_states_80], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf380, arg203_1, buf382, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg203_1
        buf383 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_82], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg205_1, buf382, buf4, buf383, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg205_1
        buf384 = buf382; del buf382  # reuse
        # Topologically Sorted Source Nodes: [value_states_80], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf380, arg204_1, buf384, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg204_1
        ps53 = 1 + s35
        ps54 = 128 + (128*s35)
        buf385 = empty_strided_cuda((128, 8, 1 + s35, 128), (1024 + (1024*s35), 128 + (128*s35), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_82], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s35)
        triton_poi_fused_cat_6.run(arg207_1, buf384, buf385, ps53, s35, ps54, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg207_1
        buf386 = reinterpret_tensor(buf380, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf380  # reuse
        # Topologically Sorted Source Nodes: [mul_149, cat_65, mul_150, q_embed_16, attn_output_64], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf381, buf4, buf386, 524288, grid=grid(524288), stream=stream0)
        buf387 = buf363; del buf363  # reuse
        # Topologically Sorted Source Nodes: [mul_149, cat_65, mul_150, q_embed_16, attn_output_64], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf383, buf387, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps55 = 4096 + (4096*s35)
        buf388 = empty_strided_cuda((128, 32, 1 + s35, 128), (4096 + (4096*s35), 128 + (128*s35), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_149, cat_65, mul_150, q_embed_16, attn_output_64], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s35)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf385, buf388, ps54, ps55, s35, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        buf389 = buf365; del buf365  # reuse
        buf412 = buf342; del buf342  # reuse
        buf436 = buf318; del buf318  # reuse
        buf459 = buf295; del buf295  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output_64, attn_output_68, attn_output_72, attn_output_76], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 1152 + ((-128)*((1 + s0) % 8)) + (128*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf389, buf412, buf436, buf459, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_149, cat_65, mul_150, q_embed_16, attn_output_64], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf390 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf386, buf387, buf388, reinterpret_tensor(buf389, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf388
        buf391 = buf390[0]
        del buf390
        buf395 = reinterpret_tensor(buf386, (128, 4096), (4096, 1), 0); del buf386  # reuse
        # Topologically Sorted Source Nodes: [attn_output_67], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf391, arg208_1, buf395, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg208_1
        buf397 = reinterpret_tensor(buf391, (128, 1, 4096), (4096, 4096, 1), 0); del buf391  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_165, hidden_states_166, pow_34, variance_33, add_103, rsqrt_33, hidden_states_167, to_69, hidden_states_168], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf372, buf378, buf395, arg209_1, buf397, 128, 4096, grid=grid(128), stream=stream0)
        del arg209_1
        buf398 = reinterpret_tensor(buf377, (128, 14336), (14336, 1), 0); del buf377  # reuse
        # Topologically Sorted Source Nodes: [linear_116], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf397, arg210_1, buf398, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg210_1
        buf399 = buf376; del buf376  # reuse
        # Topologically Sorted Source Nodes: [linear_117], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf397, arg211_1, buf399, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg211_1
        buf400 = reinterpret_tensor(buf398, (128, 1, 14336), (14336, 14336, 1), 0); del buf398  # reuse
        # Topologically Sorted Source Nodes: [silu_16, mul_155], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf400, buf399, 1835008, grid=grid(1835008), stream=stream0)
        buf401 = reinterpret_tensor(buf397, (128, 4096), (4096, 1), 0); del buf397  # reuse
        # Topologically Sorted Source Nodes: [down_proj_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf400, arg212_1, buf401, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg212_1
        buf403 = reinterpret_tensor(buf381, (128, 1, 4096), (4096, 4096, 1), 0); del buf381  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_165, hidden_states_169, hidden_states_170, pow_35, variance_34, add_105, rsqrt_34, hidden_states_171, to_71, hidden_states_172], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf372, buf378, buf395, buf401, arg213_1, buf403, 128, 4096, grid=grid(128), stream=stream0)
        del arg213_1
        buf404 = buf348; del buf348  # reuse
        # Topologically Sorted Source Nodes: [query_states_51], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf403, arg214_1, buf404, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg214_1
        buf405 = buf384; del buf384  # reuse
        # Topologically Sorted Source Nodes: [key_states_85], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf403, arg215_1, buf405, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg215_1
        buf406 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_87], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg217_1, buf405, buf4, buf406, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg217_1
        buf407 = buf405; del buf405  # reuse
        # Topologically Sorted Source Nodes: [value_states_85], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf403, arg216_1, buf407, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg216_1
        ps56 = 1 + s37
        ps57 = 128 + (128*s37)
        buf408 = empty_strided_cuda((128, 8, 1 + s37, 128), (1024 + (1024*s37), 128 + (128*s37), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_87], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s37)
        triton_poi_fused_cat_6.run(arg219_1, buf407, buf408, ps56, s37, ps57, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg219_1
        buf409 = reinterpret_tensor(buf403, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf403  # reuse
        # Topologically Sorted Source Nodes: [mul_158, cat_69, mul_159, q_embed_17, attn_output_68], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf404, buf4, buf409, 524288, grid=grid(524288), stream=stream0)
        del buf404
        buf410 = buf387; del buf387  # reuse
        # Topologically Sorted Source Nodes: [mul_158, cat_69, mul_159, q_embed_17, attn_output_68], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf406, buf410, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps58 = 4096 + (4096*s37)
        buf411 = empty_strided_cuda((128, 32, 1 + s37, 128), (4096 + (4096*s37), 128 + (128*s37), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_158, cat_69, mul_159, q_embed_17, attn_output_68], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s37)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf408, buf411, ps57, ps58, s37, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_158, cat_69, mul_159, q_embed_17, attn_output_68], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf413 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf409, buf410, buf411, reinterpret_tensor(buf412, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf411
        buf414 = buf413[0]
        del buf413
        buf418 = reinterpret_tensor(buf409, (128, 4096), (4096, 1), 0); del buf409  # reuse
        # Topologically Sorted Source Nodes: [attn_output_71], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf414, arg220_1, buf418, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg220_1
        buf419 = buf372; del buf372  # reuse
        buf421 = reinterpret_tensor(buf414, (128, 1, 4096), (4096, 4096, 1), 0); del buf414  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_165, hidden_states_169, hidden_states_175, hidden_states_176, pow_36, variance_35, add_109, rsqrt_35, hidden_states_177, to_73, hidden_states_178], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf419, buf378, buf395, buf401, buf418, arg221_1, buf421, 128, 4096, grid=grid(128), stream=stream0)
        del arg221_1
        del buf378
        buf422 = reinterpret_tensor(buf400, (128, 14336), (14336, 1), 0); del buf400  # reuse
        # Topologically Sorted Source Nodes: [linear_123], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf421, arg222_1, buf422, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg222_1
        buf423 = buf399; del buf399  # reuse
        # Topologically Sorted Source Nodes: [linear_124], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf421, arg223_1, buf423, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg223_1
        buf424 = reinterpret_tensor(buf422, (128, 1, 14336), (14336, 14336, 1), 0); del buf422  # reuse
        # Topologically Sorted Source Nodes: [silu_17, mul_164], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf424, buf423, 1835008, grid=grid(1835008), stream=stream0)
        buf425 = reinterpret_tensor(buf421, (128, 4096), (4096, 1), 0); del buf421  # reuse
        # Topologically Sorted Source Nodes: [down_proj_17], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf424, arg224_1, buf425, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg224_1
        buf427 = reinterpret_tensor(buf418, (128, 1, 4096), (4096, 4096, 1), 0); del buf418  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_179, hidden_states_180, pow_37, variance_36, add_111, rsqrt_36, hidden_states_181, to_75, hidden_states_182], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf419, buf425, arg225_1, buf427, 128, 4096, grid=grid(128), stream=stream0)
        del arg225_1
        buf428 = buf401; del buf401  # reuse
        # Topologically Sorted Source Nodes: [query_states_54], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf427, arg226_1, buf428, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg226_1
        buf429 = buf407; del buf407  # reuse
        # Topologically Sorted Source Nodes: [key_states_90], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf427, arg227_1, buf429, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg227_1
        buf430 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_92], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg229_1, buf429, buf4, buf430, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg229_1
        buf431 = buf429; del buf429  # reuse
        # Topologically Sorted Source Nodes: [value_states_90], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf427, arg228_1, buf431, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg228_1
        ps59 = 1 + s39
        ps60 = 128 + (128*s39)
        buf432 = empty_strided_cuda((128, 8, 1 + s39, 128), (1024 + (1024*s39), 128 + (128*s39), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_92], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s39)
        triton_poi_fused_cat_6.run(arg231_1, buf431, buf432, ps59, s39, ps60, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg231_1
        buf433 = reinterpret_tensor(buf427, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf427  # reuse
        # Topologically Sorted Source Nodes: [mul_167, cat_73, mul_168, q_embed_18, attn_output_72], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf428, buf4, buf433, 524288, grid=grid(524288), stream=stream0)
        buf434 = buf410; del buf410  # reuse
        # Topologically Sorted Source Nodes: [mul_167, cat_73, mul_168, q_embed_18, attn_output_72], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf430, buf434, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps61 = 4096 + (4096*s39)
        buf435 = empty_strided_cuda((128, 32, 1 + s39, 128), (4096 + (4096*s39), 128 + (128*s39), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_167, cat_73, mul_168, q_embed_18, attn_output_72], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s39)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf432, buf435, ps60, ps61, s39, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_167, cat_73, mul_168, q_embed_18, attn_output_72], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf437 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf433, buf434, buf435, reinterpret_tensor(buf436, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf435
        buf438 = buf437[0]
        del buf437
        buf442 = reinterpret_tensor(buf433, (128, 4096), (4096, 1), 0); del buf433  # reuse
        # Topologically Sorted Source Nodes: [attn_output_75], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf438, arg232_1, buf442, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg232_1
        buf444 = reinterpret_tensor(buf438, (128, 1, 4096), (4096, 4096, 1), 0); del buf438  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_179, hidden_states_185, hidden_states_186, pow_38, variance_37, add_115, rsqrt_37, hidden_states_187, to_77, hidden_states_188], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf419, buf425, buf442, arg233_1, buf444, 128, 4096, grid=grid(128), stream=stream0)
        del arg233_1
        buf445 = reinterpret_tensor(buf424, (128, 14336), (14336, 1), 0); del buf424  # reuse
        # Topologically Sorted Source Nodes: [linear_130], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf444, arg234_1, buf445, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg234_1
        buf446 = buf423; del buf423  # reuse
        # Topologically Sorted Source Nodes: [linear_131], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf444, arg235_1, buf446, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg235_1
        buf447 = reinterpret_tensor(buf445, (128, 1, 14336), (14336, 14336, 1), 0); del buf445  # reuse
        # Topologically Sorted Source Nodes: [silu_18, mul_173], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf447, buf446, 1835008, grid=grid(1835008), stream=stream0)
        buf448 = reinterpret_tensor(buf444, (128, 4096), (4096, 1), 0); del buf444  # reuse
        # Topologically Sorted Source Nodes: [down_proj_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf447, arg236_1, buf448, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg236_1
        buf450 = reinterpret_tensor(buf428, (128, 1, 4096), (4096, 4096, 1), 0); del buf428  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_179, hidden_states_185, hidden_states_189, hidden_states_190, pow_39, variance_38, add_117, rsqrt_38, hidden_states_191, to_79, hidden_states_192], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf419, buf425, buf442, buf448, arg237_1, buf450, 128, 4096, grid=grid(128), stream=stream0)
        del arg237_1
        buf451 = buf395; del buf395  # reuse
        # Topologically Sorted Source Nodes: [query_states_57], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf450, arg238_1, buf451, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg238_1
        buf452 = buf431; del buf431  # reuse
        # Topologically Sorted Source Nodes: [key_states_95], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf450, arg239_1, buf452, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg239_1
        buf453 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_97], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg241_1, buf452, buf4, buf453, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg241_1
        buf454 = buf452; del buf452  # reuse
        # Topologically Sorted Source Nodes: [value_states_95], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf450, arg240_1, buf454, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg240_1
        ps62 = 1 + s41
        ps63 = 128 + (128*s41)
        buf455 = empty_strided_cuda((128, 8, 1 + s41, 128), (1024 + (1024*s41), 128 + (128*s41), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_97], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s41)
        triton_poi_fused_cat_6.run(arg243_1, buf454, buf455, ps62, s41, ps63, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg243_1
        buf456 = reinterpret_tensor(buf450, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf450  # reuse
        # Topologically Sorted Source Nodes: [mul_176, cat_77, mul_177, q_embed_19, attn_output_76], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf451, buf4, buf456, 524288, grid=grid(524288), stream=stream0)
        del buf451
        buf457 = buf434; del buf434  # reuse
        # Topologically Sorted Source Nodes: [mul_176, cat_77, mul_177, q_embed_19, attn_output_76], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf453, buf457, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps64 = 4096 + (4096*s41)
        buf458 = empty_strided_cuda((128, 32, 1 + s41, 128), (4096 + (4096*s41), 128 + (128*s41), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_176, cat_77, mul_177, q_embed_19, attn_output_76], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s41)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf455, buf458, ps63, ps64, s41, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_176, cat_77, mul_177, q_embed_19, attn_output_76], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf460 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf456, buf457, buf458, reinterpret_tensor(buf459, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf458
        buf461 = buf460[0]
        del buf460
        buf465 = reinterpret_tensor(buf456, (128, 4096), (4096, 1), 0); del buf456  # reuse
        # Topologically Sorted Source Nodes: [attn_output_79], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf461, arg244_1, buf465, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg244_1
        buf466 = buf419; del buf419  # reuse
        buf468 = reinterpret_tensor(buf461, (128, 1, 4096), (4096, 4096, 1), 0); del buf461  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_179, hidden_states_185, hidden_states_189, hidden_states_195, hidden_states_196, pow_40, variance_39, add_121, rsqrt_39, hidden_states_197, to_81, hidden_states_198], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf466, buf425, buf442, buf448, buf465, arg245_1, buf468, 128, 4096, grid=grid(128), stream=stream0)
        del arg245_1
        del buf425
        buf469 = reinterpret_tensor(buf447, (128, 14336), (14336, 1), 0); del buf447  # reuse
        # Topologically Sorted Source Nodes: [linear_137], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf468, arg246_1, buf469, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg246_1
        buf470 = buf446; del buf446  # reuse
        # Topologically Sorted Source Nodes: [linear_138], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf468, arg247_1, buf470, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg247_1
        buf471 = reinterpret_tensor(buf469, (128, 1, 14336), (14336, 14336, 1), 0); del buf469  # reuse
        # Topologically Sorted Source Nodes: [silu_19, mul_182], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf471, buf470, 1835008, grid=grid(1835008), stream=stream0)
        buf472 = reinterpret_tensor(buf468, (128, 4096), (4096, 1), 0); del buf468  # reuse
        # Topologically Sorted Source Nodes: [down_proj_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf471, arg248_1, buf472, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg248_1
        buf474 = reinterpret_tensor(buf465, (128, 1, 4096), (4096, 4096, 1), 0); del buf465  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_199, hidden_states_200, pow_41, variance_40, add_123, rsqrt_40, hidden_states_201, to_83, hidden_states_202], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf466, buf472, arg249_1, buf474, 128, 4096, grid=grid(128), stream=stream0)
        del arg249_1
        buf475 = buf448; del buf448  # reuse
        # Topologically Sorted Source Nodes: [query_states_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf474, arg250_1, buf475, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg250_1
        buf476 = buf454; del buf454  # reuse
        # Topologically Sorted Source Nodes: [key_states_100], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf474, arg251_1, buf476, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg251_1
        buf477 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_102], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg253_1, buf476, buf4, buf477, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg253_1
        buf478 = buf476; del buf476  # reuse
        # Topologically Sorted Source Nodes: [value_states_100], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf474, arg252_1, buf478, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg252_1
        ps65 = 1 + s43
        ps66 = 128 + (128*s43)
        buf479 = empty_strided_cuda((128, 8, 1 + s43, 128), (1024 + (1024*s43), 128 + (128*s43), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_102], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s43)
        triton_poi_fused_cat_6.run(arg255_1, buf478, buf479, ps65, s43, ps66, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg255_1
        buf480 = reinterpret_tensor(buf474, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf474  # reuse
        # Topologically Sorted Source Nodes: [mul_185, cat_81, mul_186, q_embed_20, attn_output_80], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf475, buf4, buf480, 524288, grid=grid(524288), stream=stream0)
        buf481 = buf457; del buf457  # reuse
        # Topologically Sorted Source Nodes: [mul_185, cat_81, mul_186, q_embed_20, attn_output_80], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf477, buf481, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps67 = 4096 + (4096*s43)
        buf482 = empty_strided_cuda((128, 32, 1 + s43, 128), (4096 + (4096*s43), 128 + (128*s43), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_185, cat_81, mul_186, q_embed_20, attn_output_80], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s43)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf479, buf482, ps66, ps67, s43, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        buf483 = buf459; del buf459  # reuse
        buf506 = buf436; del buf436  # reuse
        buf530 = buf412; del buf412  # reuse
        buf553 = buf389; del buf389  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output_80, attn_output_84, attn_output_88, attn_output_92], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 1152 + ((-128)*((1 + s0) % 8)) + (128*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf483, buf506, buf530, buf553, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_185, cat_81, mul_186, q_embed_20, attn_output_80], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf484 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf480, buf481, buf482, reinterpret_tensor(buf483, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf482
        buf485 = buf484[0]
        del buf484
        buf489 = reinterpret_tensor(buf480, (128, 4096), (4096, 1), 0); del buf480  # reuse
        # Topologically Sorted Source Nodes: [attn_output_83], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf485, arg256_1, buf489, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg256_1
        buf491 = reinterpret_tensor(buf485, (128, 1, 4096), (4096, 4096, 1), 0); del buf485  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_199, hidden_states_205, hidden_states_206, pow_42, variance_41, add_127, rsqrt_41, hidden_states_207, to_85, hidden_states_208], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf466, buf472, buf489, arg257_1, buf491, 128, 4096, grid=grid(128), stream=stream0)
        del arg257_1
        buf492 = reinterpret_tensor(buf471, (128, 14336), (14336, 1), 0); del buf471  # reuse
        # Topologically Sorted Source Nodes: [linear_144], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf491, arg258_1, buf492, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg258_1
        buf493 = buf470; del buf470  # reuse
        # Topologically Sorted Source Nodes: [linear_145], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf491, arg259_1, buf493, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg259_1
        buf494 = reinterpret_tensor(buf492, (128, 1, 14336), (14336, 14336, 1), 0); del buf492  # reuse
        # Topologically Sorted Source Nodes: [silu_20, mul_191], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf494, buf493, 1835008, grid=grid(1835008), stream=stream0)
        buf495 = reinterpret_tensor(buf491, (128, 4096), (4096, 1), 0); del buf491  # reuse
        # Topologically Sorted Source Nodes: [down_proj_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf494, arg260_1, buf495, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg260_1
        buf497 = reinterpret_tensor(buf475, (128, 1, 4096), (4096, 4096, 1), 0); del buf475  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_199, hidden_states_205, hidden_states_209, hidden_states_210, pow_43, variance_42, add_129, rsqrt_42, hidden_states_211, to_87, hidden_states_212], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf466, buf472, buf489, buf495, arg261_1, buf497, 128, 4096, grid=grid(128), stream=stream0)
        del arg261_1
        buf498 = buf442; del buf442  # reuse
        # Topologically Sorted Source Nodes: [query_states_63], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf497, arg262_1, buf498, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg262_1
        buf499 = buf478; del buf478  # reuse
        # Topologically Sorted Source Nodes: [key_states_105], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf497, arg263_1, buf499, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg263_1
        buf500 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_107], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg265_1, buf499, buf4, buf500, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg265_1
        buf501 = buf499; del buf499  # reuse
        # Topologically Sorted Source Nodes: [value_states_105], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf497, arg264_1, buf501, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg264_1
        ps68 = 1 + s45
        ps69 = 128 + (128*s45)
        buf502 = empty_strided_cuda((128, 8, 1 + s45, 128), (1024 + (1024*s45), 128 + (128*s45), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_107], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s45)
        triton_poi_fused_cat_6.run(arg267_1, buf501, buf502, ps68, s45, ps69, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg267_1
        buf503 = reinterpret_tensor(buf497, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf497  # reuse
        # Topologically Sorted Source Nodes: [mul_194, cat_85, mul_195, q_embed_21, attn_output_84], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf498, buf4, buf503, 524288, grid=grid(524288), stream=stream0)
        del buf498
        buf504 = buf481; del buf481  # reuse
        # Topologically Sorted Source Nodes: [mul_194, cat_85, mul_195, q_embed_21, attn_output_84], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf500, buf504, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps70 = 4096 + (4096*s45)
        buf505 = empty_strided_cuda((128, 32, 1 + s45, 128), (4096 + (4096*s45), 128 + (128*s45), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_194, cat_85, mul_195, q_embed_21, attn_output_84], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s45)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf502, buf505, ps69, ps70, s45, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_194, cat_85, mul_195, q_embed_21, attn_output_84], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf507 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf503, buf504, buf505, reinterpret_tensor(buf506, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf505
        buf508 = buf507[0]
        del buf507
        buf512 = reinterpret_tensor(buf503, (128, 4096), (4096, 1), 0); del buf503  # reuse
        # Topologically Sorted Source Nodes: [attn_output_87], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf508, arg268_1, buf512, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg268_1
        buf513 = buf466; del buf466  # reuse
        buf515 = reinterpret_tensor(buf508, (128, 1, 4096), (4096, 4096, 1), 0); del buf508  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_199, hidden_states_205, hidden_states_209, hidden_states_215, hidden_states_216, pow_44, variance_43, add_133, rsqrt_43, hidden_states_217, to_89, hidden_states_218], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf513, buf472, buf489, buf495, buf512, arg269_1, buf515, 128, 4096, grid=grid(128), stream=stream0)
        del arg269_1
        del buf472
        buf516 = reinterpret_tensor(buf494, (128, 14336), (14336, 1), 0); del buf494  # reuse
        # Topologically Sorted Source Nodes: [linear_151], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf515, arg270_1, buf516, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg270_1
        buf517 = buf493; del buf493  # reuse
        # Topologically Sorted Source Nodes: [linear_152], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf515, arg271_1, buf517, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg271_1
        buf518 = reinterpret_tensor(buf516, (128, 1, 14336), (14336, 14336, 1), 0); del buf516  # reuse
        # Topologically Sorted Source Nodes: [silu_21, mul_200], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf518, buf517, 1835008, grid=grid(1835008), stream=stream0)
        buf519 = reinterpret_tensor(buf515, (128, 4096), (4096, 1), 0); del buf515  # reuse
        # Topologically Sorted Source Nodes: [down_proj_21], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf518, arg272_1, buf519, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg272_1
        buf521 = reinterpret_tensor(buf512, (128, 1, 4096), (4096, 4096, 1), 0); del buf512  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_219, hidden_states_220, pow_45, variance_44, add_135, rsqrt_44, hidden_states_221, to_91, hidden_states_222], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf513, buf519, arg273_1, buf521, 128, 4096, grid=grid(128), stream=stream0)
        del arg273_1
        buf522 = buf495; del buf495  # reuse
        # Topologically Sorted Source Nodes: [query_states_66], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf521, arg274_1, buf522, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg274_1
        buf523 = buf501; del buf501  # reuse
        # Topologically Sorted Source Nodes: [key_states_110], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf521, arg275_1, buf523, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg275_1
        buf524 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_112], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg277_1, buf523, buf4, buf524, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg277_1
        buf525 = buf523; del buf523  # reuse
        # Topologically Sorted Source Nodes: [value_states_110], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf521, arg276_1, buf525, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg276_1
        ps71 = 1 + s47
        ps72 = 128 + (128*s47)
        buf526 = empty_strided_cuda((128, 8, 1 + s47, 128), (1024 + (1024*s47), 128 + (128*s47), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_112], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s47)
        triton_poi_fused_cat_6.run(arg279_1, buf525, buf526, ps71, s47, ps72, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg279_1
        buf527 = reinterpret_tensor(buf521, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf521  # reuse
        # Topologically Sorted Source Nodes: [mul_203, cat_89, mul_204, q_embed_22, attn_output_88], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf522, buf4, buf527, 524288, grid=grid(524288), stream=stream0)
        buf528 = buf504; del buf504  # reuse
        # Topologically Sorted Source Nodes: [mul_203, cat_89, mul_204, q_embed_22, attn_output_88], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf524, buf528, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps73 = 4096 + (4096*s47)
        buf529 = empty_strided_cuda((128, 32, 1 + s47, 128), (4096 + (4096*s47), 128 + (128*s47), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_203, cat_89, mul_204, q_embed_22, attn_output_88], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s47)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf526, buf529, ps72, ps73, s47, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_203, cat_89, mul_204, q_embed_22, attn_output_88], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf531 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf527, buf528, buf529, reinterpret_tensor(buf530, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf529
        buf532 = buf531[0]
        del buf531
        buf536 = reinterpret_tensor(buf527, (128, 4096), (4096, 1), 0); del buf527  # reuse
        # Topologically Sorted Source Nodes: [attn_output_91], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf532, arg280_1, buf536, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg280_1
        buf538 = reinterpret_tensor(buf532, (128, 1, 4096), (4096, 4096, 1), 0); del buf532  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_219, hidden_states_225, hidden_states_226, pow_46, variance_45, add_139, rsqrt_45, hidden_states_227, to_93, hidden_states_228], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf513, buf519, buf536, arg281_1, buf538, 128, 4096, grid=grid(128), stream=stream0)
        del arg281_1
        buf539 = reinterpret_tensor(buf518, (128, 14336), (14336, 1), 0); del buf518  # reuse
        # Topologically Sorted Source Nodes: [linear_158], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf538, arg282_1, buf539, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg282_1
        buf540 = buf517; del buf517  # reuse
        # Topologically Sorted Source Nodes: [linear_159], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf538, arg283_1, buf540, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg283_1
        buf541 = reinterpret_tensor(buf539, (128, 1, 14336), (14336, 14336, 1), 0); del buf539  # reuse
        # Topologically Sorted Source Nodes: [silu_22, mul_209], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf541, buf540, 1835008, grid=grid(1835008), stream=stream0)
        buf542 = reinterpret_tensor(buf538, (128, 4096), (4096, 1), 0); del buf538  # reuse
        # Topologically Sorted Source Nodes: [down_proj_22], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf541, arg284_1, buf542, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg284_1
        buf544 = reinterpret_tensor(buf522, (128, 1, 4096), (4096, 4096, 1), 0); del buf522  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_219, hidden_states_225, hidden_states_229, hidden_states_230, pow_47, variance_46, add_141, rsqrt_46, hidden_states_231, to_95, hidden_states_232], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf513, buf519, buf536, buf542, arg285_1, buf544, 128, 4096, grid=grid(128), stream=stream0)
        del arg285_1
        buf545 = buf489; del buf489  # reuse
        # Topologically Sorted Source Nodes: [query_states_69], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf544, arg286_1, buf545, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg286_1
        buf546 = buf525; del buf525  # reuse
        # Topologically Sorted Source Nodes: [key_states_115], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf544, arg287_1, buf546, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg287_1
        buf547 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_117], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg289_1, buf546, buf4, buf547, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg289_1
        buf548 = buf546; del buf546  # reuse
        # Topologically Sorted Source Nodes: [value_states_115], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf544, arg288_1, buf548, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg288_1
        ps74 = 1 + s49
        ps75 = 128 + (128*s49)
        buf549 = empty_strided_cuda((128, 8, 1 + s49, 128), (1024 + (1024*s49), 128 + (128*s49), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_117], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s49)
        triton_poi_fused_cat_6.run(arg291_1, buf548, buf549, ps74, s49, ps75, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg291_1
        buf550 = reinterpret_tensor(buf544, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf544  # reuse
        # Topologically Sorted Source Nodes: [mul_212, cat_93, mul_213, q_embed_23, attn_output_92], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf545, buf4, buf550, 524288, grid=grid(524288), stream=stream0)
        del buf545
        buf551 = buf528; del buf528  # reuse
        # Topologically Sorted Source Nodes: [mul_212, cat_93, mul_213, q_embed_23, attn_output_92], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf547, buf551, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps76 = 4096 + (4096*s49)
        buf552 = empty_strided_cuda((128, 32, 1 + s49, 128), (4096 + (4096*s49), 128 + (128*s49), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_212, cat_93, mul_213, q_embed_23, attn_output_92], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s49)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf549, buf552, ps75, ps76, s49, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_212, cat_93, mul_213, q_embed_23, attn_output_92], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf554 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf550, buf551, buf552, reinterpret_tensor(buf553, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf552
        buf555 = buf554[0]
        del buf554
        buf559 = reinterpret_tensor(buf550, (128, 4096), (4096, 1), 0); del buf550  # reuse
        # Topologically Sorted Source Nodes: [attn_output_95], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf555, arg292_1, buf559, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg292_1
        buf560 = buf513; del buf513  # reuse
        buf562 = reinterpret_tensor(buf555, (128, 1, 4096), (4096, 4096, 1), 0); del buf555  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_219, hidden_states_225, hidden_states_229, hidden_states_235, hidden_states_236, pow_48, variance_47, add_145, rsqrt_47, hidden_states_237, to_97, hidden_states_238], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf560, buf519, buf536, buf542, buf559, arg293_1, buf562, 128, 4096, grid=grid(128), stream=stream0)
        del arg293_1
        del buf519
        buf563 = reinterpret_tensor(buf541, (128, 14336), (14336, 1), 0); del buf541  # reuse
        # Topologically Sorted Source Nodes: [linear_165], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf562, arg294_1, buf563, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg294_1
        buf564 = buf540; del buf540  # reuse
        # Topologically Sorted Source Nodes: [linear_166], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf562, arg295_1, buf564, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg295_1
        buf565 = reinterpret_tensor(buf563, (128, 1, 14336), (14336, 14336, 1), 0); del buf563  # reuse
        # Topologically Sorted Source Nodes: [silu_23, mul_218], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf565, buf564, 1835008, grid=grid(1835008), stream=stream0)
        buf566 = reinterpret_tensor(buf562, (128, 4096), (4096, 1), 0); del buf562  # reuse
        # Topologically Sorted Source Nodes: [down_proj_23], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf565, arg296_1, buf566, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg296_1
        buf568 = reinterpret_tensor(buf559, (128, 1, 4096), (4096, 4096, 1), 0); del buf559  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_240, pow_49, variance_48, add_147, rsqrt_48, hidden_states_241, to_99, hidden_states_242], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf560, buf566, arg297_1, buf568, 128, 4096, grid=grid(128), stream=stream0)
        del arg297_1
        buf569 = buf542; del buf542  # reuse
        # Topologically Sorted Source Nodes: [query_states_72], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf568, arg298_1, buf569, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg298_1
        buf570 = buf548; del buf548  # reuse
        # Topologically Sorted Source Nodes: [key_states_120], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf568, arg299_1, buf570, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg299_1
        buf571 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_122], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg301_1, buf570, buf4, buf571, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg301_1
        buf572 = buf570; del buf570  # reuse
        # Topologically Sorted Source Nodes: [value_states_120], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf568, arg300_1, buf572, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg300_1
        ps77 = 1 + s51
        ps78 = 128 + (128*s51)
        buf573 = empty_strided_cuda((128, 8, 1 + s51, 128), (1024 + (1024*s51), 128 + (128*s51), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_122], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s51)
        triton_poi_fused_cat_6.run(arg303_1, buf572, buf573, ps77, s51, ps78, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg303_1
        buf574 = reinterpret_tensor(buf568, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf568  # reuse
        # Topologically Sorted Source Nodes: [mul_221, cat_97, mul_222, q_embed_24, attn_output_96], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf569, buf4, buf574, 524288, grid=grid(524288), stream=stream0)
        buf575 = buf551; del buf551  # reuse
        # Topologically Sorted Source Nodes: [mul_221, cat_97, mul_222, q_embed_24, attn_output_96], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf571, buf575, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps79 = 4096 + (4096*s51)
        buf576 = empty_strided_cuda((128, 32, 1 + s51, 128), (4096 + (4096*s51), 128 + (128*s51), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_221, cat_97, mul_222, q_embed_24, attn_output_96], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s51)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf573, buf576, ps78, ps79, s51, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        buf577 = buf553; del buf553  # reuse
        buf600 = buf530; del buf530  # reuse
        buf624 = buf506; del buf506  # reuse
        buf647 = buf483; del buf483  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output_96, attn_output_100, attn_output_104, attn_output_108], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 1152 + ((-128)*((1 + s0) % 8)) + (128*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf577, buf600, buf624, buf647, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_221, cat_97, mul_222, q_embed_24, attn_output_96], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf578 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf574, buf575, buf576, reinterpret_tensor(buf577, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf576
        buf579 = buf578[0]
        del buf578
        buf583 = reinterpret_tensor(buf574, (128, 4096), (4096, 1), 0); del buf574  # reuse
        # Topologically Sorted Source Nodes: [attn_output_99], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf579, arg304_1, buf583, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg304_1
        buf585 = reinterpret_tensor(buf579, (128, 1, 4096), (4096, 4096, 1), 0); del buf579  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_245, hidden_states_246, pow_50, variance_49, add_151, rsqrt_49, hidden_states_247, to_101, hidden_states_248], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf560, buf566, buf583, arg305_1, buf585, 128, 4096, grid=grid(128), stream=stream0)
        del arg305_1
        buf586 = reinterpret_tensor(buf565, (128, 14336), (14336, 1), 0); del buf565  # reuse
        # Topologically Sorted Source Nodes: [linear_172], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf585, arg306_1, buf586, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg306_1
        buf587 = buf564; del buf564  # reuse
        # Topologically Sorted Source Nodes: [linear_173], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf585, arg307_1, buf587, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg307_1
        buf588 = reinterpret_tensor(buf586, (128, 1, 14336), (14336, 14336, 1), 0); del buf586  # reuse
        # Topologically Sorted Source Nodes: [silu_24, mul_227], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf588, buf587, 1835008, grid=grid(1835008), stream=stream0)
        buf589 = reinterpret_tensor(buf585, (128, 4096), (4096, 1), 0); del buf585  # reuse
        # Topologically Sorted Source Nodes: [down_proj_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf588, arg308_1, buf589, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg308_1
        buf591 = reinterpret_tensor(buf569, (128, 1, 4096), (4096, 4096, 1), 0); del buf569  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_245, hidden_states_249, hidden_states_250, pow_51, variance_50, add_153, rsqrt_50, hidden_states_251, to_103, hidden_states_252], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf560, buf566, buf583, buf589, arg309_1, buf591, 128, 4096, grid=grid(128), stream=stream0)
        del arg309_1
        buf592 = buf536; del buf536  # reuse
        # Topologically Sorted Source Nodes: [query_states_75], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf591, arg310_1, buf592, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg310_1
        buf593 = buf572; del buf572  # reuse
        # Topologically Sorted Source Nodes: [key_states_125], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf591, arg311_1, buf593, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg311_1
        buf594 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_127], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg313_1, buf593, buf4, buf594, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg313_1
        buf595 = buf593; del buf593  # reuse
        # Topologically Sorted Source Nodes: [value_states_125], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf591, arg312_1, buf595, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg312_1
        ps80 = 1 + s53
        ps81 = 128 + (128*s53)
        buf596 = empty_strided_cuda((128, 8, 1 + s53, 128), (1024 + (1024*s53), 128 + (128*s53), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_127], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s53)
        triton_poi_fused_cat_6.run(arg315_1, buf595, buf596, ps80, s53, ps81, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg315_1
        buf597 = reinterpret_tensor(buf591, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf591  # reuse
        # Topologically Sorted Source Nodes: [mul_230, cat_101, mul_231, q_embed_25, attn_output_100], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf592, buf4, buf597, 524288, grid=grid(524288), stream=stream0)
        del buf592
        buf598 = buf575; del buf575  # reuse
        # Topologically Sorted Source Nodes: [mul_230, cat_101, mul_231, q_embed_25, attn_output_100], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf594, buf598, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps82 = 4096 + (4096*s53)
        buf599 = empty_strided_cuda((128, 32, 1 + s53, 128), (4096 + (4096*s53), 128 + (128*s53), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_230, cat_101, mul_231, q_embed_25, attn_output_100], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s53)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf596, buf599, ps81, ps82, s53, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_230, cat_101, mul_231, q_embed_25, attn_output_100], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf601 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf597, buf598, buf599, reinterpret_tensor(buf600, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf599
        buf602 = buf601[0]
        del buf601
        buf606 = reinterpret_tensor(buf597, (128, 4096), (4096, 1), 0); del buf597  # reuse
        # Topologically Sorted Source Nodes: [attn_output_103], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf602, arg316_1, buf606, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg316_1
        buf607 = buf560; del buf560  # reuse
        buf609 = reinterpret_tensor(buf602, (128, 1, 4096), (4096, 4096, 1), 0); del buf602  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_245, hidden_states_249, hidden_states_255, hidden_states_256, pow_52, variance_51, add_157, rsqrt_51, hidden_states_257, to_105, hidden_states_258], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf607, buf566, buf583, buf589, buf606, arg317_1, buf609, 128, 4096, grid=grid(128), stream=stream0)
        del arg317_1
        del buf566
        buf610 = reinterpret_tensor(buf588, (128, 14336), (14336, 1), 0); del buf588  # reuse
        # Topologically Sorted Source Nodes: [linear_179], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf609, arg318_1, buf610, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg318_1
        buf611 = buf587; del buf587  # reuse
        # Topologically Sorted Source Nodes: [linear_180], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf609, arg319_1, buf611, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg319_1
        buf612 = reinterpret_tensor(buf610, (128, 1, 14336), (14336, 14336, 1), 0); del buf610  # reuse
        # Topologically Sorted Source Nodes: [silu_25, mul_236], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf612, buf611, 1835008, grid=grid(1835008), stream=stream0)
        buf613 = reinterpret_tensor(buf609, (128, 4096), (4096, 1), 0); del buf609  # reuse
        # Topologically Sorted Source Nodes: [down_proj_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf612, arg320_1, buf613, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg320_1
        buf615 = reinterpret_tensor(buf606, (128, 1, 4096), (4096, 4096, 1), 0); del buf606  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_259, hidden_states_260, pow_53, variance_52, add_159, rsqrt_52, hidden_states_261, to_107, hidden_states_262], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf607, buf613, arg321_1, buf615, 128, 4096, grid=grid(128), stream=stream0)
        del arg321_1
        buf616 = buf589; del buf589  # reuse
        # Topologically Sorted Source Nodes: [query_states_78], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf615, arg322_1, buf616, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg322_1
        buf617 = buf595; del buf595  # reuse
        # Topologically Sorted Source Nodes: [key_states_130], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf615, arg323_1, buf617, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg323_1
        buf618 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_132], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg325_1, buf617, buf4, buf618, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg325_1
        buf619 = buf617; del buf617  # reuse
        # Topologically Sorted Source Nodes: [value_states_130], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf615, arg324_1, buf619, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg324_1
        ps83 = 1 + s55
        ps84 = 128 + (128*s55)
        buf620 = empty_strided_cuda((128, 8, 1 + s55, 128), (1024 + (1024*s55), 128 + (128*s55), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_132], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s55)
        triton_poi_fused_cat_6.run(arg327_1, buf619, buf620, ps83, s55, ps84, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg327_1
        buf621 = reinterpret_tensor(buf615, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf615  # reuse
        # Topologically Sorted Source Nodes: [mul_239, cat_105, mul_240, q_embed_26, attn_output_104], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf616, buf4, buf621, 524288, grid=grid(524288), stream=stream0)
        buf622 = buf598; del buf598  # reuse
        # Topologically Sorted Source Nodes: [mul_239, cat_105, mul_240, q_embed_26, attn_output_104], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf618, buf622, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps85 = 4096 + (4096*s55)
        buf623 = empty_strided_cuda((128, 32, 1 + s55, 128), (4096 + (4096*s55), 128 + (128*s55), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_239, cat_105, mul_240, q_embed_26, attn_output_104], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s55)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf620, buf623, ps84, ps85, s55, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_239, cat_105, mul_240, q_embed_26, attn_output_104], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf625 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf621, buf622, buf623, reinterpret_tensor(buf624, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf623
        buf626 = buf625[0]
        del buf625
        buf630 = reinterpret_tensor(buf621, (128, 4096), (4096, 1), 0); del buf621  # reuse
        # Topologically Sorted Source Nodes: [attn_output_107], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf626, arg328_1, buf630, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg328_1
        buf632 = reinterpret_tensor(buf626, (128, 1, 4096), (4096, 4096, 1), 0); del buf626  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_259, hidden_states_265, hidden_states_266, pow_54, variance_53, add_163, rsqrt_53, hidden_states_267, to_109, hidden_states_268], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf607, buf613, buf630, arg329_1, buf632, 128, 4096, grid=grid(128), stream=stream0)
        del arg329_1
        buf633 = reinterpret_tensor(buf612, (128, 14336), (14336, 1), 0); del buf612  # reuse
        # Topologically Sorted Source Nodes: [linear_186], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf632, arg330_1, buf633, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg330_1
        buf634 = buf611; del buf611  # reuse
        # Topologically Sorted Source Nodes: [linear_187], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf632, arg331_1, buf634, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg331_1
        buf635 = reinterpret_tensor(buf633, (128, 1, 14336), (14336, 14336, 1), 0); del buf633  # reuse
        # Topologically Sorted Source Nodes: [silu_26, mul_245], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf635, buf634, 1835008, grid=grid(1835008), stream=stream0)
        buf636 = reinterpret_tensor(buf632, (128, 4096), (4096, 1), 0); del buf632  # reuse
        # Topologically Sorted Source Nodes: [down_proj_26], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf635, arg332_1, buf636, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg332_1
        buf638 = reinterpret_tensor(buf616, (128, 1, 4096), (4096, 4096, 1), 0); del buf616  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_259, hidden_states_265, hidden_states_269, hidden_states_270, pow_55, variance_54, add_165, rsqrt_54, hidden_states_271, to_111, hidden_states_272], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf607, buf613, buf630, buf636, arg333_1, buf638, 128, 4096, grid=grid(128), stream=stream0)
        del arg333_1
        buf639 = buf583; del buf583  # reuse
        # Topologically Sorted Source Nodes: [query_states_81], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf638, arg334_1, buf639, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg334_1
        buf640 = buf619; del buf619  # reuse
        # Topologically Sorted Source Nodes: [key_states_135], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf638, arg335_1, buf640, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg335_1
        buf641 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_137], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg337_1, buf640, buf4, buf641, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg337_1
        buf642 = buf640; del buf640  # reuse
        # Topologically Sorted Source Nodes: [value_states_135], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf638, arg336_1, buf642, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg336_1
        ps86 = 1 + s57
        ps87 = 128 + (128*s57)
        buf643 = empty_strided_cuda((128, 8, 1 + s57, 128), (1024 + (1024*s57), 128 + (128*s57), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_137], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s57)
        triton_poi_fused_cat_6.run(arg339_1, buf642, buf643, ps86, s57, ps87, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg339_1
        buf644 = reinterpret_tensor(buf638, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf638  # reuse
        # Topologically Sorted Source Nodes: [mul_248, cat_109, mul_249, q_embed_27, attn_output_108], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf639, buf4, buf644, 524288, grid=grid(524288), stream=stream0)
        del buf639
        buf645 = buf622; del buf622  # reuse
        # Topologically Sorted Source Nodes: [mul_248, cat_109, mul_249, q_embed_27, attn_output_108], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf641, buf645, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps88 = 4096 + (4096*s57)
        buf646 = empty_strided_cuda((128, 32, 1 + s57, 128), (4096 + (4096*s57), 128 + (128*s57), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_248, cat_109, mul_249, q_embed_27, attn_output_108], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s57)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf643, buf646, ps87, ps88, s57, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_248, cat_109, mul_249, q_embed_27, attn_output_108], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf648 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf644, buf645, buf646, reinterpret_tensor(buf647, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf646
        buf649 = buf648[0]
        del buf648
        buf653 = reinterpret_tensor(buf644, (128, 4096), (4096, 1), 0); del buf644  # reuse
        # Topologically Sorted Source Nodes: [attn_output_111], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf649, arg340_1, buf653, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg340_1
        buf654 = buf607; del buf607  # reuse
        buf656 = reinterpret_tensor(buf649, (128, 1, 4096), (4096, 4096, 1), 0); del buf649  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_259, hidden_states_265, hidden_states_269, hidden_states_275, hidden_states_276, pow_56, variance_55, add_169, rsqrt_55, hidden_states_277, to_113, hidden_states_278], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf654, buf613, buf630, buf636, buf653, arg341_1, buf656, 128, 4096, grid=grid(128), stream=stream0)
        del arg341_1
        del buf613
        buf657 = reinterpret_tensor(buf635, (128, 14336), (14336, 1), 0); del buf635  # reuse
        # Topologically Sorted Source Nodes: [linear_193], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf656, arg342_1, buf657, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg342_1
        buf658 = buf634; del buf634  # reuse
        # Topologically Sorted Source Nodes: [linear_194], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf656, arg343_1, buf658, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg343_1
        buf659 = reinterpret_tensor(buf657, (128, 1, 14336), (14336, 14336, 1), 0); del buf657  # reuse
        # Topologically Sorted Source Nodes: [silu_27, mul_254], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf659, buf658, 1835008, grid=grid(1835008), stream=stream0)
        buf660 = reinterpret_tensor(buf656, (128, 4096), (4096, 1), 0); del buf656  # reuse
        # Topologically Sorted Source Nodes: [down_proj_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf659, arg344_1, buf660, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg344_1
        buf662 = reinterpret_tensor(buf653, (128, 1, 4096), (4096, 4096, 1), 0); del buf653  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_279, hidden_states_280, pow_57, variance_56, add_171, rsqrt_56, hidden_states_281, to_115, hidden_states_282], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf654, buf660, arg345_1, buf662, 128, 4096, grid=grid(128), stream=stream0)
        del arg345_1
        buf663 = buf636; del buf636  # reuse
        # Topologically Sorted Source Nodes: [query_states_84], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf662, arg346_1, buf663, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg346_1
        buf664 = buf642; del buf642  # reuse
        # Topologically Sorted Source Nodes: [key_states_140], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf662, arg347_1, buf664, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg347_1
        buf665 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_142], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg349_1, buf664, buf4, buf665, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg349_1
        buf666 = buf664; del buf664  # reuse
        # Topologically Sorted Source Nodes: [value_states_140], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf662, arg348_1, buf666, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg348_1
        ps89 = 1 + s59
        ps90 = 128 + (128*s59)
        buf667 = empty_strided_cuda((128, 8, 1 + s59, 128), (1024 + (1024*s59), 128 + (128*s59), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_142], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s59)
        triton_poi_fused_cat_6.run(arg351_1, buf666, buf667, ps89, s59, ps90, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg351_1
        buf668 = reinterpret_tensor(buf662, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf662  # reuse
        # Topologically Sorted Source Nodes: [mul_257, cat_113, mul_258, q_embed_28, attn_output_112], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf663, buf4, buf668, 524288, grid=grid(524288), stream=stream0)
        buf669 = buf645; del buf645  # reuse
        # Topologically Sorted Source Nodes: [mul_257, cat_113, mul_258, q_embed_28, attn_output_112], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf665, buf669, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps91 = 4096 + (4096*s59)
        buf670 = empty_strided_cuda((128, 32, 1 + s59, 128), (4096 + (4096*s59), 128 + (128*s59), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_257, cat_113, mul_258, q_embed_28, attn_output_112], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s59)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf667, buf670, ps90, ps91, s59, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        buf671 = buf647; del buf647  # reuse
        buf694 = buf624; del buf624  # reuse
        buf718 = buf600; del buf600  # reuse
        buf741 = buf577; del buf577  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output_112, attn_output_116, attn_output_120, attn_output_124], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 1152 + ((-128)*((1 + s0) % 8)) + (128*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf671, buf694, buf718, buf741, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        del arg2_1
        del arg6_1
        del buf9
        # Topologically Sorted Source Nodes: [mul_257, cat_113, mul_258, q_embed_28, attn_output_112], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf672 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf668, buf669, buf670, reinterpret_tensor(buf671, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf670
        del buf671
        buf673 = buf672[0]
        del buf672
        buf677 = reinterpret_tensor(buf668, (128, 4096), (4096, 1), 0); del buf668  # reuse
        # Topologically Sorted Source Nodes: [attn_output_115], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf673, arg352_1, buf677, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg352_1
        buf679 = reinterpret_tensor(buf673, (128, 1, 4096), (4096, 4096, 1), 0); del buf673  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_279, hidden_states_285, hidden_states_286, pow_58, variance_57, add_175, rsqrt_57, hidden_states_287, to_117, hidden_states_288], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf654, buf660, buf677, arg353_1, buf679, 128, 4096, grid=grid(128), stream=stream0)
        del arg353_1
        buf680 = reinterpret_tensor(buf659, (128, 14336), (14336, 1), 0); del buf659  # reuse
        # Topologically Sorted Source Nodes: [linear_200], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf679, arg354_1, buf680, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg354_1
        buf681 = buf658; del buf658  # reuse
        # Topologically Sorted Source Nodes: [linear_201], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf679, arg355_1, buf681, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg355_1
        buf682 = reinterpret_tensor(buf680, (128, 1, 14336), (14336, 14336, 1), 0); del buf680  # reuse
        # Topologically Sorted Source Nodes: [silu_28, mul_263], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf682, buf681, 1835008, grid=grid(1835008), stream=stream0)
        buf683 = reinterpret_tensor(buf679, (128, 4096), (4096, 1), 0); del buf679  # reuse
        # Topologically Sorted Source Nodes: [down_proj_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf682, arg356_1, buf683, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg356_1
        buf685 = reinterpret_tensor(buf663, (128, 1, 4096), (4096, 4096, 1), 0); del buf663  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_279, hidden_states_285, hidden_states_289, hidden_states_290, pow_59, variance_58, add_177, rsqrt_58, hidden_states_291, to_119, hidden_states_292], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf654, buf660, buf677, buf683, arg357_1, buf685, 128, 4096, grid=grid(128), stream=stream0)
        del arg357_1
        buf686 = buf630; del buf630  # reuse
        # Topologically Sorted Source Nodes: [query_states_87], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf685, arg358_1, buf686, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg358_1
        buf687 = buf666; del buf666  # reuse
        # Topologically Sorted Source Nodes: [key_states_145], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf685, arg359_1, buf687, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg359_1
        buf688 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_147], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg361_1, buf687, buf4, buf688, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg361_1
        buf689 = buf687; del buf687  # reuse
        # Topologically Sorted Source Nodes: [value_states_145], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf685, arg360_1, buf689, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg360_1
        ps92 = 1 + s61
        ps93 = 128 + (128*s61)
        buf690 = empty_strided_cuda((128, 8, 1 + s61, 128), (1024 + (1024*s61), 128 + (128*s61), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_147], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s61)
        triton_poi_fused_cat_6.run(arg363_1, buf689, buf690, ps92, s61, ps93, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg363_1
        buf691 = reinterpret_tensor(buf685, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf685  # reuse
        # Topologically Sorted Source Nodes: [mul_266, cat_117, mul_267, q_embed_29, attn_output_116], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf686, buf4, buf691, 524288, grid=grid(524288), stream=stream0)
        del buf686
        buf692 = buf669; del buf669  # reuse
        # Topologically Sorted Source Nodes: [mul_266, cat_117, mul_267, q_embed_29, attn_output_116], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf688, buf692, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps94 = 4096 + (4096*s61)
        buf693 = empty_strided_cuda((128, 32, 1 + s61, 128), (4096 + (4096*s61), 128 + (128*s61), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_266, cat_117, mul_267, q_embed_29, attn_output_116], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s61)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf690, buf693, ps93, ps94, s61, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_266, cat_117, mul_267, q_embed_29, attn_output_116], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf695 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf691, buf692, buf693, reinterpret_tensor(buf694, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf693
        del buf694
        buf696 = buf695[0]
        del buf695
        buf700 = reinterpret_tensor(buf691, (128, 4096), (4096, 1), 0); del buf691  # reuse
        # Topologically Sorted Source Nodes: [attn_output_119], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf696, arg364_1, buf700, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg364_1
        buf701 = buf654; del buf654  # reuse
        buf703 = reinterpret_tensor(buf696, (128, 1, 4096), (4096, 4096, 1), 0); del buf696  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_279, hidden_states_285, hidden_states_289, hidden_states_295, hidden_states_296, pow_60, variance_59, add_181, rsqrt_59, hidden_states_297, to_121, hidden_states_298], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf701, buf660, buf677, buf683, buf700, arg365_1, buf703, 128, 4096, grid=grid(128), stream=stream0)
        del arg365_1
        del buf660
        buf704 = reinterpret_tensor(buf682, (128, 14336), (14336, 1), 0); del buf682  # reuse
        # Topologically Sorted Source Nodes: [linear_207], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf703, arg366_1, buf704, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg366_1
        buf705 = buf681; del buf681  # reuse
        # Topologically Sorted Source Nodes: [linear_208], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf703, arg367_1, buf705, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg367_1
        buf706 = reinterpret_tensor(buf704, (128, 1, 14336), (14336, 14336, 1), 0); del buf704  # reuse
        # Topologically Sorted Source Nodes: [silu_29, mul_272], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf706, buf705, 1835008, grid=grid(1835008), stream=stream0)
        buf707 = reinterpret_tensor(buf703, (128, 4096), (4096, 1), 0); del buf703  # reuse
        # Topologically Sorted Source Nodes: [down_proj_29], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf706, arg368_1, buf707, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg368_1
        buf709 = reinterpret_tensor(buf700, (128, 1, 4096), (4096, 4096, 1), 0); del buf700  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_299, hidden_states_300, pow_61, variance_60, add_183, rsqrt_60, hidden_states_301, to_123, hidden_states_302], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf701, buf707, arg369_1, buf709, 128, 4096, grid=grid(128), stream=stream0)
        del arg369_1
        buf710 = buf683; del buf683  # reuse
        # Topologically Sorted Source Nodes: [query_states_90], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf709, arg370_1, buf710, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg370_1
        buf711 = buf689; del buf689  # reuse
        # Topologically Sorted Source Nodes: [key_states_150], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf709, arg371_1, buf711, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg371_1
        buf712 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_152], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg373_1, buf711, buf4, buf712, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg373_1
        buf713 = buf711; del buf711  # reuse
        # Topologically Sorted Source Nodes: [value_states_150], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf709, arg372_1, buf713, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg372_1
        ps95 = 1 + s63
        ps96 = 128 + (128*s63)
        buf714 = empty_strided_cuda((128, 8, 1 + s63, 128), (1024 + (1024*s63), 128 + (128*s63), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_152], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s63)
        triton_poi_fused_cat_6.run(arg375_1, buf713, buf714, ps95, s63, ps96, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg375_1
        buf715 = reinterpret_tensor(buf709, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf709  # reuse
        # Topologically Sorted Source Nodes: [mul_275, cat_121, mul_276, q_embed_30, attn_output_120], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf710, buf4, buf715, 524288, grid=grid(524288), stream=stream0)
        buf716 = buf692; del buf692  # reuse
        # Topologically Sorted Source Nodes: [mul_275, cat_121, mul_276, q_embed_30, attn_output_120], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf712, buf716, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps97 = 4096 + (4096*s63)
        buf717 = empty_strided_cuda((128, 32, 1 + s63, 128), (4096 + (4096*s63), 128 + (128*s63), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_275, cat_121, mul_276, q_embed_30, attn_output_120], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s63)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf714, buf717, ps96, ps97, s63, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_275, cat_121, mul_276, q_embed_30, attn_output_120], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf719 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf715, buf716, buf717, reinterpret_tensor(buf718, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf717
        del buf718
        buf720 = buf719[0]
        del buf719
        buf724 = reinterpret_tensor(buf715, (128, 4096), (4096, 1), 0); del buf715  # reuse
        # Topologically Sorted Source Nodes: [attn_output_123], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf720, arg376_1, buf724, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg376_1
        buf726 = reinterpret_tensor(buf720, (128, 1, 4096), (4096, 4096, 1), 0); del buf720  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_299, hidden_states_305, hidden_states_306, pow_62, variance_61, add_187, rsqrt_61, hidden_states_307, to_125, hidden_states_308], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf701, buf707, buf724, arg377_1, buf726, 128, 4096, grid=grid(128), stream=stream0)
        del arg377_1
        buf727 = reinterpret_tensor(buf706, (128, 14336), (14336, 1), 0); del buf706  # reuse
        # Topologically Sorted Source Nodes: [linear_214], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf726, arg378_1, buf727, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg378_1
        buf728 = buf705; del buf705  # reuse
        # Topologically Sorted Source Nodes: [linear_215], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf726, arg379_1, buf728, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg379_1
        buf729 = reinterpret_tensor(buf727, (128, 1, 14336), (14336, 14336, 1), 0); del buf727  # reuse
        # Topologically Sorted Source Nodes: [silu_30, mul_281], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf729, buf728, 1835008, grid=grid(1835008), stream=stream0)
        buf730 = reinterpret_tensor(buf726, (128, 4096), (4096, 1), 0); del buf726  # reuse
        # Topologically Sorted Source Nodes: [down_proj_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf729, arg380_1, buf730, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg380_1
        buf732 = reinterpret_tensor(buf710, (128, 1, 4096), (4096, 4096, 1), 0); del buf710  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_299, hidden_states_305, hidden_states_309, hidden_states_310, pow_63, variance_62, add_189, rsqrt_62, hidden_states_311, to_127, hidden_states_312], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf701, buf707, buf724, buf730, arg381_1, buf732, 128, 4096, grid=grid(128), stream=stream0)
        del arg381_1
        buf733 = buf677; del buf677  # reuse
        # Topologically Sorted Source Nodes: [query_states_93], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf732, arg382_1, buf733, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg382_1
        buf734 = buf713; del buf713  # reuse
        # Topologically Sorted Source Nodes: [key_states_155], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf732, arg383_1, buf734, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg383_1
        buf735 = empty_strided_cuda((128, 8, 1 + s0, 128), (1024 + (1024*s0), 128 + (128*s0), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_157], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 131072 + (131072*s0)
        triton_poi_fused_cat_5.run(arg385_1, buf734, buf4, buf735, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg385_1
        buf736 = buf734; del buf734  # reuse
        # Topologically Sorted Source Nodes: [value_states_155], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf732, arg384_1, buf736, grid=torch._inductor.kernel.mm_common.mm_grid(128, 1024, meta2), stream=stream0)
        del arg384_1
        ps98 = 1 + s65
        ps99 = 128 + (128*s65)
        buf737 = empty_strided_cuda((128, 8, 1 + s65, 128), (1024 + (1024*s65), 128 + (128*s65), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_157], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 131072 + (131072*s65)
        triton_poi_fused_cat_6.run(arg387_1, buf736, buf737, ps98, s65, ps99, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg387_1
        del buf736
        buf738 = reinterpret_tensor(buf732, (128, 32, 1, 128), (4096, 128, 128, 1), 0); del buf732  # reuse
        # Topologically Sorted Source Nodes: [mul_284, cat_125, mul_285, q_embed_31, attn_output_124], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf733, buf4, buf738, 524288, grid=grid(524288), stream=stream0)
        del buf4
        del buf733
        buf739 = buf716; del buf716  # reuse
        # Topologically Sorted Source Nodes: [mul_284, cat_125, mul_285, q_embed_31, attn_output_124], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf735, buf739, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps100 = 4096 + (4096*s65)
        buf740 = empty_strided_cuda((128, 32, 1 + s65, 128), (4096 + (4096*s65), 128 + (128*s65), 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_284, cat_125, mul_285, q_embed_31, attn_output_124], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 524288 + (524288*s65)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf737, buf740, ps99, ps100, s65, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_284, cat_125, mul_285, q_embed_31, attn_output_124], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf742 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf738, buf739, buf740, reinterpret_tensor(buf741, (128, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf739
        del buf740
        del buf741
        buf743 = buf742[0]
        del buf742
        buf747 = reinterpret_tensor(buf738, (128, 4096), (4096, 1), 0); del buf738  # reuse
        # Topologically Sorted Source Nodes: [attn_output_127], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf743, arg388_1, buf747, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg388_1
        buf748 = buf701; del buf701  # reuse
        buf750 = reinterpret_tensor(buf743, (128, 1, 4096), (4096, 4096, 1), 0); del buf743  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_299, hidden_states_305, hidden_states_309, hidden_states_315, hidden_states_316, pow_64, variance_63, add_193, rsqrt_63, hidden_states_317, to_129, hidden_states_318], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf748, buf707, buf724, buf730, buf747, arg389_1, buf750, 128, 4096, grid=grid(128), stream=stream0)
        del arg389_1
        del buf707
        del buf724
        del buf730
        buf751 = reinterpret_tensor(buf729, (128, 14336), (14336, 1), 0); del buf729  # reuse
        # Topologically Sorted Source Nodes: [linear_221], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf750, arg390_1, buf751, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg390_1
        buf752 = buf728; del buf728  # reuse
        # Topologically Sorted Source Nodes: [linear_222], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf750, arg391_1, buf752, grid=torch._inductor.kernel.mm_common.mm_grid(128, 14336, meta3), stream=stream0)
        del arg391_1
        buf753 = reinterpret_tensor(buf751, (128, 1, 14336), (14336, 14336, 1), 0); del buf751  # reuse
        # Topologically Sorted Source Nodes: [silu_31, mul_290], Original ATen: [aten.silu, aten.mul]
        triton_poi_fused_mul_silu_14.run(buf753, buf752, 1835008, grid=grid(1835008), stream=stream0)
        del buf752
        buf754 = reinterpret_tensor(buf750, (128, 4096), (4096, 1), 0); del buf750  # reuse
        # Topologically Sorted Source Nodes: [down_proj_31], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf753, arg392_1, buf754, grid=torch._inductor.kernel.mm_common.mm_grid(128, 4096, meta0), stream=stream0)
        del arg392_1
        del buf753
        buf756 = reinterpret_tensor(buf747, (128, 1, 4096), (4096, 4096, 1), 0); del buf747  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_319, hidden_states_320, pow_65, variance_64, add_195, rsqrt_64, hidden_states_321, to_131, hidden_states_322], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf748, buf754, arg393_1, buf756, 128, 4096, grid=grid(128), stream=stream0)
        del arg393_1
        del buf748
        del buf754
        buf758 = empty_strided_cuda((128, 1, 128256), (128256, 128256, 1), torch.float32)
        # Topologically Sorted Source Nodes: [linear_224, logits], Original ATen: [aten.mm, aten._to_copy]
        triton_tem_fused__to_copy_mm_23.run(buf756, arg394_1, buf758, grid=torch._inductor.kernel.mm_common.mm_grid(128, 128256, meta4), stream=stream0)
        del arg394_1
    return (buf758, buf756, 1 + s2, buf6, buf30, buf54, buf77, buf101, buf124, buf148, buf171, buf195, buf218, buf242, buf265, buf289, buf312, buf336, buf359, buf383, buf406, buf430, buf453, buf477, buf500, buf524, buf547, buf571, buf594, buf618, buf641, buf665, buf688, buf712, buf735, buf8, buf32, buf56, buf79, buf103, buf126, buf150, buf173, buf197, buf220, buf244, buf267, buf291, buf314, buf338, buf361, buf385, buf408, buf432, buf455, buf479, buf502, buf526, buf549, buf573, buf596, buf620, buf643, buf667, buf690, buf714, buf737, )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg2_1 = rand_strided((1, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((128, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg4_1 = 13
    arg5_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg6_1 = rand_strided((128, 14), (14, 1), device='cuda:0', dtype=torch.int64)
    arg7_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg9_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg10_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg11_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg12_1 = 13
    arg13_1 = 13
    arg14_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg15_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg16_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg17_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg18_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg19_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg20_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg21_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg22_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg23_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg24_1 = 13
    arg25_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg26_1 = 13
    arg27_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg28_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg29_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg30_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg31_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg32_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg33_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg34_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg35_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg36_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg37_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg38_1 = 13
    arg39_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg40_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg41_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg42_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg43_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg44_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg45_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg46_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg47_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg48_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg49_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg50_1 = 13
    arg51_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg52_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg53_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg54_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg55_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg56_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg57_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg58_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg59_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg60_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg61_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg62_1 = 13
    arg63_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg64_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg65_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg66_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg67_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg68_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg69_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg70_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg71_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg72_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg73_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg74_1 = 13
    arg75_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg76_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg77_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg78_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg79_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg80_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg81_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg82_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg83_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg84_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg85_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg86_1 = 13
    arg87_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg88_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg89_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg90_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg91_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg92_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg93_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg94_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg95_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg96_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg97_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg98_1 = 13
    arg99_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg100_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg101_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg102_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg103_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg104_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg105_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg106_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg107_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg108_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg109_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg110_1 = 13
    arg111_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg112_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg113_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg114_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg115_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg116_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg117_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg118_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg119_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg120_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg121_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg122_1 = 13
    arg123_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg124_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg125_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg126_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg127_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg128_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg129_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg130_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg131_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg132_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg133_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg134_1 = 13
    arg135_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg136_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg137_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg138_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg139_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg140_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg141_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg142_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg143_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg144_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg145_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg146_1 = 13
    arg147_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg148_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg149_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg150_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg151_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg152_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg153_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg154_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg155_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg156_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg157_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg158_1 = 13
    arg159_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg160_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg161_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg162_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg163_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg164_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg165_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg166_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg167_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg168_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg169_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg170_1 = 13
    arg171_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg172_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg173_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg174_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg175_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg176_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg177_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg178_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg179_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg180_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg181_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg182_1 = 13
    arg183_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg184_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg185_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg186_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg187_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg188_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg189_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg190_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg191_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg192_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg193_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg194_1 = 13
    arg195_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg196_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg197_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg198_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg199_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg200_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg201_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg202_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg203_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg204_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg205_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg206_1 = 13
    arg207_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg208_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg209_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg210_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg211_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg212_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg213_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg214_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg215_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg216_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg217_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg218_1 = 13
    arg219_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg220_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg221_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg222_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg223_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg224_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg225_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg226_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg227_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg228_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg229_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg230_1 = 13
    arg231_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg232_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg233_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg234_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg235_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg236_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg237_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg238_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg239_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg240_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg241_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg242_1 = 13
    arg243_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg244_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg245_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg246_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg247_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg248_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg249_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg250_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg251_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg252_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg253_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg254_1 = 13
    arg255_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg256_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg257_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg258_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg259_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg260_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg261_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg262_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg263_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg264_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg265_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg266_1 = 13
    arg267_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg268_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg269_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg270_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg271_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg272_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg273_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg274_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg275_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg276_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg277_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg278_1 = 13
    arg279_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg280_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg281_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg282_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg283_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg284_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg285_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg286_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg287_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg288_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg289_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg290_1 = 13
    arg291_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg292_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg293_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg294_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg295_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg296_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg297_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg298_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg299_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg300_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg301_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg302_1 = 13
    arg303_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg304_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg305_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg306_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg307_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg308_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg309_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg310_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg311_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg312_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg313_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg314_1 = 13
    arg315_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg316_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg317_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg318_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg319_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg320_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg321_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg322_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg323_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg324_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg325_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg326_1 = 13
    arg327_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg328_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg329_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg330_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg331_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg332_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg333_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg334_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg335_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg336_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg337_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg338_1 = 13
    arg339_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg340_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg341_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg342_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg343_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg344_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg345_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg346_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg347_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg348_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg349_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg350_1 = 13
    arg351_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg352_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg353_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg354_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg355_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg356_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg357_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg358_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg359_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg360_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg361_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg362_1 = 13
    arg363_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg364_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg365_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg366_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg367_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg368_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg369_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg370_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg371_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg372_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg373_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg374_1 = 13
    arg375_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg376_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg377_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg378_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg379_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg380_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg381_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg382_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg383_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg384_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg385_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg386_1 = 13
    arg387_1 = rand_strided((128, 8, 13, 128), (13312, 1664, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    arg388_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg389_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg390_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg391_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg392_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg393_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg394_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1])
    return print_performance(fn, times=1, repeat=1)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
    print(f"max memory: {torch.cuda.max_memory_allocated(device=None)}")