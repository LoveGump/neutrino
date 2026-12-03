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

# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/64/c64svkt2bjq6zanu3xeuzkkl6zaewg7cbu4rs4e4ts7lfzlkffc7.py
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
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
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
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000266496}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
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
    arg_0 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000266496
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/ym/cym6lod2kabohtlpinjwtmzbvtw3g3oscyju2s2b44miwji6qodh.py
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
    num_stages=5,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_1', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008650752},
)
@triton.jit
def triton_tem_fused_mm_1(arg_A, arg_B, out_ptr0):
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
    arg_0 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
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
    num_gb = 0.008650752
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta0 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 32, 'BLOCK_K': 128}


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/zj/czjllenjgdpbq3n3p2nwtnyzpoe6eiigqf2arnesqiu7fekalzmg.py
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
    size_hints=[32], 
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*fp32', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_2', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 3.84e-07},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


def get_args():
    arg_0 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((32, 1, 1), (1, 32, 32), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_2.run(*args, 32, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__to_copy_2.benchmark_all_configs(*args, 32, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 3.84e-07
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/6z/c6znt3etxkjujrors54hlhcc6fggpeyrtglaiunmeqpguxdjfmco.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused__to_copy_bmm_3', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 8.32e-06},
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
    N = 1
    K = 1

    stride_aq = 0
    stride_am = 1
    stride_ak = 0

    stride_bq = 1
    stride_bk = 32
    stride_bn = 32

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
    xindex = idx_m + idx_n + (32*idx_q)
    tl.store(out_ptr0 + (tl.broadcast_to(idx_m + (32*idx_q), acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((32,), (1,), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((32, 1, 1), (1, 32, 32), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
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
    num_gb = 8.32e-06
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta1 = {'GROUP_M': 8, 'EVEN_K': False, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 16, 'BLOCK_K': 16}


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/dl/cdlltnc43tqkmoxnzhhu745wyszkohjbobzkze64ztjcletbxduz.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_4', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.002260992},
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

    M = 32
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
    arg_0 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 512), (512, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_4.run(*args, grid=(16, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_4.benchmark_all_configs(*args, grid=(16, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.002260992
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/b6/cb6mvkvfahbgx6prvzo3jsvlmfayjivysdahunpkcwahu3gye2o3.py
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
    size_hints=[262144], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*fp32', 3: '*bf16', 4: 'i32', 5: 'i32', 6: 'i32', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_5', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.0009216},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_5(in_ptr0, in_ptr1, in_ptr2, out_ptr0, ks0, ks1, ks2, ks3, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x1 = (xindex // 64) % ks0
    x0 = xindex % 64
    x4 = (xindex // ks2)
    x3 = (xindex // ks3)
    x5 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = ks1
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + (64*x1) + (64*ks1*x4)), tmp4, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp6 = tmp0 >= tmp3
    tmp7 = ks0
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (x0 + (64*x4)), tmp6, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp10 = tl.load(in_ptr2 + ((32*x3) + (x0 % 32)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp11 = tl_math.cos(tmp10)
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp13.to(tl.float32)
    tmp15 = tmp9 * tmp14
    tmp16 = x0
    tmp17 = tmp16 >= tmp1
    tmp18 = tl.full([1], 32, tl.int64)
    tmp19 = tmp16 < tmp18
    tmp20 = tmp19 & tmp6
    tmp21 = tl.load(in_ptr1 + (32 + (64*x4) + x0), tmp20, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp22 = -tmp21
    tmp23 = tl.full(tmp22.shape, 0.0, tmp22.dtype)
    tmp24 = tl.where(tmp20, tmp22, tmp23)
    tmp25 = tmp16 >= tmp18
    tmp26 = tl.full([1], 64, tl.int64)
    tmp27 = tmp16 < tmp26
    tmp28 = tmp25 & tmp6
    tmp29 = tl.load(in_ptr1 + ((64*x4) + ((-32) + x0)), tmp28, eviction_policy='evict_last', other=0.0).to(tl.float32)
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
    arg_0 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 512), (512, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_3 = rand_strided((32, 8, 14, 64), (7168, 896, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = 14
    arg_5 = 13
    arg_6 = 896
    arg_7 = 7168
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_5.run(*args, 229376, grid=grid(229376), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_cat_5.benchmark_all_configs(*args, 229376, grid=grid(229376))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.0009216
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/rg/crgmde4lnc6gphqqxzmovgd3kdp5ezpuwhxodkped5emwui26m6q.py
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
    size_hints=[262144], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: 'i32', 4: 'i32', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_cat_6', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000917504},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_6(in_ptr0, in_ptr1, out_ptr0, ks0, ks1, ks2, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x1 = (xindex // 64) % ks0
    x0 = xindex % 64
    x2 = (xindex // ks2)
    x3 = xindex
    tmp0 = x1
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = ks1
    tmp4 = tmp0 < tmp3
    tmp5 = tl.load(in_ptr0 + (x0 + (64*x1) + (64*ks1*x2)), tmp4, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp6 = tmp0 >= tmp3
    tmp7 = ks0
    tmp8 = tmp0 < tmp7
    tmp9 = tl.load(in_ptr1 + (x0 + (64*x2)), tmp6, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp10 = tl.where(tmp4, tmp5, tmp9)
    tl.store(out_ptr0 + (x3), tmp10, None)


def get_args():
    arg_0 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 512), (512, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 8, 14, 64), (7168, 896, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = 14
    arg_4 = 13
    arg_5 = 896
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_cat_6.run(*args, 229376, grid=grid(229376), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_cat_6.benchmark_all_configs(*args, 229376, grid=grid(229376))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000917504
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/cm/ccmgb6r63clb7oujvrzokbqbxj76abe4ocilnj273ce3dr724pqo.py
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
    size_hints=[32, 16],
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*i64', 2: '*i1', 3: 'i32', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 4), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused_add_all_clone_eq_masked_fill_7', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 3.624e-06}
)
@triton.jit
def triton_red_fused_add_all_clone_eq_masked_fill_7(in_ptr0, in_ptr1, out_ptr0, ks0, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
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
    arg_1 = rand_strided((32, 14), (14, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((32, 1, 1, 1), (1, 32, 32, 32), device='cuda:0', dtype=torch.bool)
    arg_3 = 13
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused_add_all_clone_eq_masked_fill_7.run(*args, 32, 14, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused_add_all_clone_eq_masked_fill_7.benchmark_all_configs(*args, 32, 14, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 3.624e-06
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/ev/cevpxnkyber7t2c5vrhncqtzoifwpnpc3c47yp2r6o74rkxc7jje.py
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
    size_hints=[65536], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*fp32', 2: '*bf16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00026624},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x0 = xindex % 64
    x2 = (xindex // 2048)
    x4 = (xindex // 64)
    tmp0 = tl.load(in_ptr0 + (x3), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + ((32*x2) + (x0 % 32)), None, eviction_policy='evict_last')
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
    tmp12 = tl.load(in_ptr0 + (32 + (64*x4) + x0), tmp11, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp13 = -tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp11, tmp13, tmp14)
    tmp16 = tmp7 >= tmp10
    tmp17 = tl.full([1], 64, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tl.load(in_ptr0 + ((64*x4) + ((-32) + x0)), tmp16, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp20 = tl.where(tmp11, tmp15, tmp19)
    tmp21 = tl_math.sin(tmp1)
    tmp22 = tmp21 * tmp3
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tmp20 * tmp23
    tmp25 = tmp6 + tmp24
    tl.store(out_ptr0 + (x3), tmp25, None)


def get_args():
    arg_0 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 32, 1), (32, 1, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((32, 32, 1, 64), (2048, 64, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(*args, 65536, grid=grid(65536), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.benchmark_all_configs(*args, 65536, grid=grid(65536))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00026624
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/35/c356fx4iybmidcnuxkdhjgfpvdgy2dwmh5ldzhdb74dm4ybcs3h6.py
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
    size_hints=[1048576], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: 'i32', 3: 'i32', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00229376},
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
    tmp0 = tl.load(in_ptr0 + (x0 + (64*(x1 // 4)) + (512*x2) + (64*ks2*(x1 // 4)) + (512*ks2*x2)), None, eviction_policy='evict_last').to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp0, None)


def get_args():
    arg_0 = rand_strided((32, 8, 14, 64), (7168, 896, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 32, 14, 64), (28672, 896, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = 896
    arg_3 = 28672
    arg_4 = 13
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(*args, 917504, grid=grid(917504), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.benchmark_all_configs(*args, 917504, grid=grid(917504))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00229376
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/ga/cgact265mylboftwy6ihjyxrxxt245pjoxslu3ns6z3yjpayzlsx.py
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
#   %mul_110 : [num_users=16] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where, %bitwise_not), kwargs = {})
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
    size_hints=[512], 
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*i64', 2: '*i1', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32', 9: 'i32', 10: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 10), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 3, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 7.72e-06},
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
    arg_1 = rand_strided((32, 14), (14, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((32, 1, 1, 1), (1, 32, 32, 32), device='cuda:0', dtype=torch.bool)
    arg_3 = rand_strided((32, 1, 1, 16), (16, 1, 512, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((32, 1, 1, 16), (16, 1, 512, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((32, 1, 1, 16), (16, 1, 512, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((32, 1, 1, 16), (16, 1, 512, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_7 = 16
    arg_8 = 14
    arg_9 = 13
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, arg_8, arg_9,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(*args, 512, grid=grid(512), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.benchmark_all_configs(*args, 512, grid=grid(512))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 7.72e-06
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/vd/cvdmdgcc2tr57hb43fb53wfzpuv7gi2xgk35owl6rh4u2hhz4zxi.py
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
    num_stages=5,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_11', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008650752},
)
@triton.jit
def triton_tem_fused_mm_11(arg_A, arg_B, out_ptr0):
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
    arg_0 = rand_strided((32, 32, 1, 64), (2048, 64, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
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
    num_gb = 0.008650752
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/lj/clj6p4uhifcheopn2rjzk2kfikxmqfotjb4jcj5p5c3bhhgnv5nu.py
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
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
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
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000397568}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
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
    arg_0 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000397568
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/ec/cectxezjwki6m5cgv62el5cj6ppas6phxwagecbfj6kk2nwxwfup.py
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
    num_stages=4,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_13', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.034209792},
)
@triton.jit
def triton_tem_fused_mm_13(arg_A, arg_B, out_ptr0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 32
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 128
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
    arg_0 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_13.run(*args, grid=(64, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_13.benchmark_all_configs(*args, grid=(64, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.034209792
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta2 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 128, 'BLOCK_K': 128}


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/3g/c3giejt7lvvmwdsakf434y6xp2256ge6iqipe2zamp6vmgkv5odo.py
# Topologically Sorted Source Nodes: [silu, linear_5, mul_11], Original ATen: [aten.silu, aten.mm, aten.mul]
# Source node to ATen node mapping:
#   linear_5 => mm_5
#   mul_11 => mul_283
#   silu => convert_element_type_17, convert_element_type_18, mul_282, sigmoid
# Graph fragment:
#   %convert_element_type_17 : [num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_20, torch.float32), kwargs = {})
#   %sigmoid : [num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convert_element_type_17,), kwargs = {})
#   %mul_282 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_17, %sigmoid), kwargs = {})
#   %convert_element_type_18 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%mul_282, torch.bfloat16), kwargs = {})
#   %mm_5 : [num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_21, %permute_10), kwargs = {})
#   %mul_283 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_18, %view_22), kwargs = {})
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
    num_stages=4,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_mul_silu_14', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.034209792},
)
@triton.jit
def triton_tem_fused_mm_mul_silu_14(arg_A, arg_B, in_ptr2, out_ptr1):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 32
    BLOCK_N : tl.constexpr = 128
    BLOCK_K : tl.constexpr = 128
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
    tmp0 = tl.load(in_ptr2 + (tl.broadcast_to(xindex, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.sigmoid(tmp1)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp3.to(tl.float32)
    tmp5 = tmp4 * acc
    tl.store(out_ptr1 + (tl.broadcast_to(xindex, acc.shape)), tmp5, mask)


def get_args():
    arg_0 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 1, 8192), (8192, 8192, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_mul_silu_14.run(*args, grid=(64, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_mul_silu_14.benchmark_all_configs(*args, grid=(64, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.034209792
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/e7/ce7pxurqarnciu4xdyezy4j4xawqsajslnd7oefxaaalkzlsox5n.py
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
    num_stages=5,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_15', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.034209792},
)
@triton.jit
def triton_tem_fused_mm_15(arg_A, arg_B, out_ptr0):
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
    arg_0 = rand_strided((32, 1, 8192), (8192, 8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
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
    num_gb = 0.034209792
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/l3/cl3u52avobnd27ldml7ywjw6pmmrcihr2qt7xqodzwwao33jg47d.py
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
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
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
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00052864}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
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
    arg_0 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00052864
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/ah/cah3p6ngyujdti4n6vswyb4futl5bhgi4g6o3wcxpojzwbrm3c53.py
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
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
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
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*i64', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000790784}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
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
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000790784
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/mo/cmof3xpativugdsslzyhderrtislli3d2bvxqzcjoco4z5ofu4nx.py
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
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000397312}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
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
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000397312
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/mc/cmcwbmz4lmijqkelelc6qo6lwqz4fggq4jxsmrdm4xqf5qsekhxb.py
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
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000528384}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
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
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000528384
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/lw/clwnmbdmeor6pz7rzuqzubj7es3dn7572ukm3hxits3vr2roplqe.py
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
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 9, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000659456}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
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
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000659456
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/a5/ca5azbalujaew33allgsempaoc4bygipu4zcv4p3b5khp3vuqcb5.py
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
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.0009216}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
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
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.0009216
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/ky/cky7o7mvosqs5lum2hhyi4qkst43wxnqhihjl763ky3bweayyzhs.py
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
    size_hints=[32, 2048],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.0009216}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 32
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
    arg_0 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((32, 1, 2048), (2048, 65536, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((32, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.run(*args, 32, 2048, grid=grid(32), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.benchmark_all_configs(*args, 32, 2048, grid=grid(32))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.0009216
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpr6fzqdah/cp/ccp63dw7aggzyupm67rmlcczfns2csnqeqkzqng57r74csesa4nd.py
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
    A = arg_A
    B = arg_B

    M = 32
    N = 128256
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
    xindex = idx_n + (128256*idx_m)
    tmp0 = acc.to(tl.float32)
    tl.store(out_ptr1 + (tl.broadcast_to(xindex, acc.shape)), tmp0, mask)


def get_args():
    arg_0 = rand_strided((32, 1, 2048), (2048, 2048, 1), device='cuda:0', dtype=torch.bfloat16)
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


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1 = args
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
    assert_size_stride(arg0_1, (32, 1), (1, 1))
    assert_size_stride(arg1_1, (128256, 2048), (2048, 1))
    assert_size_stride(arg2_1, (1, ), (1, ))
    assert_size_stride(arg3_1, (32, 1), (1, 1))
    assert_size_stride(arg5_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg6_1, (32, 1 + s0), (1 + s0, 1))
    assert_size_stride(arg7_1, (32, ), (1, ))
    assert_size_stride(arg8_1, (2048, ), (1, ))
    assert_size_stride(arg9_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg10_1, (512, 2048), (2048, 1))
    assert_size_stride(arg11_1, (512, 2048), (2048, 1))
    assert_size_stride(arg14_1, (32, 8, s3, 64), (512*s3, 64*s3, 64, 1))
    assert_size_stride(arg15_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg16_1, (2048, ), (1, ))
    assert_size_stride(arg17_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg18_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg19_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg20_1, (2048, ), (1, ))
    assert_size_stride(arg21_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg22_1, (512, 2048), (2048, 1))
    assert_size_stride(arg23_1, (512, 2048), (2048, 1))
    assert_size_stride(arg25_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg27_1, (32, 8, s5, 64), (512*s5, 64*s5, 64, 1))
    assert_size_stride(arg28_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg29_1, (2048, ), (1, ))
    assert_size_stride(arg30_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg31_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg32_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg33_1, (2048, ), (1, ))
    assert_size_stride(arg34_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg35_1, (512, 2048), (2048, 1))
    assert_size_stride(arg36_1, (512, 2048), (2048, 1))
    assert_size_stride(arg37_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg39_1, (32, 8, s7, 64), (512*s7, 64*s7, 64, 1))
    assert_size_stride(arg40_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg41_1, (2048, ), (1, ))
    assert_size_stride(arg42_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg43_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg44_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg45_1, (2048, ), (1, ))
    assert_size_stride(arg46_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg47_1, (512, 2048), (2048, 1))
    assert_size_stride(arg48_1, (512, 2048), (2048, 1))
    assert_size_stride(arg49_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg51_1, (32, 8, s9, 64), (512*s9, 64*s9, 64, 1))
    assert_size_stride(arg52_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg53_1, (2048, ), (1, ))
    assert_size_stride(arg54_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg55_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg56_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg57_1, (2048, ), (1, ))
    assert_size_stride(arg58_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg59_1, (512, 2048), (2048, 1))
    assert_size_stride(arg60_1, (512, 2048), (2048, 1))
    assert_size_stride(arg61_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg63_1, (32, 8, s11, 64), (512*s11, 64*s11, 64, 1))
    assert_size_stride(arg64_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg65_1, (2048, ), (1, ))
    assert_size_stride(arg66_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg67_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg68_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg69_1, (2048, ), (1, ))
    assert_size_stride(arg70_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg71_1, (512, 2048), (2048, 1))
    assert_size_stride(arg72_1, (512, 2048), (2048, 1))
    assert_size_stride(arg73_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg75_1, (32, 8, s13, 64), (512*s13, 64*s13, 64, 1))
    assert_size_stride(arg76_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg77_1, (2048, ), (1, ))
    assert_size_stride(arg78_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg79_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg80_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg81_1, (2048, ), (1, ))
    assert_size_stride(arg82_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg83_1, (512, 2048), (2048, 1))
    assert_size_stride(arg84_1, (512, 2048), (2048, 1))
    assert_size_stride(arg85_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg87_1, (32, 8, s15, 64), (512*s15, 64*s15, 64, 1))
    assert_size_stride(arg88_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg89_1, (2048, ), (1, ))
    assert_size_stride(arg90_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg91_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg92_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg93_1, (2048, ), (1, ))
    assert_size_stride(arg94_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg95_1, (512, 2048), (2048, 1))
    assert_size_stride(arg96_1, (512, 2048), (2048, 1))
    assert_size_stride(arg97_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg99_1, (32, 8, s17, 64), (512*s17, 64*s17, 64, 1))
    assert_size_stride(arg100_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg101_1, (2048, ), (1, ))
    assert_size_stride(arg102_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg103_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg104_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg105_1, (2048, ), (1, ))
    assert_size_stride(arg106_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg107_1, (512, 2048), (2048, 1))
    assert_size_stride(arg108_1, (512, 2048), (2048, 1))
    assert_size_stride(arg109_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg111_1, (32, 8, s19, 64), (512*s19, 64*s19, 64, 1))
    assert_size_stride(arg112_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg113_1, (2048, ), (1, ))
    assert_size_stride(arg114_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg115_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg116_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg117_1, (2048, ), (1, ))
    assert_size_stride(arg118_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg119_1, (512, 2048), (2048, 1))
    assert_size_stride(arg120_1, (512, 2048), (2048, 1))
    assert_size_stride(arg121_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg123_1, (32, 8, s21, 64), (512*s21, 64*s21, 64, 1))
    assert_size_stride(arg124_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg125_1, (2048, ), (1, ))
    assert_size_stride(arg126_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg127_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg128_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg129_1, (2048, ), (1, ))
    assert_size_stride(arg130_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg131_1, (512, 2048), (2048, 1))
    assert_size_stride(arg132_1, (512, 2048), (2048, 1))
    assert_size_stride(arg133_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg135_1, (32, 8, s23, 64), (512*s23, 64*s23, 64, 1))
    assert_size_stride(arg136_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg137_1, (2048, ), (1, ))
    assert_size_stride(arg138_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg139_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg140_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg141_1, (2048, ), (1, ))
    assert_size_stride(arg142_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg143_1, (512, 2048), (2048, 1))
    assert_size_stride(arg144_1, (512, 2048), (2048, 1))
    assert_size_stride(arg145_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg147_1, (32, 8, s25, 64), (512*s25, 64*s25, 64, 1))
    assert_size_stride(arg148_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg149_1, (2048, ), (1, ))
    assert_size_stride(arg150_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg151_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg152_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg153_1, (2048, ), (1, ))
    assert_size_stride(arg154_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg155_1, (512, 2048), (2048, 1))
    assert_size_stride(arg156_1, (512, 2048), (2048, 1))
    assert_size_stride(arg157_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg159_1, (32, 8, s27, 64), (512*s27, 64*s27, 64, 1))
    assert_size_stride(arg160_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg161_1, (2048, ), (1, ))
    assert_size_stride(arg162_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg163_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg164_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg165_1, (2048, ), (1, ))
    assert_size_stride(arg166_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg167_1, (512, 2048), (2048, 1))
    assert_size_stride(arg168_1, (512, 2048), (2048, 1))
    assert_size_stride(arg169_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg171_1, (32, 8, s29, 64), (512*s29, 64*s29, 64, 1))
    assert_size_stride(arg172_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg173_1, (2048, ), (1, ))
    assert_size_stride(arg174_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg175_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg176_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg177_1, (2048, ), (1, ))
    assert_size_stride(arg178_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg179_1, (512, 2048), (2048, 1))
    assert_size_stride(arg180_1, (512, 2048), (2048, 1))
    assert_size_stride(arg181_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg183_1, (32, 8, s31, 64), (512*s31, 64*s31, 64, 1))
    assert_size_stride(arg184_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg185_1, (2048, ), (1, ))
    assert_size_stride(arg186_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg187_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg188_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg189_1, (2048, ), (1, ))
    assert_size_stride(arg190_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg191_1, (512, 2048), (2048, 1))
    assert_size_stride(arg192_1, (512, 2048), (2048, 1))
    assert_size_stride(arg193_1, (32, 8, s0, 64), (512*s0, 64*s0, 64, 1))
    assert_size_stride(arg195_1, (32, 8, s33, 64), (512*s33, 64*s33, 64, 1))
    assert_size_stride(arg196_1, (2048, 2048), (2048, 1))
    assert_size_stride(arg197_1, (2048, ), (1, ))
    assert_size_stride(arg198_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg199_1, (8192, 2048), (2048, 1))
    assert_size_stride(arg200_1, (2048, 8192), (8192, 1))
    assert_size_stride(arg201_1, (2048, ), (1, ))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf1 = empty_strided_cuda((32, 1, 2048), (2048, 2048, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states, pow_1, variance, add_2, rsqrt, hidden_states_1, to_3, hidden_states_2], Original ATen: [aten.embedding, aten._to_copy, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.run(arg0_1, arg1_1, arg8_1, buf1, 32, 2048, grid=grid(32), stream=stream0)
        del arg8_1
        buf2 = empty_strided_cuda((32, 2048), (2048, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [query_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1, arg9_1, buf2, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg9_1
        buf3 = empty_strided_cuda((32, 1, 1), (1, 32, 32), torch.float32)
        # Topologically Sorted Source Nodes: [position_ids_expanded], Original ATen: [aten._to_copy]
        triton_poi_fused__to_copy_2.run(arg3_1, buf3, 32, grid=grid(32), stream=stream0)
        del arg3_1
        buf4 = empty_strided_cuda((32, 32, 1), (32, 1, 1), torch.float32)
        # Topologically Sorted Source Nodes: [position_ids_expanded, matmul], Original ATen: [aten._to_copy, aten.bmm]
        triton_tem_fused__to_copy_bmm_3.run(arg7_1, buf3, buf4, grid=torch._inductor.kernel.bmm.bmm_grid(32, 32, 1, meta1), stream=stream0)
        del arg7_1
        del buf3
        buf5 = empty_strided_cuda((32, 512), (512, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1, arg10_1, buf5, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg10_1
        ps0 = 1 + s0
        ps1 = 64 + (64*s0)
        ps2 = 512 + (512*s0)
        buf6 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_2], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg5_1, buf5, buf4, buf6, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg5_1
        buf7 = buf5; del buf5  # reuse
        # Topologically Sorted Source Nodes: [value_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1, arg11_1, buf7, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg11_1
        ps3 = 1 + s3
        ps4 = 64 + (64*s3)
        buf8 = empty_strided_cuda((32, 8, 1 + s3, 64), (512 + (512*s3), 64 + (64*s3), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_2], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s3)
        triton_poi_fused_cat_6.run(arg14_1, buf7, buf8, ps3, s3, ps4, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg14_1
        buf9 = empty_strided_cuda((32, 1, 1, 1), (1, 32, 32, 32), torch.bool)
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, eq_1, all_1], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all]
        triton_red_fused_add_all_clone_eq_masked_fill_7_rnumel = 1 + s0
        triton_red_fused_add_all_clone_eq_masked_fill_7.run(arg2_1, arg6_1, buf9, s0, 32, triton_red_fused_add_all_clone_eq_masked_fill_7_rnumel, grid=grid(32), stream=stream0)
        buf10 = reinterpret_tensor(buf1, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf1  # reuse
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf2, buf4, buf10, 65536, grid=grid(65536), stream=stream0)
        ps5 = 2048 + (2048*s0)
        buf11 = empty_strided_cuda((32, 32, 1 + s0, 64), (2048 + (2048*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf6, buf11, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps6 = 2048 + (2048*s3)
        buf12 = empty_strided_cuda((32, 32, 1 + s3, 64), (2048 + (2048*s3), 64 + (64*s3), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s3)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf8, buf12, ps4, ps6, s3, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps7 = 9 + s0 + ((-1)*((1 + s0) % 8))
        buf13 = empty_strided_cuda((32, 1, 1, 9 + s0 + ((-1)*((1 + s0) % 8))), (9 + s0 + ((-1)*((1 + s0) % 8)), 1, 288 + ((-32)*((1 + s0) % 8)) + (32*s0), 1), torch.bfloat16)
        buf36 = empty_strided_cuda((32, 1, 1, 9 + s0 + ((-1)*((1 + s0) % 8))), (9 + s0 + ((-1)*((1 + s0) % 8)), 1, 288 + ((-32)*((1 + s0) % 8)) + (32*s0), 1), torch.bfloat16)
        buf60 = empty_strided_cuda((32, 1, 1, 9 + s0 + ((-1)*((1 + s0) % 8))), (9 + s0 + ((-1)*((1 + s0) % 8)), 1, 288 + ((-32)*((1 + s0) % 8)) + (32*s0), 1), torch.bfloat16)
        buf83 = empty_strided_cuda((32, 1, 1, 9 + s0 + ((-1)*((1 + s0) % 8))), (9 + s0 + ((-1)*((1 + s0) % 8)), 1, 288 + ((-32)*((1 + s0) % 8)) + (32*s0), 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output, attn_output_4, attn_output_8, attn_output_12], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 288 + ((-32)*((1 + s0) % 8)) + (32*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf13, buf36, buf60, buf83, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf14 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf10, buf11, buf12, reinterpret_tensor(buf13, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf12
        buf15 = buf14[0]
        del buf14
        buf19 = reinterpret_tensor(buf10, (32, 2048), (2048, 1), 0); del buf10  # reuse
        # Topologically Sorted Source Nodes: [attn_output_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf15, arg15_1, buf19, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg15_1
        buf21 = reinterpret_tensor(buf15, (32, 1, 2048), (2048, 2048, 1), 0); del buf15  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_6, pow_2, variance_1, add_7, rsqrt_1, hidden_states_7, to_5, hidden_states_8], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.run(arg0_1, arg1_1, buf19, arg16_1, buf21, 32, 2048, grid=grid(32), stream=stream0)
        del arg16_1
        buf22 = empty_strided_cuda((32, 8192), (8192, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf21, arg17_1, buf22, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg17_1
        buf24 = empty_strided_cuda((32, 1, 8192), (8192, 8192, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [silu, linear_5, mul_11], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf21, arg18_1, buf22, buf24, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg18_1
        buf25 = reinterpret_tensor(buf21, (32, 2048), (2048, 1), 0); del buf21  # reuse
        # Topologically Sorted Source Nodes: [down_proj], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf24, arg19_1, buf25, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg19_1
        buf27 = reinterpret_tensor(buf2, (32, 1, 2048), (2048, 2048, 1), 0); del buf2  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_10, pow_3, variance_2, add_9, rsqrt_2, hidden_states_11, to_7, hidden_states_12], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.run(arg0_1, arg1_1, buf19, buf25, arg20_1, buf27, 32, 2048, grid=grid(32), stream=stream0)
        del arg20_1
        buf28 = empty_strided_cuda((32, 2048), (2048, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [query_states_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf27, arg21_1, buf28, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg21_1
        buf29 = buf7; del buf7  # reuse
        # Topologically Sorted Source Nodes: [key_states_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf27, arg22_1, buf29, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg22_1
        buf30 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_7], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg25_1, buf29, buf4, buf30, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg25_1
        buf31 = buf29; del buf29  # reuse
        # Topologically Sorted Source Nodes: [value_states_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf27, arg23_1, buf31, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg23_1
        ps8 = 1 + s5
        ps9 = 64 + (64*s5)
        buf32 = empty_strided_cuda((32, 8, 1 + s5, 64), (512 + (512*s5), 64 + (64*s5), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_7], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s5)
        triton_poi_fused_cat_6.run(arg27_1, buf31, buf32, ps8, s5, ps9, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg27_1
        buf33 = reinterpret_tensor(buf27, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf27  # reuse
        # Topologically Sorted Source Nodes: [mul_14, cat_5, mul_15, q_embed_1, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf28, buf4, buf33, 65536, grid=grid(65536), stream=stream0)
        buf34 = buf11; del buf11  # reuse
        # Topologically Sorted Source Nodes: [mul_14, cat_5, mul_15, q_embed_1, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf30, buf34, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps10 = 2048 + (2048*s5)
        buf35 = empty_strided_cuda((32, 32, 1 + s5, 64), (2048 + (2048*s5), 64 + (64*s5), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_14, cat_5, mul_15, q_embed_1, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s5)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf32, buf35, ps9, ps10, s5, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_14, cat_5, mul_15, q_embed_1, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf37 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf33, buf34, buf35, reinterpret_tensor(buf36, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf35
        buf38 = buf37[0]
        del buf37
        buf42 = reinterpret_tensor(buf33, (32, 2048), (2048, 1), 0); del buf33  # reuse
        # Topologically Sorted Source Nodes: [attn_output_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf38, arg28_1, buf42, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg28_1
        buf43 = reinterpret_tensor(buf19, (32, 1, 2048), (2048, 65536, 1), 0); del buf19  # reuse
        buf45 = reinterpret_tensor(buf38, (32, 1, 2048), (2048, 2048, 1), 0); del buf38  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_15, hidden_states_16, pow_4, variance_3, add_13, rsqrt_3, hidden_states_17, to_9, hidden_states_18], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.run(buf43, arg0_1, arg1_1, buf25, buf42, arg29_1, buf45, 32, 2048, grid=grid(32), stream=stream0)
        del arg0_1
        del arg29_1
        buf46 = reinterpret_tensor(buf24, (32, 8192), (8192, 1), 0); del buf24  # reuse
        # Topologically Sorted Source Nodes: [linear_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf45, arg30_1, buf46, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg30_1
        buf48 = reinterpret_tensor(buf22, (32, 1, 8192), (8192, 8192, 1), 0); del buf22  # reuse
        # Topologically Sorted Source Nodes: [silu_1, linear_12, mul_20], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf45, arg31_1, buf46, buf48, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg31_1
        buf49 = reinterpret_tensor(buf45, (32, 2048), (2048, 1), 0); del buf45  # reuse
        # Topologically Sorted Source Nodes: [down_proj_1], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf48, arg32_1, buf49, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg32_1
        buf51 = reinterpret_tensor(buf42, (32, 1, 2048), (2048, 2048, 1), 0); del buf42  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20, pow_5, variance_4, add_15, rsqrt_4, hidden_states_21, to_11, hidden_states_22], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf43, buf49, arg33_1, buf51, 32, 2048, grid=grid(32), stream=stream0)
        del arg33_1
        buf52 = buf25; del buf25  # reuse
        # Topologically Sorted Source Nodes: [query_states_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf51, arg34_1, buf52, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg34_1
        buf53 = buf31; del buf31  # reuse
        # Topologically Sorted Source Nodes: [key_states_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf51, arg35_1, buf53, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg35_1
        buf54 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_12], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg37_1, buf53, buf4, buf54, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg37_1
        buf55 = buf53; del buf53  # reuse
        # Topologically Sorted Source Nodes: [value_states_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf51, arg36_1, buf55, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg36_1
        ps11 = 1 + s7
        ps12 = 64 + (64*s7)
        buf56 = empty_strided_cuda((32, 8, 1 + s7, 64), (512 + (512*s7), 64 + (64*s7), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_12], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s7)
        triton_poi_fused_cat_6.run(arg39_1, buf55, buf56, ps11, s7, ps12, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg39_1
        buf57 = reinterpret_tensor(buf51, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf51  # reuse
        # Topologically Sorted Source Nodes: [mul_23, cat_9, mul_24, q_embed_2, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf52, buf4, buf57, 65536, grid=grid(65536), stream=stream0)
        buf58 = buf34; del buf34  # reuse
        # Topologically Sorted Source Nodes: [mul_23, cat_9, mul_24, q_embed_2, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf54, buf58, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps13 = 2048 + (2048*s7)
        buf59 = empty_strided_cuda((32, 32, 1 + s7, 64), (2048 + (2048*s7), 64 + (64*s7), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_23, cat_9, mul_24, q_embed_2, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s7)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf56, buf59, ps12, ps13, s7, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_23, cat_9, mul_24, q_embed_2, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf61 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf57, buf58, buf59, reinterpret_tensor(buf60, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf59
        buf62 = buf61[0]
        del buf61
        buf66 = reinterpret_tensor(buf57, (32, 2048), (2048, 1), 0); del buf57  # reuse
        # Topologically Sorted Source Nodes: [attn_output_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf62, arg40_1, buf66, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg40_1
        buf68 = reinterpret_tensor(buf62, (32, 1, 2048), (2048, 2048, 1), 0); del buf62  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_26, pow_6, variance_5, add_19, rsqrt_5, hidden_states_27, to_13, hidden_states_28], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf43, buf49, buf66, arg41_1, buf68, 32, 2048, grid=grid(32), stream=stream0)
        del arg41_1
        buf69 = reinterpret_tensor(buf48, (32, 8192), (8192, 1), 0); del buf48  # reuse
        # Topologically Sorted Source Nodes: [linear_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf68, arg42_1, buf69, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg42_1
        buf71 = reinterpret_tensor(buf46, (32, 1, 8192), (8192, 8192, 1), 0); del buf46  # reuse
        # Topologically Sorted Source Nodes: [silu_2, linear_19, mul_29], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf68, arg43_1, buf69, buf71, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg43_1
        buf72 = reinterpret_tensor(buf68, (32, 2048), (2048, 1), 0); del buf68  # reuse
        # Topologically Sorted Source Nodes: [down_proj_2], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf71, arg44_1, buf72, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg44_1
        buf74 = reinterpret_tensor(buf52, (32, 1, 2048), (2048, 2048, 1), 0); del buf52  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_30, pow_7, variance_6, add_21, rsqrt_6, hidden_states_31, to_15, hidden_states_32], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf43, buf49, buf66, buf72, arg45_1, buf74, 32, 2048, grid=grid(32), stream=stream0)
        del arg45_1
        buf75 = buf28; del buf28  # reuse
        # Topologically Sorted Source Nodes: [query_states_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf74, arg46_1, buf75, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg46_1
        buf76 = buf55; del buf55  # reuse
        # Topologically Sorted Source Nodes: [key_states_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf74, arg47_1, buf76, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg47_1
        buf77 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_17], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg49_1, buf76, buf4, buf77, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg49_1
        buf78 = buf76; del buf76  # reuse
        # Topologically Sorted Source Nodes: [value_states_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf74, arg48_1, buf78, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg48_1
        ps14 = 1 + s9
        ps15 = 64 + (64*s9)
        buf79 = empty_strided_cuda((32, 8, 1 + s9, 64), (512 + (512*s9), 64 + (64*s9), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_17], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s9)
        triton_poi_fused_cat_6.run(arg51_1, buf78, buf79, ps14, s9, ps15, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg51_1
        buf80 = reinterpret_tensor(buf74, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf74  # reuse
        # Topologically Sorted Source Nodes: [mul_32, cat_13, mul_33, q_embed_3, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf75, buf4, buf80, 65536, grid=grid(65536), stream=stream0)
        del buf75
        buf81 = buf58; del buf58  # reuse
        # Topologically Sorted Source Nodes: [mul_32, cat_13, mul_33, q_embed_3, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf77, buf81, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps16 = 2048 + (2048*s9)
        buf82 = empty_strided_cuda((32, 32, 1 + s9, 64), (2048 + (2048*s9), 64 + (64*s9), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_32, cat_13, mul_33, q_embed_3, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s9)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf79, buf82, ps15, ps16, s9, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_32, cat_13, mul_33, q_embed_3, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf84 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf80, buf81, buf82, reinterpret_tensor(buf83, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf82
        buf85 = buf84[0]
        del buf84
        buf89 = reinterpret_tensor(buf80, (32, 2048), (2048, 1), 0); del buf80  # reuse
        # Topologically Sorted Source Nodes: [attn_output_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf85, arg52_1, buf89, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg52_1
        buf90 = buf43; del buf43  # reuse
        buf92 = reinterpret_tensor(buf85, (32, 1, 2048), (2048, 2048, 1), 0); del buf85  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_35, hidden_states_36, pow_8, variance_7, add_25, rsqrt_7, hidden_states_37, to_17, hidden_states_38], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf90, buf49, buf66, buf72, buf89, arg53_1, buf92, 32, 2048, grid=grid(32), stream=stream0)
        del arg53_1
        del buf49
        buf93 = reinterpret_tensor(buf71, (32, 8192), (8192, 1), 0); del buf71  # reuse
        # Topologically Sorted Source Nodes: [linear_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf92, arg54_1, buf93, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg54_1
        buf95 = reinterpret_tensor(buf69, (32, 1, 8192), (8192, 8192, 1), 0); del buf69  # reuse
        # Topologically Sorted Source Nodes: [silu_3, linear_26, mul_38], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf92, arg55_1, buf93, buf95, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg55_1
        buf96 = reinterpret_tensor(buf92, (32, 2048), (2048, 1), 0); del buf92  # reuse
        # Topologically Sorted Source Nodes: [down_proj_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf95, arg56_1, buf96, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg56_1
        buf98 = reinterpret_tensor(buf89, (32, 1, 2048), (2048, 2048, 1), 0); del buf89  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_40, pow_9, variance_8, add_27, rsqrt_8, hidden_states_41, to_19, hidden_states_42], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf90, buf96, arg57_1, buf98, 32, 2048, grid=grid(32), stream=stream0)
        del arg57_1
        buf99 = buf72; del buf72  # reuse
        # Topologically Sorted Source Nodes: [query_states_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf98, arg58_1, buf99, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg58_1
        buf100 = buf78; del buf78  # reuse
        # Topologically Sorted Source Nodes: [key_states_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf98, arg59_1, buf100, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg59_1
        buf101 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_22], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg61_1, buf100, buf4, buf101, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg61_1
        buf102 = buf100; del buf100  # reuse
        # Topologically Sorted Source Nodes: [value_states_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf98, arg60_1, buf102, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg60_1
        ps17 = 1 + s11
        ps18 = 64 + (64*s11)
        buf103 = empty_strided_cuda((32, 8, 1 + s11, 64), (512 + (512*s11), 64 + (64*s11), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_22], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s11)
        triton_poi_fused_cat_6.run(arg63_1, buf102, buf103, ps17, s11, ps18, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg63_1
        buf104 = reinterpret_tensor(buf98, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf98  # reuse
        # Topologically Sorted Source Nodes: [mul_41, cat_17, mul_42, q_embed_4, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf99, buf4, buf104, 65536, grid=grid(65536), stream=stream0)
        buf105 = buf81; del buf81  # reuse
        # Topologically Sorted Source Nodes: [mul_41, cat_17, mul_42, q_embed_4, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf101, buf105, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps19 = 2048 + (2048*s11)
        buf106 = empty_strided_cuda((32, 32, 1 + s11, 64), (2048 + (2048*s11), 64 + (64*s11), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_41, cat_17, mul_42, q_embed_4, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s11)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf103, buf106, ps18, ps19, s11, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        buf107 = buf83; del buf83  # reuse
        buf130 = buf60; del buf60  # reuse
        buf154 = buf36; del buf36  # reuse
        buf177 = buf13; del buf13  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output_16, attn_output_20, attn_output_24, attn_output_28], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 288 + ((-32)*((1 + s0) % 8)) + (32*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf107, buf130, buf154, buf177, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_41, cat_17, mul_42, q_embed_4, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf108 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf104, buf105, buf106, reinterpret_tensor(buf107, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf106
        buf109 = buf108[0]
        del buf108
        buf113 = reinterpret_tensor(buf104, (32, 2048), (2048, 1), 0); del buf104  # reuse
        # Topologically Sorted Source Nodes: [attn_output_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf109, arg64_1, buf113, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg64_1
        buf115 = reinterpret_tensor(buf109, (32, 1, 2048), (2048, 2048, 1), 0); del buf109  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_46, pow_10, variance_9, add_31, rsqrt_9, hidden_states_47, to_21, hidden_states_48], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf90, buf96, buf113, arg65_1, buf115, 32, 2048, grid=grid(32), stream=stream0)
        del arg65_1
        buf116 = reinterpret_tensor(buf95, (32, 8192), (8192, 1), 0); del buf95  # reuse
        # Topologically Sorted Source Nodes: [linear_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf115, arg66_1, buf116, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg66_1
        buf118 = reinterpret_tensor(buf93, (32, 1, 8192), (8192, 8192, 1), 0); del buf93  # reuse
        # Topologically Sorted Source Nodes: [silu_4, linear_33, mul_47], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf115, arg67_1, buf116, buf118, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg67_1
        buf119 = reinterpret_tensor(buf115, (32, 2048), (2048, 1), 0); del buf115  # reuse
        # Topologically Sorted Source Nodes: [down_proj_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf118, arg68_1, buf119, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg68_1
        buf121 = reinterpret_tensor(buf99, (32, 1, 2048), (2048, 2048, 1), 0); del buf99  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_49, hidden_states_50, pow_11, variance_10, add_33, rsqrt_10, hidden_states_51, to_23, hidden_states_52], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf90, buf96, buf113, buf119, arg69_1, buf121, 32, 2048, grid=grid(32), stream=stream0)
        del arg69_1
        buf122 = buf66; del buf66  # reuse
        # Topologically Sorted Source Nodes: [query_states_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf121, arg70_1, buf122, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg70_1
        buf123 = buf102; del buf102  # reuse
        # Topologically Sorted Source Nodes: [key_states_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf121, arg71_1, buf123, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg71_1
        buf124 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_27], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg73_1, buf123, buf4, buf124, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg73_1
        buf125 = buf123; del buf123  # reuse
        # Topologically Sorted Source Nodes: [value_states_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf121, arg72_1, buf125, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg72_1
        ps20 = 1 + s13
        ps21 = 64 + (64*s13)
        buf126 = empty_strided_cuda((32, 8, 1 + s13, 64), (512 + (512*s13), 64 + (64*s13), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_27], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s13)
        triton_poi_fused_cat_6.run(arg75_1, buf125, buf126, ps20, s13, ps21, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg75_1
        buf127 = reinterpret_tensor(buf121, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf121  # reuse
        # Topologically Sorted Source Nodes: [mul_50, cat_21, mul_51, q_embed_5, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf122, buf4, buf127, 65536, grid=grid(65536), stream=stream0)
        del buf122
        buf128 = buf105; del buf105  # reuse
        # Topologically Sorted Source Nodes: [mul_50, cat_21, mul_51, q_embed_5, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf124, buf128, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps22 = 2048 + (2048*s13)
        buf129 = empty_strided_cuda((32, 32, 1 + s13, 64), (2048 + (2048*s13), 64 + (64*s13), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_50, cat_21, mul_51, q_embed_5, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s13)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf126, buf129, ps21, ps22, s13, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_50, cat_21, mul_51, q_embed_5, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf131 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf127, buf128, buf129, reinterpret_tensor(buf130, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf129
        buf132 = buf131[0]
        del buf131
        buf136 = reinterpret_tensor(buf127, (32, 2048), (2048, 1), 0); del buf127  # reuse
        # Topologically Sorted Source Nodes: [attn_output_23], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf132, arg76_1, buf136, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg76_1
        buf137 = reinterpret_tensor(buf113, (32, 1, 2048), (2048, 65536, 1), 0); del buf113  # reuse
        buf139 = reinterpret_tensor(buf132, (32, 1, 2048), (2048, 2048, 1), 0); del buf132  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_49, hidden_states_55, hidden_states_56, pow_12, variance_11, add_37, rsqrt_11, hidden_states_57, to_25, hidden_states_58], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.run(buf137, buf90, buf96, buf119, buf136, arg77_1, buf139, 32, 2048, grid=grid(32), stream=stream0)
        del arg77_1
        del buf119
        buf140 = reinterpret_tensor(buf118, (32, 8192), (8192, 1), 0); del buf118  # reuse
        # Topologically Sorted Source Nodes: [linear_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf139, arg78_1, buf140, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg78_1
        buf142 = reinterpret_tensor(buf116, (32, 1, 8192), (8192, 8192, 1), 0); del buf116  # reuse
        # Topologically Sorted Source Nodes: [silu_5, linear_40, mul_56], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf139, arg79_1, buf140, buf142, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg79_1
        buf143 = reinterpret_tensor(buf139, (32, 2048), (2048, 1), 0); del buf139  # reuse
        # Topologically Sorted Source Nodes: [down_proj_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf142, arg80_1, buf143, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg80_1
        buf145 = reinterpret_tensor(buf96, (32, 1, 2048), (2048, 2048, 1), 0); del buf96  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_60, pow_13, variance_12, add_39, rsqrt_12, hidden_states_61, to_27, hidden_states_62], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf137, buf143, arg81_1, buf145, 32, 2048, grid=grid(32), stream=stream0)
        del arg81_1
        buf146 = reinterpret_tensor(buf90, (32, 2048), (2048, 1), 0); del buf90  # reuse
        # Topologically Sorted Source Nodes: [query_states_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf145, arg82_1, buf146, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg82_1
        buf147 = buf125; del buf125  # reuse
        # Topologically Sorted Source Nodes: [key_states_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf145, arg83_1, buf147, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg83_1
        buf148 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_32], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg85_1, buf147, buf4, buf148, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg85_1
        buf149 = buf147; del buf147  # reuse
        # Topologically Sorted Source Nodes: [value_states_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf145, arg84_1, buf149, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg84_1
        ps23 = 1 + s15
        ps24 = 64 + (64*s15)
        buf150 = empty_strided_cuda((32, 8, 1 + s15, 64), (512 + (512*s15), 64 + (64*s15), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_32], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s15)
        triton_poi_fused_cat_6.run(arg87_1, buf149, buf150, ps23, s15, ps24, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg87_1
        buf151 = reinterpret_tensor(buf145, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf145  # reuse
        # Topologically Sorted Source Nodes: [mul_59, cat_25, mul_60, q_embed_6, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf146, buf4, buf151, 65536, grid=grid(65536), stream=stream0)
        buf152 = buf128; del buf128  # reuse
        # Topologically Sorted Source Nodes: [mul_59, cat_25, mul_60, q_embed_6, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf148, buf152, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps25 = 2048 + (2048*s15)
        buf153 = empty_strided_cuda((32, 32, 1 + s15, 64), (2048 + (2048*s15), 64 + (64*s15), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_59, cat_25, mul_60, q_embed_6, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s15)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf150, buf153, ps24, ps25, s15, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_59, cat_25, mul_60, q_embed_6, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf155 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf151, buf152, buf153, reinterpret_tensor(buf154, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf153
        buf156 = buf155[0]
        del buf155
        buf160 = reinterpret_tensor(buf151, (32, 2048), (2048, 1), 0); del buf151  # reuse
        # Topologically Sorted Source Nodes: [attn_output_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf156, arg88_1, buf160, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg88_1
        buf162 = reinterpret_tensor(buf156, (32, 1, 2048), (2048, 2048, 1), 0); del buf156  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_66, pow_14, variance_13, add_43, rsqrt_13, hidden_states_67, to_29, hidden_states_68], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf137, buf143, buf160, arg89_1, buf162, 32, 2048, grid=grid(32), stream=stream0)
        del arg89_1
        buf163 = reinterpret_tensor(buf142, (32, 8192), (8192, 1), 0); del buf142  # reuse
        # Topologically Sorted Source Nodes: [linear_46], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf162, arg90_1, buf163, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg90_1
        buf165 = reinterpret_tensor(buf140, (32, 1, 8192), (8192, 8192, 1), 0); del buf140  # reuse
        # Topologically Sorted Source Nodes: [silu_6, linear_47, mul_65], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf162, arg91_1, buf163, buf165, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg91_1
        buf166 = reinterpret_tensor(buf162, (32, 2048), (2048, 1), 0); del buf162  # reuse
        # Topologically Sorted Source Nodes: [down_proj_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf165, arg92_1, buf166, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg92_1
        buf168 = reinterpret_tensor(buf146, (32, 1, 2048), (2048, 2048, 1), 0); del buf146  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_69, hidden_states_70, pow_15, variance_14, add_45, rsqrt_14, hidden_states_71, to_31, hidden_states_72], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf137, buf143, buf160, buf166, arg93_1, buf168, 32, 2048, grid=grid(32), stream=stream0)
        del arg93_1
        buf169 = buf136; del buf136  # reuse
        # Topologically Sorted Source Nodes: [query_states_21], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf168, arg94_1, buf169, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg94_1
        buf170 = buf149; del buf149  # reuse
        # Topologically Sorted Source Nodes: [key_states_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf168, arg95_1, buf170, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg95_1
        buf171 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_37], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg97_1, buf170, buf4, buf171, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg97_1
        buf172 = buf170; del buf170  # reuse
        # Topologically Sorted Source Nodes: [value_states_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf168, arg96_1, buf172, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg96_1
        ps26 = 1 + s17
        ps27 = 64 + (64*s17)
        buf173 = empty_strided_cuda((32, 8, 1 + s17, 64), (512 + (512*s17), 64 + (64*s17), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_37], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s17)
        triton_poi_fused_cat_6.run(arg99_1, buf172, buf173, ps26, s17, ps27, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg99_1
        buf174 = reinterpret_tensor(buf168, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf168  # reuse
        # Topologically Sorted Source Nodes: [mul_68, cat_29, mul_69, q_embed_7, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf169, buf4, buf174, 65536, grid=grid(65536), stream=stream0)
        del buf169
        buf175 = buf152; del buf152  # reuse
        # Topologically Sorted Source Nodes: [mul_68, cat_29, mul_69, q_embed_7, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf171, buf175, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps28 = 2048 + (2048*s17)
        buf176 = empty_strided_cuda((32, 32, 1 + s17, 64), (2048 + (2048*s17), 64 + (64*s17), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_68, cat_29, mul_69, q_embed_7, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s17)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf173, buf176, ps27, ps28, s17, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_68, cat_29, mul_69, q_embed_7, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf178 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf174, buf175, buf176, reinterpret_tensor(buf177, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf176
        buf179 = buf178[0]
        del buf178
        buf183 = reinterpret_tensor(buf174, (32, 2048), (2048, 1), 0); del buf174  # reuse
        # Topologically Sorted Source Nodes: [attn_output_31], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf179, arg100_1, buf183, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg100_1
        buf184 = buf137; del buf137  # reuse
        buf186 = reinterpret_tensor(buf179, (32, 1, 2048), (2048, 2048, 1), 0); del buf179  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_69, hidden_states_75, hidden_states_76, pow_16, variance_15, add_49, rsqrt_15, hidden_states_77, to_33, hidden_states_78], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf184, buf143, buf160, buf166, buf183, arg101_1, buf186, 32, 2048, grid=grid(32), stream=stream0)
        del arg101_1
        del buf143
        buf187 = reinterpret_tensor(buf165, (32, 8192), (8192, 1), 0); del buf165  # reuse
        # Topologically Sorted Source Nodes: [linear_53], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf186, arg102_1, buf187, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg102_1
        buf189 = reinterpret_tensor(buf163, (32, 1, 8192), (8192, 8192, 1), 0); del buf163  # reuse
        # Topologically Sorted Source Nodes: [silu_7, linear_54, mul_74], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf186, arg103_1, buf187, buf189, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg103_1
        buf190 = reinterpret_tensor(buf186, (32, 2048), (2048, 1), 0); del buf186  # reuse
        # Topologically Sorted Source Nodes: [down_proj_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf189, arg104_1, buf190, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg104_1
        buf192 = reinterpret_tensor(buf183, (32, 1, 2048), (2048, 2048, 1), 0); del buf183  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_80, pow_17, variance_16, add_51, rsqrt_16, hidden_states_81, to_35, hidden_states_82], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf184, buf190, arg105_1, buf192, 32, 2048, grid=grid(32), stream=stream0)
        del arg105_1
        buf193 = buf166; del buf166  # reuse
        # Topologically Sorted Source Nodes: [query_states_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf192, arg106_1, buf193, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg106_1
        buf194 = buf172; del buf172  # reuse
        # Topologically Sorted Source Nodes: [key_states_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf192, arg107_1, buf194, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg107_1
        buf195 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_42], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg109_1, buf194, buf4, buf195, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg109_1
        buf196 = buf194; del buf194  # reuse
        # Topologically Sorted Source Nodes: [value_states_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf192, arg108_1, buf196, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg108_1
        ps29 = 1 + s19
        ps30 = 64 + (64*s19)
        buf197 = empty_strided_cuda((32, 8, 1 + s19, 64), (512 + (512*s19), 64 + (64*s19), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_42], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s19)
        triton_poi_fused_cat_6.run(arg111_1, buf196, buf197, ps29, s19, ps30, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg111_1
        buf198 = reinterpret_tensor(buf192, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf192  # reuse
        # Topologically Sorted Source Nodes: [mul_77, cat_33, mul_78, q_embed_8, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf193, buf4, buf198, 65536, grid=grid(65536), stream=stream0)
        buf199 = buf175; del buf175  # reuse
        # Topologically Sorted Source Nodes: [mul_77, cat_33, mul_78, q_embed_8, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf195, buf199, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps31 = 2048 + (2048*s19)
        buf200 = empty_strided_cuda((32, 32, 1 + s19, 64), (2048 + (2048*s19), 64 + (64*s19), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_77, cat_33, mul_78, q_embed_8, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s19)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf197, buf200, ps30, ps31, s19, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        buf201 = buf177; del buf177  # reuse
        buf224 = buf154; del buf154  # reuse
        buf248 = buf130; del buf130  # reuse
        buf271 = buf107; del buf107  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output_32, attn_output_36, attn_output_40, attn_output_44], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 288 + ((-32)*((1 + s0) % 8)) + (32*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf201, buf224, buf248, buf271, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_77, cat_33, mul_78, q_embed_8, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf202 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf198, buf199, buf200, reinterpret_tensor(buf201, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf200
        buf203 = buf202[0]
        del buf202
        buf207 = reinterpret_tensor(buf198, (32, 2048), (2048, 1), 0); del buf198  # reuse
        # Topologically Sorted Source Nodes: [attn_output_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf203, arg112_1, buf207, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg112_1
        buf209 = reinterpret_tensor(buf203, (32, 1, 2048), (2048, 2048, 1), 0); del buf203  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_86, pow_18, variance_17, add_55, rsqrt_17, hidden_states_87, to_37, hidden_states_88], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf184, buf190, buf207, arg113_1, buf209, 32, 2048, grid=grid(32), stream=stream0)
        del arg113_1
        buf210 = reinterpret_tensor(buf189, (32, 8192), (8192, 1), 0); del buf189  # reuse
        # Topologically Sorted Source Nodes: [linear_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf209, arg114_1, buf210, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg114_1
        buf212 = reinterpret_tensor(buf187, (32, 1, 8192), (8192, 8192, 1), 0); del buf187  # reuse
        # Topologically Sorted Source Nodes: [silu_8, linear_61, mul_83], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf209, arg115_1, buf210, buf212, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg115_1
        buf213 = reinterpret_tensor(buf209, (32, 2048), (2048, 1), 0); del buf209  # reuse
        # Topologically Sorted Source Nodes: [down_proj_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf212, arg116_1, buf213, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg116_1
        buf215 = reinterpret_tensor(buf193, (32, 1, 2048), (2048, 2048, 1), 0); del buf193  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_89, hidden_states_90, pow_19, variance_18, add_57, rsqrt_18, hidden_states_91, to_39, hidden_states_92], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf184, buf190, buf207, buf213, arg117_1, buf215, 32, 2048, grid=grid(32), stream=stream0)
        del arg117_1
        buf216 = buf160; del buf160  # reuse
        # Topologically Sorted Source Nodes: [query_states_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf215, arg118_1, buf216, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg118_1
        buf217 = buf196; del buf196  # reuse
        # Topologically Sorted Source Nodes: [key_states_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf215, arg119_1, buf217, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg119_1
        buf218 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_47], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg121_1, buf217, buf4, buf218, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg121_1
        buf219 = buf217; del buf217  # reuse
        # Topologically Sorted Source Nodes: [value_states_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf215, arg120_1, buf219, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg120_1
        ps32 = 1 + s21
        ps33 = 64 + (64*s21)
        buf220 = empty_strided_cuda((32, 8, 1 + s21, 64), (512 + (512*s21), 64 + (64*s21), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_47], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s21)
        triton_poi_fused_cat_6.run(arg123_1, buf219, buf220, ps32, s21, ps33, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg123_1
        buf221 = reinterpret_tensor(buf215, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf215  # reuse
        # Topologically Sorted Source Nodes: [mul_86, cat_37, mul_87, q_embed_9, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf216, buf4, buf221, 65536, grid=grid(65536), stream=stream0)
        del buf216
        buf222 = buf199; del buf199  # reuse
        # Topologically Sorted Source Nodes: [mul_86, cat_37, mul_87, q_embed_9, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf218, buf222, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps34 = 2048 + (2048*s21)
        buf223 = empty_strided_cuda((32, 32, 1 + s21, 64), (2048 + (2048*s21), 64 + (64*s21), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_86, cat_37, mul_87, q_embed_9, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s21)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf220, buf223, ps33, ps34, s21, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_86, cat_37, mul_87, q_embed_9, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf225 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf221, buf222, buf223, reinterpret_tensor(buf224, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf223
        buf226 = buf225[0]
        del buf225
        buf230 = reinterpret_tensor(buf221, (32, 2048), (2048, 1), 0); del buf221  # reuse
        # Topologically Sorted Source Nodes: [attn_output_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf226, arg124_1, buf230, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg124_1
        buf231 = buf184; del buf184  # reuse
        buf233 = reinterpret_tensor(buf226, (32, 1, 2048), (2048, 2048, 1), 0); del buf226  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_89, hidden_states_95, hidden_states_96, pow_20, variance_19, add_61, rsqrt_19, hidden_states_97, to_41, hidden_states_98], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf231, buf190, buf207, buf213, buf230, arg125_1, buf233, 32, 2048, grid=grid(32), stream=stream0)
        del arg125_1
        del buf190
        buf234 = reinterpret_tensor(buf212, (32, 8192), (8192, 1), 0); del buf212  # reuse
        # Topologically Sorted Source Nodes: [linear_67], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf233, arg126_1, buf234, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg126_1
        buf236 = reinterpret_tensor(buf210, (32, 1, 8192), (8192, 8192, 1), 0); del buf210  # reuse
        # Topologically Sorted Source Nodes: [silu_9, linear_68, mul_92], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf233, arg127_1, buf234, buf236, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg127_1
        buf237 = reinterpret_tensor(buf233, (32, 2048), (2048, 1), 0); del buf233  # reuse
        # Topologically Sorted Source Nodes: [down_proj_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf236, arg128_1, buf237, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg128_1
        buf239 = reinterpret_tensor(buf230, (32, 1, 2048), (2048, 2048, 1), 0); del buf230  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_100, pow_21, variance_20, add_63, rsqrt_20, hidden_states_101, to_43, hidden_states_102], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf231, buf237, arg129_1, buf239, 32, 2048, grid=grid(32), stream=stream0)
        del arg129_1
        buf240 = buf213; del buf213  # reuse
        # Topologically Sorted Source Nodes: [query_states_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf239, arg130_1, buf240, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg130_1
        buf241 = buf219; del buf219  # reuse
        # Topologically Sorted Source Nodes: [key_states_50], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf239, arg131_1, buf241, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg131_1
        buf242 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_52], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg133_1, buf241, buf4, buf242, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg133_1
        buf243 = buf241; del buf241  # reuse
        # Topologically Sorted Source Nodes: [value_states_50], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf239, arg132_1, buf243, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg132_1
        ps35 = 1 + s23
        ps36 = 64 + (64*s23)
        buf244 = empty_strided_cuda((32, 8, 1 + s23, 64), (512 + (512*s23), 64 + (64*s23), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_52], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s23)
        triton_poi_fused_cat_6.run(arg135_1, buf243, buf244, ps35, s23, ps36, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg135_1
        buf245 = reinterpret_tensor(buf239, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf239  # reuse
        # Topologically Sorted Source Nodes: [mul_95, cat_41, mul_96, q_embed_10, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf240, buf4, buf245, 65536, grid=grid(65536), stream=stream0)
        buf246 = buf222; del buf222  # reuse
        # Topologically Sorted Source Nodes: [mul_95, cat_41, mul_96, q_embed_10, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf242, buf246, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps37 = 2048 + (2048*s23)
        buf247 = empty_strided_cuda((32, 32, 1 + s23, 64), (2048 + (2048*s23), 64 + (64*s23), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_95, cat_41, mul_96, q_embed_10, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s23)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf244, buf247, ps36, ps37, s23, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_95, cat_41, mul_96, q_embed_10, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf249 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf245, buf246, buf247, reinterpret_tensor(buf248, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf247
        buf250 = buf249[0]
        del buf249
        buf254 = reinterpret_tensor(buf245, (32, 2048), (2048, 1), 0); del buf245  # reuse
        # Topologically Sorted Source Nodes: [attn_output_43], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf250, arg136_1, buf254, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg136_1
        buf256 = reinterpret_tensor(buf250, (32, 1, 2048), (2048, 2048, 1), 0); del buf250  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_106, pow_22, variance_21, add_67, rsqrt_21, hidden_states_107, to_45, hidden_states_108], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf231, buf237, buf254, arg137_1, buf256, 32, 2048, grid=grid(32), stream=stream0)
        del arg137_1
        buf257 = reinterpret_tensor(buf236, (32, 8192), (8192, 1), 0); del buf236  # reuse
        # Topologically Sorted Source Nodes: [linear_74], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf256, arg138_1, buf257, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg138_1
        buf259 = reinterpret_tensor(buf234, (32, 1, 8192), (8192, 8192, 1), 0); del buf234  # reuse
        # Topologically Sorted Source Nodes: [silu_10, linear_75, mul_101], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf256, arg139_1, buf257, buf259, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg139_1
        buf260 = reinterpret_tensor(buf256, (32, 2048), (2048, 1), 0); del buf256  # reuse
        # Topologically Sorted Source Nodes: [down_proj_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf259, arg140_1, buf260, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg140_1
        buf262 = reinterpret_tensor(buf240, (32, 1, 2048), (2048, 2048, 1), 0); del buf240  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_109, hidden_states_110, pow_23, variance_22, add_69, rsqrt_22, hidden_states_111, to_47, hidden_states_112], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf231, buf237, buf254, buf260, arg141_1, buf262, 32, 2048, grid=grid(32), stream=stream0)
        del arg141_1
        buf263 = buf207; del buf207  # reuse
        # Topologically Sorted Source Nodes: [query_states_33], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf262, arg142_1, buf263, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg142_1
        buf264 = buf243; del buf243  # reuse
        # Topologically Sorted Source Nodes: [key_states_55], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf262, arg143_1, buf264, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg143_1
        buf265 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_57], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg145_1, buf264, buf4, buf265, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg145_1
        buf266 = buf264; del buf264  # reuse
        # Topologically Sorted Source Nodes: [value_states_55], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf262, arg144_1, buf266, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg144_1
        ps38 = 1 + s25
        ps39 = 64 + (64*s25)
        buf267 = empty_strided_cuda((32, 8, 1 + s25, 64), (512 + (512*s25), 64 + (64*s25), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_57], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s25)
        triton_poi_fused_cat_6.run(arg147_1, buf266, buf267, ps38, s25, ps39, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg147_1
        buf268 = reinterpret_tensor(buf262, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf262  # reuse
        # Topologically Sorted Source Nodes: [mul_104, cat_45, mul_105, q_embed_11, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf263, buf4, buf268, 65536, grid=grid(65536), stream=stream0)
        del buf263
        buf269 = buf246; del buf246  # reuse
        # Topologically Sorted Source Nodes: [mul_104, cat_45, mul_105, q_embed_11, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf265, buf269, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps40 = 2048 + (2048*s25)
        buf270 = empty_strided_cuda((32, 32, 1 + s25, 64), (2048 + (2048*s25), 64 + (64*s25), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_104, cat_45, mul_105, q_embed_11, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s25)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf267, buf270, ps39, ps40, s25, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_104, cat_45, mul_105, q_embed_11, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf272 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf268, buf269, buf270, reinterpret_tensor(buf271, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf270
        buf273 = buf272[0]
        del buf272
        buf277 = reinterpret_tensor(buf268, (32, 2048), (2048, 1), 0); del buf268  # reuse
        # Topologically Sorted Source Nodes: [attn_output_47], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf273, arg148_1, buf277, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg148_1
        buf278 = buf231; del buf231  # reuse
        buf280 = reinterpret_tensor(buf273, (32, 1, 2048), (2048, 2048, 1), 0); del buf273  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_109, hidden_states_115, hidden_states_116, pow_24, variance_23, add_73, rsqrt_23, hidden_states_117, to_49, hidden_states_118], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf278, buf237, buf254, buf260, buf277, arg149_1, buf280, 32, 2048, grid=grid(32), stream=stream0)
        del arg149_1
        del buf237
        buf281 = reinterpret_tensor(buf259, (32, 8192), (8192, 1), 0); del buf259  # reuse
        # Topologically Sorted Source Nodes: [linear_81], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf280, arg150_1, buf281, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg150_1
        buf283 = reinterpret_tensor(buf257, (32, 1, 8192), (8192, 8192, 1), 0); del buf257  # reuse
        # Topologically Sorted Source Nodes: [silu_11, linear_82, mul_110], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf280, arg151_1, buf281, buf283, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg151_1
        buf284 = reinterpret_tensor(buf280, (32, 2048), (2048, 1), 0); del buf280  # reuse
        # Topologically Sorted Source Nodes: [down_proj_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf283, arg152_1, buf284, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg152_1
        buf286 = reinterpret_tensor(buf277, (32, 1, 2048), (2048, 2048, 1), 0); del buf277  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_120, pow_25, variance_24, add_75, rsqrt_24, hidden_states_121, to_51, hidden_states_122], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf278, buf284, arg153_1, buf286, 32, 2048, grid=grid(32), stream=stream0)
        del arg153_1
        buf287 = buf260; del buf260  # reuse
        # Topologically Sorted Source Nodes: [query_states_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf286, arg154_1, buf287, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg154_1
        buf288 = buf266; del buf266  # reuse
        # Topologically Sorted Source Nodes: [key_states_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf286, arg155_1, buf288, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg155_1
        buf289 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_62], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg157_1, buf288, buf4, buf289, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg157_1
        buf290 = buf288; del buf288  # reuse
        # Topologically Sorted Source Nodes: [value_states_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf286, arg156_1, buf290, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg156_1
        ps41 = 1 + s27
        ps42 = 64 + (64*s27)
        buf291 = empty_strided_cuda((32, 8, 1 + s27, 64), (512 + (512*s27), 64 + (64*s27), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_62], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s27)
        triton_poi_fused_cat_6.run(arg159_1, buf290, buf291, ps41, s27, ps42, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg159_1
        buf292 = reinterpret_tensor(buf286, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf286  # reuse
        # Topologically Sorted Source Nodes: [mul_113, cat_49, mul_114, q_embed_12, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf287, buf4, buf292, 65536, grid=grid(65536), stream=stream0)
        buf293 = buf269; del buf269  # reuse
        # Topologically Sorted Source Nodes: [mul_113, cat_49, mul_114, q_embed_12, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf289, buf293, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps43 = 2048 + (2048*s27)
        buf294 = empty_strided_cuda((32, 32, 1 + s27, 64), (2048 + (2048*s27), 64 + (64*s27), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_113, cat_49, mul_114, q_embed_12, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s27)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf291, buf294, ps42, ps43, s27, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        buf295 = buf271; del buf271  # reuse
        buf318 = buf248; del buf248  # reuse
        buf342 = buf224; del buf224  # reuse
        buf365 = buf201; del buf201  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_3, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_4, attn_output_48, attn_output_52, attn_output_56, attn_output_60], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel = 288 + ((-32)*((1 + s0) % 8)) + (32*s0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg6_1, buf9, buf295, buf318, buf342, buf365, ps7, ps0, s0, triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel, grid=grid(triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10_xnumel), stream=stream0)
        del arg2_1
        del arg6_1
        del buf9
        # Topologically Sorted Source Nodes: [mul_113, cat_49, mul_114, q_embed_12, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf296 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf292, buf293, buf294, reinterpret_tensor(buf295, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf294
        del buf295
        buf297 = buf296[0]
        del buf296
        buf301 = reinterpret_tensor(buf292, (32, 2048), (2048, 1), 0); del buf292  # reuse
        # Topologically Sorted Source Nodes: [attn_output_51], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf297, arg160_1, buf301, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg160_1
        buf303 = reinterpret_tensor(buf297, (32, 1, 2048), (2048, 2048, 1), 0); del buf297  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_126, pow_26, variance_25, add_79, rsqrt_25, hidden_states_127, to_53, hidden_states_128], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf278, buf284, buf301, arg161_1, buf303, 32, 2048, grid=grid(32), stream=stream0)
        del arg161_1
        buf304 = reinterpret_tensor(buf283, (32, 8192), (8192, 1), 0); del buf283  # reuse
        # Topologically Sorted Source Nodes: [linear_88], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf303, arg162_1, buf304, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg162_1
        buf306 = reinterpret_tensor(buf281, (32, 1, 8192), (8192, 8192, 1), 0); del buf281  # reuse
        # Topologically Sorted Source Nodes: [silu_12, linear_89, mul_119], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf303, arg163_1, buf304, buf306, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg163_1
        buf307 = reinterpret_tensor(buf303, (32, 2048), (2048, 1), 0); del buf303  # reuse
        # Topologically Sorted Source Nodes: [down_proj_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf306, arg164_1, buf307, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg164_1
        buf309 = reinterpret_tensor(buf287, (32, 1, 2048), (2048, 2048, 1), 0); del buf287  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_129, hidden_states_130, pow_27, variance_26, add_81, rsqrt_26, hidden_states_131, to_55, hidden_states_132], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf278, buf284, buf301, buf307, arg165_1, buf309, 32, 2048, grid=grid(32), stream=stream0)
        del arg165_1
        buf310 = buf254; del buf254  # reuse
        # Topologically Sorted Source Nodes: [query_states_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf309, arg166_1, buf310, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg166_1
        buf311 = buf290; del buf290  # reuse
        # Topologically Sorted Source Nodes: [key_states_65], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf309, arg167_1, buf311, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg167_1
        buf312 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_67], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg169_1, buf311, buf4, buf312, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg169_1
        buf313 = buf311; del buf311  # reuse
        # Topologically Sorted Source Nodes: [value_states_65], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf309, arg168_1, buf313, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg168_1
        ps44 = 1 + s29
        ps45 = 64 + (64*s29)
        buf314 = empty_strided_cuda((32, 8, 1 + s29, 64), (512 + (512*s29), 64 + (64*s29), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_67], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s29)
        triton_poi_fused_cat_6.run(arg171_1, buf313, buf314, ps44, s29, ps45, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg171_1
        buf315 = reinterpret_tensor(buf309, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf309  # reuse
        # Topologically Sorted Source Nodes: [mul_122, cat_53, mul_123, q_embed_13, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf310, buf4, buf315, 65536, grid=grid(65536), stream=stream0)
        del buf310
        buf316 = buf293; del buf293  # reuse
        # Topologically Sorted Source Nodes: [mul_122, cat_53, mul_123, q_embed_13, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf312, buf316, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps46 = 2048 + (2048*s29)
        buf317 = empty_strided_cuda((32, 32, 1 + s29, 64), (2048 + (2048*s29), 64 + (64*s29), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_122, cat_53, mul_123, q_embed_13, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s29)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf314, buf317, ps45, ps46, s29, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_122, cat_53, mul_123, q_embed_13, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf319 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf315, buf316, buf317, reinterpret_tensor(buf318, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf317
        del buf318
        buf320 = buf319[0]
        del buf319
        buf324 = reinterpret_tensor(buf315, (32, 2048), (2048, 1), 0); del buf315  # reuse
        # Topologically Sorted Source Nodes: [attn_output_55], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf320, arg172_1, buf324, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg172_1
        buf325 = buf278; del buf278  # reuse
        buf327 = reinterpret_tensor(buf320, (32, 1, 2048), (2048, 2048, 1), 0); del buf320  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_129, hidden_states_135, hidden_states_136, pow_28, variance_27, add_85, rsqrt_27, hidden_states_137, to_57, hidden_states_138], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf325, buf284, buf301, buf307, buf324, arg173_1, buf327, 32, 2048, grid=grid(32), stream=stream0)
        del arg173_1
        del buf284
        buf328 = reinterpret_tensor(buf306, (32, 8192), (8192, 1), 0); del buf306  # reuse
        # Topologically Sorted Source Nodes: [linear_95], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf327, arg174_1, buf328, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg174_1
        buf330 = reinterpret_tensor(buf304, (32, 1, 8192), (8192, 8192, 1), 0); del buf304  # reuse
        # Topologically Sorted Source Nodes: [silu_13, linear_96, mul_128], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf327, arg175_1, buf328, buf330, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg175_1
        buf331 = reinterpret_tensor(buf327, (32, 2048), (2048, 1), 0); del buf327  # reuse
        # Topologically Sorted Source Nodes: [down_proj_13], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf330, arg176_1, buf331, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg176_1
        buf333 = reinterpret_tensor(buf324, (32, 1, 2048), (2048, 2048, 1), 0); del buf324  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_140, pow_29, variance_28, add_87, rsqrt_28, hidden_states_141, to_59, hidden_states_142], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf325, buf331, arg177_1, buf333, 32, 2048, grid=grid(32), stream=stream0)
        del arg177_1
        buf334 = buf307; del buf307  # reuse
        # Topologically Sorted Source Nodes: [query_states_42], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf333, arg178_1, buf334, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg178_1
        buf335 = buf313; del buf313  # reuse
        # Topologically Sorted Source Nodes: [key_states_70], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf333, arg179_1, buf335, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg179_1
        buf336 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_72], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg181_1, buf335, buf4, buf336, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg181_1
        buf337 = buf335; del buf335  # reuse
        # Topologically Sorted Source Nodes: [value_states_70], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf333, arg180_1, buf337, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg180_1
        ps47 = 1 + s31
        ps48 = 64 + (64*s31)
        buf338 = empty_strided_cuda((32, 8, 1 + s31, 64), (512 + (512*s31), 64 + (64*s31), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_72], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s31)
        triton_poi_fused_cat_6.run(arg183_1, buf337, buf338, ps47, s31, ps48, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg183_1
        buf339 = reinterpret_tensor(buf333, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf333  # reuse
        # Topologically Sorted Source Nodes: [mul_131, cat_57, mul_132, q_embed_14, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf334, buf4, buf339, 65536, grid=grid(65536), stream=stream0)
        buf340 = buf316; del buf316  # reuse
        # Topologically Sorted Source Nodes: [mul_131, cat_57, mul_132, q_embed_14, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf336, buf340, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps49 = 2048 + (2048*s31)
        buf341 = empty_strided_cuda((32, 32, 1 + s31, 64), (2048 + (2048*s31), 64 + (64*s31), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_131, cat_57, mul_132, q_embed_14, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s31)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf338, buf341, ps48, ps49, s31, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_131, cat_57, mul_132, q_embed_14, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf343 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf339, buf340, buf341, reinterpret_tensor(buf342, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf341
        del buf342
        buf344 = buf343[0]
        del buf343
        buf348 = reinterpret_tensor(buf339, (32, 2048), (2048, 1), 0); del buf339  # reuse
        # Topologically Sorted Source Nodes: [attn_output_59], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf344, arg184_1, buf348, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg184_1
        buf350 = reinterpret_tensor(buf344, (32, 1, 2048), (2048, 2048, 1), 0); del buf344  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_146, pow_30, variance_29, add_91, rsqrt_29, hidden_states_147, to_61, hidden_states_148], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf325, buf331, buf348, arg185_1, buf350, 32, 2048, grid=grid(32), stream=stream0)
        del arg185_1
        buf351 = reinterpret_tensor(buf330, (32, 8192), (8192, 1), 0); del buf330  # reuse
        # Topologically Sorted Source Nodes: [linear_102], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf350, arg186_1, buf351, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg186_1
        buf353 = reinterpret_tensor(buf328, (32, 1, 8192), (8192, 8192, 1), 0); del buf328  # reuse
        # Topologically Sorted Source Nodes: [silu_14, linear_103, mul_137], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf350, arg187_1, buf351, buf353, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg187_1
        buf354 = reinterpret_tensor(buf350, (32, 2048), (2048, 1), 0); del buf350  # reuse
        # Topologically Sorted Source Nodes: [down_proj_14], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf353, arg188_1, buf354, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg188_1
        buf356 = reinterpret_tensor(buf334, (32, 1, 2048), (2048, 2048, 1), 0); del buf334  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_149, hidden_states_150, pow_31, variance_30, add_93, rsqrt_30, hidden_states_151, to_63, hidden_states_152], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf325, buf331, buf348, buf354, arg189_1, buf356, 32, 2048, grid=grid(32), stream=stream0)
        del arg189_1
        buf357 = buf301; del buf301  # reuse
        # Topologically Sorted Source Nodes: [query_states_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf356, arg190_1, buf357, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg190_1
        buf358 = buf337; del buf337  # reuse
        # Topologically Sorted Source Nodes: [key_states_75], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf356, arg191_1, buf358, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg191_1
        buf359 = empty_strided_cuda((32, 8, 1 + s0, 64), (512 + (512*s0), 64 + (64*s0), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_77], Original ATen: [aten.cat]
        triton_poi_fused_cat_5_xnumel = 16384 + (16384*s0)
        triton_poi_fused_cat_5.run(arg193_1, buf358, buf4, buf359, ps0, s0, ps1, ps2, triton_poi_fused_cat_5_xnumel, grid=grid(triton_poi_fused_cat_5_xnumel), stream=stream0)
        del arg193_1
        buf360 = buf358; del buf358  # reuse
        # Topologically Sorted Source Nodes: [value_states_75], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf356, arg192_1, buf360, grid=torch._inductor.kernel.mm_common.mm_grid(32, 512, meta0), stream=stream0)
        del arg192_1
        ps50 = 1 + s33
        ps51 = 64 + (64*s33)
        buf361 = empty_strided_cuda((32, 8, 1 + s33, 64), (512 + (512*s33), 64 + (64*s33), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [value_states_77], Original ATen: [aten.cat]
        triton_poi_fused_cat_6_xnumel = 16384 + (16384*s33)
        triton_poi_fused_cat_6.run(arg195_1, buf360, buf361, ps50, s33, ps51, triton_poi_fused_cat_6_xnumel, grid=grid(triton_poi_fused_cat_6_xnumel), stream=stream0)
        del arg195_1
        del buf360
        buf362 = reinterpret_tensor(buf356, (32, 32, 1, 64), (2048, 64, 64, 1), 0); del buf356  # reuse
        # Topologically Sorted Source Nodes: [mul_140, cat_61, mul_141, q_embed_15, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_8.run(buf357, buf4, buf362, 65536, grid=grid(65536), stream=stream0)
        del buf357
        del buf4
        buf363 = buf340; del buf340  # reuse
        # Topologically Sorted Source Nodes: [mul_140, cat_61, mul_141, q_embed_15, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf359, buf363, ps1, ps5, s0, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        ps52 = 2048 + (2048*s33)
        buf364 = empty_strided_cuda((32, 32, 1 + s33, 64), (2048 + (2048*s33), 64 + (64*s33), 64, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_140, cat_61, mul_141, q_embed_15, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel = 65536 + (65536*s33)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9.run(buf361, buf364, ps51, ps52, s33, triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel, grid=grid(triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_mul_9_xnumel), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_140, cat_61, mul_141, q_embed_15, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten._scaled_dot_product_efficient_attention]
        buf366 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf362, buf363, buf364, reinterpret_tensor(buf365, (32, 32, 1, 1 + s0), (9 + s0 + ((-1)*((1 + s0) % 8)), 0, 9 + s0 + ((-1)*((1 + s0) % 8)), 1), 0), False)
        del buf363
        del buf364
        del buf365
        buf367 = buf366[0]
        del buf366
        buf371 = reinterpret_tensor(buf362, (32, 2048), (2048, 1), 0); del buf362  # reuse
        # Topologically Sorted Source Nodes: [attn_output_63], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf367, arg196_1, buf371, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg196_1
        buf372 = buf325; del buf325  # reuse
        buf374 = reinterpret_tensor(buf367, (32, 1, 2048), (2048, 2048, 1), 0); del buf367  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_149, hidden_states_155, hidden_states_156, pow_32, variance_31, add_97, rsqrt_31, hidden_states_157, to_65, hidden_states_158], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf372, buf331, buf348, buf354, buf371, arg197_1, buf374, 32, 2048, grid=grid(32), stream=stream0)
        del arg197_1
        del buf331
        del buf348
        del buf354
        buf375 = reinterpret_tensor(buf353, (32, 8192), (8192, 1), 0); del buf353  # reuse
        # Topologically Sorted Source Nodes: [linear_109], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf374, arg198_1, buf375, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg198_1
        buf377 = reinterpret_tensor(buf351, (32, 1, 8192), (8192, 8192, 1), 0); del buf351  # reuse
        # Topologically Sorted Source Nodes: [silu_15, linear_110, mul_146], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf374, arg199_1, buf375, buf377, grid=torch._inductor.kernel.mm_common.mm_grid(32, 8192, meta2), stream=stream0)
        del arg199_1
        del buf375
        buf378 = reinterpret_tensor(buf374, (32, 2048), (2048, 1), 0); del buf374  # reuse
        # Topologically Sorted Source Nodes: [down_proj_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf377, arg200_1, buf378, grid=torch._inductor.kernel.mm_common.mm_grid(32, 2048, meta0), stream=stream0)
        del arg200_1
        del buf377
        buf380 = reinterpret_tensor(buf371, (32, 1, 2048), (2048, 2048, 1), 0); del buf371  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_160, pow_33, variance_32, add_99, rsqrt_32, hidden_states_161, to_67, hidden_states_162], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf372, buf378, arg201_1, buf380, 32, 2048, grid=grid(32), stream=stream0)
        del arg201_1
        del buf372
        del buf378
        buf382 = empty_strided_cuda((32, 1, 128256), (128256, 128256, 1), torch.float32)
        # Topologically Sorted Source Nodes: [linear_112, logits], Original ATen: [aten.mm, aten._to_copy]
        triton_tem_fused__to_copy_mm_23.run(buf380, arg1_1, buf382, grid=torch._inductor.kernel.mm_common.mm_grid(32, 128256, meta2), stream=stream0)
        del arg1_1
    return (buf382, buf380, 1 + s2, buf6, buf30, buf54, buf77, buf101, buf124, buf148, buf171, buf195, buf218, buf242, buf265, buf289, buf312, buf336, buf359, buf8, buf32, buf56, buf79, buf103, buf126, buf150, buf173, buf197, buf220, buf244, buf267, buf291, buf314, buf338, buf361, )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((128256, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg2_1 = rand_strided((1, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((32, 1), (1, 1), device='cuda:0', dtype=torch.int64)
    arg4_1 = 13
    arg5_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg6_1 = rand_strided((32, 14), (14, 1), device='cuda:0', dtype=torch.int64)
    arg7_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg9_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg10_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg11_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg12_1 = 13
    arg13_1 = 13
    arg14_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg15_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg16_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg17_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg18_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg19_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg20_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg21_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg22_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg23_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg24_1 = 13
    arg25_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg26_1 = 13
    arg27_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg28_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg29_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg30_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg31_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg32_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg33_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg34_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg35_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg36_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg37_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg38_1 = 13
    arg39_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg40_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg41_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg42_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg43_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg44_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg45_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg46_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg47_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg48_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg49_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg50_1 = 13
    arg51_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg52_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg53_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg54_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg55_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg56_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg57_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg58_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg59_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg60_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg61_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg62_1 = 13
    arg63_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg64_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg65_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg66_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg67_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg68_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg69_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg70_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg71_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg72_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg73_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg74_1 = 13
    arg75_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg76_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg77_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg78_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg79_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg80_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg81_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg82_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg83_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg84_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg85_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg86_1 = 13
    arg87_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg88_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg89_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg90_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg91_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg92_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg93_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg94_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg95_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg96_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg97_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg98_1 = 13
    arg99_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg100_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg101_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg102_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg103_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg104_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg105_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg106_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg107_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg108_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg109_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg110_1 = 13
    arg111_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg112_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg113_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg114_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg115_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg116_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg117_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg118_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg119_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg120_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg121_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg122_1 = 13
    arg123_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg124_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg125_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg126_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg127_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg128_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg129_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg130_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg131_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg132_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg133_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg134_1 = 13
    arg135_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg136_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg137_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg138_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg139_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg140_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg141_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg142_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg143_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg144_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg145_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg146_1 = 13
    arg147_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg148_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg149_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg150_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg151_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg152_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg153_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg154_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg155_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg156_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg157_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg158_1 = 13
    arg159_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg160_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg161_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg162_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg163_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg164_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg165_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg166_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg167_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg168_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg169_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg170_1 = 13
    arg171_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg172_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg173_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg174_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg175_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg176_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg177_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg178_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg179_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg180_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg181_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg182_1 = 13
    arg183_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg184_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg185_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg186_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg187_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg188_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg189_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg190_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg191_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg192_1 = rand_strided((512, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg193_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg194_1 = 13
    arg195_1 = rand_strided((32, 8, 13, 64), (6656, 832, 64, 1), device='cuda:0', dtype=torch.bfloat16)
    arg196_1 = rand_strided((2048, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg197_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg198_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg199_1 = rand_strided((8192, 2048), (2048, 1), device='cuda:0', dtype=torch.bfloat16)
    arg200_1 = rand_strided((2048, 8192), (8192, 1), device='cuda:0', dtype=torch.bfloat16)
    arg201_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1])
    return print_performance(fn, times=1, repeat=1)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
    print(f"max memory: {torch.cuda.max_memory_allocated(device=None)}")
