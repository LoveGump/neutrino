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

# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/54/c54g3erzgdfb4ozxhx7egea6khrhmhkzxtgg3mayrhj2ilfzmtp5.py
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
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1, 128004), kwargs = {})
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
    size_hints=[4096, 4096],
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.050364416}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 3072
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
    arg_0 = rand_strided((256, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.run(*args, 3072, 4096, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.benchmark_all_configs(*args, 3072, 4096, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.050364416
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/z5/cz5z4vafj457etusdkry2ougil3vxhoaigkrdkqkwtbfakmdzf2k.py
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
    num_stages=3,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_1', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.08388608},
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

    M = 3072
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
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_1.run(*args, grid=(768, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_1.benchmark_all_configs(*args, grid=(768, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.08388608
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta0 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/2p/c2pi2brytgazfiq4uatnh73tazfyat24hehwakzizkm3rz7zv5iz.py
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
    size_hints=[4096], 
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*fp32', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__to_copy_2', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 3.6864e-05},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp1, xmask)


def get_args():
    arg_0 = rand_strided((256, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((256, 1, 12), (12, 3072, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__to_copy_2.run(*args, 3072, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__to_copy_2.benchmark_all_configs(*args, 3072, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 3.6864e-05
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/63/c63r3qcb3vsiefoj3llzflgysyvjjchnpkigoowwnvcwbw766cuf.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused__to_copy_bmm_3', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000864256},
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
    N = 12
    K = 1

    stride_aq = 0
    stride_am = 1
    stride_ak = 0

    stride_bq = 12
    stride_bk = 3072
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
    xindex = idx_n + (12*idx_m) + (768*idx_q)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float32)
    arg_1 = rand_strided((256, 1, 12), (12, 3072, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((256, 64, 12), (768, 12, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__to_copy_bmm_3.run(*args, grid=(2, 256, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__to_copy_bmm_3.benchmark_all_configs(*args, grid=(2, 256, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000864256
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta1 = {'GROUP_M': 8, 'EVEN_K': False, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 32, 'BLOCK_N': 16, 'BLOCK_K': 16}


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/pe/cpeyiwvdbtzvm2mhbradvkpch4atooq5j6dizgucwlzxnd57k2kg.py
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
    num_stages=3,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_4', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.039845888},
)
@triton.jit
def triton_tem_fused_mm_4(arg_A, arg_B, out_ptr0):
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

    M = 3072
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
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 1024), (1024, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_4.run(*args, grid=(192, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_4.benchmark_all_configs(*args, grid=(192, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.039845888
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/nc/cncphzsp7cxpk6mxhbatnphhsyuinychngihqskptgwbc6tioytr.py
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
    size_hints=[4194304], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*fp32', 2: '*bf16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_cat_mul_5', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.013369344},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_mul_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3145728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x4 = xindex
    x0 = xindex % 128
    x2 = (xindex // 1024) % 12
    x3 = (xindex // 12288)
    x5 = (xindex // 128)
    tmp0 = tl.load(in_ptr0 + (x4), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x2 + (12*(x0 % 64)) + (768*x3)), None, eviction_policy='evict_last')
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
    tmp12 = tl.load(in_ptr0 + (64 + (128*x5) + x0), tmp11, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp13 = -tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp11, tmp13, tmp14)
    tmp16 = tmp7 >= tmp10
    tmp17 = tl.full([1], 128, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tl.load(in_ptr0 + ((128*x5) + ((-64) + x0)), tmp16, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp20 = tl.where(tmp11, tmp15, tmp19)
    tmp21 = tl_math.sin(tmp1)
    tmp22 = tmp21 * tmp3
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tmp20 * tmp23
    tmp25 = tmp6 + tmp24
    tl.store(out_ptr0 + (x4), tmp25, None)


def get_args():
    arg_0 = rand_strided((3072, 1024), (1024, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((256, 64, 12), (768, 12, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((256, 8, 12, 128), (12288, 128, 1024, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_cat_mul_5.run(*args, 3145728, grid=grid(3145728), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_add_cat_mul_5.benchmark_all_configs(*args, 3145728, grid=grid(3145728))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.013369344
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/bp/cbpjtchsscd56rig7ylqfqoxcgyxizxxv64hdefm6awwzogqgukv.py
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
    size_hints=[4096, 16],
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*i64', 2: '*i1', 3: 'i32', 4: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_per_fused_add_all_clone_eq_masked_fill_6', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 2, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 2.7744e-05}
)
@triton.jit
def triton_per_fused_add_all_clone_eq_masked_fill_6(in_ptr0, in_ptr1, out_ptr0, xnumel, rnumel, XBLOCK : tl.constexpr):
    xnumel = 3072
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
    arg_1 = rand_strided((256, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((256, 1, 12, 1), (12, 3072, 1, 3072), device='cuda:0', dtype=torch.bool)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_per_fused_add_all_clone_eq_masked_fill_6.run(*args, 3072, 12, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_per_fused_add_all_clone_eq_masked_fill_6.benchmark_all_configs(*args, 3072, 12, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 2.7744e-05
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/te/cteefrljp3jt5mhglpleaotlbnfzhmevnhy3x5anbybwjicrfvfg.py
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
    size_hints=[16777216], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*fp32', 2: '*bf16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.05111808},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12582912
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x4 = xindex
    x0 = xindex % 128
    x2 = (xindex // 4096) % 12
    x3 = (xindex // 49152)
    x5 = (xindex // 128)
    x1 = (xindex // 128) % 32
    tmp0 = tl.load(in_ptr0 + (x4), None).to(tl.float32)
    tmp1 = tl.load(in_ptr1 + (x2 + (12*(x0 % 64)) + (768*x3)), None, eviction_policy='evict_last')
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
    tmp12 = tl.load(in_ptr0 + (64 + (128*x5) + x0), tmp11, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp13 = -tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp11, tmp13, tmp14)
    tmp16 = tmp7 >= tmp10
    tmp17 = tl.full([1], 128, tl.int64)
    tmp18 = tmp7 < tmp17
    tmp19 = tl.load(in_ptr0 + ((128*x5) + ((-64) + x0)), tmp16, eviction_policy='evict_last', other=0.0).to(tl.float32)
    tmp20 = tl.where(tmp11, tmp15, tmp19)
    tmp21 = tl_math.sin(tmp1)
    tmp22 = tmp21 * tmp3
    tmp23 = tmp22.to(tl.float32)
    tmp24 = tmp20 * tmp23
    tmp25 = tmp6 + tmp24
    tl.store(out_ptr0 + (x0 + (128*x2) + (1536*x1) + (49152*x3)), tmp25, None)


def get_args():
    arg_0 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((256, 64, 12), (768, 12, 1), device='cuda:0', dtype=torch.float32)
    arg_2 = rand_strided((256, 32, 12, 128), (49152, 1536, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(*args, 12582912, grid=grid(12582912), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.benchmark_all_configs(*args, 12582912, grid=grid(12582912))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.05111808
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/d5/cd5q33agc6pjqnonapdjejr5ip4k7iyib2qvrkkm26qok3equoyb.py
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
    size_hints=[16777216], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.03145728},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12582912
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex % 128
    x1 = (xindex // 128) % 12
    x2 = (xindex // 1536) % 32
    x3 = (xindex // 49152)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + (128*(x2 // 4)) + (1024*x1) + (12288*x3)), None).to(tl.float32)
    tl.store(out_ptr0 + (x4), tmp0, None)


def get_args():
    arg_0 = rand_strided((256, 8, 12, 128), (12288, 128, 1024, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((256, 32, 12, 128), (49152, 1536, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(*args, 12582912, grid=grid(12582912), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.benchmark_all_configs(*args, 12582912, grid=grid(12582912))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.03145728
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/ia/cia2vkex73zhetjhnv3chtzruce6o2qbkvfc7nxf3p2e3bfsfrwk.py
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
    size_hints=[16777216], 
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 1, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.03145728},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12582912
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x0 = xindex % 128
    x1 = (xindex // 128) % 12
    x2 = (xindex // 1536) % 32
    x3 = (xindex // 49152)
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + (128*(x2 // 4)) + (1024*x1) + (12288*x3)), None).to(tl.float32)
    tl.store(out_ptr0 + (x4), tmp0, None)


def get_args():
    arg_0 = rand_strided((3072, 1024), (1024, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((256, 32, 12, 128), (49152, 1536, 128, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(*args, 12582912, grid=grid(12582912), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.benchmark_all_configs(*args, 12582912, grid=grid(12582912))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.03145728
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/33/c33e3ilhodvw6knyuigcygbg6p3nlafdcg7six4kbvjnhov3xsd7.py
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
#   %mul_1 : [num_users=32] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_1, %bitwise_not), kwargs = {})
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
    size_hints=[65536], 
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*i64', 2: '*i1', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 3, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00042096},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, out_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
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
    arg_1 = rand_strided((256, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((256, 1, 12, 1), (12, 3072, 1, 3072), device='cuda:0', dtype=torch.bool)
    arg_3 = rand_strided((256, 1, 12, 16), (192, 1, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((256, 1, 12, 16), (192, 1, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((256, 1, 12, 16), (192, 1, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((256, 1, 12, 16), (192, 1, 16, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(*args, 49152, grid=grid(49152), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.benchmark_all_configs(*args, 49152, grid=grid(49152))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00042096
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/qs/cqs67mv3y3h7jcn2oytlnk7nvw5kerq77alzzkvupum3kvhoritn.py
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
    num_stages=3,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_11', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.08388608},
)
@triton.jit
def triton_tem_fused_mm_11(arg_A, arg_B, out_ptr0):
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

    M = 3072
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
    arg_0 = rand_strided((256, 32, 12, 128), (49152, 128, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_11.run(*args, grid=(768, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_11.benchmark_all_configs(*args, grid=(768, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.08388608
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/rq/crqavr7fk4mb27cwpkv5p5ixtollqsm3zxtdwkojrmbe3u7hfxpo.py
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
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1, 128004), kwargs = {})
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
    size_hints=[4096, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 4, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.07553024}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 3072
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
    arg_0 = rand_strided((256, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.run(*args, 3072, 4096, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.benchmark_all_configs(*args, 3072, 4096, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.07553024
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/b5/cb5ozd2j23yhowq5rxaezj5al5xzywdptuhhvuzo5srmdxdnhou6.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_13', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.23068672},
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

    M = 3072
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
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_13.run(*args, grid=(2688, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_13.benchmark_all_configs(*args, grid=(2688, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.23068672
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/ni/cnil5tuhqknbuohqgtftmt3r5kzg4blkmgnv3idyi3a6arkydnhy.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_mul_silu_14', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.23068672},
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

    M = 3072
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
    tmp0 = tl.load(in_ptr2 + (tl.broadcast_to(xindex, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = tl.sigmoid(tmp1)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp3.to(tl.float32)
    tmp5 = tmp4 * acc
    tl.store(out_ptr1 + (tl.broadcast_to(xindex, acc.shape)), tmp5, mask)


def get_args():
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((256, 12, 14336), (172032, 14336, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_mul_silu_14.run(*args, grid=(2688, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_mul_silu_14.benchmark_all_configs(*args, grid=(2688, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.23068672
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/cj/ccjvpyfjkvknypiaziwmdl27n52engoduc2hdszb2jnnlv565xhx.py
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
    num_stages=3,
    num_warps=4,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_mm_15', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.23068672},
)
@triton.jit
def triton_tem_fused_mm_15(arg_A, arg_B, out_ptr0):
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

    M = 3072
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
    arg_0 = rand_strided((256, 12, 14336), (172032, 14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_mm_15.run(*args, grid=(768, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_mm_15.benchmark_all_configs(*args, grid=(768, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.23068672
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/ex/cex4qbk72oz7hhwxb6fuyv6qmovc7v7f5znucp7pialkhgrfhmn7.py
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
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1, 128004), kwargs = {})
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
    size_hints=[4096, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*i64', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.100696064}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 3072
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
    arg_0 = rand_strided((256, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.run(*args, 3072, 4096, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.benchmark_all_configs(*args, 3072, 4096, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.100696064
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/kp/ckpmdymxwtwlcfllhq6uwstolqnxvwmnmtnr6roz6scps7qfkupg.py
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
#   %embedding : [num_users=2] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1, 128004), kwargs = {})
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
    size_hints=[4096, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*i64', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.151027712}
)
@triton.jit
def triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 3072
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
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((256, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg_2 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.run(*args, 3072, 4096, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.benchmark_all_configs(*args, 3072, 4096, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.151027712
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/pz/cpzqep6hllfcae4hjjpzbjcihuzxxjztwn5qtgdktycd5tkqrk7u.py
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
    size_hints=[4096, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: 'i32', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.075505664}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 3072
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
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(*args, 3072, 4096, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.benchmark_all_configs(*args, 3072, 4096, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.075505664
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/tc/ctcjq3ifbicktybcrztsvvzvkpb4jauhiijtalr7c343lf5kv53t.py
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
    size_hints=[4096, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: 'i32', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.100671488}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 3072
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
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(*args, 3072, 4096, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.benchmark_all_configs(*args, 3072, 4096, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.100671488
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/ln/cln7wxulvwc5wyxlebtqkheupdrcuu7vbqihoqcxkfuqojocufmy.py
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
    size_hints=[4096, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: 'i32', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 9, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.125837312}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 3072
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
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(*args, 3072, 4096, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.benchmark_all_configs(*args, 3072, 4096, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.125837312
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/sn/csnbtu5t7y3migjv54vzwoqptyjiyoqauyfmnjecfaxu6eavmvnf.py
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
    size_hints=[4096, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.17616896}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 3072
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
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(*args, 3072, 4096, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.benchmark_all_configs(*args, 3072, 4096, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.17616896
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/3t/c3tnljc2aw235b4exo2a4c4ter33zq2iyh67x6ipj565bwz6ehba.py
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
    size_hints=[4096, 4096],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*bf16', 1: '*bf16', 2: '*bf16', 3: '*bf16', 4: '*bf16', 5: '*bf16', 6: '*bf16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 7, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.17616896}
)
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr, RBLOCK : tl.constexpr):
    xnumel = 3072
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
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_3 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_4 = rand_strided((3072, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_5 = rand_strided((4096,), (1,), device='cuda:0', dtype=torch.bfloat16)
    arg_6 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.run(*args, 3072, 4096, grid=grid(3072), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.benchmark_all_configs(*args, 3072, 4096, grid=grid(3072))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.17616896
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpb__uy94r/qf/cqfr6j6a7p72o7zfems7364uhxveb5mcazdtxixh4ij54566sykk.py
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
    inductor_meta={'kernel_name': 'triton_tem_fused__to_copy_mm_23', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 1.118437376},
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
    A = arg_A + 45056
    B = arg_B

    M = 256
    N = 128256
    K = 4096
    if M * N == 0:
        # early exit due to zero-size input(s)
        return
    stride_am = 49152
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
    arg_0 = rand_strided((256, 12, 4096), (49152, 4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg_2 = rand_strided((256, 1, 128256), (128256, 128256, 1), device='cuda:0', dtype=torch.float32)
    return arg_0, arg_1, arg_2,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__to_copy_mm_23.run(*args, grid=(2004, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__to_copy_mm_23.benchmark_all_configs(*args, grid=(2004, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 1.118437376
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta2 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 128, 'BLOCK_N': 128, 'BLOCK_K': 64}


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1 = args
    args.clear()
    assert_size_stride(arg0_1, (256, 12), (12, 1))
    assert_size_stride(arg1_1, (128256, 4096), (4096, 1))
    assert_size_stride(arg2_1, (12, ), (1, ))
    assert_size_stride(arg3_1, (256, 12), (12, 1))
    assert_size_stride(arg4_1, (256, 12), (12, 1))
    assert_size_stride(arg5_1, (64, ), (1, ))
    assert_size_stride(arg6_1, (4096, ), (1, ))
    assert_size_stride(arg7_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg8_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg9_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg10_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg11_1, (4096, ), (1, ))
    assert_size_stride(arg12_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg13_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg14_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg15_1, (4096, ), (1, ))
    assert_size_stride(arg16_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg17_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg18_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg19_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg20_1, (4096, ), (1, ))
    assert_size_stride(arg21_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg22_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg23_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg24_1, (4096, ), (1, ))
    assert_size_stride(arg25_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg26_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg27_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg28_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg29_1, (4096, ), (1, ))
    assert_size_stride(arg30_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg31_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg32_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg33_1, (4096, ), (1, ))
    assert_size_stride(arg34_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg35_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg36_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg37_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg38_1, (4096, ), (1, ))
    assert_size_stride(arg39_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg40_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg41_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg42_1, (4096, ), (1, ))
    assert_size_stride(arg43_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg44_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg45_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg46_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg47_1, (4096, ), (1, ))
    assert_size_stride(arg48_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg49_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg50_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg51_1, (4096, ), (1, ))
    assert_size_stride(arg52_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg53_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg54_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg55_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg56_1, (4096, ), (1, ))
    assert_size_stride(arg57_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg58_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg59_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg60_1, (4096, ), (1, ))
    assert_size_stride(arg61_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg62_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg63_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg64_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg65_1, (4096, ), (1, ))
    assert_size_stride(arg66_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg67_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg68_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg69_1, (4096, ), (1, ))
    assert_size_stride(arg70_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg71_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg72_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg73_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg74_1, (4096, ), (1, ))
    assert_size_stride(arg75_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg76_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg77_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg78_1, (4096, ), (1, ))
    assert_size_stride(arg79_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg80_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg81_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg82_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg83_1, (4096, ), (1, ))
    assert_size_stride(arg84_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg85_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg86_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg87_1, (4096, ), (1, ))
    assert_size_stride(arg88_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg89_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg90_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg91_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg92_1, (4096, ), (1, ))
    assert_size_stride(arg93_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg94_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg95_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg96_1, (4096, ), (1, ))
    assert_size_stride(arg97_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg98_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg99_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg100_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg101_1, (4096, ), (1, ))
    assert_size_stride(arg102_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg103_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg104_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg105_1, (4096, ), (1, ))
    assert_size_stride(arg106_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg107_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg108_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg109_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg110_1, (4096, ), (1, ))
    assert_size_stride(arg111_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg112_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg113_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg114_1, (4096, ), (1, ))
    assert_size_stride(arg115_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg116_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg117_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg118_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg119_1, (4096, ), (1, ))
    assert_size_stride(arg120_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg121_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg122_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg123_1, (4096, ), (1, ))
    assert_size_stride(arg124_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg125_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg126_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg127_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg128_1, (4096, ), (1, ))
    assert_size_stride(arg129_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg130_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg131_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg132_1, (4096, ), (1, ))
    assert_size_stride(arg133_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg134_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg135_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg136_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg137_1, (4096, ), (1, ))
    assert_size_stride(arg138_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg139_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg140_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg141_1, (4096, ), (1, ))
    assert_size_stride(arg142_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg143_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg144_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg145_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg146_1, (4096, ), (1, ))
    assert_size_stride(arg147_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg148_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg149_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg150_1, (4096, ), (1, ))
    assert_size_stride(arg151_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg152_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg153_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg154_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg155_1, (4096, ), (1, ))
    assert_size_stride(arg156_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg157_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg158_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg159_1, (4096, ), (1, ))
    assert_size_stride(arg160_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg161_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg162_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg163_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg164_1, (4096, ), (1, ))
    assert_size_stride(arg165_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg166_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg167_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg168_1, (4096, ), (1, ))
    assert_size_stride(arg169_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg170_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg171_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg172_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg173_1, (4096, ), (1, ))
    assert_size_stride(arg174_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg175_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg176_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg177_1, (4096, ), (1, ))
    assert_size_stride(arg178_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg179_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg180_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg181_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg182_1, (4096, ), (1, ))
    assert_size_stride(arg183_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg184_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg185_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg186_1, (4096, ), (1, ))
    assert_size_stride(arg187_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg188_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg189_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg190_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg191_1, (4096, ), (1, ))
    assert_size_stride(arg192_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg193_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg194_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg195_1, (4096, ), (1, ))
    assert_size_stride(arg196_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg197_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg198_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg199_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg200_1, (4096, ), (1, ))
    assert_size_stride(arg201_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg202_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg203_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg204_1, (4096, ), (1, ))
    assert_size_stride(arg205_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg206_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg207_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg208_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg209_1, (4096, ), (1, ))
    assert_size_stride(arg210_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg211_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg212_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg213_1, (4096, ), (1, ))
    assert_size_stride(arg214_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg215_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg216_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg217_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg218_1, (4096, ), (1, ))
    assert_size_stride(arg219_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg220_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg221_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg222_1, (4096, ), (1, ))
    assert_size_stride(arg223_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg224_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg225_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg226_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg227_1, (4096, ), (1, ))
    assert_size_stride(arg228_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg229_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg230_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg231_1, (4096, ), (1, ))
    assert_size_stride(arg232_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg233_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg234_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg235_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg236_1, (4096, ), (1, ))
    assert_size_stride(arg237_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg238_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg239_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg240_1, (4096, ), (1, ))
    assert_size_stride(arg241_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg242_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg243_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg244_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg245_1, (4096, ), (1, ))
    assert_size_stride(arg246_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg247_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg248_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg249_1, (4096, ), (1, ))
    assert_size_stride(arg250_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg251_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg252_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg253_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg254_1, (4096, ), (1, ))
    assert_size_stride(arg255_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg256_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg257_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg258_1, (4096, ), (1, ))
    assert_size_stride(arg259_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg260_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg261_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg262_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg263_1, (4096, ), (1, ))
    assert_size_stride(arg264_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg265_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg266_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg267_1, (4096, ), (1, ))
    assert_size_stride(arg268_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg269_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg270_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg271_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg272_1, (4096, ), (1, ))
    assert_size_stride(arg273_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg274_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg275_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg276_1, (4096, ), (1, ))
    assert_size_stride(arg277_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg278_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg279_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg280_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg281_1, (4096, ), (1, ))
    assert_size_stride(arg282_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg283_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg284_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg285_1, (4096, ), (1, ))
    assert_size_stride(arg286_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg287_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg288_1, (1024, 4096), (4096, 1))
    assert_size_stride(arg289_1, (4096, 4096), (4096, 1))
    assert_size_stride(arg290_1, (4096, ), (1, ))
    assert_size_stride(arg291_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg292_1, (14336, 4096), (4096, 1))
    assert_size_stride(arg293_1, (4096, 14336), (14336, 1))
    assert_size_stride(arg294_1, (4096, ), (1, ))
    assert_size_stride(arg295_1, (128256, 4096), (4096, 1))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf1 = empty_strided_cuda((256, 12, 4096), (49152, 4096, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states, pow_1, variance, add_1, rsqrt, hidden_states_1, to_3, hidden_states_2], Original ATen: [aten.embedding, aten._to_copy, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
        stream0 = get_raw_stream(0)
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_0.run(arg0_1, arg1_1, arg6_1, buf1, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg6_1
        buf2 = empty_strided_cuda((3072, 4096), (4096, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [query_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf1, arg7_1, buf2, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg7_1
        buf3 = empty_strided_cuda((256, 1, 12), (12, 3072, 1), torch.float32)
        # Topologically Sorted Source Nodes: [position_ids_expanded], Original ATen: [aten._to_copy]
        triton_poi_fused__to_copy_2.run(arg3_1, buf3, 3072, grid=grid(3072), stream=stream0)
        del arg3_1
        buf4 = empty_strided_cuda((256, 64, 12), (768, 12, 1), torch.float32)
        # Topologically Sorted Source Nodes: [position_ids_expanded, matmul], Original ATen: [aten._to_copy, aten.bmm]
        triton_tem_fused__to_copy_bmm_3.run(arg5_1, buf3, buf4, grid=torch._inductor.kernel.bmm.bmm_grid(256, 64, 12, meta1), stream=stream0)
        del arg5_1
        del buf3
        buf5 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1, arg8_1, buf5, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg8_1
        buf6 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_7, cat_2, mul_8, k_embed], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf5, buf4, buf6, 3145728, grid=grid(3145728), stream=stream0)
        buf7 = buf5; del buf5  # reuse
        # Topologically Sorted Source Nodes: [value_states], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf1, arg9_1, buf7, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg9_1
        buf8 = empty_strided_cuda((256, 1, 12, 1), (12, 3072, 1, 3072), torch.bool)
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, eq_1, all_1], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all]
        triton_per_fused_add_all_clone_eq_masked_fill_6.run(arg2_1, arg4_1, buf8, 3072, 12, grid=grid(3072), stream=stream0)
        buf9 = reinterpret_tensor(buf1, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf1  # reuse
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf2, buf4, buf9, 12582912, grid=grid(12582912), stream=stream0)
        buf10 = reinterpret_tensor(buf2, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf2  # reuse
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf6, buf10, 12582912, grid=grid(12582912), stream=stream0)
        buf11 = empty_strided_cuda((256, 32, 12, 128), (49152, 1536, 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf7, buf11, 12582912, grid=grid(12582912), stream=stream0)
        buf12 = empty_strided_cuda((256, 1, 12, 16), (192, 1, 16, 1), torch.bfloat16)
        buf34 = empty_strided_cuda((256, 1, 12, 16), (192, 1, 16, 1), torch.bfloat16)
        buf57 = empty_strided_cuda((256, 1, 12, 16), (192, 1, 16, 1), torch.bfloat16)
        buf79 = empty_strided_cuda((256, 1, 12, 16), (192, 1, 16, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output, attn_output_4, attn_output_8, attn_output_12], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf12, buf34, buf57, buf79, 49152, grid=grid(49152), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_5, cat_1, mul_6, q_embed, query_states_2, attn_output], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf13 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf9, buf10, buf11, reinterpret_tensor(buf12, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf14 = buf13[0]
        del buf13
        buf18 = reinterpret_tensor(buf9, (3072, 4096), (4096, 1), 0); del buf9  # reuse
        # Topologically Sorted Source Nodes: [attn_output_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf14, arg10_1, buf18, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg10_1
        buf20 = reinterpret_tensor(buf14, (256, 12, 4096), (49152, 4096, 1), 0); del buf14  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_6, pow_2, variance_1, add_5, rsqrt_1, hidden_states_7, to_5, hidden_states_8], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_12.run(arg0_1, arg1_1, buf18, arg11_1, buf20, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg11_1
        buf21 = empty_strided_cuda((3072, 14336), (14336, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf20, arg12_1, buf21, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg12_1
        buf23 = empty_strided_cuda((256, 12, 14336), (172032, 14336, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [silu, linear_5, mul_11], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf20, arg13_1, buf21, buf23, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg13_1
        buf24 = reinterpret_tensor(buf20, (3072, 4096), (4096, 1), 0); del buf20  # reuse
        # Topologically Sorted Source Nodes: [down_proj], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf23, arg14_1, buf24, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg14_1
        buf26 = reinterpret_tensor(buf11, (256, 12, 4096), (49152, 4096, 1), 0); del buf11  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_10, pow_3, variance_2, add_7, rsqrt_2, hidden_states_11, to_7, hidden_states_12], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_16.run(arg0_1, arg1_1, buf18, buf24, arg15_1, buf26, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg15_1
        buf27 = reinterpret_tensor(buf10, (3072, 4096), (4096, 1), 0); del buf10  # reuse
        # Topologically Sorted Source Nodes: [query_states_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf26, arg16_1, buf27, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg16_1
        buf28 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf26, arg17_1, buf28, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg17_1
        buf29 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_16, cat_4, mul_17, k_embed_1], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf28, buf4, buf29, 3145728, grid=grid(3145728), stream=stream0)
        buf30 = buf28; del buf28  # reuse
        # Topologically Sorted Source Nodes: [value_states_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf26, arg18_1, buf30, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg18_1
        buf31 = reinterpret_tensor(buf26, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf26  # reuse
        # Topologically Sorted Source Nodes: [mul_14, cat_3, mul_15, q_embed_1, query_states_5, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf27, buf4, buf31, 12582912, grid=grid(12582912), stream=stream0)
        buf32 = reinterpret_tensor(buf27, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf27  # reuse
        # Topologically Sorted Source Nodes: [mul_14, cat_3, mul_15, q_embed_1, query_states_5, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf29, buf32, 12582912, grid=grid(12582912), stream=stream0)
        buf33 = empty_strided_cuda((256, 32, 12, 128), (49152, 1536, 128, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_14, cat_3, mul_15, q_embed_1, query_states_5, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf30, buf33, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_14, cat_3, mul_15, q_embed_1, query_states_5, attn_output_4], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf35 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf31, buf32, buf33, reinterpret_tensor(buf34, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf36 = buf35[0]
        del buf35
        buf40 = reinterpret_tensor(buf33, (3072, 4096), (4096, 1), 0); del buf33  # reuse
        # Topologically Sorted Source Nodes: [attn_output_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf36, arg19_1, buf40, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg19_1
        buf41 = reinterpret_tensor(buf18, (256, 12, 4096), (49152, 4096, 1), 0); del buf18  # reuse
        buf43 = reinterpret_tensor(buf36, (256, 12, 4096), (49152, 4096, 1), 0); del buf36  # reuse
        # Topologically Sorted Source Nodes: [inputs_embeds, hidden_states_5, hidden_states_9, hidden_states_15, hidden_states_16, pow_4, variance_3, add_11, rsqrt_3, hidden_states_17, to_9, hidden_states_18], Original ATen: [aten.embedding, aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_embedding_mean_mul_pow_rsqrt_17.run(buf41, arg0_1, arg1_1, buf24, buf40, arg20_1, buf43, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg0_1
        del arg1_1
        del arg20_1
        buf44 = reinterpret_tensor(buf23, (3072, 14336), (14336, 1), 0); del buf23  # reuse
        # Topologically Sorted Source Nodes: [linear_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf43, arg21_1, buf44, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg21_1
        buf46 = reinterpret_tensor(buf21, (256, 12, 14336), (172032, 14336, 1), 0); del buf21  # reuse
        # Topologically Sorted Source Nodes: [silu_1, linear_12, mul_20], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf43, arg22_1, buf44, buf46, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg22_1
        buf47 = reinterpret_tensor(buf43, (3072, 4096), (4096, 1), 0); del buf43  # reuse
        # Topologically Sorted Source Nodes: [down_proj_1], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf46, arg23_1, buf47, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg23_1
        buf49 = reinterpret_tensor(buf40, (256, 12, 4096), (49152, 4096, 1), 0); del buf40  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_20, pow_5, variance_4, add_13, rsqrt_4, hidden_states_21, to_11, hidden_states_22], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf41, buf47, arg24_1, buf49, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg24_1
        buf50 = buf24; del buf24  # reuse
        # Topologically Sorted Source Nodes: [query_states_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf49, arg25_1, buf50, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg25_1
        buf51 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf49, arg26_1, buf51, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg26_1
        buf52 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_25, cat_6, mul_26, k_embed_2], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf51, buf4, buf52, 3145728, grid=grid(3145728), stream=stream0)
        buf53 = buf51; del buf51  # reuse
        # Topologically Sorted Source Nodes: [value_states_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf49, arg27_1, buf53, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg27_1
        buf54 = reinterpret_tensor(buf49, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf49  # reuse
        # Topologically Sorted Source Nodes: [mul_23, cat_5, mul_24, q_embed_2, query_states_8, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf50, buf4, buf54, 12582912, grid=grid(12582912), stream=stream0)
        buf55 = reinterpret_tensor(buf50, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf50  # reuse
        # Topologically Sorted Source Nodes: [mul_23, cat_5, mul_24, q_embed_2, query_states_8, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf52, buf55, 12582912, grid=grid(12582912), stream=stream0)
        buf56 = buf32; del buf32  # reuse
        # Topologically Sorted Source Nodes: [mul_23, cat_5, mul_24, q_embed_2, query_states_8, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf53, buf56, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_23, cat_5, mul_24, q_embed_2, query_states_8, attn_output_8], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf58 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf54, buf55, buf56, reinterpret_tensor(buf57, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf59 = buf58[0]
        del buf58
        buf63 = reinterpret_tensor(buf56, (3072, 4096), (4096, 1), 0); del buf56  # reuse
        # Topologically Sorted Source Nodes: [attn_output_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf59, arg28_1, buf63, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg28_1
        buf65 = reinterpret_tensor(buf59, (256, 12, 4096), (49152, 4096, 1), 0); del buf59  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_26, pow_6, variance_5, add_17, rsqrt_5, hidden_states_27, to_13, hidden_states_28], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf41, buf47, buf63, arg29_1, buf65, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg29_1
        buf66 = reinterpret_tensor(buf46, (3072, 14336), (14336, 1), 0); del buf46  # reuse
        # Topologically Sorted Source Nodes: [linear_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf65, arg30_1, buf66, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg30_1
        buf68 = reinterpret_tensor(buf44, (256, 12, 14336), (172032, 14336, 1), 0); del buf44  # reuse
        # Topologically Sorted Source Nodes: [silu_2, linear_19, mul_29], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf65, arg31_1, buf66, buf68, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg31_1
        buf69 = reinterpret_tensor(buf65, (3072, 4096), (4096, 1), 0); del buf65  # reuse
        # Topologically Sorted Source Nodes: [down_proj_2], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf68, arg32_1, buf69, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg32_1
        buf71 = reinterpret_tensor(buf55, (256, 12, 4096), (49152, 4096, 1), 0); del buf55  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_30, pow_7, variance_6, add_19, rsqrt_6, hidden_states_31, to_15, hidden_states_32], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf41, buf47, buf63, buf69, arg33_1, buf71, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg33_1
        buf72 = reinterpret_tensor(buf54, (3072, 4096), (4096, 1), 0); del buf54  # reuse
        # Topologically Sorted Source Nodes: [query_states_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf71, arg34_1, buf72, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg34_1
        buf73 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf71, arg35_1, buf73, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg35_1
        buf74 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_34, cat_8, mul_35, k_embed_3], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf73, buf4, buf74, 3145728, grid=grid(3145728), stream=stream0)
        buf75 = buf73; del buf73  # reuse
        # Topologically Sorted Source Nodes: [value_states_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf71, arg36_1, buf75, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg36_1
        buf76 = reinterpret_tensor(buf71, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf71  # reuse
        # Topologically Sorted Source Nodes: [mul_32, cat_7, mul_33, q_embed_3, query_states_11, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf72, buf4, buf76, 12582912, grid=grid(12582912), stream=stream0)
        buf77 = reinterpret_tensor(buf72, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf72  # reuse
        # Topologically Sorted Source Nodes: [mul_32, cat_7, mul_33, q_embed_3, query_states_11, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf74, buf77, 12582912, grid=grid(12582912), stream=stream0)
        buf78 = buf31; del buf31  # reuse
        # Topologically Sorted Source Nodes: [mul_32, cat_7, mul_33, q_embed_3, query_states_11, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf75, buf78, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_32, cat_7, mul_33, q_embed_3, query_states_11, attn_output_12], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf80 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf76, buf77, buf78, reinterpret_tensor(buf79, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf76
        del buf77
        buf81 = buf80[0]
        del buf80
        buf85 = reinterpret_tensor(buf78, (3072, 4096), (4096, 1), 0); del buf78  # reuse
        # Topologically Sorted Source Nodes: [attn_output_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf81, arg37_1, buf85, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg37_1
        buf86 = buf41; del buf41  # reuse
        buf88 = reinterpret_tensor(buf81, (256, 12, 4096), (49152, 4096, 1), 0); del buf81  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_19, hidden_states_25, hidden_states_29, hidden_states_35, hidden_states_36, pow_8, variance_7, add_23, rsqrt_7, hidden_states_37, to_17, hidden_states_38], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf86, buf47, buf63, buf69, buf85, arg38_1, buf88, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg38_1
        buf89 = reinterpret_tensor(buf68, (3072, 14336), (14336, 1), 0); del buf68  # reuse
        # Topologically Sorted Source Nodes: [linear_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf88, arg39_1, buf89, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg39_1
        buf91 = reinterpret_tensor(buf66, (256, 12, 14336), (172032, 14336, 1), 0); del buf66  # reuse
        # Topologically Sorted Source Nodes: [silu_3, linear_26, mul_38], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf88, arg40_1, buf89, buf91, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg40_1
        buf92 = reinterpret_tensor(buf88, (3072, 4096), (4096, 1), 0); del buf88  # reuse
        # Topologically Sorted Source Nodes: [down_proj_3], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf91, arg41_1, buf92, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg41_1
        buf94 = reinterpret_tensor(buf85, (256, 12, 4096), (49152, 4096, 1), 0); del buf85  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_40, pow_9, variance_8, add_25, rsqrt_8, hidden_states_41, to_19, hidden_states_42], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf86, buf92, arg42_1, buf94, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg42_1
        buf95 = buf69; del buf69  # reuse
        # Topologically Sorted Source Nodes: [query_states_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf94, arg43_1, buf95, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg43_1
        buf96 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf94, arg44_1, buf96, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg44_1
        buf97 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_43, cat_10, mul_44, k_embed_4], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf96, buf4, buf97, 3145728, grid=grid(3145728), stream=stream0)
        buf98 = buf96; del buf96  # reuse
        # Topologically Sorted Source Nodes: [value_states_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf94, arg45_1, buf98, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg45_1
        buf99 = reinterpret_tensor(buf94, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf94  # reuse
        # Topologically Sorted Source Nodes: [mul_41, cat_9, mul_42, q_embed_4, query_states_14, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf95, buf4, buf99, 12582912, grid=grid(12582912), stream=stream0)
        buf100 = reinterpret_tensor(buf95, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf95  # reuse
        # Topologically Sorted Source Nodes: [mul_41, cat_9, mul_42, q_embed_4, query_states_14, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf97, buf100, 12582912, grid=grid(12582912), stream=stream0)
        buf101 = reinterpret_tensor(buf63, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf63  # reuse
        # Topologically Sorted Source Nodes: [mul_41, cat_9, mul_42, q_embed_4, query_states_14, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf98, buf101, 12582912, grid=grid(12582912), stream=stream0)
        buf102 = buf79; del buf79  # reuse
        buf124 = buf57; del buf57  # reuse
        buf147 = buf34; del buf34  # reuse
        buf169 = buf12; del buf12  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output_16, attn_output_20, attn_output_24, attn_output_28], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf102, buf124, buf147, buf169, 49152, grid=grid(49152), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_41, cat_9, mul_42, q_embed_4, query_states_14, attn_output_16], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf103 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf99, buf100, buf101, reinterpret_tensor(buf102, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf104 = buf103[0]
        del buf103
        buf108 = reinterpret_tensor(buf99, (3072, 4096), (4096, 1), 0); del buf99  # reuse
        # Topologically Sorted Source Nodes: [attn_output_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf104, arg46_1, buf108, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg46_1
        buf110 = reinterpret_tensor(buf104, (256, 12, 4096), (49152, 4096, 1), 0); del buf104  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_46, pow_10, variance_9, add_29, rsqrt_9, hidden_states_47, to_21, hidden_states_48], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf86, buf92, buf108, arg47_1, buf110, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg47_1
        buf111 = reinterpret_tensor(buf91, (3072, 14336), (14336, 1), 0); del buf91  # reuse
        # Topologically Sorted Source Nodes: [linear_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf110, arg48_1, buf111, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg48_1
        buf113 = reinterpret_tensor(buf89, (256, 12, 14336), (172032, 14336, 1), 0); del buf89  # reuse
        # Topologically Sorted Source Nodes: [silu_4, linear_33, mul_47], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf110, arg49_1, buf111, buf113, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg49_1
        buf114 = reinterpret_tensor(buf110, (3072, 4096), (4096, 1), 0); del buf110  # reuse
        # Topologically Sorted Source Nodes: [down_proj_4], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf113, arg50_1, buf114, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg50_1
        buf116 = reinterpret_tensor(buf101, (256, 12, 4096), (49152, 4096, 1), 0); del buf101  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_49, hidden_states_50, pow_11, variance_10, add_31, rsqrt_10, hidden_states_51, to_23, hidden_states_52], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf86, buf92, buf108, buf114, arg51_1, buf116, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg51_1
        buf117 = reinterpret_tensor(buf100, (3072, 4096), (4096, 1), 0); del buf100  # reuse
        # Topologically Sorted Source Nodes: [query_states_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf116, arg52_1, buf117, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg52_1
        buf118 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf116, arg53_1, buf118, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg53_1
        buf119 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_52, cat_12, mul_53, k_embed_5], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf118, buf4, buf119, 3145728, grid=grid(3145728), stream=stream0)
        buf120 = buf118; del buf118  # reuse
        # Topologically Sorted Source Nodes: [value_states_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf116, arg54_1, buf120, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg54_1
        buf121 = reinterpret_tensor(buf116, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf116  # reuse
        # Topologically Sorted Source Nodes: [mul_50, cat_11, mul_51, q_embed_5, query_states_17, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf117, buf4, buf121, 12582912, grid=grid(12582912), stream=stream0)
        buf122 = reinterpret_tensor(buf117, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf117  # reuse
        # Topologically Sorted Source Nodes: [mul_50, cat_11, mul_51, q_embed_5, query_states_17, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf119, buf122, 12582912, grid=grid(12582912), stream=stream0)
        buf123 = reinterpret_tensor(buf47, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf47  # reuse
        # Topologically Sorted Source Nodes: [mul_50, cat_11, mul_51, q_embed_5, query_states_17, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf120, buf123, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_50, cat_11, mul_51, q_embed_5, query_states_17, attn_output_20], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf125 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf121, buf122, buf123, reinterpret_tensor(buf124, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf121
        del buf122
        buf126 = buf125[0]
        del buf125
        buf130 = reinterpret_tensor(buf123, (3072, 4096), (4096, 1), 0); del buf123  # reuse
        # Topologically Sorted Source Nodes: [attn_output_23], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf126, arg55_1, buf130, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg55_1
        buf131 = reinterpret_tensor(buf108, (256, 12, 4096), (49152, 4096, 1), 0); del buf108  # reuse
        buf133 = reinterpret_tensor(buf126, (256, 12, 4096), (49152, 4096, 1), 0); del buf126  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_39, hidden_states_45, hidden_states_49, hidden_states_55, hidden_states_56, pow_12, variance_11, add_35, rsqrt_11, hidden_states_57, to_25, hidden_states_58], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_22.run(buf131, buf86, buf92, buf114, buf130, arg56_1, buf133, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg56_1
        buf134 = reinterpret_tensor(buf113, (3072, 14336), (14336, 1), 0); del buf113  # reuse
        # Topologically Sorted Source Nodes: [linear_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf133, arg57_1, buf134, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg57_1
        buf136 = reinterpret_tensor(buf111, (256, 12, 14336), (172032, 14336, 1), 0); del buf111  # reuse
        # Topologically Sorted Source Nodes: [silu_5, linear_40, mul_56], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf133, arg58_1, buf134, buf136, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg58_1
        buf137 = reinterpret_tensor(buf133, (3072, 4096), (4096, 1), 0); del buf133  # reuse
        # Topologically Sorted Source Nodes: [down_proj_5], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf136, arg59_1, buf137, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg59_1
        buf139 = reinterpret_tensor(buf92, (256, 12, 4096), (49152, 4096, 1), 0); del buf92  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_60, pow_13, variance_12, add_37, rsqrt_12, hidden_states_61, to_27, hidden_states_62], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf131, buf137, arg60_1, buf139, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg60_1
        buf140 = reinterpret_tensor(buf86, (3072, 4096), (4096, 1), 0); del buf86  # reuse
        # Topologically Sorted Source Nodes: [query_states_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf139, arg61_1, buf140, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg61_1
        buf141 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf139, arg62_1, buf141, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg62_1
        buf142 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_61, cat_14, mul_62, k_embed_6], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf141, buf4, buf142, 3145728, grid=grid(3145728), stream=stream0)
        buf143 = buf141; del buf141  # reuse
        # Topologically Sorted Source Nodes: [value_states_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf139, arg63_1, buf143, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg63_1
        buf144 = reinterpret_tensor(buf139, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf139  # reuse
        # Topologically Sorted Source Nodes: [mul_59, cat_13, mul_60, q_embed_6, query_states_20, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf140, buf4, buf144, 12582912, grid=grid(12582912), stream=stream0)
        buf145 = reinterpret_tensor(buf140, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf140  # reuse
        # Topologically Sorted Source Nodes: [mul_59, cat_13, mul_60, q_embed_6, query_states_20, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf142, buf145, 12582912, grid=grid(12582912), stream=stream0)
        buf146 = reinterpret_tensor(buf130, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf130  # reuse
        # Topologically Sorted Source Nodes: [mul_59, cat_13, mul_60, q_embed_6, query_states_20, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf143, buf146, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_59, cat_13, mul_60, q_embed_6, query_states_20, attn_output_24], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf148 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf144, buf145, buf146, reinterpret_tensor(buf147, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf149 = buf148[0]
        del buf148
        buf153 = reinterpret_tensor(buf146, (3072, 4096), (4096, 1), 0); del buf146  # reuse
        # Topologically Sorted Source Nodes: [attn_output_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf149, arg64_1, buf153, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg64_1
        buf155 = reinterpret_tensor(buf149, (256, 12, 4096), (49152, 4096, 1), 0); del buf149  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_66, pow_14, variance_13, add_41, rsqrt_13, hidden_states_67, to_29, hidden_states_68], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf131, buf137, buf153, arg65_1, buf155, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg65_1
        buf156 = reinterpret_tensor(buf136, (3072, 14336), (14336, 1), 0); del buf136  # reuse
        # Topologically Sorted Source Nodes: [linear_46], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf155, arg66_1, buf156, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg66_1
        buf158 = reinterpret_tensor(buf134, (256, 12, 14336), (172032, 14336, 1), 0); del buf134  # reuse
        # Topologically Sorted Source Nodes: [silu_6, linear_47, mul_65], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf155, arg67_1, buf156, buf158, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg67_1
        buf159 = reinterpret_tensor(buf155, (3072, 4096), (4096, 1), 0); del buf155  # reuse
        # Topologically Sorted Source Nodes: [down_proj_6], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf158, arg68_1, buf159, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg68_1
        buf161 = reinterpret_tensor(buf145, (256, 12, 4096), (49152, 4096, 1), 0); del buf145  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_69, hidden_states_70, pow_15, variance_14, add_43, rsqrt_14, hidden_states_71, to_31, hidden_states_72], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf131, buf137, buf153, buf159, arg69_1, buf161, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg69_1
        buf162 = reinterpret_tensor(buf144, (3072, 4096), (4096, 1), 0); del buf144  # reuse
        # Topologically Sorted Source Nodes: [query_states_21], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf161, arg70_1, buf162, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg70_1
        buf163 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf161, arg71_1, buf163, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg71_1
        buf164 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_70, cat_16, mul_71, k_embed_7], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf163, buf4, buf164, 3145728, grid=grid(3145728), stream=stream0)
        buf165 = buf163; del buf163  # reuse
        # Topologically Sorted Source Nodes: [value_states_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf161, arg72_1, buf165, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg72_1
        buf166 = reinterpret_tensor(buf161, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf161  # reuse
        # Topologically Sorted Source Nodes: [mul_68, cat_15, mul_69, q_embed_7, query_states_23, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf162, buf4, buf166, 12582912, grid=grid(12582912), stream=stream0)
        buf167 = reinterpret_tensor(buf162, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf162  # reuse
        # Topologically Sorted Source Nodes: [mul_68, cat_15, mul_69, q_embed_7, query_states_23, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf164, buf167, 12582912, grid=grid(12582912), stream=stream0)
        buf168 = reinterpret_tensor(buf114, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf114  # reuse
        # Topologically Sorted Source Nodes: [mul_68, cat_15, mul_69, q_embed_7, query_states_23, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf165, buf168, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_68, cat_15, mul_69, q_embed_7, query_states_23, attn_output_28], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf170 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf166, buf167, buf168, reinterpret_tensor(buf169, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf166
        del buf167
        buf171 = buf170[0]
        del buf170
        buf175 = reinterpret_tensor(buf168, (3072, 4096), (4096, 1), 0); del buf168  # reuse
        # Topologically Sorted Source Nodes: [attn_output_31], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf171, arg73_1, buf175, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg73_1
        buf176 = buf131; del buf131  # reuse
        buf178 = reinterpret_tensor(buf171, (256, 12, 4096), (49152, 4096, 1), 0); del buf171  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_59, hidden_states_65, hidden_states_69, hidden_states_75, hidden_states_76, pow_16, variance_15, add_47, rsqrt_15, hidden_states_77, to_33, hidden_states_78], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf176, buf137, buf153, buf159, buf175, arg74_1, buf178, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg74_1
        buf179 = reinterpret_tensor(buf158, (3072, 14336), (14336, 1), 0); del buf158  # reuse
        # Topologically Sorted Source Nodes: [linear_53], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf178, arg75_1, buf179, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg75_1
        buf181 = reinterpret_tensor(buf156, (256, 12, 14336), (172032, 14336, 1), 0); del buf156  # reuse
        # Topologically Sorted Source Nodes: [silu_7, linear_54, mul_74], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf178, arg76_1, buf179, buf181, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg76_1
        buf182 = reinterpret_tensor(buf178, (3072, 4096), (4096, 1), 0); del buf178  # reuse
        # Topologically Sorted Source Nodes: [down_proj_7], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf181, arg77_1, buf182, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg77_1
        buf184 = reinterpret_tensor(buf175, (256, 12, 4096), (49152, 4096, 1), 0); del buf175  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_80, pow_17, variance_16, add_49, rsqrt_16, hidden_states_81, to_35, hidden_states_82], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf176, buf182, arg78_1, buf184, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg78_1
        buf185 = buf159; del buf159  # reuse
        # Topologically Sorted Source Nodes: [query_states_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf184, arg79_1, buf185, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg79_1
        buf186 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf184, arg80_1, buf186, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg80_1
        buf187 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_79, cat_18, mul_80, k_embed_8], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf186, buf4, buf187, 3145728, grid=grid(3145728), stream=stream0)
        buf188 = buf186; del buf186  # reuse
        # Topologically Sorted Source Nodes: [value_states_32], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf184, arg81_1, buf188, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg81_1
        buf189 = reinterpret_tensor(buf184, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf184  # reuse
        # Topologically Sorted Source Nodes: [mul_77, cat_17, mul_78, q_embed_8, query_states_26, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf185, buf4, buf189, 12582912, grid=grid(12582912), stream=stream0)
        buf190 = reinterpret_tensor(buf185, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf185  # reuse
        # Topologically Sorted Source Nodes: [mul_77, cat_17, mul_78, q_embed_8, query_states_26, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf187, buf190, 12582912, grid=grid(12582912), stream=stream0)
        buf191 = reinterpret_tensor(buf153, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf153  # reuse
        # Topologically Sorted Source Nodes: [mul_77, cat_17, mul_78, q_embed_8, query_states_26, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf188, buf191, 12582912, grid=grid(12582912), stream=stream0)
        buf192 = buf169; del buf169  # reuse
        buf214 = buf147; del buf147  # reuse
        buf237 = buf124; del buf124  # reuse
        buf259 = buf102; del buf102  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output_32, attn_output_36, attn_output_40, attn_output_44], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf192, buf214, buf237, buf259, 49152, grid=grid(49152), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_77, cat_17, mul_78, q_embed_8, query_states_26, attn_output_32], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf193 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf189, buf190, buf191, reinterpret_tensor(buf192, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf194 = buf193[0]
        del buf193
        buf198 = reinterpret_tensor(buf191, (3072, 4096), (4096, 1), 0); del buf191  # reuse
        # Topologically Sorted Source Nodes: [attn_output_35], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf194, arg82_1, buf198, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg82_1
        buf200 = reinterpret_tensor(buf194, (256, 12, 4096), (49152, 4096, 1), 0); del buf194  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_86, pow_18, variance_17, add_53, rsqrt_17, hidden_states_87, to_37, hidden_states_88], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf176, buf182, buf198, arg83_1, buf200, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg83_1
        buf201 = reinterpret_tensor(buf181, (3072, 14336), (14336, 1), 0); del buf181  # reuse
        # Topologically Sorted Source Nodes: [linear_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf200, arg84_1, buf201, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg84_1
        buf203 = reinterpret_tensor(buf179, (256, 12, 14336), (172032, 14336, 1), 0); del buf179  # reuse
        # Topologically Sorted Source Nodes: [silu_8, linear_61, mul_83], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf200, arg85_1, buf201, buf203, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg85_1
        buf204 = reinterpret_tensor(buf200, (3072, 4096), (4096, 1), 0); del buf200  # reuse
        # Topologically Sorted Source Nodes: [down_proj_8], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf203, arg86_1, buf204, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg86_1
        buf206 = reinterpret_tensor(buf190, (256, 12, 4096), (49152, 4096, 1), 0); del buf190  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_89, hidden_states_90, pow_19, variance_18, add_55, rsqrt_18, hidden_states_91, to_39, hidden_states_92], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf176, buf182, buf198, buf204, arg87_1, buf206, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg87_1
        buf207 = reinterpret_tensor(buf189, (3072, 4096), (4096, 1), 0); del buf189  # reuse
        # Topologically Sorted Source Nodes: [query_states_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf206, arg88_1, buf207, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg88_1
        buf208 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf206, arg89_1, buf208, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg89_1
        buf209 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_88, cat_20, mul_89, k_embed_9], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf208, buf4, buf209, 3145728, grid=grid(3145728), stream=stream0)
        buf210 = buf208; del buf208  # reuse
        # Topologically Sorted Source Nodes: [value_states_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf206, arg90_1, buf210, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg90_1
        buf211 = reinterpret_tensor(buf206, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf206  # reuse
        # Topologically Sorted Source Nodes: [mul_86, cat_19, mul_87, q_embed_9, query_states_29, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf207, buf4, buf211, 12582912, grid=grid(12582912), stream=stream0)
        buf212 = reinterpret_tensor(buf207, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf207  # reuse
        # Topologically Sorted Source Nodes: [mul_86, cat_19, mul_87, q_embed_9, query_states_29, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf209, buf212, 12582912, grid=grid(12582912), stream=stream0)
        buf213 = reinterpret_tensor(buf137, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf137  # reuse
        # Topologically Sorted Source Nodes: [mul_86, cat_19, mul_87, q_embed_9, query_states_29, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf210, buf213, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_86, cat_19, mul_87, q_embed_9, query_states_29, attn_output_36], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf215 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf211, buf212, buf213, reinterpret_tensor(buf214, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf211
        del buf212
        buf216 = buf215[0]
        del buf215
        buf220 = reinterpret_tensor(buf213, (3072, 4096), (4096, 1), 0); del buf213  # reuse
        # Topologically Sorted Source Nodes: [attn_output_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf216, arg91_1, buf220, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg91_1
        buf221 = buf176; del buf176  # reuse
        buf223 = reinterpret_tensor(buf216, (256, 12, 4096), (49152, 4096, 1), 0); del buf216  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_79, hidden_states_85, hidden_states_89, hidden_states_95, hidden_states_96, pow_20, variance_19, add_59, rsqrt_19, hidden_states_97, to_41, hidden_states_98], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf221, buf182, buf198, buf204, buf220, arg92_1, buf223, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg92_1
        buf224 = reinterpret_tensor(buf203, (3072, 14336), (14336, 1), 0); del buf203  # reuse
        # Topologically Sorted Source Nodes: [linear_67], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf223, arg93_1, buf224, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg93_1
        buf226 = reinterpret_tensor(buf201, (256, 12, 14336), (172032, 14336, 1), 0); del buf201  # reuse
        # Topologically Sorted Source Nodes: [silu_9, linear_68, mul_92], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf223, arg94_1, buf224, buf226, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg94_1
        buf227 = reinterpret_tensor(buf223, (3072, 4096), (4096, 1), 0); del buf223  # reuse
        # Topologically Sorted Source Nodes: [down_proj_9], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf226, arg95_1, buf227, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg95_1
        buf229 = reinterpret_tensor(buf220, (256, 12, 4096), (49152, 4096, 1), 0); del buf220  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_100, pow_21, variance_20, add_61, rsqrt_20, hidden_states_101, to_43, hidden_states_102], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf221, buf227, arg96_1, buf229, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg96_1
        buf230 = buf204; del buf204  # reuse
        # Topologically Sorted Source Nodes: [query_states_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf229, arg97_1, buf230, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg97_1
        buf231 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf229, arg98_1, buf231, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg98_1
        buf232 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_97, cat_22, mul_98, k_embed_10], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf231, buf4, buf232, 3145728, grid=grid(3145728), stream=stream0)
        buf233 = buf231; del buf231  # reuse
        # Topologically Sorted Source Nodes: [value_states_40], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf229, arg99_1, buf233, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg99_1
        buf234 = reinterpret_tensor(buf229, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf229  # reuse
        # Topologically Sorted Source Nodes: [mul_95, cat_21, mul_96, q_embed_10, query_states_32, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf230, buf4, buf234, 12582912, grid=grid(12582912), stream=stream0)
        buf235 = reinterpret_tensor(buf230, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf230  # reuse
        # Topologically Sorted Source Nodes: [mul_95, cat_21, mul_96, q_embed_10, query_states_32, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf232, buf235, 12582912, grid=grid(12582912), stream=stream0)
        buf236 = reinterpret_tensor(buf198, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf198  # reuse
        # Topologically Sorted Source Nodes: [mul_95, cat_21, mul_96, q_embed_10, query_states_32, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf233, buf236, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_95, cat_21, mul_96, q_embed_10, query_states_32, attn_output_40], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf238 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf234, buf235, buf236, reinterpret_tensor(buf237, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf239 = buf238[0]
        del buf238
        buf243 = reinterpret_tensor(buf236, (3072, 4096), (4096, 1), 0); del buf236  # reuse
        # Topologically Sorted Source Nodes: [attn_output_43], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf239, arg100_1, buf243, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg100_1
        buf245 = reinterpret_tensor(buf239, (256, 12, 4096), (49152, 4096, 1), 0); del buf239  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_106, pow_22, variance_21, add_65, rsqrt_21, hidden_states_107, to_45, hidden_states_108], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf221, buf227, buf243, arg101_1, buf245, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg101_1
        buf246 = reinterpret_tensor(buf226, (3072, 14336), (14336, 1), 0); del buf226  # reuse
        # Topologically Sorted Source Nodes: [linear_74], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf245, arg102_1, buf246, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg102_1
        buf248 = reinterpret_tensor(buf224, (256, 12, 14336), (172032, 14336, 1), 0); del buf224  # reuse
        # Topologically Sorted Source Nodes: [silu_10, linear_75, mul_101], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf245, arg103_1, buf246, buf248, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg103_1
        buf249 = reinterpret_tensor(buf245, (3072, 4096), (4096, 1), 0); del buf245  # reuse
        # Topologically Sorted Source Nodes: [down_proj_10], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf248, arg104_1, buf249, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg104_1
        buf251 = reinterpret_tensor(buf235, (256, 12, 4096), (49152, 4096, 1), 0); del buf235  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_109, hidden_states_110, pow_23, variance_22, add_67, rsqrt_22, hidden_states_111, to_47, hidden_states_112], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf221, buf227, buf243, buf249, arg105_1, buf251, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg105_1
        buf252 = reinterpret_tensor(buf234, (3072, 4096), (4096, 1), 0); del buf234  # reuse
        # Topologically Sorted Source Nodes: [query_states_33], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf251, arg106_1, buf252, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg106_1
        buf253 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf251, arg107_1, buf253, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg107_1
        buf254 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_106, cat_24, mul_107, k_embed_11], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf253, buf4, buf254, 3145728, grid=grid(3145728), stream=stream0)
        buf255 = buf253; del buf253  # reuse
        # Topologically Sorted Source Nodes: [value_states_44], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf251, arg108_1, buf255, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg108_1
        buf256 = reinterpret_tensor(buf251, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf251  # reuse
        # Topologically Sorted Source Nodes: [mul_104, cat_23, mul_105, q_embed_11, query_states_35, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf252, buf4, buf256, 12582912, grid=grid(12582912), stream=stream0)
        buf257 = reinterpret_tensor(buf252, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf252  # reuse
        # Topologically Sorted Source Nodes: [mul_104, cat_23, mul_105, q_embed_11, query_states_35, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf254, buf257, 12582912, grid=grid(12582912), stream=stream0)
        buf258 = reinterpret_tensor(buf182, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf182  # reuse
        # Topologically Sorted Source Nodes: [mul_104, cat_23, mul_105, q_embed_11, query_states_35, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf255, buf258, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_104, cat_23, mul_105, q_embed_11, query_states_35, attn_output_44], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf260 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf256, buf257, buf258, reinterpret_tensor(buf259, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf256
        del buf257
        buf261 = buf260[0]
        del buf260
        buf265 = reinterpret_tensor(buf258, (3072, 4096), (4096, 1), 0); del buf258  # reuse
        # Topologically Sorted Source Nodes: [attn_output_47], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf261, arg109_1, buf265, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg109_1
        buf266 = buf221; del buf221  # reuse
        buf268 = reinterpret_tensor(buf261, (256, 12, 4096), (49152, 4096, 1), 0); del buf261  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_99, hidden_states_105, hidden_states_109, hidden_states_115, hidden_states_116, pow_24, variance_23, add_71, rsqrt_23, hidden_states_117, to_49, hidden_states_118], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf266, buf227, buf243, buf249, buf265, arg110_1, buf268, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg110_1
        buf269 = reinterpret_tensor(buf248, (3072, 14336), (14336, 1), 0); del buf248  # reuse
        # Topologically Sorted Source Nodes: [linear_81], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf268, arg111_1, buf269, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg111_1
        buf271 = reinterpret_tensor(buf246, (256, 12, 14336), (172032, 14336, 1), 0); del buf246  # reuse
        # Topologically Sorted Source Nodes: [silu_11, linear_82, mul_110], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf268, arg112_1, buf269, buf271, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg112_1
        buf272 = reinterpret_tensor(buf268, (3072, 4096), (4096, 1), 0); del buf268  # reuse
        # Topologically Sorted Source Nodes: [down_proj_11], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf271, arg113_1, buf272, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg113_1
        buf274 = reinterpret_tensor(buf265, (256, 12, 4096), (49152, 4096, 1), 0); del buf265  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_120, pow_25, variance_24, add_73, rsqrt_24, hidden_states_121, to_51, hidden_states_122], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf266, buf272, arg114_1, buf274, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg114_1
        buf275 = buf249; del buf249  # reuse
        # Topologically Sorted Source Nodes: [query_states_36], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf274, arg115_1, buf275, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg115_1
        buf276 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_48], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf274, arg116_1, buf276, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg116_1
        buf277 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_115, cat_26, mul_116, k_embed_12], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf276, buf4, buf277, 3145728, grid=grid(3145728), stream=stream0)
        buf278 = buf276; del buf276  # reuse
        # Topologically Sorted Source Nodes: [value_states_48], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf274, arg117_1, buf278, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg117_1
        buf279 = reinterpret_tensor(buf274, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf274  # reuse
        # Topologically Sorted Source Nodes: [mul_113, cat_25, mul_114, q_embed_12, query_states_38, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf275, buf4, buf279, 12582912, grid=grid(12582912), stream=stream0)
        buf280 = reinterpret_tensor(buf275, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf275  # reuse
        # Topologically Sorted Source Nodes: [mul_113, cat_25, mul_114, q_embed_12, query_states_38, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf277, buf280, 12582912, grid=grid(12582912), stream=stream0)
        buf281 = reinterpret_tensor(buf243, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf243  # reuse
        # Topologically Sorted Source Nodes: [mul_113, cat_25, mul_114, q_embed_12, query_states_38, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf278, buf281, 12582912, grid=grid(12582912), stream=stream0)
        buf282 = buf259; del buf259  # reuse
        buf304 = buf237; del buf237  # reuse
        buf327 = buf214; del buf214  # reuse
        buf349 = buf192; del buf192  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output_48, attn_output_52, attn_output_56, attn_output_60], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf282, buf304, buf327, buf349, 49152, grid=grid(49152), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_113, cat_25, mul_114, q_embed_12, query_states_38, attn_output_48], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf283 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf279, buf280, buf281, reinterpret_tensor(buf282, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf284 = buf283[0]
        del buf283
        buf288 = reinterpret_tensor(buf281, (3072, 4096), (4096, 1), 0); del buf281  # reuse
        # Topologically Sorted Source Nodes: [attn_output_51], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf284, arg118_1, buf288, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg118_1
        buf290 = reinterpret_tensor(buf284, (256, 12, 4096), (49152, 4096, 1), 0); del buf284  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_126, pow_26, variance_25, add_77, rsqrt_25, hidden_states_127, to_53, hidden_states_128], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf266, buf272, buf288, arg119_1, buf290, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg119_1
        buf291 = reinterpret_tensor(buf271, (3072, 14336), (14336, 1), 0); del buf271  # reuse
        # Topologically Sorted Source Nodes: [linear_88], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf290, arg120_1, buf291, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg120_1
        buf293 = reinterpret_tensor(buf269, (256, 12, 14336), (172032, 14336, 1), 0); del buf269  # reuse
        # Topologically Sorted Source Nodes: [silu_12, linear_89, mul_119], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf290, arg121_1, buf291, buf293, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg121_1
        buf294 = reinterpret_tensor(buf290, (3072, 4096), (4096, 1), 0); del buf290  # reuse
        # Topologically Sorted Source Nodes: [down_proj_12], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf293, arg122_1, buf294, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg122_1
        buf296 = reinterpret_tensor(buf280, (256, 12, 4096), (49152, 4096, 1), 0); del buf280  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_129, hidden_states_130, pow_27, variance_26, add_79, rsqrt_26, hidden_states_131, to_55, hidden_states_132], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf266, buf272, buf288, buf294, arg123_1, buf296, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg123_1
        buf297 = reinterpret_tensor(buf279, (3072, 4096), (4096, 1), 0); del buf279  # reuse
        # Topologically Sorted Source Nodes: [query_states_39], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf296, arg124_1, buf297, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg124_1
        buf298 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_52], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf296, arg125_1, buf298, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg125_1
        buf299 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_124, cat_28, mul_125, k_embed_13], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf298, buf4, buf299, 3145728, grid=grid(3145728), stream=stream0)
        buf300 = buf298; del buf298  # reuse
        # Topologically Sorted Source Nodes: [value_states_52], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf296, arg126_1, buf300, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg126_1
        buf301 = reinterpret_tensor(buf296, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf296  # reuse
        # Topologically Sorted Source Nodes: [mul_122, cat_27, mul_123, q_embed_13, query_states_41, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf297, buf4, buf301, 12582912, grid=grid(12582912), stream=stream0)
        buf302 = reinterpret_tensor(buf297, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf297  # reuse
        # Topologically Sorted Source Nodes: [mul_122, cat_27, mul_123, q_embed_13, query_states_41, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf299, buf302, 12582912, grid=grid(12582912), stream=stream0)
        buf303 = reinterpret_tensor(buf227, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf227  # reuse
        # Topologically Sorted Source Nodes: [mul_122, cat_27, mul_123, q_embed_13, query_states_41, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf300, buf303, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_122, cat_27, mul_123, q_embed_13, query_states_41, attn_output_52], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf305 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf301, buf302, buf303, reinterpret_tensor(buf304, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf301
        del buf302
        buf306 = buf305[0]
        del buf305
        buf310 = reinterpret_tensor(buf303, (3072, 4096), (4096, 1), 0); del buf303  # reuse
        # Topologically Sorted Source Nodes: [attn_output_55], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf306, arg127_1, buf310, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg127_1
        buf311 = buf266; del buf266  # reuse
        buf313 = reinterpret_tensor(buf306, (256, 12, 4096), (49152, 4096, 1), 0); del buf306  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_119, hidden_states_125, hidden_states_129, hidden_states_135, hidden_states_136, pow_28, variance_27, add_83, rsqrt_27, hidden_states_137, to_57, hidden_states_138], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf311, buf272, buf288, buf294, buf310, arg128_1, buf313, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg128_1
        buf314 = reinterpret_tensor(buf293, (3072, 14336), (14336, 1), 0); del buf293  # reuse
        # Topologically Sorted Source Nodes: [linear_95], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf313, arg129_1, buf314, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg129_1
        buf316 = reinterpret_tensor(buf291, (256, 12, 14336), (172032, 14336, 1), 0); del buf291  # reuse
        # Topologically Sorted Source Nodes: [silu_13, linear_96, mul_128], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf313, arg130_1, buf314, buf316, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg130_1
        buf317 = reinterpret_tensor(buf313, (3072, 4096), (4096, 1), 0); del buf313  # reuse
        # Topologically Sorted Source Nodes: [down_proj_13], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf316, arg131_1, buf317, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg131_1
        buf319 = reinterpret_tensor(buf310, (256, 12, 4096), (49152, 4096, 1), 0); del buf310  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_140, pow_29, variance_28, add_85, rsqrt_28, hidden_states_141, to_59, hidden_states_142], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf311, buf317, arg132_1, buf319, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg132_1
        buf320 = buf294; del buf294  # reuse
        # Topologically Sorted Source Nodes: [query_states_42], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf319, arg133_1, buf320, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg133_1
        buf321 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_56], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf319, arg134_1, buf321, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg134_1
        buf322 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_133, cat_30, mul_134, k_embed_14], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf321, buf4, buf322, 3145728, grid=grid(3145728), stream=stream0)
        buf323 = buf321; del buf321  # reuse
        # Topologically Sorted Source Nodes: [value_states_56], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf319, arg135_1, buf323, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg135_1
        buf324 = reinterpret_tensor(buf319, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf319  # reuse
        # Topologically Sorted Source Nodes: [mul_131, cat_29, mul_132, q_embed_14, query_states_44, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf320, buf4, buf324, 12582912, grid=grid(12582912), stream=stream0)
        buf325 = reinterpret_tensor(buf320, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf320  # reuse
        # Topologically Sorted Source Nodes: [mul_131, cat_29, mul_132, q_embed_14, query_states_44, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf322, buf325, 12582912, grid=grid(12582912), stream=stream0)
        buf326 = reinterpret_tensor(buf288, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf288  # reuse
        # Topologically Sorted Source Nodes: [mul_131, cat_29, mul_132, q_embed_14, query_states_44, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf323, buf326, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_131, cat_29, mul_132, q_embed_14, query_states_44, attn_output_56], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf328 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf324, buf325, buf326, reinterpret_tensor(buf327, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf329 = buf328[0]
        del buf328
        buf333 = reinterpret_tensor(buf326, (3072, 4096), (4096, 1), 0); del buf326  # reuse
        # Topologically Sorted Source Nodes: [attn_output_59], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf329, arg136_1, buf333, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg136_1
        buf335 = reinterpret_tensor(buf329, (256, 12, 4096), (49152, 4096, 1), 0); del buf329  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_146, pow_30, variance_29, add_89, rsqrt_29, hidden_states_147, to_61, hidden_states_148], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf311, buf317, buf333, arg137_1, buf335, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg137_1
        buf336 = reinterpret_tensor(buf316, (3072, 14336), (14336, 1), 0); del buf316  # reuse
        # Topologically Sorted Source Nodes: [linear_102], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf335, arg138_1, buf336, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg138_1
        buf338 = reinterpret_tensor(buf314, (256, 12, 14336), (172032, 14336, 1), 0); del buf314  # reuse
        # Topologically Sorted Source Nodes: [silu_14, linear_103, mul_137], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf335, arg139_1, buf336, buf338, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg139_1
        buf339 = reinterpret_tensor(buf335, (3072, 4096), (4096, 1), 0); del buf335  # reuse
        # Topologically Sorted Source Nodes: [down_proj_14], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf338, arg140_1, buf339, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg140_1
        buf341 = reinterpret_tensor(buf325, (256, 12, 4096), (49152, 4096, 1), 0); del buf325  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_149, hidden_states_150, pow_31, variance_30, add_91, rsqrt_30, hidden_states_151, to_63, hidden_states_152], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf311, buf317, buf333, buf339, arg141_1, buf341, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg141_1
        buf342 = reinterpret_tensor(buf324, (3072, 4096), (4096, 1), 0); del buf324  # reuse
        # Topologically Sorted Source Nodes: [query_states_45], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf341, arg142_1, buf342, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg142_1
        buf343 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf341, arg143_1, buf343, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg143_1
        buf344 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_142, cat_32, mul_143, k_embed_15], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf343, buf4, buf344, 3145728, grid=grid(3145728), stream=stream0)
        buf345 = buf343; del buf343  # reuse
        # Topologically Sorted Source Nodes: [value_states_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf341, arg144_1, buf345, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg144_1
        buf346 = reinterpret_tensor(buf341, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf341  # reuse
        # Topologically Sorted Source Nodes: [mul_140, cat_31, mul_141, q_embed_15, query_states_47, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf342, buf4, buf346, 12582912, grid=grid(12582912), stream=stream0)
        buf347 = reinterpret_tensor(buf342, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf342  # reuse
        # Topologically Sorted Source Nodes: [mul_140, cat_31, mul_141, q_embed_15, query_states_47, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf344, buf347, 12582912, grid=grid(12582912), stream=stream0)
        buf348 = reinterpret_tensor(buf272, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf272  # reuse
        # Topologically Sorted Source Nodes: [mul_140, cat_31, mul_141, q_embed_15, query_states_47, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf345, buf348, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_140, cat_31, mul_141, q_embed_15, query_states_47, attn_output_60], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf350 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf346, buf347, buf348, reinterpret_tensor(buf349, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf346
        del buf347
        buf351 = buf350[0]
        del buf350
        buf355 = reinterpret_tensor(buf348, (3072, 4096), (4096, 1), 0); del buf348  # reuse
        # Topologically Sorted Source Nodes: [attn_output_63], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf351, arg145_1, buf355, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg145_1
        buf356 = buf311; del buf311  # reuse
        buf358 = reinterpret_tensor(buf351, (256, 12, 4096), (49152, 4096, 1), 0); del buf351  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_139, hidden_states_145, hidden_states_149, hidden_states_155, hidden_states_156, pow_32, variance_31, add_95, rsqrt_31, hidden_states_157, to_65, hidden_states_158], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf356, buf317, buf333, buf339, buf355, arg146_1, buf358, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg146_1
        buf359 = reinterpret_tensor(buf338, (3072, 14336), (14336, 1), 0); del buf338  # reuse
        # Topologically Sorted Source Nodes: [linear_109], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf358, arg147_1, buf359, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg147_1
        buf361 = reinterpret_tensor(buf336, (256, 12, 14336), (172032, 14336, 1), 0); del buf336  # reuse
        # Topologically Sorted Source Nodes: [silu_15, linear_110, mul_146], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf358, arg148_1, buf359, buf361, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg148_1
        buf362 = reinterpret_tensor(buf358, (3072, 4096), (4096, 1), 0); del buf358  # reuse
        # Topologically Sorted Source Nodes: [down_proj_15], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf361, arg149_1, buf362, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg149_1
        buf364 = reinterpret_tensor(buf355, (256, 12, 4096), (49152, 4096, 1), 0); del buf355  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_160, pow_33, variance_32, add_97, rsqrt_32, hidden_states_161, to_67, hidden_states_162], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf356, buf362, arg150_1, buf364, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg150_1
        buf365 = buf339; del buf339  # reuse
        # Topologically Sorted Source Nodes: [query_states_48], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf364, arg151_1, buf365, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg151_1
        buf366 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_64], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf364, arg152_1, buf366, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg152_1
        buf367 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_151, cat_34, mul_152, k_embed_16], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf366, buf4, buf367, 3145728, grid=grid(3145728), stream=stream0)
        buf368 = buf366; del buf366  # reuse
        # Topologically Sorted Source Nodes: [value_states_64], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf364, arg153_1, buf368, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg153_1
        buf369 = reinterpret_tensor(buf364, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf364  # reuse
        # Topologically Sorted Source Nodes: [mul_149, cat_33, mul_150, q_embed_16, query_states_50, attn_output_64], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf365, buf4, buf369, 12582912, grid=grid(12582912), stream=stream0)
        buf370 = reinterpret_tensor(buf365, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf365  # reuse
        # Topologically Sorted Source Nodes: [mul_149, cat_33, mul_150, q_embed_16, query_states_50, attn_output_64], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf367, buf370, 12582912, grid=grid(12582912), stream=stream0)
        buf371 = reinterpret_tensor(buf333, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf333  # reuse
        # Topologically Sorted Source Nodes: [mul_149, cat_33, mul_150, q_embed_16, query_states_50, attn_output_64], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf368, buf371, 12582912, grid=grid(12582912), stream=stream0)
        buf372 = buf349; del buf349  # reuse
        buf394 = buf327; del buf327  # reuse
        buf417 = buf304; del buf304  # reuse
        buf439 = buf282; del buf282  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output_64, attn_output_68, attn_output_72, attn_output_76], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf372, buf394, buf417, buf439, 49152, grid=grid(49152), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_149, cat_33, mul_150, q_embed_16, query_states_50, attn_output_64], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf373 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf369, buf370, buf371, reinterpret_tensor(buf372, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf374 = buf373[0]
        del buf373
        buf378 = reinterpret_tensor(buf371, (3072, 4096), (4096, 1), 0); del buf371  # reuse
        # Topologically Sorted Source Nodes: [attn_output_67], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf374, arg154_1, buf378, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg154_1
        buf380 = reinterpret_tensor(buf374, (256, 12, 4096), (49152, 4096, 1), 0); del buf374  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_165, hidden_states_166, pow_34, variance_33, add_101, rsqrt_33, hidden_states_167, to_69, hidden_states_168], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf356, buf362, buf378, arg155_1, buf380, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg155_1
        buf381 = reinterpret_tensor(buf361, (3072, 14336), (14336, 1), 0); del buf361  # reuse
        # Topologically Sorted Source Nodes: [linear_116], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf380, arg156_1, buf381, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg156_1
        buf383 = reinterpret_tensor(buf359, (256, 12, 14336), (172032, 14336, 1), 0); del buf359  # reuse
        # Topologically Sorted Source Nodes: [silu_16, linear_117, mul_155], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf380, arg157_1, buf381, buf383, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg157_1
        buf384 = reinterpret_tensor(buf380, (3072, 4096), (4096, 1), 0); del buf380  # reuse
        # Topologically Sorted Source Nodes: [down_proj_16], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf383, arg158_1, buf384, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg158_1
        buf386 = reinterpret_tensor(buf370, (256, 12, 4096), (49152, 4096, 1), 0); del buf370  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_165, hidden_states_169, hidden_states_170, pow_35, variance_34, add_103, rsqrt_34, hidden_states_171, to_71, hidden_states_172], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf356, buf362, buf378, buf384, arg159_1, buf386, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg159_1
        buf387 = reinterpret_tensor(buf369, (3072, 4096), (4096, 1), 0); del buf369  # reuse
        # Topologically Sorted Source Nodes: [query_states_51], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf386, arg160_1, buf387, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg160_1
        buf388 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_68], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf386, arg161_1, buf388, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg161_1
        buf389 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_160, cat_36, mul_161, k_embed_17], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf388, buf4, buf389, 3145728, grid=grid(3145728), stream=stream0)
        buf390 = buf388; del buf388  # reuse
        # Topologically Sorted Source Nodes: [value_states_68], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf386, arg162_1, buf390, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg162_1
        buf391 = reinterpret_tensor(buf386, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf386  # reuse
        # Topologically Sorted Source Nodes: [mul_158, cat_35, mul_159, q_embed_17, query_states_53, attn_output_68], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf387, buf4, buf391, 12582912, grid=grid(12582912), stream=stream0)
        buf392 = reinterpret_tensor(buf387, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf387  # reuse
        # Topologically Sorted Source Nodes: [mul_158, cat_35, mul_159, q_embed_17, query_states_53, attn_output_68], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf389, buf392, 12582912, grid=grid(12582912), stream=stream0)
        buf393 = reinterpret_tensor(buf317, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf317  # reuse
        # Topologically Sorted Source Nodes: [mul_158, cat_35, mul_159, q_embed_17, query_states_53, attn_output_68], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf390, buf393, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_158, cat_35, mul_159, q_embed_17, query_states_53, attn_output_68], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf395 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf391, buf392, buf393, reinterpret_tensor(buf394, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf391
        del buf392
        buf396 = buf395[0]
        del buf395
        buf400 = reinterpret_tensor(buf393, (3072, 4096), (4096, 1), 0); del buf393  # reuse
        # Topologically Sorted Source Nodes: [attn_output_71], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf396, arg163_1, buf400, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg163_1
        buf401 = buf356; del buf356  # reuse
        buf403 = reinterpret_tensor(buf396, (256, 12, 4096), (49152, 4096, 1), 0); del buf396  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_159, hidden_states_165, hidden_states_169, hidden_states_175, hidden_states_176, pow_36, variance_35, add_107, rsqrt_35, hidden_states_177, to_73, hidden_states_178], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf401, buf362, buf378, buf384, buf400, arg164_1, buf403, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg164_1
        buf404 = reinterpret_tensor(buf383, (3072, 14336), (14336, 1), 0); del buf383  # reuse
        # Topologically Sorted Source Nodes: [linear_123], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf403, arg165_1, buf404, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg165_1
        buf406 = reinterpret_tensor(buf381, (256, 12, 14336), (172032, 14336, 1), 0); del buf381  # reuse
        # Topologically Sorted Source Nodes: [silu_17, linear_124, mul_164], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf403, arg166_1, buf404, buf406, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg166_1
        buf407 = reinterpret_tensor(buf403, (3072, 4096), (4096, 1), 0); del buf403  # reuse
        # Topologically Sorted Source Nodes: [down_proj_17], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf406, arg167_1, buf407, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg167_1
        buf409 = reinterpret_tensor(buf400, (256, 12, 4096), (49152, 4096, 1), 0); del buf400  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_179, hidden_states_180, pow_37, variance_36, add_109, rsqrt_36, hidden_states_181, to_75, hidden_states_182], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf401, buf407, arg168_1, buf409, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg168_1
        buf410 = buf384; del buf384  # reuse
        # Topologically Sorted Source Nodes: [query_states_54], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf409, arg169_1, buf410, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg169_1
        buf411 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_72], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf409, arg170_1, buf411, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg170_1
        buf412 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_169, cat_38, mul_170, k_embed_18], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf411, buf4, buf412, 3145728, grid=grid(3145728), stream=stream0)
        buf413 = buf411; del buf411  # reuse
        # Topologically Sorted Source Nodes: [value_states_72], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf409, arg171_1, buf413, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg171_1
        buf414 = reinterpret_tensor(buf409, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf409  # reuse
        # Topologically Sorted Source Nodes: [mul_167, cat_37, mul_168, q_embed_18, query_states_56, attn_output_72], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf410, buf4, buf414, 12582912, grid=grid(12582912), stream=stream0)
        buf415 = reinterpret_tensor(buf410, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf410  # reuse
        # Topologically Sorted Source Nodes: [mul_167, cat_37, mul_168, q_embed_18, query_states_56, attn_output_72], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf412, buf415, 12582912, grid=grid(12582912), stream=stream0)
        buf416 = reinterpret_tensor(buf378, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf378  # reuse
        # Topologically Sorted Source Nodes: [mul_167, cat_37, mul_168, q_embed_18, query_states_56, attn_output_72], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf413, buf416, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_167, cat_37, mul_168, q_embed_18, query_states_56, attn_output_72], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf418 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf414, buf415, buf416, reinterpret_tensor(buf417, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf419 = buf418[0]
        del buf418
        buf423 = reinterpret_tensor(buf416, (3072, 4096), (4096, 1), 0); del buf416  # reuse
        # Topologically Sorted Source Nodes: [attn_output_75], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf419, arg172_1, buf423, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg172_1
        buf425 = reinterpret_tensor(buf419, (256, 12, 4096), (49152, 4096, 1), 0); del buf419  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_179, hidden_states_185, hidden_states_186, pow_38, variance_37, add_113, rsqrt_37, hidden_states_187, to_77, hidden_states_188], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf401, buf407, buf423, arg173_1, buf425, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg173_1
        buf426 = reinterpret_tensor(buf406, (3072, 14336), (14336, 1), 0); del buf406  # reuse
        # Topologically Sorted Source Nodes: [linear_130], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf425, arg174_1, buf426, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg174_1
        buf428 = reinterpret_tensor(buf404, (256, 12, 14336), (172032, 14336, 1), 0); del buf404  # reuse
        # Topologically Sorted Source Nodes: [silu_18, linear_131, mul_173], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf425, arg175_1, buf426, buf428, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg175_1
        buf429 = reinterpret_tensor(buf425, (3072, 4096), (4096, 1), 0); del buf425  # reuse
        # Topologically Sorted Source Nodes: [down_proj_18], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf428, arg176_1, buf429, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg176_1
        buf431 = reinterpret_tensor(buf415, (256, 12, 4096), (49152, 4096, 1), 0); del buf415  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_179, hidden_states_185, hidden_states_189, hidden_states_190, pow_39, variance_38, add_115, rsqrt_38, hidden_states_191, to_79, hidden_states_192], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf401, buf407, buf423, buf429, arg177_1, buf431, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg177_1
        buf432 = reinterpret_tensor(buf414, (3072, 4096), (4096, 1), 0); del buf414  # reuse
        # Topologically Sorted Source Nodes: [query_states_57], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf431, arg178_1, buf432, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg178_1
        buf433 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_76], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf431, arg179_1, buf433, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg179_1
        buf434 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_178, cat_40, mul_179, k_embed_19], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf433, buf4, buf434, 3145728, grid=grid(3145728), stream=stream0)
        buf435 = buf433; del buf433  # reuse
        # Topologically Sorted Source Nodes: [value_states_76], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf431, arg180_1, buf435, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg180_1
        buf436 = reinterpret_tensor(buf431, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf431  # reuse
        # Topologically Sorted Source Nodes: [mul_176, cat_39, mul_177, q_embed_19, query_states_59, attn_output_76], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf432, buf4, buf436, 12582912, grid=grid(12582912), stream=stream0)
        buf437 = reinterpret_tensor(buf432, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf432  # reuse
        # Topologically Sorted Source Nodes: [mul_176, cat_39, mul_177, q_embed_19, query_states_59, attn_output_76], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf434, buf437, 12582912, grid=grid(12582912), stream=stream0)
        buf438 = reinterpret_tensor(buf362, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf362  # reuse
        # Topologically Sorted Source Nodes: [mul_176, cat_39, mul_177, q_embed_19, query_states_59, attn_output_76], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf435, buf438, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_176, cat_39, mul_177, q_embed_19, query_states_59, attn_output_76], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf440 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf436, buf437, buf438, reinterpret_tensor(buf439, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf436
        del buf437
        buf441 = buf440[0]
        del buf440
        buf445 = reinterpret_tensor(buf438, (3072, 4096), (4096, 1), 0); del buf438  # reuse
        # Topologically Sorted Source Nodes: [attn_output_79], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf441, arg181_1, buf445, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg181_1
        buf446 = buf401; del buf401  # reuse
        buf448 = reinterpret_tensor(buf441, (256, 12, 4096), (49152, 4096, 1), 0); del buf441  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_179, hidden_states_185, hidden_states_189, hidden_states_195, hidden_states_196, pow_40, variance_39, add_119, rsqrt_39, hidden_states_197, to_81, hidden_states_198], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf446, buf407, buf423, buf429, buf445, arg182_1, buf448, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg182_1
        buf449 = reinterpret_tensor(buf428, (3072, 14336), (14336, 1), 0); del buf428  # reuse
        # Topologically Sorted Source Nodes: [linear_137], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf448, arg183_1, buf449, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg183_1
        buf451 = reinterpret_tensor(buf426, (256, 12, 14336), (172032, 14336, 1), 0); del buf426  # reuse
        # Topologically Sorted Source Nodes: [silu_19, linear_138, mul_182], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf448, arg184_1, buf449, buf451, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg184_1
        buf452 = reinterpret_tensor(buf448, (3072, 4096), (4096, 1), 0); del buf448  # reuse
        # Topologically Sorted Source Nodes: [down_proj_19], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf451, arg185_1, buf452, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg185_1
        buf454 = reinterpret_tensor(buf445, (256, 12, 4096), (49152, 4096, 1), 0); del buf445  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_199, hidden_states_200, pow_41, variance_40, add_121, rsqrt_40, hidden_states_201, to_83, hidden_states_202], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf446, buf452, arg186_1, buf454, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg186_1
        buf455 = buf429; del buf429  # reuse
        # Topologically Sorted Source Nodes: [query_states_60], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf454, arg187_1, buf455, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg187_1
        buf456 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_80], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf454, arg188_1, buf456, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg188_1
        buf457 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_187, cat_42, mul_188, k_embed_20], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf456, buf4, buf457, 3145728, grid=grid(3145728), stream=stream0)
        buf458 = buf456; del buf456  # reuse
        # Topologically Sorted Source Nodes: [value_states_80], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf454, arg189_1, buf458, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg189_1
        buf459 = reinterpret_tensor(buf454, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf454  # reuse
        # Topologically Sorted Source Nodes: [mul_185, cat_41, mul_186, q_embed_20, query_states_62, attn_output_80], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf455, buf4, buf459, 12582912, grid=grid(12582912), stream=stream0)
        buf460 = reinterpret_tensor(buf455, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf455  # reuse
        # Topologically Sorted Source Nodes: [mul_185, cat_41, mul_186, q_embed_20, query_states_62, attn_output_80], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf457, buf460, 12582912, grid=grid(12582912), stream=stream0)
        buf461 = reinterpret_tensor(buf423, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf423  # reuse
        # Topologically Sorted Source Nodes: [mul_185, cat_41, mul_186, q_embed_20, query_states_62, attn_output_80], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf458, buf461, 12582912, grid=grid(12582912), stream=stream0)
        buf462 = buf439; del buf439  # reuse
        buf484 = buf417; del buf417  # reuse
        buf507 = buf394; del buf394  # reuse
        buf529 = buf372; del buf372  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output_80, attn_output_84, attn_output_88, attn_output_92], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf462, buf484, buf507, buf529, 49152, grid=grid(49152), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_185, cat_41, mul_186, q_embed_20, query_states_62, attn_output_80], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf463 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf459, buf460, buf461, reinterpret_tensor(buf462, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf464 = buf463[0]
        del buf463
        buf468 = reinterpret_tensor(buf461, (3072, 4096), (4096, 1), 0); del buf461  # reuse
        # Topologically Sorted Source Nodes: [attn_output_83], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf464, arg190_1, buf468, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg190_1
        buf470 = reinterpret_tensor(buf464, (256, 12, 4096), (49152, 4096, 1), 0); del buf464  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_199, hidden_states_205, hidden_states_206, pow_42, variance_41, add_125, rsqrt_41, hidden_states_207, to_85, hidden_states_208], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf446, buf452, buf468, arg191_1, buf470, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg191_1
        buf471 = reinterpret_tensor(buf451, (3072, 14336), (14336, 1), 0); del buf451  # reuse
        # Topologically Sorted Source Nodes: [linear_144], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf470, arg192_1, buf471, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg192_1
        buf473 = reinterpret_tensor(buf449, (256, 12, 14336), (172032, 14336, 1), 0); del buf449  # reuse
        # Topologically Sorted Source Nodes: [silu_20, linear_145, mul_191], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf470, arg193_1, buf471, buf473, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg193_1
        buf474 = reinterpret_tensor(buf470, (3072, 4096), (4096, 1), 0); del buf470  # reuse
        # Topologically Sorted Source Nodes: [down_proj_20], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf473, arg194_1, buf474, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg194_1
        buf476 = reinterpret_tensor(buf460, (256, 12, 4096), (49152, 4096, 1), 0); del buf460  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_199, hidden_states_205, hidden_states_209, hidden_states_210, pow_43, variance_42, add_127, rsqrt_42, hidden_states_211, to_87, hidden_states_212], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf446, buf452, buf468, buf474, arg195_1, buf476, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg195_1
        buf477 = reinterpret_tensor(buf459, (3072, 4096), (4096, 1), 0); del buf459  # reuse
        # Topologically Sorted Source Nodes: [query_states_63], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf476, arg196_1, buf477, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg196_1
        buf478 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_84], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf476, arg197_1, buf478, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg197_1
        buf479 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_196, cat_44, mul_197, k_embed_21], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf478, buf4, buf479, 3145728, grid=grid(3145728), stream=stream0)
        buf480 = buf478; del buf478  # reuse
        # Topologically Sorted Source Nodes: [value_states_84], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf476, arg198_1, buf480, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg198_1
        buf481 = reinterpret_tensor(buf476, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf476  # reuse
        # Topologically Sorted Source Nodes: [mul_194, cat_43, mul_195, q_embed_21, query_states_65, attn_output_84], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf477, buf4, buf481, 12582912, grid=grid(12582912), stream=stream0)
        buf482 = reinterpret_tensor(buf477, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf477  # reuse
        # Topologically Sorted Source Nodes: [mul_194, cat_43, mul_195, q_embed_21, query_states_65, attn_output_84], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf479, buf482, 12582912, grid=grid(12582912), stream=stream0)
        buf483 = reinterpret_tensor(buf407, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf407  # reuse
        # Topologically Sorted Source Nodes: [mul_194, cat_43, mul_195, q_embed_21, query_states_65, attn_output_84], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf480, buf483, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_194, cat_43, mul_195, q_embed_21, query_states_65, attn_output_84], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf485 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf481, buf482, buf483, reinterpret_tensor(buf484, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf481
        del buf482
        buf486 = buf485[0]
        del buf485
        buf490 = reinterpret_tensor(buf483, (3072, 4096), (4096, 1), 0); del buf483  # reuse
        # Topologically Sorted Source Nodes: [attn_output_87], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf486, arg199_1, buf490, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg199_1
        buf491 = buf446; del buf446  # reuse
        buf493 = reinterpret_tensor(buf486, (256, 12, 4096), (49152, 4096, 1), 0); del buf486  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_199, hidden_states_205, hidden_states_209, hidden_states_215, hidden_states_216, pow_44, variance_43, add_131, rsqrt_43, hidden_states_217, to_89, hidden_states_218], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf491, buf452, buf468, buf474, buf490, arg200_1, buf493, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg200_1
        buf494 = reinterpret_tensor(buf473, (3072, 14336), (14336, 1), 0); del buf473  # reuse
        # Topologically Sorted Source Nodes: [linear_151], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf493, arg201_1, buf494, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg201_1
        buf496 = reinterpret_tensor(buf471, (256, 12, 14336), (172032, 14336, 1), 0); del buf471  # reuse
        # Topologically Sorted Source Nodes: [silu_21, linear_152, mul_200], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf493, arg202_1, buf494, buf496, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg202_1
        buf497 = reinterpret_tensor(buf493, (3072, 4096), (4096, 1), 0); del buf493  # reuse
        # Topologically Sorted Source Nodes: [down_proj_21], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf496, arg203_1, buf497, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg203_1
        buf499 = reinterpret_tensor(buf490, (256, 12, 4096), (49152, 4096, 1), 0); del buf490  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_219, hidden_states_220, pow_45, variance_44, add_133, rsqrt_44, hidden_states_221, to_91, hidden_states_222], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf491, buf497, arg204_1, buf499, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg204_1
        buf500 = buf474; del buf474  # reuse
        # Topologically Sorted Source Nodes: [query_states_66], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf499, arg205_1, buf500, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg205_1
        buf501 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_88], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf499, arg206_1, buf501, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg206_1
        buf502 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_205, cat_46, mul_206, k_embed_22], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf501, buf4, buf502, 3145728, grid=grid(3145728), stream=stream0)
        buf503 = buf501; del buf501  # reuse
        # Topologically Sorted Source Nodes: [value_states_88], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf499, arg207_1, buf503, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg207_1
        buf504 = reinterpret_tensor(buf499, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf499  # reuse
        # Topologically Sorted Source Nodes: [mul_203, cat_45, mul_204, q_embed_22, query_states_68, attn_output_88], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf500, buf4, buf504, 12582912, grid=grid(12582912), stream=stream0)
        buf505 = reinterpret_tensor(buf500, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf500  # reuse
        # Topologically Sorted Source Nodes: [mul_203, cat_45, mul_204, q_embed_22, query_states_68, attn_output_88], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf502, buf505, 12582912, grid=grid(12582912), stream=stream0)
        buf506 = reinterpret_tensor(buf468, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf468  # reuse
        # Topologically Sorted Source Nodes: [mul_203, cat_45, mul_204, q_embed_22, query_states_68, attn_output_88], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf503, buf506, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_203, cat_45, mul_204, q_embed_22, query_states_68, attn_output_88], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf508 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf504, buf505, buf506, reinterpret_tensor(buf507, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf509 = buf508[0]
        del buf508
        buf513 = reinterpret_tensor(buf506, (3072, 4096), (4096, 1), 0); del buf506  # reuse
        # Topologically Sorted Source Nodes: [attn_output_91], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf509, arg208_1, buf513, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg208_1
        buf515 = reinterpret_tensor(buf509, (256, 12, 4096), (49152, 4096, 1), 0); del buf509  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_219, hidden_states_225, hidden_states_226, pow_46, variance_45, add_137, rsqrt_45, hidden_states_227, to_93, hidden_states_228], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf491, buf497, buf513, arg209_1, buf515, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg209_1
        buf516 = reinterpret_tensor(buf496, (3072, 14336), (14336, 1), 0); del buf496  # reuse
        # Topologically Sorted Source Nodes: [linear_158], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf515, arg210_1, buf516, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg210_1
        buf518 = reinterpret_tensor(buf494, (256, 12, 14336), (172032, 14336, 1), 0); del buf494  # reuse
        # Topologically Sorted Source Nodes: [silu_22, linear_159, mul_209], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf515, arg211_1, buf516, buf518, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg211_1
        buf519 = reinterpret_tensor(buf515, (3072, 4096), (4096, 1), 0); del buf515  # reuse
        # Topologically Sorted Source Nodes: [down_proj_22], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf518, arg212_1, buf519, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg212_1
        buf521 = reinterpret_tensor(buf505, (256, 12, 4096), (49152, 4096, 1), 0); del buf505  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_219, hidden_states_225, hidden_states_229, hidden_states_230, pow_47, variance_46, add_139, rsqrt_46, hidden_states_231, to_95, hidden_states_232], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf491, buf497, buf513, buf519, arg213_1, buf521, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg213_1
        buf522 = reinterpret_tensor(buf504, (3072, 4096), (4096, 1), 0); del buf504  # reuse
        # Topologically Sorted Source Nodes: [query_states_69], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf521, arg214_1, buf522, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg214_1
        buf523 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_92], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf521, arg215_1, buf523, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg215_1
        buf524 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_214, cat_48, mul_215, k_embed_23], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf523, buf4, buf524, 3145728, grid=grid(3145728), stream=stream0)
        buf525 = buf523; del buf523  # reuse
        # Topologically Sorted Source Nodes: [value_states_92], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf521, arg216_1, buf525, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg216_1
        buf526 = reinterpret_tensor(buf521, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf521  # reuse
        # Topologically Sorted Source Nodes: [mul_212, cat_47, mul_213, q_embed_23, query_states_71, attn_output_92], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf522, buf4, buf526, 12582912, grid=grid(12582912), stream=stream0)
        buf527 = reinterpret_tensor(buf522, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf522  # reuse
        # Topologically Sorted Source Nodes: [mul_212, cat_47, mul_213, q_embed_23, query_states_71, attn_output_92], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf524, buf527, 12582912, grid=grid(12582912), stream=stream0)
        buf528 = reinterpret_tensor(buf452, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf452  # reuse
        # Topologically Sorted Source Nodes: [mul_212, cat_47, mul_213, q_embed_23, query_states_71, attn_output_92], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf525, buf528, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_212, cat_47, mul_213, q_embed_23, query_states_71, attn_output_92], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf530 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf526, buf527, buf528, reinterpret_tensor(buf529, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf526
        del buf527
        buf531 = buf530[0]
        del buf530
        buf535 = reinterpret_tensor(buf528, (3072, 4096), (4096, 1), 0); del buf528  # reuse
        # Topologically Sorted Source Nodes: [attn_output_95], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf531, arg217_1, buf535, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg217_1
        buf536 = buf491; del buf491  # reuse
        buf538 = reinterpret_tensor(buf531, (256, 12, 4096), (49152, 4096, 1), 0); del buf531  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_219, hidden_states_225, hidden_states_229, hidden_states_235, hidden_states_236, pow_48, variance_47, add_143, rsqrt_47, hidden_states_237, to_97, hidden_states_238], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf536, buf497, buf513, buf519, buf535, arg218_1, buf538, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg218_1
        buf539 = reinterpret_tensor(buf518, (3072, 14336), (14336, 1), 0); del buf518  # reuse
        # Topologically Sorted Source Nodes: [linear_165], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf538, arg219_1, buf539, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg219_1
        buf541 = reinterpret_tensor(buf516, (256, 12, 14336), (172032, 14336, 1), 0); del buf516  # reuse
        # Topologically Sorted Source Nodes: [silu_23, linear_166, mul_218], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf538, arg220_1, buf539, buf541, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg220_1
        buf542 = reinterpret_tensor(buf538, (3072, 4096), (4096, 1), 0); del buf538  # reuse
        # Topologically Sorted Source Nodes: [down_proj_23], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf541, arg221_1, buf542, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg221_1
        buf544 = reinterpret_tensor(buf535, (256, 12, 4096), (49152, 4096, 1), 0); del buf535  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_240, pow_49, variance_48, add_145, rsqrt_48, hidden_states_241, to_99, hidden_states_242], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf536, buf542, arg222_1, buf544, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg222_1
        buf545 = buf519; del buf519  # reuse
        # Topologically Sorted Source Nodes: [query_states_72], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf544, arg223_1, buf545, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg223_1
        buf546 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_96], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf544, arg224_1, buf546, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg224_1
        buf547 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_223, cat_50, mul_224, k_embed_24], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf546, buf4, buf547, 3145728, grid=grid(3145728), stream=stream0)
        buf548 = buf546; del buf546  # reuse
        # Topologically Sorted Source Nodes: [value_states_96], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf544, arg225_1, buf548, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg225_1
        buf549 = reinterpret_tensor(buf544, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf544  # reuse
        # Topologically Sorted Source Nodes: [mul_221, cat_49, mul_222, q_embed_24, query_states_74, attn_output_96], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf545, buf4, buf549, 12582912, grid=grid(12582912), stream=stream0)
        buf550 = reinterpret_tensor(buf545, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf545  # reuse
        # Topologically Sorted Source Nodes: [mul_221, cat_49, mul_222, q_embed_24, query_states_74, attn_output_96], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf547, buf550, 12582912, grid=grid(12582912), stream=stream0)
        buf551 = reinterpret_tensor(buf513, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf513  # reuse
        # Topologically Sorted Source Nodes: [mul_221, cat_49, mul_222, q_embed_24, query_states_74, attn_output_96], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf548, buf551, 12582912, grid=grid(12582912), stream=stream0)
        buf552 = buf529; del buf529  # reuse
        buf574 = buf507; del buf507  # reuse
        buf597 = buf484; del buf484  # reuse
        buf619 = buf462; del buf462  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output_96, attn_output_100, attn_output_104, attn_output_108], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf552, buf574, buf597, buf619, 49152, grid=grid(49152), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_221, cat_49, mul_222, q_embed_24, query_states_74, attn_output_96], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf553 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf549, buf550, buf551, reinterpret_tensor(buf552, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf554 = buf553[0]
        del buf553
        buf558 = reinterpret_tensor(buf551, (3072, 4096), (4096, 1), 0); del buf551  # reuse
        # Topologically Sorted Source Nodes: [attn_output_99], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf554, arg226_1, buf558, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg226_1
        buf560 = reinterpret_tensor(buf554, (256, 12, 4096), (49152, 4096, 1), 0); del buf554  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_245, hidden_states_246, pow_50, variance_49, add_149, rsqrt_49, hidden_states_247, to_101, hidden_states_248], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf536, buf542, buf558, arg227_1, buf560, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg227_1
        buf561 = reinterpret_tensor(buf541, (3072, 14336), (14336, 1), 0); del buf541  # reuse
        # Topologically Sorted Source Nodes: [linear_172], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf560, arg228_1, buf561, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg228_1
        buf563 = reinterpret_tensor(buf539, (256, 12, 14336), (172032, 14336, 1), 0); del buf539  # reuse
        # Topologically Sorted Source Nodes: [silu_24, linear_173, mul_227], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf560, arg229_1, buf561, buf563, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg229_1
        buf564 = reinterpret_tensor(buf560, (3072, 4096), (4096, 1), 0); del buf560  # reuse
        # Topologically Sorted Source Nodes: [down_proj_24], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf563, arg230_1, buf564, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg230_1
        buf566 = reinterpret_tensor(buf550, (256, 12, 4096), (49152, 4096, 1), 0); del buf550  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_245, hidden_states_249, hidden_states_250, pow_51, variance_50, add_151, rsqrt_50, hidden_states_251, to_103, hidden_states_252], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf536, buf542, buf558, buf564, arg231_1, buf566, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg231_1
        buf567 = reinterpret_tensor(buf549, (3072, 4096), (4096, 1), 0); del buf549  # reuse
        # Topologically Sorted Source Nodes: [query_states_75], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf566, arg232_1, buf567, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg232_1
        buf568 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_100], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf566, arg233_1, buf568, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg233_1
        buf569 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_232, cat_52, mul_233, k_embed_25], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf568, buf4, buf569, 3145728, grid=grid(3145728), stream=stream0)
        buf570 = buf568; del buf568  # reuse
        # Topologically Sorted Source Nodes: [value_states_100], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf566, arg234_1, buf570, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg234_1
        buf571 = reinterpret_tensor(buf566, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf566  # reuse
        # Topologically Sorted Source Nodes: [mul_230, cat_51, mul_231, q_embed_25, query_states_77, attn_output_100], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf567, buf4, buf571, 12582912, grid=grid(12582912), stream=stream0)
        buf572 = reinterpret_tensor(buf567, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf567  # reuse
        # Topologically Sorted Source Nodes: [mul_230, cat_51, mul_231, q_embed_25, query_states_77, attn_output_100], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf569, buf572, 12582912, grid=grid(12582912), stream=stream0)
        buf573 = reinterpret_tensor(buf497, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf497  # reuse
        # Topologically Sorted Source Nodes: [mul_230, cat_51, mul_231, q_embed_25, query_states_77, attn_output_100], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf570, buf573, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_230, cat_51, mul_231, q_embed_25, query_states_77, attn_output_100], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf575 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf571, buf572, buf573, reinterpret_tensor(buf574, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf571
        del buf572
        buf576 = buf575[0]
        del buf575
        buf580 = reinterpret_tensor(buf573, (3072, 4096), (4096, 1), 0); del buf573  # reuse
        # Topologically Sorted Source Nodes: [attn_output_103], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf576, arg235_1, buf580, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg235_1
        buf581 = buf536; del buf536  # reuse
        buf583 = reinterpret_tensor(buf576, (256, 12, 4096), (49152, 4096, 1), 0); del buf576  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_239, hidden_states_245, hidden_states_249, hidden_states_255, hidden_states_256, pow_52, variance_51, add_155, rsqrt_51, hidden_states_257, to_105, hidden_states_258], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf581, buf542, buf558, buf564, buf580, arg236_1, buf583, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg236_1
        buf584 = reinterpret_tensor(buf563, (3072, 14336), (14336, 1), 0); del buf563  # reuse
        # Topologically Sorted Source Nodes: [linear_179], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf583, arg237_1, buf584, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg237_1
        buf586 = reinterpret_tensor(buf561, (256, 12, 14336), (172032, 14336, 1), 0); del buf561  # reuse
        # Topologically Sorted Source Nodes: [silu_25, linear_180, mul_236], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf583, arg238_1, buf584, buf586, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg238_1
        buf587 = reinterpret_tensor(buf583, (3072, 4096), (4096, 1), 0); del buf583  # reuse
        # Topologically Sorted Source Nodes: [down_proj_25], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf586, arg239_1, buf587, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg239_1
        buf589 = reinterpret_tensor(buf580, (256, 12, 4096), (49152, 4096, 1), 0); del buf580  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_259, hidden_states_260, pow_53, variance_52, add_157, rsqrt_52, hidden_states_261, to_107, hidden_states_262], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf581, buf587, arg240_1, buf589, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg240_1
        buf590 = buf564; del buf564  # reuse
        # Topologically Sorted Source Nodes: [query_states_78], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf589, arg241_1, buf590, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg241_1
        buf591 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_104], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf589, arg242_1, buf591, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg242_1
        buf592 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_241, cat_54, mul_242, k_embed_26], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf591, buf4, buf592, 3145728, grid=grid(3145728), stream=stream0)
        buf593 = buf591; del buf591  # reuse
        # Topologically Sorted Source Nodes: [value_states_104], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf589, arg243_1, buf593, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg243_1
        buf594 = reinterpret_tensor(buf589, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf589  # reuse
        # Topologically Sorted Source Nodes: [mul_239, cat_53, mul_240, q_embed_26, query_states_80, attn_output_104], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf590, buf4, buf594, 12582912, grid=grid(12582912), stream=stream0)
        buf595 = reinterpret_tensor(buf590, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf590  # reuse
        # Topologically Sorted Source Nodes: [mul_239, cat_53, mul_240, q_embed_26, query_states_80, attn_output_104], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf592, buf595, 12582912, grid=grid(12582912), stream=stream0)
        buf596 = reinterpret_tensor(buf558, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf558  # reuse
        # Topologically Sorted Source Nodes: [mul_239, cat_53, mul_240, q_embed_26, query_states_80, attn_output_104], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf593, buf596, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_239, cat_53, mul_240, q_embed_26, query_states_80, attn_output_104], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf598 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf594, buf595, buf596, reinterpret_tensor(buf597, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        buf599 = buf598[0]
        del buf598
        buf603 = reinterpret_tensor(buf596, (3072, 4096), (4096, 1), 0); del buf596  # reuse
        # Topologically Sorted Source Nodes: [attn_output_107], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf599, arg244_1, buf603, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg244_1
        buf605 = reinterpret_tensor(buf599, (256, 12, 4096), (49152, 4096, 1), 0); del buf599  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_259, hidden_states_265, hidden_states_266, pow_54, variance_53, add_161, rsqrt_53, hidden_states_267, to_109, hidden_states_268], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf581, buf587, buf603, arg245_1, buf605, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg245_1
        buf606 = reinterpret_tensor(buf586, (3072, 14336), (14336, 1), 0); del buf586  # reuse
        # Topologically Sorted Source Nodes: [linear_186], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf605, arg246_1, buf606, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg246_1
        buf608 = reinterpret_tensor(buf584, (256, 12, 14336), (172032, 14336, 1), 0); del buf584  # reuse
        # Topologically Sorted Source Nodes: [silu_26, linear_187, mul_245], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf605, arg247_1, buf606, buf608, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg247_1
        buf609 = reinterpret_tensor(buf605, (3072, 4096), (4096, 1), 0); del buf605  # reuse
        # Topologically Sorted Source Nodes: [down_proj_26], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf608, arg248_1, buf609, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg248_1
        buf611 = reinterpret_tensor(buf595, (256, 12, 4096), (49152, 4096, 1), 0); del buf595  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_259, hidden_states_265, hidden_states_269, hidden_states_270, pow_55, variance_54, add_163, rsqrt_54, hidden_states_271, to_111, hidden_states_272], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf581, buf587, buf603, buf609, arg249_1, buf611, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg249_1
        buf612 = reinterpret_tensor(buf594, (3072, 4096), (4096, 1), 0); del buf594  # reuse
        # Topologically Sorted Source Nodes: [query_states_81], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf611, arg250_1, buf612, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg250_1
        buf613 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_108], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf611, arg251_1, buf613, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg251_1
        buf614 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_250, cat_56, mul_251, k_embed_27], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf613, buf4, buf614, 3145728, grid=grid(3145728), stream=stream0)
        buf615 = buf613; del buf613  # reuse
        # Topologically Sorted Source Nodes: [value_states_108], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf611, arg252_1, buf615, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg252_1
        buf616 = reinterpret_tensor(buf611, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf611  # reuse
        # Topologically Sorted Source Nodes: [mul_248, cat_55, mul_249, q_embed_27, query_states_83, attn_output_108], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf612, buf4, buf616, 12582912, grid=grid(12582912), stream=stream0)
        buf617 = reinterpret_tensor(buf612, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf612  # reuse
        # Topologically Sorted Source Nodes: [mul_248, cat_55, mul_249, q_embed_27, query_states_83, attn_output_108], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf614, buf617, 12582912, grid=grid(12582912), stream=stream0)
        buf618 = reinterpret_tensor(buf542, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf542  # reuse
        # Topologically Sorted Source Nodes: [mul_248, cat_55, mul_249, q_embed_27, query_states_83, attn_output_108], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf615, buf618, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_248, cat_55, mul_249, q_embed_27, query_states_83, attn_output_108], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf620 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf616, buf617, buf618, reinterpret_tensor(buf619, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf616
        del buf617
        buf621 = buf620[0]
        del buf620
        buf625 = reinterpret_tensor(buf618, (3072, 4096), (4096, 1), 0); del buf618  # reuse
        # Topologically Sorted Source Nodes: [attn_output_111], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf621, arg253_1, buf625, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg253_1
        buf626 = buf581; del buf581  # reuse
        buf628 = reinterpret_tensor(buf621, (256, 12, 4096), (49152, 4096, 1), 0); del buf621  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_259, hidden_states_265, hidden_states_269, hidden_states_275, hidden_states_276, pow_56, variance_55, add_167, rsqrt_55, hidden_states_277, to_113, hidden_states_278], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf626, buf587, buf603, buf609, buf625, arg254_1, buf628, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg254_1
        buf629 = reinterpret_tensor(buf608, (3072, 14336), (14336, 1), 0); del buf608  # reuse
        # Topologically Sorted Source Nodes: [linear_193], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf628, arg255_1, buf629, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg255_1
        buf631 = reinterpret_tensor(buf606, (256, 12, 14336), (172032, 14336, 1), 0); del buf606  # reuse
        # Topologically Sorted Source Nodes: [silu_27, linear_194, mul_254], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf628, arg256_1, buf629, buf631, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg256_1
        buf632 = reinterpret_tensor(buf628, (3072, 4096), (4096, 1), 0); del buf628  # reuse
        # Topologically Sorted Source Nodes: [down_proj_27], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf631, arg257_1, buf632, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg257_1
        buf634 = reinterpret_tensor(buf625, (256, 12, 4096), (49152, 4096, 1), 0); del buf625  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_279, hidden_states_280, pow_57, variance_56, add_169, rsqrt_56, hidden_states_281, to_115, hidden_states_282], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf626, buf632, arg258_1, buf634, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg258_1
        buf635 = buf609; del buf609  # reuse
        # Topologically Sorted Source Nodes: [query_states_84], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf634, arg259_1, buf635, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg259_1
        buf636 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_112], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf634, arg260_1, buf636, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg260_1
        buf637 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_259, cat_58, mul_260, k_embed_28], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf636, buf4, buf637, 3145728, grid=grid(3145728), stream=stream0)
        buf638 = buf636; del buf636  # reuse
        # Topologically Sorted Source Nodes: [value_states_112], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf634, arg261_1, buf638, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg261_1
        buf639 = reinterpret_tensor(buf634, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf634  # reuse
        # Topologically Sorted Source Nodes: [mul_257, cat_57, mul_258, q_embed_28, query_states_86, attn_output_112], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf635, buf4, buf639, 12582912, grid=grid(12582912), stream=stream0)
        buf640 = reinterpret_tensor(buf635, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf635  # reuse
        # Topologically Sorted Source Nodes: [mul_257, cat_57, mul_258, q_embed_28, query_states_86, attn_output_112], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf637, buf640, 12582912, grid=grid(12582912), stream=stream0)
        buf641 = reinterpret_tensor(buf603, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf603  # reuse
        # Topologically Sorted Source Nodes: [mul_257, cat_57, mul_258, q_embed_28, query_states_86, attn_output_112], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf638, buf641, 12582912, grid=grid(12582912), stream=stream0)
        buf642 = buf619; del buf619  # reuse
        buf664 = buf597; del buf597  # reuse
        buf687 = buf574; del buf574  # reuse
        buf709 = buf552; del buf552  # reuse
        # Topologically Sorted Source Nodes: [causal_mask_4, padding_mask, padding_mask_1, masked_fill, all_1, invert, causal_mask_5, attn_output_112, attn_output_116, attn_output_120, attn_output_124], Original ATen: [aten.clone, aten.add, aten.eq, aten.masked_fill, aten.all, aten.bitwise_not, aten.mul, aten.constant_pad_nd]
        triton_poi_fused_add_all_bitwise_not_clone_constant_pad_nd_eq_masked_fill_mul_10.run(arg2_1, arg4_1, buf8, buf642, buf664, buf687, buf709, 49152, grid=grid(49152), stream=stream0)
        del arg2_1
        del arg4_1
        del buf8
        # Topologically Sorted Source Nodes: [mul_257, cat_57, mul_258, q_embed_28, query_states_86, attn_output_112], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf643 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf639, buf640, buf641, reinterpret_tensor(buf642, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf642
        buf644 = buf643[0]
        del buf643
        buf648 = reinterpret_tensor(buf641, (3072, 4096), (4096, 1), 0); del buf641  # reuse
        # Topologically Sorted Source Nodes: [attn_output_115], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf644, arg262_1, buf648, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg262_1
        buf650 = reinterpret_tensor(buf644, (256, 12, 4096), (49152, 4096, 1), 0); del buf644  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_279, hidden_states_285, hidden_states_286, pow_58, variance_57, add_173, rsqrt_57, hidden_states_287, to_117, hidden_states_288], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf626, buf632, buf648, arg263_1, buf650, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg263_1
        buf651 = reinterpret_tensor(buf631, (3072, 14336), (14336, 1), 0); del buf631  # reuse
        # Topologically Sorted Source Nodes: [linear_200], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf650, arg264_1, buf651, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg264_1
        buf653 = reinterpret_tensor(buf629, (256, 12, 14336), (172032, 14336, 1), 0); del buf629  # reuse
        # Topologically Sorted Source Nodes: [silu_28, linear_201, mul_263], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf650, arg265_1, buf651, buf653, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg265_1
        buf654 = reinterpret_tensor(buf650, (3072, 4096), (4096, 1), 0); del buf650  # reuse
        # Topologically Sorted Source Nodes: [down_proj_28], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf653, arg266_1, buf654, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg266_1
        buf656 = reinterpret_tensor(buf640, (256, 12, 4096), (49152, 4096, 1), 0); del buf640  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_279, hidden_states_285, hidden_states_289, hidden_states_290, pow_59, variance_58, add_175, rsqrt_58, hidden_states_291, to_119, hidden_states_292], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf626, buf632, buf648, buf654, arg267_1, buf656, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg267_1
        buf657 = reinterpret_tensor(buf639, (3072, 4096), (4096, 1), 0); del buf639  # reuse
        # Topologically Sorted Source Nodes: [query_states_87], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf656, arg268_1, buf657, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg268_1
        buf658 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_116], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf656, arg269_1, buf658, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg269_1
        buf659 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_268, cat_60, mul_269, k_embed_29], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf658, buf4, buf659, 3145728, grid=grid(3145728), stream=stream0)
        buf660 = buf658; del buf658  # reuse
        # Topologically Sorted Source Nodes: [value_states_116], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf656, arg270_1, buf660, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg270_1
        buf661 = reinterpret_tensor(buf656, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf656  # reuse
        # Topologically Sorted Source Nodes: [mul_266, cat_59, mul_267, q_embed_29, query_states_89, attn_output_116], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf657, buf4, buf661, 12582912, grid=grid(12582912), stream=stream0)
        buf662 = reinterpret_tensor(buf657, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf657  # reuse
        # Topologically Sorted Source Nodes: [mul_266, cat_59, mul_267, q_embed_29, query_states_89, attn_output_116], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf659, buf662, 12582912, grid=grid(12582912), stream=stream0)
        buf663 = reinterpret_tensor(buf587, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf587  # reuse
        # Topologically Sorted Source Nodes: [mul_266, cat_59, mul_267, q_embed_29, query_states_89, attn_output_116], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf660, buf663, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_266, cat_59, mul_267, q_embed_29, query_states_89, attn_output_116], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf665 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf661, buf662, buf663, reinterpret_tensor(buf664, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf661
        del buf662
        del buf664
        buf666 = buf665[0]
        del buf665
        buf670 = reinterpret_tensor(buf663, (3072, 4096), (4096, 1), 0); del buf663  # reuse
        # Topologically Sorted Source Nodes: [attn_output_119], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf666, arg271_1, buf670, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg271_1
        buf671 = buf626; del buf626  # reuse
        buf673 = reinterpret_tensor(buf666, (256, 12, 4096), (49152, 4096, 1), 0); del buf666  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_279, hidden_states_285, hidden_states_289, hidden_states_295, hidden_states_296, pow_60, variance_59, add_179, rsqrt_59, hidden_states_297, to_121, hidden_states_298], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf671, buf632, buf648, buf654, buf670, arg272_1, buf673, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg272_1
        buf674 = reinterpret_tensor(buf653, (3072, 14336), (14336, 1), 0); del buf653  # reuse
        # Topologically Sorted Source Nodes: [linear_207], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf673, arg273_1, buf674, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg273_1
        buf676 = reinterpret_tensor(buf651, (256, 12, 14336), (172032, 14336, 1), 0); del buf651  # reuse
        # Topologically Sorted Source Nodes: [silu_29, linear_208, mul_272], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf673, arg274_1, buf674, buf676, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg274_1
        buf677 = reinterpret_tensor(buf673, (3072, 4096), (4096, 1), 0); del buf673  # reuse
        # Topologically Sorted Source Nodes: [down_proj_29], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf676, arg275_1, buf677, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg275_1
        buf679 = reinterpret_tensor(buf670, (256, 12, 4096), (49152, 4096, 1), 0); del buf670  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_299, hidden_states_300, pow_61, variance_60, add_181, rsqrt_60, hidden_states_301, to_123, hidden_states_302], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf671, buf677, arg276_1, buf679, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg276_1
        buf680 = buf654; del buf654  # reuse
        # Topologically Sorted Source Nodes: [query_states_90], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf679, arg277_1, buf680, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg277_1
        buf681 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_120], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf679, arg278_1, buf681, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg278_1
        buf682 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_277, cat_62, mul_278, k_embed_30], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf681, buf4, buf682, 3145728, grid=grid(3145728), stream=stream0)
        buf683 = buf681; del buf681  # reuse
        # Topologically Sorted Source Nodes: [value_states_120], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf679, arg279_1, buf683, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg279_1
        buf684 = reinterpret_tensor(buf679, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf679  # reuse
        # Topologically Sorted Source Nodes: [mul_275, cat_61, mul_276, q_embed_30, query_states_92, attn_output_120], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf680, buf4, buf684, 12582912, grid=grid(12582912), stream=stream0)
        buf685 = reinterpret_tensor(buf680, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf680  # reuse
        # Topologically Sorted Source Nodes: [mul_275, cat_61, mul_276, q_embed_30, query_states_92, attn_output_120], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf682, buf685, 12582912, grid=grid(12582912), stream=stream0)
        buf686 = reinterpret_tensor(buf648, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf648  # reuse
        # Topologically Sorted Source Nodes: [mul_275, cat_61, mul_276, q_embed_30, query_states_92, attn_output_120], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf683, buf686, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_275, cat_61, mul_276, q_embed_30, query_states_92, attn_output_120], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf688 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf684, buf685, buf686, reinterpret_tensor(buf687, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf687
        buf689 = buf688[0]
        del buf688
        buf693 = reinterpret_tensor(buf686, (3072, 4096), (4096, 1), 0); del buf686  # reuse
        # Topologically Sorted Source Nodes: [attn_output_123], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf689, arg280_1, buf693, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg280_1
        buf695 = reinterpret_tensor(buf689, (256, 12, 4096), (49152, 4096, 1), 0); del buf689  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_299, hidden_states_305, hidden_states_306, pow_62, variance_61, add_185, rsqrt_61, hidden_states_307, to_125, hidden_states_308], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_19.run(buf671, buf677, buf693, arg281_1, buf695, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg281_1
        buf696 = reinterpret_tensor(buf676, (3072, 14336), (14336, 1), 0); del buf676  # reuse
        # Topologically Sorted Source Nodes: [linear_214], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf695, arg282_1, buf696, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg282_1
        buf698 = reinterpret_tensor(buf674, (256, 12, 14336), (172032, 14336, 1), 0); del buf674  # reuse
        # Topologically Sorted Source Nodes: [silu_30, linear_215, mul_281], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf695, arg283_1, buf696, buf698, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg283_1
        buf699 = reinterpret_tensor(buf695, (3072, 4096), (4096, 1), 0); del buf695  # reuse
        # Topologically Sorted Source Nodes: [down_proj_30], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf698, arg284_1, buf699, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg284_1
        buf701 = reinterpret_tensor(buf685, (256, 12, 4096), (49152, 4096, 1), 0); del buf685  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_299, hidden_states_305, hidden_states_309, hidden_states_310, pow_63, variance_62, add_187, rsqrt_62, hidden_states_311, to_127, hidden_states_312], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_20.run(buf671, buf677, buf693, buf699, arg285_1, buf701, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg285_1
        buf702 = reinterpret_tensor(buf684, (3072, 4096), (4096, 1), 0); del buf684  # reuse
        # Topologically Sorted Source Nodes: [query_states_93], Original ATen: [aten.mm]
        triton_tem_fused_mm_1.run(buf701, arg286_1, buf702, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg286_1
        buf703 = empty_strided_cuda((3072, 1024), (1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [key_states_124], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf701, arg287_1, buf703, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg287_1
        buf704 = empty_strided_cuda((256, 8, 12, 128), (12288, 128, 1024, 1), torch.bfloat16)
        # Topologically Sorted Source Nodes: [mul_286, cat_64, mul_287, k_embed_31], Original ATen: [aten.mul, aten.cat, aten.add]
        triton_poi_fused_add_cat_mul_5.run(buf703, buf4, buf704, 3145728, grid=grid(3145728), stream=stream0)
        buf705 = buf703; del buf703  # reuse
        # Topologically Sorted Source Nodes: [value_states_124], Original ATen: [aten.mm]
        triton_tem_fused_mm_4.run(buf701, arg288_1, buf705, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 1024, meta0), stream=stream0)
        del arg288_1
        buf706 = reinterpret_tensor(buf701, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf701  # reuse
        # Topologically Sorted Source Nodes: [mul_284, cat_63, mul_285, q_embed_31, query_states_95, attn_output_124], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_7.run(buf702, buf4, buf706, 12582912, grid=grid(12582912), stream=stream0)
        del buf4
        buf707 = reinterpret_tensor(buf702, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf702  # reuse
        # Topologically Sorted Source Nodes: [mul_284, cat_63, mul_285, q_embed_31, query_states_95, attn_output_124], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_8.run(buf704, buf707, 12582912, grid=grid(12582912), stream=stream0)
        buf708 = reinterpret_tensor(buf632, (256, 32, 12, 128), (49152, 1536, 128, 1), 0); del buf632  # reuse
        # Topologically Sorted Source Nodes: [mul_284, cat_63, mul_285, q_embed_31, query_states_95, attn_output_124], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        triton_poi_fused__scaled_dot_product_efficient_attention_add_cat_clone_mul_9.run(buf705, buf708, 12582912, grid=grid(12582912), stream=stream0)
        # Topologically Sorted Source Nodes: [mul_284, cat_63, mul_285, q_embed_31, query_states_95, attn_output_124], Original ATen: [aten.mul, aten.cat, aten.add, aten.clone, aten._scaled_dot_product_efficient_attention]
        buf710 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf706, buf707, buf708, reinterpret_tensor(buf709, (256, 32, 12, 12), (192, 0, 16, 1), 0), False)
        del buf706
        del buf707
        del buf709
        buf711 = buf710[0]
        del buf710
        buf715 = reinterpret_tensor(buf708, (3072, 4096), (4096, 1), 0); del buf708  # reuse
        # Topologically Sorted Source Nodes: [attn_output_127], Original ATen: [aten.mm]
        triton_tem_fused_mm_11.run(buf711, arg289_1, buf715, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg289_1
        buf716 = buf671; del buf671  # reuse
        buf718 = reinterpret_tensor(buf711, (256, 12, 4096), (49152, 4096, 1), 0); del buf711  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_299, hidden_states_305, hidden_states_309, hidden_states_315, hidden_states_316, pow_64, variance_63, add_191, rsqrt_63, hidden_states_317, to_129, hidden_states_318], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_21.run(buf716, buf677, buf693, buf699, buf715, arg290_1, buf718, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg290_1
        del buf677
        del buf693
        del buf699
        buf719 = reinterpret_tensor(buf698, (3072, 14336), (14336, 1), 0); del buf698  # reuse
        # Topologically Sorted Source Nodes: [linear_221], Original ATen: [aten.mm]
        triton_tem_fused_mm_13.run(buf718, arg291_1, buf719, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg291_1
        buf721 = reinterpret_tensor(buf696, (256, 12, 14336), (172032, 14336, 1), 0); del buf696  # reuse
        # Topologically Sorted Source Nodes: [silu_31, linear_222, mul_290], Original ATen: [aten.silu, aten.mm, aten.mul]
        triton_tem_fused_mm_mul_silu_14.run(buf718, arg292_1, buf719, buf721, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 14336, meta0), stream=stream0)
        del arg292_1
        del buf719
        buf722 = reinterpret_tensor(buf718, (3072, 4096), (4096, 1), 0); del buf718  # reuse
        # Topologically Sorted Source Nodes: [down_proj_31], Original ATen: [aten.mm]
        triton_tem_fused_mm_15.run(buf721, arg293_1, buf722, grid=torch._inductor.kernel.mm_common.mm_grid(3072, 4096, meta0), stream=stream0)
        del arg293_1
        del buf721
        buf724 = reinterpret_tensor(buf715, (256, 12, 4096), (49152, 4096, 1), 0); del buf715  # reuse
        # Topologically Sorted Source Nodes: [hidden_states_319, hidden_states_320, pow_65, variance_64, add_193, rsqrt_64, hidden_states_321, to_131, hidden_states_322], Original ATen: [aten.add, aten._to_copy, aten.pow, aten.mean, aten.rsqrt, aten.mul]
        triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_18.run(buf716, buf722, arg294_1, buf724, 3072, 4096, grid=grid(3072), stream=stream0)
        del arg294_1
        del buf716
        del buf722
        buf726 = empty_strided_cuda((256, 1, 128256), (128256, 128256, 1), torch.float32)
        # Topologically Sorted Source Nodes: [linear_224, logits], Original ATen: [aten.mm, aten._to_copy]
        triton_tem_fused__to_copy_mm_23.run(buf724, arg295_1, buf726, grid=torch._inductor.kernel.mm_common.mm_grid(256, 128256, meta2), stream=stream0)
        del arg295_1
    return (buf726, buf724, buf6, buf29, buf52, buf74, buf97, buf119, buf142, buf164, buf187, buf209, buf232, buf254, buf277, buf299, buf322, buf344, buf367, buf389, buf412, buf434, buf457, buf479, buf502, buf524, buf547, buf569, buf592, buf614, buf637, buf659, buf682, buf704, reinterpret_tensor(buf7, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf30, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf53, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf75, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf98, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf120, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf143, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf165, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf188, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf210, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf233, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf255, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf278, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf300, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf323, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf345, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf368, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf390, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf413, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf435, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf458, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf480, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf503, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf525, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf548, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf570, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf593, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf615, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf638, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf660, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf683, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), reinterpret_tensor(buf705, (256, 8, 12, 128), (12288, 128, 1024, 1), 0), )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((256, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg2_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg3_1 = rand_strided((256, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg4_1 = rand_strided((256, 12), (12, 1), device='cuda:0', dtype=torch.int64)
    arg5_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg7_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg8_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg9_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg10_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg11_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg12_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg13_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg14_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg15_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg16_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg17_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg18_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg19_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg20_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg21_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg22_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg23_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg24_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg25_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg26_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg27_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg28_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg29_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg30_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg31_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg32_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg33_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg34_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg35_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg36_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg37_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg38_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg39_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg40_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg41_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg42_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg43_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg44_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg45_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg46_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg47_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg48_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg49_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg50_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg51_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg52_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg53_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg54_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg55_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg56_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg57_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg58_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg59_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg60_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg61_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg62_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg63_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg64_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg65_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg66_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg67_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg68_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg69_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg70_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg71_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg72_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg73_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg74_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg75_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg76_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg77_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg78_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg79_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg80_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg81_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg82_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg83_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg84_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg85_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg86_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg87_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg88_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg89_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg90_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg91_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg92_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg93_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg94_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg95_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg96_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg97_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg98_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg99_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg100_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg101_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg102_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg103_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg104_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg105_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg106_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg107_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg108_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg109_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg110_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg111_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg112_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg113_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg114_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg115_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg116_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg117_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg118_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg119_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg120_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg121_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg122_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg123_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg124_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg125_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg126_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg127_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg128_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg129_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg130_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg131_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg132_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg133_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg134_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg135_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg136_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg137_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg138_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg139_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg140_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg141_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg142_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg143_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg144_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg145_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg146_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg147_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg148_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg149_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg150_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg151_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg152_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg153_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg154_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg155_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg156_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg157_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg158_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg159_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg160_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg161_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg162_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg163_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg164_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg165_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg166_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg167_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg168_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg169_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg170_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg171_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg172_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg173_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg174_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg175_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg176_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg177_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg178_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg179_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg180_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg181_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg182_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg183_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg184_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg185_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg186_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg187_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg188_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg189_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg190_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg191_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg192_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg193_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg194_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg195_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg196_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg197_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg198_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg199_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg200_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg201_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg202_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg203_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg204_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg205_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg206_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg207_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg208_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg209_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg210_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg211_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg212_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg213_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg214_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg215_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg216_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg217_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg218_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg219_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg220_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg221_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg222_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg223_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg224_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg225_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg226_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg227_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg228_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg229_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg230_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg231_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg232_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg233_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg234_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg235_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg236_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg237_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg238_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg239_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg240_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg241_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg242_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg243_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg244_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg245_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg246_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg247_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg248_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg249_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg250_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg251_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg252_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg253_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg254_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg255_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg256_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg257_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg258_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg259_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg260_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg261_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg262_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg263_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg264_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg265_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg266_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg267_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg268_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg269_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg270_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg271_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg272_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg273_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg274_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg275_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg276_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg277_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg278_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg279_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg280_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg281_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg282_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg283_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg284_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg285_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg286_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg287_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg288_1 = rand_strided((1024, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg289_1 = rand_strided((4096, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg290_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg291_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg292_1 = rand_strided((14336, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    arg293_1 = rand_strided((4096, 14336), (14336, 1), device='cuda:0', dtype=torch.bfloat16)
    arg294_1 = rand_strided((4096, ), (1, ), device='cuda:0', dtype=torch.bfloat16)
    arg295_1 = rand_strided((128256, 4096), (4096, 1), device='cuda:0', dtype=torch.bfloat16)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1])
    return print_performance(fn, times=1, repeat=1)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
    print(f"max memory: {torch.cuda.max_memory_allocated(device=None)}")
