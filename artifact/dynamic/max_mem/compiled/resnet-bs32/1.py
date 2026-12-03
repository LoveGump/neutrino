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
import torch._inductor.kernel.conv
from torch._C import _cuda_getCurrentRawStream as get_raw_stream
import triton
import triton.language as tl
from torch._inductor.runtime.triton_heuristics import grid, split_scan_grid, grid_combo_kernels, start_graph, end_graph
import torch._inductor.kernel.mm_common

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

# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/af/cafimotsr73mpns65adgd5l4ozas4eru2yb72k2fnp5r4kt34thh.py
# Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x => convolution
# Graph fragment:
#   %convolution : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, None, [2, 2], [3, 3], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused_convolution_0 = async_compile.triton('triton_tem_fused_convolution_0', '''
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
    num_warps=8,
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_convolution_0', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.01527232},
)
@triton.jit
def triton_tem_fused_convolution_0(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 7
    KERNEL_W : tl.constexpr = 7
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 3
    PADDING_W : tl.constexpr = 3
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = False
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 256
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 16
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 3
    IN_H = 224
    IN_W = 224
    OUT_C = 64
    OUT_H = 112
    OUT_W = 112

    # Strides:
    stride_xn = 150528
    stride_xc = 50176
    stride_xh = 224
    stride_xw = 1
    stride_wc_out = 147
    stride_wc_in = 49
    stride_wh = 7
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


    # Could be simplified, but slightly slower:
    # for i in range(KERNEL_H):
    #     for j in range(KERNEL_W):
    #         for k in range(0, GROUP_IN_C, BLOCK_K):
    BLOCK_K_COUNT = (GROUP_IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)



    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (112*idx_h) + (12544*idx_c) + (802816*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((64, 3, 7, 7), (147, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 64, 112, 112), (802816, 12544, 112, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_convolution_0.run(*args, grid=(392, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_convolution_0.benchmark_all_configs(*args, grid=(392, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.01527232
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta0 = {'KERNEL_H': 7, 'KERNEL_W': 7, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 3, 'PADDING_W': 3, 'GROUPS': 1, 'UNROLL': False, 'ALLOW_TF32': True, 'BLOCK_M': 256, 'BLOCK_N': 64, 'BLOCK_K': 16}


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/ly/clyxg6hmpj66tntjlnel7tybyjedjvj473mwobiw5cbkgfdt6pga.py
# Topologically Sorted Source Nodes: [x_1, x_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   x_1 => add_6, convert_element_type_2, mul_6, mul_7, sub_1
#   x_2 => relu
# Graph fragment:
#   %sub_1 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_1), kwargs = {})
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_3), kwargs = {})
#   %mul_7 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %unsqueeze_5), kwargs = {})
#   %add_6 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %unsqueeze_7), kwargs = {})
#   %convert_element_type_2 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_6, torch.float16), kwargs = {})
#   %relu : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_2,), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_relu_1 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_1', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_1', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.025690624},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x1 = (xindex // 12544) % 64
    tmp0 = tl.load(in_out_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tl.full([1], 0, tl.int32)
    tmp23 = triton_helpers.maximum(tmp22, tmp21)
    tl.store(in_out_ptr0 + (x3), tmp23, None)


def get_args():
    arg_0 = rand_strided((8, 64, 112, 112), (802816, 12544, 112, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_relu_1.run(*args, 6422528, grid=grid(6422528), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_relu_1.benchmark_all_configs(*args, 6422528, grid=grid(6422528))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.025690624
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/vb/cvbnlbd2nx7wyy7jzweb7yaotgbeeaxgqg2qystkhgkih2it2ati.py
# Topologically Sorted Source Nodes: [x_1, x_2, x_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.max_pool2d_with_indices]
# Source node to ATen node mapping:
#   x_1 => add_6, convert_element_type_2, mul_6, mul_7, sub_1
#   x_2 => relu
#   x_3 => _low_memory_max_pool2d_with_offsets
# Graph fragment:
#   %sub_1 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_1), kwargs = {})
#   %mul_6 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_3), kwargs = {})
#   %mul_7 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %unsqueeze_5), kwargs = {})
#   %add_6 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %unsqueeze_7), kwargs = {})
#   %convert_element_type_2 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_6, torch.float16), kwargs = {})
#   %relu : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_2,), kwargs = {})
#   %_low_memory_max_pool2d_with_offsets : [num_users=1] = call_function[target=torch.ops.prims._low_memory_max_pool2d_with_offsets.default](args = (%relu, [3, 3], [2, 2], [1, 1], [1, 1], False), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_2 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_2', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_2', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 9, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.03211264},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x1 = (xindex // 56) % 56
    x0 = xindex % 56
    x3 = (xindex // 56)
    x4 = xindex
    tmp0 = (-1) + (2*x1)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 112, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tmp2 & tmp4
    tmp6 = (-1) + (2*x0)
    tmp7 = tmp6 >= tmp1
    tmp8 = tmp6 < tmp3
    tmp9 = tmp7 & tmp8
    tmp10 = tmp5 & tmp9
    tmp11 = tl.load(in_ptr0 + ((-113) + (2*x0) + (224*x3)), tmp10, eviction_policy='evict_last', other=float("-inf")).to(tl.float32)
    tmp12 = 2*x0
    tmp13 = tmp12 >= tmp1
    tmp14 = tmp12 < tmp3
    tmp15 = tmp13 & tmp14
    tmp16 = tmp5 & tmp15
    tmp17 = tl.load(in_ptr0 + ((-112) + (2*x0) + (224*x3)), tmp16, eviction_policy='evict_last', other=float("-inf")).to(tl.float32)
    tmp18 = triton_helpers.maximum(tmp17, tmp11)
    tmp19 = 1 + (2*x0)
    tmp20 = tmp19 >= tmp1
    tmp21 = tmp19 < tmp3
    tmp22 = tmp20 & tmp21
    tmp23 = tmp5 & tmp22
    tmp24 = tl.load(in_ptr0 + ((-111) + (2*x0) + (224*x3)), tmp23, eviction_policy='evict_last', other=float("-inf")).to(tl.float32)
    tmp25 = triton_helpers.maximum(tmp24, tmp18)
    tmp26 = 2*x1
    tmp27 = tmp26 >= tmp1
    tmp28 = tmp26 < tmp3
    tmp29 = tmp27 & tmp28
    tmp30 = tmp29 & tmp9
    tmp31 = tl.load(in_ptr0 + ((-1) + (2*x0) + (224*x3)), tmp30, eviction_policy='evict_last', other=float("-inf")).to(tl.float32)
    tmp32 = triton_helpers.maximum(tmp31, tmp25)
    tmp33 = tmp29 & tmp15
    tmp34 = tl.load(in_ptr0 + ((2*x0) + (224*x3)), tmp33, eviction_policy='evict_last', other=float("-inf")).to(tl.float32)
    tmp35 = triton_helpers.maximum(tmp34, tmp32)
    tmp36 = tmp29 & tmp22
    tmp37 = tl.load(in_ptr0 + (1 + (2*x0) + (224*x3)), tmp36, eviction_policy='evict_last', other=float("-inf")).to(tl.float32)
    tmp38 = triton_helpers.maximum(tmp37, tmp35)
    tmp39 = 1 + (2*x1)
    tmp40 = tmp39 >= tmp1
    tmp41 = tmp39 < tmp3
    tmp42 = tmp40 & tmp41
    tmp43 = tmp42 & tmp9
    tmp44 = tl.load(in_ptr0 + (111 + (2*x0) + (224*x3)), tmp43, eviction_policy='evict_last', other=float("-inf")).to(tl.float32)
    tmp45 = triton_helpers.maximum(tmp44, tmp38)
    tmp46 = tmp42 & tmp15
    tmp47 = tl.load(in_ptr0 + (112 + (2*x0) + (224*x3)), tmp46, eviction_policy='evict_last', other=float("-inf")).to(tl.float32)
    tmp48 = triton_helpers.maximum(tmp47, tmp45)
    tmp49 = tmp42 & tmp22
    tmp50 = tl.load(in_ptr0 + (113 + (2*x0) + (224*x3)), tmp49, eviction_policy='evict_last', other=float("-inf")).to(tl.float32)
    tmp51 = triton_helpers.maximum(tmp50, tmp48)
    tl.store(out_ptr0 + (x4), tmp51, None)


def get_args():
    arg_0 = rand_strided((8, 64, 112, 112), (802816, 12544, 112, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((8, 64, 56, 56), (200704, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_2.run(*args, 1605632, grid=grid(1605632), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_2.benchmark_all_configs(*args, 1605632, grid=grid(1605632))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.03211264
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/42/c42zhf6lqs7la2uf7qktkgphlztug77f3l5ptcfqd6z4mpok7khw.py
# Topologically Sorted Source Nodes: [out, out_1, out_2, out_3], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   out => convolution_1
#   out_1 => add_38, convert_element_type_5, mul_24, mul_25, sub_8
#   out_2 => relu_1
#   out_3 => convolution_2
# Graph fragment:
#   %convolution_1 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem, %arg7_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_8 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %mul_24 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_11), kwargs = {})
#   %mul_25 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %unsqueeze_13), kwargs = {})
#   %add_38 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_25, %unsqueeze_15), kwargs = {})
#   %convert_element_type_5 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_38, torch.float16), kwargs = {})
#   %relu_1 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_5,), kwargs = {})
#   %convolution_2 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_1, %arg12_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_3 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_3', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_3', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00643072},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_3(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 64
    IN_H = 56
    IN_W = 56
    OUT_C = 64
    OUT_H = 56
    OUT_W = 56

    # Strides:
    stride_xn = 200704
    stride_xc = 3136
    stride_xh = 56
    stride_xw = 1
    stride_wc_out = 64
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (56*idx_h) + (3136*idx_c) + (200704*idx_n)
    x5 = xindex % 3136
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = triton_helpers.maximum(tmp21, tmp20)
    tl.store(out_ptr1 + (x5 + (3136*idx_c) + (200704*idx_n)), tmp22, mask)


def get_args():
    arg_0 = rand_strided((8, 64, 56, 56), (200704, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((64, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 64, 56, 56), (200704, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_3.run(*args, grid=(392, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_3.benchmark_all_configs(*args, grid=(392, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00643072
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta1 = {'KERNEL_H': 1, 'KERNEL_W': 1, 'STRIDE_H': 1, 'STRIDE_W': 1, 'PADDING_H': 0, 'PADDING_W': 0, 'GROUPS': 1, 'UNROLL': True, 'ALLOW_TF32': True, 'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/4h/c4hauge4726rchye76vkes7arkkmh3qlpe5t3mrzrv4bffkliqrq.py
# Topologically Sorted Source Nodes: [out_1, out_2, out_3, out_4, out_5, out_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_1 => add_38, convert_element_type_5, mul_24, mul_25, sub_8
#   out_2 => relu_1
#   out_3 => convolution_2
#   out_4 => add_60, convert_element_type_8, mul_38, mul_39, sub_13
#   out_5 => relu_2
#   out_6 => convolution_3
# Graph fragment:
#   %sub_8 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %mul_24 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_11), kwargs = {})
#   %mul_25 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %unsqueeze_13), kwargs = {})
#   %add_38 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_25, %unsqueeze_15), kwargs = {})
#   %convert_element_type_5 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_38, torch.float16), kwargs = {})
#   %relu_1 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_5,), kwargs = {})
#   %convolution_2 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_1, %arg12_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_13 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_17), kwargs = {})
#   %mul_38 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %unsqueeze_19), kwargs = {})
#   %mul_39 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_38, %unsqueeze_21), kwargs = {})
#   %add_60 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %unsqueeze_23), kwargs = {})
#   %convert_element_type_8 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_60, torch.float16), kwargs = {})
#   %relu_2 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_8,), kwargs = {})
#   %convolution_3 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_2, %arg17_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_4 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_4', '''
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
    num_warps=8,
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_4', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.006496256},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_4(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = False
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 256
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 64
    IN_H = 56
    IN_W = 56
    OUT_C = 64
    OUT_H = 56
    OUT_W = 56

    # Strides:
    stride_xn = 200704
    stride_xc = 3136
    stride_xh = 56
    stride_xw = 1
    stride_wc_out = 576
    stride_wc_in = 9
    stride_wh = 3
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


    # Could be simplified, but slightly slower:
    # for i in range(KERNEL_H):
    #     for j in range(KERNEL_W):
    #         for k in range(0, GROUP_IN_C, BLOCK_K):
    BLOCK_K_COUNT = (GROUP_IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)



    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (56*idx_h) + (3136*idx_c) + (200704*idx_n)
    x5 = xindex % 3136
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = triton_helpers.maximum(tmp21, tmp20)
    tl.store(out_ptr1 + (x5 + (3136*idx_c) + (200704*idx_n)), tmp22, mask)


def get_args():
    arg_0 = rand_strided((8, 64, 56, 56), (200704, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((64, 64, 3, 3), (576, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 64, 56, 56), (200704, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_4.run(*args, grid=(98, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_4.benchmark_all_configs(*args, grid=(98, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.006496256
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta2 = {'KERNEL_H': 3, 'KERNEL_W': 3, 'STRIDE_H': 1, 'STRIDE_W': 1, 'PADDING_H': 1, 'PADDING_W': 1, 'GROUPS': 1, 'UNROLL': False, 'ALLOW_TF32': True, 'BLOCK_M': 256, 'BLOCK_N': 64, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/yu/cyunrfp7m4mnbfa5epqbe7pl7dltfrneb7ddmokuwb2hzsno4mbf.py
# Topologically Sorted Source Nodes: [out_4, out_5, out_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_4 => add_60, convert_element_type_8, mul_38, mul_39, sub_13
#   out_5 => relu_2
#   out_6 => convolution_3
# Graph fragment:
#   %sub_13 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_17), kwargs = {})
#   %mul_38 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %unsqueeze_19), kwargs = {})
#   %mul_39 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_38, %unsqueeze_21), kwargs = {})
#   %add_60 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %unsqueeze_23), kwargs = {})
#   %convert_element_type_8 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_60, torch.float16), kwargs = {})
#   %relu_2 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_8,), kwargs = {})
#   %convolution_3 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_2, %arg17_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_5 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_5', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_5', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.016089088},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_5(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 256
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 16
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 64
    IN_H = 56
    IN_W = 56
    OUT_C = 256
    OUT_H = 56
    OUT_W = 56

    # Strides:
    stride_xn = 200704
    stride_xc = 3136
    stride_xh = 56
    stride_xw = 1
    stride_wc_out = 64
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (56*idx_h) + (3136*idx_c) + (802816*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 64, 56, 56), (200704, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((256, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 256, 56, 56), (802816, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_5.run(*args, grid=(98, 4, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_5.benchmark_all_configs(*args, grid=(98, 4, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.016089088
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta3 = {'KERNEL_H': 1, 'KERNEL_W': 1, 'STRIDE_H': 1, 'STRIDE_W': 1, 'PADDING_H': 0, 'PADDING_W': 0, 'GROUPS': 1, 'UNROLL': True, 'ALLOW_TF32': True, 'BLOCK_M': 256, 'BLOCK_N': 64, 'BLOCK_K': 16}


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/jk/cjk7nyrccznfztsol4hkt26hdhqhwsqj4cqc3khkbmytm3clm3sf.py
# Topologically Sorted Source Nodes: [out_7, input_2, out_8, out_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_2 => add_94, convert_element_type_14, mul_62, mul_63, sub_21
#   out_7 => add_82, convert_element_type_11, mul_52, mul_53, sub_18
#   out_8 => add_110
#   out_9 => relu_3
# Graph fragment:
#   %sub_18 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %unsqueeze_25), kwargs = {})
#   %mul_52 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %unsqueeze_27), kwargs = {})
#   %mul_53 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_52, %unsqueeze_29), kwargs = {})
#   %add_82 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_31), kwargs = {})
#   %convert_element_type_11 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_82, torch.float16), kwargs = {})
#   %sub_21 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_33), kwargs = {})
#   %mul_62 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_35), kwargs = {})
#   %mul_63 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_62, %unsqueeze_37), kwargs = {})
#   %add_94 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_63, %unsqueeze_39), kwargs = {})
#   %convert_element_type_14 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_94, torch.float16), kwargs = {})
#   %add_110 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_11, %convert_element_type_14), kwargs = {})
#   %relu_3 : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_110,), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_6 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_6', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: '*fp16', 8: '*fp16', 9: '*fp16', 10: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_6', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 10, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.038539264},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x1 = (xindex // 3136) % 256
    tmp0 = tl.load(in_out_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp22 = tl.load(in_ptr4 + (x3), None).to(tl.float32)
    tmp24 = tl.load(in_ptr5 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp27 = tl.load(in_ptr6 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp34 = tl.load(in_ptr7 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp37 = tl.load(in_ptr8 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp23 = tmp22.to(tl.float32)
    tmp25 = tmp24.to(tl.float32)
    tmp26 = tmp23 - tmp25
    tmp28 = tmp27.to(tl.float32)
    tmp29 = tmp28 + tmp7
    tmp30 = libdevice.sqrt(tmp29)
    tmp31 = tmp10 / tmp30
    tmp32 = tmp31 * tmp12
    tmp33 = tmp26 * tmp32
    tmp35 = tmp34.to(tl.float32)
    tmp36 = tmp33 * tmp35
    tmp38 = tmp37.to(tl.float32)
    tmp39 = tmp36 + tmp38
    tmp40 = tmp39.to(tl.float32)
    tmp41 = tmp21 + tmp40
    tmp42 = tl.full([1], 0, tl.int32)
    tmp43 = triton_helpers.maximum(tmp42, tmp41)
    tl.store(in_out_ptr0 + (x3), tmp43, None)


def get_args():
    arg_0 = rand_strided((8, 256, 56, 56), (802816, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((8, 256, 56, 56), (802816, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_7 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_8 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_9 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, arg_8, arg_9,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_6.run(*args, 6422528, grid=grid(6422528), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_add_relu_6.benchmark_all_configs(*args, 6422528, grid=grid(6422528))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.038539264
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/zu/czut3gmmcj2pgtgzum3byk5pqkn4moigpld2g36xmjfq7wx5qbdm.py
# Topologically Sorted Source Nodes: [out_10, out_11, out_12, out_13], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   out_10 => convolution_5
#   out_11 => add_132, convert_element_type_17, mul_82, mul_83, sub_29
#   out_12 => relu_4
#   out_13 => convolution_6
# Graph fragment:
#   %convolution_5 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_3, %arg27_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_29 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %unsqueeze_41), kwargs = {})
#   %mul_82 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, %unsqueeze_43), kwargs = {})
#   %mul_83 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_82, %unsqueeze_45), kwargs = {})
#   %add_132 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_83, %unsqueeze_47), kwargs = {})
#   %convert_element_type_17 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_132, torch.float16), kwargs = {})
#   %relu_4 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_17,), kwargs = {})
#   %convolution_6 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_4, %arg32_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_7 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_7', '''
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
    num_warps=8,
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_7', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.016089088},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_7(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 256
    IN_H = 56
    IN_W = 56
    OUT_C = 64
    OUT_H = 56
    OUT_W = 56

    # Strides:
    stride_xn = 802816
    stride_xc = 3136
    stride_xh = 56
    stride_xw = 1
    stride_wc_out = 256
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (56*idx_h) + (3136*idx_c) + (200704*idx_n)
    x5 = xindex % 3136
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = triton_helpers.maximum(tmp21, tmp20)
    tl.store(out_ptr1 + (x5 + (3136*idx_c) + (200704*idx_n)), tmp22, mask)


def get_args():
    arg_0 = rand_strided((8, 256, 56, 56), (802816, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((64, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((64,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 64, 56, 56), (200704, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_7.run(*args, grid=(196, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_7.benchmark_all_configs(*args, grid=(196, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.016089088
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta4 = {'KERNEL_H': 1, 'KERNEL_W': 1, 'STRIDE_H': 1, 'STRIDE_W': 1, 'PADDING_H': 0, 'PADDING_W': 0, 'GROUPS': 1, 'UNROLL': True, 'ALLOW_TF32': True, 'BLOCK_M': 128, 'BLOCK_N': 64, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/7t/c7tonwjz7msemvybkvzghsuumxj7ejuizxt7g3kcxs3d52vwhj3e.py
# Topologically Sorted Source Nodes: [out_17, out_18, out_19], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   out_17 => add_176, convert_element_type_23, mul_110, mul_111, sub_39
#   out_18 => add_192
#   out_19 => relu_6
# Graph fragment:
#   %sub_39 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_57), kwargs = {})
#   %mul_110 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_39, %unsqueeze_59), kwargs = {})
#   %mul_111 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_110, %unsqueeze_61), kwargs = {})
#   %add_176 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_111, %unsqueeze_63), kwargs = {})
#   %convert_element_type_23 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_176, torch.float16), kwargs = {})
#   %add_192 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_23, %relu_3), kwargs = {})
#   %relu_6 : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_192,), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.038537216},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x1 = (xindex // 3136) % 256
    tmp0 = tl.load(in_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr4 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp22 = tl.load(in_out_ptr0 + (x3), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp23 = tmp21 + tmp22
    tmp24 = tl.full([1], 0, tl.int32)
    tmp25 = triton_helpers.maximum(tmp24, tmp23)
    tl.store(in_out_ptr0 + (x3), tmp25, None)


def get_args():
    arg_0 = rand_strided((8, 256, 56, 56), (802816, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((8, 256, 56, 56), (802816, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8.run(*args, 6422528, grid=grid(6422528), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8.benchmark_all_configs(*args, 6422528, grid=grid(6422528))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.038537216
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/5u/c5urdfgjiogmakttcvav46hrickeh5mhxlzrzzhcju4n7ecurvxo.py
# Topologically Sorted Source Nodes: [out_30], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   out_30 => convolution_11
# Graph fragment:
#   %convolution_11 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_9, %arg57_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused_convolution_9 = async_compile.triton('triton_tem_fused_convolution_9', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_convolution_9', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.01933312},
)
@triton.jit
def triton_tem_fused_convolution_9(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 256
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 16
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 256
    IN_H = 56
    IN_W = 56
    OUT_C = 128
    OUT_H = 56
    OUT_W = 56

    # Strides:
    stride_xn = 802816
    stride_xc = 3136
    stride_xh = 56
    stride_xw = 1
    stride_wc_out = 256
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (56*idx_h) + (3136*idx_c) + (401408*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 256, 56, 56), (802816, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((128, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 128, 56, 56), (401408, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_convolution_9.run(*args, grid=(98, 2, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_convolution_9.benchmark_all_configs(*args, grid=(98, 2, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.01933312
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/wy/cwytcmwwc2m2ciihlfwocpb6ydcekilvtv2hppajcbvifkhz24jw.py
# Topologically Sorted Source Nodes: [out_31, out_32, out_33], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_31 => add_296, convert_element_type_35, mul_178, mul_179, sub_65
#   out_32 => relu_10
#   out_33 => convolution_12
# Graph fragment:
#   %sub_65 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %mul_178 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_65, %unsqueeze_91), kwargs = {})
#   %mul_179 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_178, %unsqueeze_93), kwargs = {})
#   %add_296 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_179, %unsqueeze_95), kwargs = {})
#   %convert_element_type_35 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_296, torch.float16), kwargs = {})
#   %relu_10 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_35,), kwargs = {})
#   %convolution_12 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_10, %arg62_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_10 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_10', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_10', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.01284608},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x1 = (xindex // 3136) % 128
    tmp0 = tl.load(in_out_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tl.full([1], 0, tl.int32)
    tmp23 = triton_helpers.maximum(tmp22, tmp21)
    tl.store(in_out_ptr0 + (x3), tmp23, None)


def get_args():
    arg_0 = rand_strided((8, 128, 56, 56), (401408, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_10.run(*args, 3211264, grid=grid(3211264), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_10.benchmark_all_configs(*args, 3211264, grid=grid(3211264))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.01284608
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/6z/c6z7czgqdjleazbxei2zmagsg5y3fbfa7suj3wex4mgkacelwjya.py
# Topologically Sorted Source Nodes: [out_31, out_32, out_33], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_31 => add_296, convert_element_type_35, mul_178, mul_179, sub_65
#   out_32 => relu_10
#   out_33 => convolution_12
# Graph fragment:
#   %sub_65 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %mul_178 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_65, %unsqueeze_91), kwargs = {})
#   %mul_179 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_178, %unsqueeze_93), kwargs = {})
#   %add_296 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_179, %unsqueeze_95), kwargs = {})
#   %convert_element_type_35 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_296, torch.float16), kwargs = {})
#   %relu_10 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_35,), kwargs = {})
#   %convolution_12 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_10, %arg62_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_11 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_11', '''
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
    num_warps=8,
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_11', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008323072},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_11(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = False
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 256
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 128
    IN_H = 56
    IN_W = 56
    OUT_C = 128
    OUT_H = 28
    OUT_W = 28

    # Strides:
    stride_xn = 401408
    stride_xc = 3136
    stride_xh = 56
    stride_xw = 1
    stride_wc_out = 1152
    stride_wc_in = 9
    stride_wh = 3
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


    # Could be simplified, but slightly slower:
    # for i in range(KERNEL_H):
    #     for j in range(KERNEL_W):
    #         for k in range(0, GROUP_IN_C, BLOCK_K):
    BLOCK_K_COUNT = (GROUP_IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)



    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (28*idx_h) + (784*idx_c) + (100352*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 128, 56, 56), (401408, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((128, 128, 3, 3), (1152, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 128, 28, 28), (100352, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(*args, grid=(25, 2, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_11.benchmark_all_configs(*args, grid=(25, 2, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008323072
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta5 = {'KERNEL_H': 3, 'KERNEL_W': 3, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 1, 'PADDING_W': 1, 'GROUPS': 1, 'UNROLL': False, 'ALLOW_TF32': True, 'BLOCK_M': 256, 'BLOCK_N': 64, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/4h/c4hcbn54lvuz7fagbl34mpg4ombbsetc2d42mcbnnpte3nahnzoy.py
# Topologically Sorted Source Nodes: [out_34, out_35, out_36], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_34 => add_318, convert_element_type_38, mul_192, mul_193, sub_70
#   out_35 => relu_11
#   out_36 => convolution_13
# Graph fragment:
#   %sub_70 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_12, %unsqueeze_97), kwargs = {})
#   %mul_192 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_70, %unsqueeze_99), kwargs = {})
#   %mul_193 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_192, %unsqueeze_101), kwargs = {})
#   %add_318 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_193, %unsqueeze_103), kwargs = {})
#   %convert_element_type_38 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_318, torch.float16), kwargs = {})
#   %relu_11 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_38,), kwargs = {})
#   %convolution_13 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_11, %arg67_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_12 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_12', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_12', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.003212288},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x1 = (xindex // 784) % 128
    tmp0 = tl.load(in_out_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tl.full([1], 0, tl.int32)
    tmp23 = triton_helpers.maximum(tmp22, tmp21)
    tl.store(in_out_ptr0 + (x3), tmp23, None)


def get_args():
    arg_0 = rand_strided((8, 128, 28, 28), (100352, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_12.run(*args, 802816, grid=grid(802816), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_12.benchmark_all_configs(*args, 802816, grid=grid(802816))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.003212288
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/p7/cp7oy7ozliryx2lku7otys5wj5xfoszosh3r4tap3qi32msuojsw.py
# Topologically Sorted Source Nodes: [out_34, out_35, out_36], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_34 => add_318, convert_element_type_38, mul_192, mul_193, sub_70
#   out_35 => relu_11
#   out_36 => convolution_13
# Graph fragment:
#   %sub_70 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_12, %unsqueeze_97), kwargs = {})
#   %mul_192 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_70, %unsqueeze_99), kwargs = {})
#   %mul_193 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_192, %unsqueeze_101), kwargs = {})
#   %add_318 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_193, %unsqueeze_103), kwargs = {})
#   %convert_element_type_38 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_318, torch.float16), kwargs = {})
#   %relu_11 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_38,), kwargs = {})
#   %convolution_13 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_11, %arg67_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_13 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_13', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_13', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008159232},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_13(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 128
    IN_H = 28
    IN_W = 28
    OUT_C = 512
    OUT_H = 28
    OUT_W = 28

    # Strides:
    stride_xn = 100352
    stride_xc = 784
    stride_xh = 28
    stride_xw = 1
    stride_wc_out = 128
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (28*idx_h) + (784*idx_c) + (401408*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 128, 28, 28), (100352, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((512, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 512, 28, 28), (401408, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_13.run(*args, grid=(98, 8, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_13.benchmark_all_configs(*args, grid=(98, 8, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008159232
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/ni/cniy2bpwnychefdy536oll6c2j5ecns36rnjmaeyjom3vopwmaxi.py
# Topologically Sorted Source Nodes: [input_3], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_3 => convolution_14
# Graph fragment:
#   %convolution_14 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_9, %arg72_1, None, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused_convolution_14 = async_compile.triton('triton_tem_fused_convolution_14', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_convolution_14', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.019529728},
)
@triton.jit
def triton_tem_fused_convolution_14(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 256
    BLOCK_K : tl.constexpr = 16
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 256
    IN_H = 56
    IN_W = 56
    OUT_C = 512
    OUT_H = 28
    OUT_W = 28

    # Strides:
    stride_xn = 802816
    stride_xc = 3136
    stride_xh = 56
    stride_xw = 1
    stride_wc_out = 256
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (28*idx_h) + (784*idx_c) + (401408*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 256, 56, 56), (802816, 3136, 56, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((512, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 512, 28, 28), (401408, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_convolution_14.run(*args, grid=(98, 2, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_convolution_14.benchmark_all_configs(*args, grid=(98, 2, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.019529728
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta6 = {'KERNEL_H': 1, 'KERNEL_W': 1, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 0, 'PADDING_W': 0, 'GROUPS': 1, 'UNROLL': True, 'ALLOW_TF32': True, 'BLOCK_M': 64, 'BLOCK_N': 256, 'BLOCK_K': 16}


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/s7/cs7ec5iftsegjxfeeuqt7ypnztrd5bsr6puxrbnt3gxpj2iqbnbd.py
# Topologically Sorted Source Nodes: [out_37, input_4, out_38, out_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_4 => add_352, convert_element_type_44, mul_216, mul_217, sub_78
#   out_37 => add_340, convert_element_type_41, mul_206, mul_207, sub_75
#   out_38 => add_368
#   out_39 => relu_12
# Graph fragment:
#   %sub_75 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_13, %unsqueeze_105), kwargs = {})
#   %mul_206 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_75, %unsqueeze_107), kwargs = {})
#   %mul_207 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_206, %unsqueeze_109), kwargs = {})
#   %add_340 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_207, %unsqueeze_111), kwargs = {})
#   %convert_element_type_41 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_340, torch.float16), kwargs = {})
#   %sub_78 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %unsqueeze_113), kwargs = {})
#   %mul_216 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_78, %unsqueeze_115), kwargs = {})
#   %mul_217 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_216, %unsqueeze_117), kwargs = {})
#   %add_352 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_217, %unsqueeze_119), kwargs = {})
#   %convert_element_type_44 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_352, torch.float16), kwargs = {})
#   %add_368 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_41, %convert_element_type_44), kwargs = {})
#   %relu_12 : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_368,), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_15 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_15', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: '*fp16', 8: '*fp16', 9: '*fp16', 10: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_15', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 10, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.019275776},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x1 = (xindex // 784) % 512
    tmp0 = tl.load(in_out_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp22 = tl.load(in_ptr4 + (x3), None).to(tl.float32)
    tmp24 = tl.load(in_ptr5 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp27 = tl.load(in_ptr6 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp34 = tl.load(in_ptr7 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp37 = tl.load(in_ptr8 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp23 = tmp22.to(tl.float32)
    tmp25 = tmp24.to(tl.float32)
    tmp26 = tmp23 - tmp25
    tmp28 = tmp27.to(tl.float32)
    tmp29 = tmp28 + tmp7
    tmp30 = libdevice.sqrt(tmp29)
    tmp31 = tmp10 / tmp30
    tmp32 = tmp31 * tmp12
    tmp33 = tmp26 * tmp32
    tmp35 = tmp34.to(tl.float32)
    tmp36 = tmp33 * tmp35
    tmp38 = tmp37.to(tl.float32)
    tmp39 = tmp36 + tmp38
    tmp40 = tmp39.to(tl.float32)
    tmp41 = tmp21 + tmp40
    tmp42 = tl.full([1], 0, tl.int32)
    tmp43 = triton_helpers.maximum(tmp42, tmp41)
    tl.store(in_out_ptr0 + (x3), tmp43, None)


def get_args():
    arg_0 = rand_strided((8, 512, 28, 28), (401408, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((8, 512, 28, 28), (401408, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_7 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_8 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_9 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, arg_8, arg_9,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_15.run(*args, 3211264, grid=grid(3211264), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_add_relu_15.benchmark_all_configs(*args, 3211264, grid=grid(3211264))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.019275776
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/7r/c7rektdurkrwu63ztlxvgomu4744pmfjf4ybvmcio7eitf3h7eh5.py
# Topologically Sorted Source Nodes: [out_40, out_41, out_42, out_43], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   out_40 => convolution_15
#   out_41 => add_390, convert_element_type_47, mul_236, mul_237, sub_86
#   out_42 => relu_13
#   out_43 => convolution_16
# Graph fragment:
#   %convolution_15 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_12, %arg77_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_86 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_121), kwargs = {})
#   %mul_236 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_86, %unsqueeze_123), kwargs = {})
#   %mul_237 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_236, %unsqueeze_125), kwargs = {})
#   %add_390 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_237, %unsqueeze_127), kwargs = {})
#   %convert_element_type_47 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_390, torch.float16), kwargs = {})
#   %relu_13 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_47,), kwargs = {})
#   %convolution_16 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_13, %arg82_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_16 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_16', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_16', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.008159232},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_16(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 512
    IN_H = 28
    IN_W = 28
    OUT_C = 128
    OUT_H = 28
    OUT_W = 28

    # Strides:
    stride_xn = 401408
    stride_xc = 784
    stride_xh = 28
    stride_xw = 1
    stride_wc_out = 512
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (28*idx_h) + (784*idx_c) + (100352*idx_n)
    x5 = xindex % 784
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = triton_helpers.maximum(tmp21, tmp20)
    tl.store(out_ptr1 + (x5 + (784*idx_c) + (100352*idx_n)), tmp22, mask)


def get_args():
    arg_0 = rand_strided((8, 512, 28, 28), (401408, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((128, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 128, 28, 28), (100352, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(*args, grid=(98, 2, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_16.benchmark_all_configs(*args, grid=(98, 2, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.008159232
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/yh/cyhh3x7ycc7zqeglny7m7lhjdt5phqkbenpm7imc42s2mui5ehlw.py
# Topologically Sorted Source Nodes: [out_41, out_42, out_43, out_44, out_45, out_46], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_41 => add_390, convert_element_type_47, mul_236, mul_237, sub_86
#   out_42 => relu_13
#   out_43 => convolution_16
#   out_44 => add_412, convert_element_type_50, mul_250, mul_251, sub_91
#   out_45 => relu_14
#   out_46 => convolution_17
# Graph fragment:
#   %sub_86 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_121), kwargs = {})
#   %mul_236 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_86, %unsqueeze_123), kwargs = {})
#   %mul_237 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_236, %unsqueeze_125), kwargs = {})
#   %add_390 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_237, %unsqueeze_127), kwargs = {})
#   %convert_element_type_47 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_390, torch.float16), kwargs = {})
#   %relu_13 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_47,), kwargs = {})
#   %convolution_16 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_13, %arg82_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_91 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_129), kwargs = {})
#   %mul_250 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_91, %unsqueeze_131), kwargs = {})
#   %mul_251 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_250, %unsqueeze_133), kwargs = {})
#   %add_412 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_251, %unsqueeze_135), kwargs = {})
#   %convert_element_type_50 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_412, torch.float16), kwargs = {})
#   %relu_14 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_50,), kwargs = {})
#   %convolution_17 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_14, %arg87_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_17 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_17', '''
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
    num_warps=8,
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_17', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.003506176},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_17(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = False
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 256
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 128
    IN_H = 28
    IN_W = 28
    OUT_C = 128
    OUT_H = 28
    OUT_W = 28

    # Strides:
    stride_xn = 100352
    stride_xc = 784
    stride_xh = 28
    stride_xw = 1
    stride_wc_out = 1152
    stride_wc_in = 9
    stride_wh = 3
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


    # Could be simplified, but slightly slower:
    # for i in range(KERNEL_H):
    #     for j in range(KERNEL_W):
    #         for k in range(0, GROUP_IN_C, BLOCK_K):
    BLOCK_K_COUNT = (GROUP_IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)



    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (28*idx_h) + (784*idx_c) + (100352*idx_n)
    x5 = xindex % 784
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = triton_helpers.maximum(tmp21, tmp20)
    tl.store(out_ptr1 + (x5 + (784*idx_c) + (100352*idx_n)), tmp22, mask)


def get_args():
    arg_0 = rand_strided((8, 128, 28, 28), (100352, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((128, 128, 3, 3), (1152, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((128,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 128, 28, 28), (100352, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_17.run(*args, grid=(25, 2, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_17.benchmark_all_configs(*args, grid=(25, 2, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.003506176
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/ra/craugoovdy2mdt7qq2sxyn4jajhxv4gd6wkavb3shhv5g3ds2lly.py
# Topologically Sorted Source Nodes: [out_47, out_48, out_49], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   out_47 => add_434, convert_element_type_53, mul_264, mul_265, sub_96
#   out_48 => add_450
#   out_49 => relu_15
# Graph fragment:
#   %sub_96 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_17, %unsqueeze_137), kwargs = {})
#   %mul_264 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_96, %unsqueeze_139), kwargs = {})
#   %mul_265 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_264, %unsqueeze_141), kwargs = {})
#   %add_434 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_265, %unsqueeze_143), kwargs = {})
#   %convert_element_type_53 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_434, torch.float16), kwargs = {})
#   %add_450 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_53, %relu_12), kwargs = {})
#   %relu_15 : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_450,), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.01927168},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x1 = (xindex // 784) % 512
    tmp0 = tl.load(in_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr4 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp22 = tl.load(in_out_ptr0 + (x3), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp23 = tmp21 + tmp22
    tmp24 = tl.full([1], 0, tl.int32)
    tmp25 = triton_helpers.maximum(tmp24, tmp23)
    tl.store(in_out_ptr0 + (x3), tmp25, None)


def get_args():
    arg_0 = rand_strided((8, 512, 28, 28), (401408, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((8, 512, 28, 28), (401408, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18.run(*args, 3211264, grid=grid(3211264), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18.benchmark_all_configs(*args, 3211264, grid=grid(3211264))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.01927168
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/to/ctokkuqlsajs6wog5l6slwjsr4qgnlr55z3uuyqjhp5c3vlvwhts.py
# Topologically Sorted Source Nodes: [out_70, out_71, out_72, out_73], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   out_70 => convolution_24
#   out_71 => add_636, convert_element_type_74, mul_380, mul_381, sub_140
#   out_72 => relu_22
#   out_73 => convolution_25
# Graph fragment:
#   %convolution_24 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_21, %arg122_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_140 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_24, %unsqueeze_193), kwargs = {})
#   %mul_380 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_140, %unsqueeze_195), kwargs = {})
#   %mul_381 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_380, %unsqueeze_197), kwargs = {})
#   %add_636 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_381, %unsqueeze_199), kwargs = {})
#   %convert_element_type_74 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_636, torch.float16), kwargs = {})
#   %relu_22 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_74,), kwargs = {})
#   %convolution_25 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_22, %arg127_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_19 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_19', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_19', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.009895936},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_19(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 512
    IN_H = 28
    IN_W = 28
    OUT_C = 256
    OUT_H = 28
    OUT_W = 28

    # Strides:
    stride_xn = 401408
    stride_xc = 784
    stride_xh = 28
    stride_xw = 1
    stride_wc_out = 512
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (28*idx_h) + (784*idx_c) + (200704*idx_n)
    x5 = xindex % 784
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = triton_helpers.maximum(tmp21, tmp20)
    tl.store(out_ptr1 + (x5 + (784*idx_c) + (200704*idx_n)), tmp22, mask)


def get_args():
    arg_0 = rand_strided((8, 512, 28, 28), (401408, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((256, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 256, 28, 28), (200704, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_19.run(*args, grid=(98, 4, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_19.benchmark_all_configs(*args, grid=(98, 4, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.009895936
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/bb/cbbnsxefjaxjnbstixzq27lhch5n27sdwpxmapqgcrcwxatft4yu.py
# Topologically Sorted Source Nodes: [out_71, out_72, out_73, out_74, out_75, out_76], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_71 => add_636, convert_element_type_74, mul_380, mul_381, sub_140
#   out_72 => relu_22
#   out_73 => convolution_25
#   out_74 => add_658, convert_element_type_77, mul_394, mul_395, sub_145
#   out_75 => relu_23
#   out_76 => convolution_26
# Graph fragment:
#   %sub_140 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_24, %unsqueeze_193), kwargs = {})
#   %mul_380 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_140, %unsqueeze_195), kwargs = {})
#   %mul_381 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_380, %unsqueeze_197), kwargs = {})
#   %add_636 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_381, %unsqueeze_199), kwargs = {})
#   %convert_element_type_74 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_636, torch.float16), kwargs = {})
#   %relu_22 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_74,), kwargs = {})
#   %convolution_25 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_22, %arg127_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_145 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %mul_394 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_145, %unsqueeze_203), kwargs = {})
#   %mul_395 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_394, %unsqueeze_205), kwargs = {})
#   %add_658 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_395, %unsqueeze_207), kwargs = {})
#   %convert_element_type_77 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_658, torch.float16), kwargs = {})
#   %relu_23 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_77,), kwargs = {})
#   %convolution_26 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_23, %arg132_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_20 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_20', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_20', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.005193728},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_20(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = False
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 256
    IN_H = 28
    IN_W = 28
    OUT_C = 256
    OUT_H = 14
    OUT_W = 14

    # Strides:
    stride_xn = 200704
    stride_xc = 784
    stride_xh = 28
    stride_xw = 1
    stride_wc_out = 2304
    stride_wc_in = 9
    stride_wh = 3
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


    # Could be simplified, but slightly slower:
    # for i in range(KERNEL_H):
    #     for j in range(KERNEL_W):
    #         for k in range(0, GROUP_IN_C, BLOCK_K):
    BLOCK_K_COUNT = (GROUP_IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)



    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (14*idx_h) + (196*idx_c) + (50176*idx_n)
    x5 = xindex % 196
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = triton_helpers.maximum(tmp21, tmp20)
    tl.store(out_ptr1 + (x5 + (196*idx_c) + (50176*idx_n)), tmp22, mask)


def get_args():
    arg_0 = rand_strided((8, 256, 28, 28), (200704, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((256, 256, 3, 3), (2304, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 256, 14, 14), (50176, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_20.run(*args, grid=(25, 4, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_20.benchmark_all_configs(*args, grid=(25, 4, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.005193728
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta7 = {'KERNEL_H': 3, 'KERNEL_W': 3, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 1, 'PADDING_W': 1, 'GROUPS': 1, 'UNROLL': False, 'ALLOW_TF32': True, 'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/lg/clge2mbc7p6ivjtkv7xd4vscet2wu5l3bzujnewpcpf57znscpkp.py
# Topologically Sorted Source Nodes: [out_74, out_75, out_76], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_74 => add_658, convert_element_type_77, mul_394, mul_395, sub_145
#   out_75 => relu_23
#   out_76 => convolution_26
# Graph fragment:
#   %sub_145 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %mul_394 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_145, %unsqueeze_203), kwargs = {})
#   %mul_395 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_394, %unsqueeze_205), kwargs = {})
#   %add_658 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_395, %unsqueeze_207), kwargs = {})
#   %convert_element_type_77 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_658, torch.float16), kwargs = {})
#   %relu_23 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_77,), kwargs = {})
#   %convolution_26 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_23, %arg132_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.004538368},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 256
    IN_H = 14
    IN_W = 14
    OUT_C = 1024
    OUT_H = 14
    OUT_W = 14

    # Strides:
    stride_xn = 50176
    stride_xc = 196
    stride_xh = 14
    stride_xw = 1
    stride_wc_out = 256
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (14*idx_h) + (196*idx_c) + (200704*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 256, 14, 14), (50176, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((1024, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 1024, 14, 14), (200704, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(*args, grid=(25, 16, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21.benchmark_all_configs(*args, grid=(25, 16, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.004538368
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/f4/cf4srftp5ts4k7eyaf4w3roizmg37vh53yjsmaf7irm2qepmxzrt.py
# Topologically Sorted Source Nodes: [input_5], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_5 => convolution_27
# Graph fragment:
#   %convolution_27 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_21, %arg137_1, None, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused_convolution_22 = async_compile.triton('triton_tem_fused_convolution_22', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_convolution_22', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.010682368},
)
@triton.jit
def triton_tem_fused_convolution_22(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 512
    IN_H = 28
    IN_W = 28
    OUT_C = 1024
    OUT_H = 14
    OUT_W = 14

    # Strides:
    stride_xn = 401408
    stride_xc = 784
    stride_xh = 28
    stride_xw = 1
    stride_wc_out = 512
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (14*idx_h) + (196*idx_c) + (200704*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 512, 28, 28), (401408, 784, 28, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((1024, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 1024, 14, 14), (200704, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_convolution_22.run(*args, grid=(25, 16, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_convolution_22.benchmark_all_configs(*args, grid=(25, 16, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.010682368
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta8 = {'KERNEL_H': 1, 'KERNEL_W': 1, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 0, 'PADDING_W': 0, 'GROUPS': 1, 'UNROLL': True, 'ALLOW_TF32': True, 'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/ya/cyak63ek3xjqgnm5lfoztarhpwsgdsxfwk3tirswjz2w5fsldn73.py
# Topologically Sorted Source Nodes: [out_77, input_6, out_78, out_79], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_6 => add_692, convert_element_type_83, mul_418, mul_419, sub_153
#   out_77 => add_680, convert_element_type_80, mul_408, mul_409, sub_150
#   out_78 => add_708
#   out_79 => relu_24
# Graph fragment:
#   %sub_150 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_26, %unsqueeze_209), kwargs = {})
#   %mul_408 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_150, %unsqueeze_211), kwargs = {})
#   %mul_409 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_408, %unsqueeze_213), kwargs = {})
#   %add_680 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_409, %unsqueeze_215), kwargs = {})
#   %convert_element_type_80 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_680, torch.float16), kwargs = {})
#   %sub_153 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_27, %unsqueeze_217), kwargs = {})
#   %mul_418 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_153, %unsqueeze_219), kwargs = {})
#   %mul_419 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_418, %unsqueeze_221), kwargs = {})
#   %add_692 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_419, %unsqueeze_223), kwargs = {})
#   %convert_element_type_83 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_692, torch.float16), kwargs = {})
#   %add_708 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_80, %convert_element_type_83), kwargs = {})
#   %relu_24 : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_708,), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: '*fp16', 8: '*fp16', 9: '*fp16', 10: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 10, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.009650176},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x1 = (xindex // 196) % 1024
    tmp0 = tl.load(in_out_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp22 = tl.load(in_ptr4 + (x3), None).to(tl.float32)
    tmp24 = tl.load(in_ptr5 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp27 = tl.load(in_ptr6 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp34 = tl.load(in_ptr7 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp37 = tl.load(in_ptr8 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp23 = tmp22.to(tl.float32)
    tmp25 = tmp24.to(tl.float32)
    tmp26 = tmp23 - tmp25
    tmp28 = tmp27.to(tl.float32)
    tmp29 = tmp28 + tmp7
    tmp30 = libdevice.sqrt(tmp29)
    tmp31 = tmp10 / tmp30
    tmp32 = tmp31 * tmp12
    tmp33 = tmp26 * tmp32
    tmp35 = tmp34.to(tl.float32)
    tmp36 = tmp33 * tmp35
    tmp38 = tmp37.to(tl.float32)
    tmp39 = tmp36 + tmp38
    tmp40 = tmp39.to(tl.float32)
    tmp41 = tmp21 + tmp40
    tmp42 = tl.full([1], 0, tl.int32)
    tmp43 = triton_helpers.maximum(tmp42, tmp41)
    tl.store(in_out_ptr0 + (x3), tmp43, None)


def get_args():
    arg_0 = rand_strided((8, 1024, 14, 14), (200704, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((8, 1024, 14, 14), (200704, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    arg_7 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    arg_8 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    arg_9 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, arg_8, arg_9,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23.run(*args, 1605632, grid=grid(1605632), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23.benchmark_all_configs(*args, 1605632, grid=grid(1605632))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.009650176
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/fh/cfhjizu5ksumw4xucn5h3gsa4oz3ezisfvheo3ix5muggluvvuna.py
# Topologically Sorted Source Nodes: [out_80, out_81, out_82, out_83], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   out_80 => convolution_28
#   out_81 => add_730, convert_element_type_86, mul_438, mul_439, sub_161
#   out_82 => relu_25
#   out_83 => convolution_29
# Graph fragment:
#   %convolution_28 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_24, %arg142_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_161 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_28, %unsqueeze_225), kwargs = {})
#   %mul_438 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_161, %unsqueeze_227), kwargs = {})
#   %mul_439 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_438, %unsqueeze_229), kwargs = {})
#   %add_730 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_439, %unsqueeze_231), kwargs = {})
#   %convert_element_type_86 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_730, torch.float16), kwargs = {})
#   %relu_25 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_86,), kwargs = {})
#   %convolution_29 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_25, %arg147_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.004538368},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 1024
    IN_H = 14
    IN_W = 14
    OUT_C = 256
    OUT_H = 14
    OUT_W = 14

    # Strides:
    stride_xn = 200704
    stride_xc = 196
    stride_xh = 14
    stride_xw = 1
    stride_wc_out = 1024
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (14*idx_h) + (196*idx_c) + (50176*idx_n)
    x5 = xindex % 196
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = triton_helpers.maximum(tmp21, tmp20)
    tl.store(out_ptr1 + (x5 + (196*idx_c) + (50176*idx_n)), tmp22, mask)


def get_args():
    arg_0 = rand_strided((8, 1024, 14, 14), (200704, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((256, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 256, 14, 14), (50176, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24.run(*args, grid=(25, 4, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24.benchmark_all_configs(*args, grid=(25, 4, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.004538368
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/me/cmesddlqajrtrwtoikaxzoqklznmx2eafq4ib6aqyttuw5rdqy6r.py
# Topologically Sorted Source Nodes: [out_81, out_82, out_83], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_81 => add_730, convert_element_type_86, mul_438, mul_439, sub_161
#   out_82 => relu_25
#   out_83 => convolution_29
# Graph fragment:
#   %sub_161 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_28, %unsqueeze_225), kwargs = {})
#   %mul_438 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_161, %unsqueeze_227), kwargs = {})
#   %mul_439 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_438, %unsqueeze_229), kwargs = {})
#   %add_730 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_439, %unsqueeze_231), kwargs = {})
#   %convert_element_type_86 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_730, torch.float16), kwargs = {})
#   %relu_25 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_86,), kwargs = {})
#   %convolution_29 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_25, %arg147_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00278528},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = False
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 256
    IN_H = 14
    IN_W = 14
    OUT_C = 256
    OUT_H = 14
    OUT_W = 14

    # Strides:
    stride_xn = 50176
    stride_xc = 196
    stride_xh = 14
    stride_xw = 1
    stride_wc_out = 2304
    stride_wc_in = 9
    stride_wh = 3
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


    # Could be simplified, but slightly slower:
    # for i in range(KERNEL_H):
    #     for j in range(KERNEL_W):
    #         for k in range(0, GROUP_IN_C, BLOCK_K):
    BLOCK_K_COUNT = (GROUP_IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)



    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (14*idx_h) + (196*idx_c) + (50176*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 256, 14, 14), (50176, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((256, 256, 3, 3), (2304, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 256, 14, 14), (50176, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(*args, grid=(25, 4, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25.benchmark_all_configs(*args, grid=(25, 4, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00278528
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta9 = {'KERNEL_H': 3, 'KERNEL_W': 3, 'STRIDE_H': 1, 'STRIDE_W': 1, 'PADDING_H': 1, 'PADDING_W': 1, 'GROUPS': 1, 'UNROLL': False, 'ALLOW_TF32': True, 'BLOCK_M': 64, 'BLOCK_N': 64, 'BLOCK_K': 32}


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/kh/ckhh5dw5si4x4qhzwxsy3z5d5anlhlvevn2grxlrro5v4ijxwfbv.py
# Topologically Sorted Source Nodes: [out_84, out_85, out_86], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_84 => add_752, convert_element_type_89, mul_452, mul_453, sub_166
#   out_85 => relu_26
#   out_86 => convolution_30
# Graph fragment:
#   %sub_166 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_29, %unsqueeze_233), kwargs = {})
#   %mul_452 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_166, %unsqueeze_235), kwargs = {})
#   %mul_453 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_452, %unsqueeze_237), kwargs = {})
#   %add_752 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_453, %unsqueeze_239), kwargs = {})
#   %convert_element_type_89 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_752, torch.float16), kwargs = {})
#   %relu_26 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_89,), kwargs = {})
#   %convolution_30 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_26, %arg152_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.00160768},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x1 = (xindex // 196) % 256
    tmp0 = tl.load(in_out_ptr0 + (x3), xmask).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tl.full([1], 0, tl.int32)
    tmp23 = triton_helpers.maximum(tmp22, tmp21)
    tl.store(in_out_ptr0 + (x3), tmp23, xmask)


def get_args():
    arg_0 = rand_strided((8, 256, 14, 14), (50176, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((256,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26.run(*args, 401408, grid=grid(401408), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26.benchmark_all_configs(*args, 401408, grid=grid(401408))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.00160768
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/lk/clksw6vvcvon657gcwmi3fhl3whxhzahtyk23p655wfq2hkgzntt.py
# Topologically Sorted Source Nodes: [out_87, out_88, out_89], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   out_87 => add_774, convert_element_type_92, mul_466, mul_467, sub_171
#   out_88 => add_790
#   out_89 => relu_27
# Graph fragment:
#   %sub_171 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_30, %unsqueeze_241), kwargs = {})
#   %mul_466 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_171, %unsqueeze_243), kwargs = {})
#   %mul_467 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_466, %unsqueeze_245), kwargs = {})
#   %add_774 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_467, %unsqueeze_247), kwargs = {})
#   %convert_element_type_92 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_774, torch.float16), kwargs = {})
#   %add_790 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_92, %relu_24), kwargs = {})
#   %relu_27 : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_790,), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.009641984},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x1 = (xindex // 196) % 1024
    tmp0 = tl.load(in_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr4 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp22 = tl.load(in_out_ptr0 + (x3), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp23 = tmp21 + tmp22
    tmp24 = tl.full([1], 0, tl.int32)
    tmp25 = triton_helpers.maximum(tmp24, tmp23)
    tl.store(in_out_ptr0 + (x3), tmp25, None)


def get_args():
    arg_0 = rand_strided((8, 1024, 14, 14), (200704, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((8, 1024, 14, 14), (200704, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((1024,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27.run(*args, 1605632, grid=grid(1605632), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27.benchmark_all_configs(*args, 1605632, grid=grid(1605632))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.009641984
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/co/ccobixdyecfchln6unr7zjop7yrgb5ndpyqhtdbn7m3lxszbxbui.py
# Topologically Sorted Source Nodes: [out_130, out_131, out_132, out_133], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   out_130 => convolution_43
#   out_131 => add_1140, convert_element_type_131, mul_678, mul_679, sub_251
#   out_132 => relu_40
#   out_133 => convolution_44
# Graph fragment:
#   %convolution_43 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_39, %arg217_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_251 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_43, %unsqueeze_345), kwargs = {})
#   %mul_678 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_251, %unsqueeze_347), kwargs = {})
#   %mul_679 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_678, %unsqueeze_349), kwargs = {})
#   %add_1140 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_679, %unsqueeze_351), kwargs = {})
#   %convert_element_type_131 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1140, torch.float16), kwargs = {})
#   %relu_40 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_131,), kwargs = {})
#   %convolution_44 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_40, %arg222_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_28 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_28', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_28', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.005865472},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_28(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 1024
    IN_H = 14
    IN_W = 14
    OUT_C = 512
    OUT_H = 14
    OUT_W = 14

    # Strides:
    stride_xn = 200704
    stride_xc = 196
    stride_xh = 14
    stride_xw = 1
    stride_wc_out = 1024
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (14*idx_h) + (196*idx_c) + (100352*idx_n)
    x5 = xindex % 196
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = triton_helpers.maximum(tmp21, tmp20)
    tl.store(out_ptr1 + (x5 + (196*idx_c) + (100352*idx_n)), tmp22, mask)


def get_args():
    arg_0 = rand_strided((8, 1024, 14, 14), (200704, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((512, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 512, 14, 14), (100352, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_28.run(*args, grid=(25, 8, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_28.benchmark_all_configs(*args, grid=(25, 8, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.005865472
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/pc/cpcm2p56s4ud23xqgoyccbckexvrxlazjtnpuirlz5f22smicj65.py
# Topologically Sorted Source Nodes: [out_131, out_132, out_133, out_134, out_135, out_136], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_131 => add_1140, convert_element_type_131, mul_678, mul_679, sub_251
#   out_132 => relu_40
#   out_133 => convolution_44
#   out_134 => add_1162, convert_element_type_134, mul_692, mul_693, sub_256
#   out_135 => relu_41
#   out_136 => convolution_45
# Graph fragment:
#   %sub_251 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_43, %unsqueeze_345), kwargs = {})
#   %mul_678 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_251, %unsqueeze_347), kwargs = {})
#   %mul_679 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_678, %unsqueeze_349), kwargs = {})
#   %add_1140 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_679, %unsqueeze_351), kwargs = {})
#   %convert_element_type_131 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1140, torch.float16), kwargs = {})
#   %relu_40 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_131,), kwargs = {})
#   %convolution_44 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_40, %arg222_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_256 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_44, %unsqueeze_353), kwargs = {})
#   %mul_692 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_256, %unsqueeze_355), kwargs = {})
#   %mul_693 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_692, %unsqueeze_357), kwargs = {})
#   %add_1162 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_693, %unsqueeze_359), kwargs = {})
#   %convert_element_type_134 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1162, torch.float16), kwargs = {})
#   %relu_41 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_134,), kwargs = {})
#   %convolution_45 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_41, %arg227_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_29 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_29', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_29', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.006725632},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_29(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = False
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 512
    IN_H = 14
    IN_W = 14
    OUT_C = 512
    OUT_H = 7
    OUT_W = 7

    # Strides:
    stride_xn = 100352
    stride_xc = 196
    stride_xh = 14
    stride_xw = 1
    stride_wc_out = 4608
    stride_wc_in = 9
    stride_wh = 3
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


    # Could be simplified, but slightly slower:
    # for i in range(KERNEL_H):
    #     for j in range(KERNEL_W):
    #         for k in range(0, GROUP_IN_C, BLOCK_K):
    BLOCK_K_COUNT = (GROUP_IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)



    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (7*idx_h) + (49*idx_c) + (25088*idx_n)
    x5 = xindex % 49
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tl.full([1], 0, tl.int32)
    tmp22 = triton_helpers.maximum(tmp21, tmp20)
    tl.store(out_ptr1 + (x5 + (49*idx_c) + (25088*idx_n)), tmp22, mask)


def get_args():
    arg_0 = rand_strided((8, 512, 14, 14), (100352, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((512, 512, 3, 3), (4608, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 512, 7, 7), (25088, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_29.run(*args, grid=(7, 8, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_29.benchmark_all_configs(*args, grid=(7, 8, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.006725632
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/ds/cdskomxqdpgenm35fyaoltm6hc4gjm4adkpy3hrfdhdaxu4dv737.py
# Topologically Sorted Source Nodes: [out_134, out_135, out_136], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_134 => add_1162, convert_element_type_134, mul_692, mul_693, sub_256
#   out_135 => relu_41
#   out_136 => convolution_45
# Graph fragment:
#   %sub_256 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_44, %unsqueeze_353), kwargs = {})
#   %mul_692 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_256, %unsqueeze_355), kwargs = {})
#   %mul_693 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_692, %unsqueeze_357), kwargs = {})
#   %add_1162 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_693, %unsqueeze_359), kwargs = {})
#   %convert_element_type_134 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1162, torch.float16), kwargs = {})
#   %relu_41 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_134,), kwargs = {})
#   %convolution_45 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_41, %arg227_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_30 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_30', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_30', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.004104192},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_30(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 512
    IN_H = 7
    IN_W = 7
    OUT_C = 2048
    OUT_H = 7
    OUT_W = 7

    # Strides:
    stride_xn = 25088
    stride_xc = 49
    stride_xh = 7
    stride_xw = 1
    stride_wc_out = 512
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (7*idx_h) + (49*idx_c) + (100352*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 512, 7, 7), (25088, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((2048, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 2048, 7, 7), (100352, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_30.run(*args, grid=(7, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_30.benchmark_all_configs(*args, grid=(7, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.004104192
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/qt/cqtdcpifw2573lv5mzgni5nd4fxy2vsubucs22ade3brc3mbjbsa.py
# Topologically Sorted Source Nodes: [input_7], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_7 => convolution_46
# Graph fragment:
#   %convolution_46 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_39, %arg232_1, None, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused_convolution_31 = async_compile.triton('triton_tem_fused_convolution_31', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_convolution_31', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.0090112},
)
@triton.jit
def triton_tem_fused_convolution_31(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 1024
    IN_H = 14
    IN_W = 14
    OUT_C = 2048
    OUT_H = 7
    OUT_W = 7

    # Strides:
    stride_xn = 200704
    stride_xc = 196
    stride_xh = 14
    stride_xw = 1
    stride_wc_out = 1024
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (7*idx_h) + (49*idx_c) + (100352*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 1024, 14, 14), (200704, 196, 14, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((2048, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 2048, 7, 7), (100352, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_convolution_31.run(*args, grid=(7, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_convolution_31.benchmark_all_configs(*args, grid=(7, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.0090112
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/oo/cooqraab6uhnzcwy7y2hx6e3xlkqdkfm3nw2cala2du5eyogalud.py
# Topologically Sorted Source Nodes: [out_137, input_8, out_138, out_139], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_8 => add_1196, convert_element_type_140, mul_716, mul_717, sub_264
#   out_137 => add_1184, convert_element_type_137, mul_706, mul_707, sub_261
#   out_138 => add_1212
#   out_139 => relu_42
# Graph fragment:
#   %sub_261 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_45, %unsqueeze_361), kwargs = {})
#   %mul_706 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_261, %unsqueeze_363), kwargs = {})
#   %mul_707 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_706, %unsqueeze_365), kwargs = {})
#   %add_1184 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_707, %unsqueeze_367), kwargs = {})
#   %convert_element_type_137 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1184, torch.float16), kwargs = {})
#   %sub_264 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_46, %unsqueeze_369), kwargs = {})
#   %mul_716 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_264, %unsqueeze_371), kwargs = {})
#   %mul_717 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_716, %unsqueeze_373), kwargs = {})
#   %add_1196 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_717, %unsqueeze_375), kwargs = {})
#   %convert_element_type_140 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1196, torch.float16), kwargs = {})
#   %add_1212 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_137, %convert_element_type_140), kwargs = {})
#   %relu_42 : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_1212,), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: '*fp16', 8: '*fp16', 9: '*fp16', 10: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 10, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.004849664},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)
    x3 = xindex
    x1 = (xindex // 49) % 2048
    tmp0 = tl.load(in_out_ptr0 + (x3), None).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr3 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp22 = tl.load(in_ptr4 + (x3), None).to(tl.float32)
    tmp24 = tl.load(in_ptr5 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp27 = tl.load(in_ptr6 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp34 = tl.load(in_ptr7 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp37 = tl.load(in_ptr8 + (x1), None, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp23 = tmp22.to(tl.float32)
    tmp25 = tmp24.to(tl.float32)
    tmp26 = tmp23 - tmp25
    tmp28 = tmp27.to(tl.float32)
    tmp29 = tmp28 + tmp7
    tmp30 = libdevice.sqrt(tmp29)
    tmp31 = tmp10 / tmp30
    tmp32 = tmp31 * tmp12
    tmp33 = tmp26 * tmp32
    tmp35 = tmp34.to(tl.float32)
    tmp36 = tmp33 * tmp35
    tmp38 = tmp37.to(tl.float32)
    tmp39 = tmp36 + tmp38
    tmp40 = tmp39.to(tl.float32)
    tmp41 = tmp21 + tmp40
    tmp42 = tl.full([1], 0, tl.int32)
    tmp43 = triton_helpers.maximum(tmp42, tmp41)
    tl.store(in_out_ptr0 + (x3), tmp43, None)


def get_args():
    arg_0 = rand_strided((8, 2048, 7, 7), (100352, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((8, 2048, 7, 7), (100352, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_7 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_8 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_9 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, arg_8, arg_9,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32.run(*args, 802816, grid=grid(802816), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32.benchmark_all_configs(*args, 802816, grid=grid(802816))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.004849664
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/hu/chu7lh5touo3avwgd3i4hxabxpcxbj6ndd2crt3ezaxkdctlxexy.py
# Topologically Sorted Source Nodes: [out_140], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   out_140 => convolution_47
# Graph fragment:
#   %convolution_47 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_42, %arg237_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused_convolution_33 = async_compile.triton('triton_tem_fused_convolution_33', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_convolution_33', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.004104192},
)
@triton.jit
def triton_tem_fused_convolution_33(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 2048
    IN_H = 7
    IN_W = 7
    OUT_C = 512
    OUT_H = 7
    OUT_W = 7

    # Strides:
    stride_xn = 100352
    stride_xc = 49
    stride_xh = 7
    stride_xw = 1
    stride_wc_out = 2048
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (7*idx_h) + (49*idx_c) + (25088*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 2048, 7, 7), (100352, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((512, 2048, 1, 1), (2048, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 512, 7, 7), (25088, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_convolution_33.run(*args, grid=(7, 8, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_convolution_33.benchmark_all_configs(*args, grid=(7, 8, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.004104192
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/et/cetdiik3bw3s3ozrasqevntx7i3nqv7btjwuqtx32jj3hb5ilx3y.py
# Topologically Sorted Source Nodes: [out_141, out_142, out_143], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_141 => add_1234, convert_element_type_143, mul_736, mul_737, sub_272
#   out_142 => relu_43
#   out_143 => convolution_48
# Graph fragment:
#   %sub_272 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_47, %unsqueeze_377), kwargs = {})
#   %mul_736 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_272, %unsqueeze_379), kwargs = {})
#   %mul_737 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_736, %unsqueeze_381), kwargs = {})
#   %add_1234 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_737, %unsqueeze_383), kwargs = {})
#   %convert_element_type_143 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1234, torch.float16), kwargs = {})
#   %relu_43 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_143,), kwargs = {})
#   %convolution_48 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_43, %arg242_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34', 'mutated_arg_names': ['in_out_ptr0'], 'no_x_dim': False, 'num_load': 5, 'num_reduction': 0, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.000806912},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x1 = (xindex // 49) % 512
    tmp0 = tl.load(in_out_ptr0 + (x3), xmask).to(tl.float32)
    tmp2 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last').to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tl.full([1], 0, tl.int32)
    tmp23 = triton_helpers.maximum(tmp22, tmp21)
    tl.store(in_out_ptr0 + (x3), tmp23, xmask)


def get_args():
    arg_0 = rand_strided((8, 512, 7, 7), (25088, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((512,), (1,), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34.run(*args, 200704, grid=grid(200704), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34.benchmark_all_configs(*args, 200704, grid=grid(200704))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.000806912
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/sw/cswabr3fvppclhc2fwpbqbbllwu3sv6ezjywa4lw7uqmtgwjsscx.py
# Topologically Sorted Source Nodes: [out_141, out_142, out_143], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   out_141 => add_1234, convert_element_type_143, mul_736, mul_737, sub_272
#   out_142 => relu_43
#   out_143 => convolution_48
# Graph fragment:
#   %sub_272 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_47, %unsqueeze_377), kwargs = {})
#   %mul_736 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_272, %unsqueeze_379), kwargs = {})
#   %mul_737 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_736, %unsqueeze_381), kwargs = {})
#   %add_1234 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_737, %unsqueeze_383), kwargs = {})
#   %convert_element_type_143 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1234, torch.float16), kwargs = {})
#   %relu_43 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_143,), kwargs = {})
#   %convolution_48 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_43, %arg242_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_35 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_35', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_35', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.005521408},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_35(arg_X, arg_W, out_ptr0, ks0):
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = False
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 512
    IN_H = 7
    IN_W = 7
    OUT_C = 512
    OUT_H = 7
    OUT_W = 7

    # Strides:
    stride_xn = 25088
    stride_xc = 49
    stride_xh = 7
    stride_xw = 1
    stride_wc_out = 4608
    stride_wc_in = 9
    stride_wh = 3
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


    # Could be simplified, but slightly slower:
    # for i in range(KERNEL_H):
    #     for j in range(KERNEL_W):
    #         for k in range(0, GROUP_IN_C, BLOCK_K):
    BLOCK_K_COUNT = (GROUP_IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)



    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (7*idx_h) + (49*idx_c) + (25088*idx_n)
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), acc, mask)


def get_args():
    arg_0 = rand_strided((8, 512, 7, 7), (25088, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((512, 512, 3, 3), (4608, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((8, 512, 7, 7), (25088, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = 8
    return arg_0, arg_1, arg_2, arg_3,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_35.run(*args, grid=(7, 8, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_35.benchmark_all_configs(*args, grid=(7, 8, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.005521408
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/i3/ci32lrqg4pbkirpstyiz4xc3g74mk52qr3ff5ocmaxsnyuvgmgmd.py
# Topologically Sorted Source Nodes: [out_144, out_145, out_146, out_147, out_148, out_149], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution, aten.add]
# Source node to ATen node mapping:
#   out_144 => add_1256, convert_element_type_146, mul_750, mul_751, sub_277
#   out_145 => relu_44
#   out_146 => convolution_49
#   out_147 => add_1278, convert_element_type_149, mul_764, mul_765, sub_282
#   out_148 => add_1294
#   out_149 => relu_45
# Graph fragment:
#   %sub_277 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_48, %unsqueeze_385), kwargs = {})
#   %mul_750 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_277, %unsqueeze_387), kwargs = {})
#   %mul_751 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_750, %unsqueeze_389), kwargs = {})
#   %add_1256 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_751, %unsqueeze_391), kwargs = {})
#   %convert_element_type_146 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1256, torch.float16), kwargs = {})
#   %relu_44 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convert_element_type_146,), kwargs = {})
#   %convolution_49 : [num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_44, %arg247_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_282 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_49, %unsqueeze_393), kwargs = {})
#   %mul_764 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_282, %unsqueeze_395), kwargs = {})
#   %mul_765 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_764, %unsqueeze_397), kwargs = {})
#   %add_1278 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_765, %unsqueeze_399), kwargs = {})
#   %convert_element_type_149 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1278, torch.float16), kwargs = {})
#   %add_1294 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_149, %relu_42), kwargs = {})
#   %relu_45 : [num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_1294,), kwargs = {})
triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_36 = async_compile.triton('triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_36', '''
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
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: '*fp16', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_36', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.004104192},
)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_36(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr1, ks0):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    GROUPS : tl.constexpr = 1
    UNROLL : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    BLOCK_M : tl.constexpr = 64
    BLOCK_N : tl.constexpr = 64
    BLOCK_K : tl.constexpr = 32
    X = arg_X
    W = arg_W

    # Tensor dimensions
    BATCH = ks0
    IN_C = 512
    IN_H = 7
    IN_W = 7
    OUT_C = 2048
    OUT_H = 7
    OUT_W = 7

    # Strides:
    stride_xn = 25088
    stride_xc = 49
    stride_xh = 7
    stride_xw = 1
    stride_wc_out = 512
    stride_wc_in = 1
    stride_wh = 1
    stride_ww = 1

    nhw = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    idx_y_w = nhw % OUT_W
    nh = nhw // OUT_W
    idx_y_h = nh % OUT_H
    idx_n = nh // OUT_H
    idx_y_c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)


    group = 0
    GROUP_IN_C = IN_C
    GROUP_OUT_C = OUT_C


    x_base = X + (group * stride_xc * GROUP_IN_C + idx_n * stride_xn)[:, None]
    w_base = (
        W + (group * stride_wc_out * GROUP_OUT_C + idx_y_c * stride_wc_out)[None, :]
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)




    i = 0
    j = 0
    for k in range(0, GROUP_IN_C, BLOCK_K):

        idx_x_h = i - PADDING_H + idx_y_h * STRIDE_H
        idx_x_w = j - PADDING_W + idx_y_w * STRIDE_W
        idx_x_c = tl.arange(0, BLOCK_K) + k

        x_ptrs = x_base + (
            (idx_x_h * stride_xh)[:, None]
            + (idx_x_w * stride_xw)[:, None]
            + (idx_x_c * stride_xc)[None, :]
        )
        mask_x = (
            (idx_n < BATCH)[:, None]
            & (idx_x_h >= 0)[:, None]
            & (idx_x_h < IN_H)[:, None]
            & (idx_x_w >= 0)[:, None]
            & (idx_x_w < IN_W)[:, None]
            & (idx_x_c < GROUP_IN_C)[None, :]
        )
        matrix_x = tl.load(x_ptrs, mask=mask_x, other=0.0)

        w_ptrs = w_base + (
            (idx_x_c * stride_wc_in)[:, None] + (i * stride_wh) + (j * stride_ww)
        )
        mask_w = (idx_x_c[:, None] < GROUP_IN_C) & (idx_y_c[None, :] < GROUP_OUT_C)
        matrix_w = tl.load(w_ptrs, mask=mask_w, other=0.0)
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)





    mask = (
        (idx_n < BATCH)[:, None]
        & (idx_y_h < OUT_H)[:, None]
        & (idx_y_w < OUT_W)[:, None]
        & (idx_y_c < GROUP_OUT_C)[None, :]
    )
    idx_n = idx_n[:, None]
    idx_c = idx_y_c[None, :] + group * GROUP_OUT_C
    idx_h = idx_y_h[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    xindex = idx_w + (7*idx_h) + (49*idx_c) + (100352*idx_n)
    x5 = xindex % 49
    tmp1 = tl.load(in_ptr2 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr3 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp17 = tl.load(in_ptr5 + (tl.broadcast_to(idx_c, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp21 = tl.load(in_ptr6 + (x5 + (49*idx_c) + (100352*idx_n)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp0 = acc.to(tl.float32)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp0 - tmp2
    tmp5 = tmp4.to(tl.float32)
    tmp6 = 1e-05
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.sqrt(tmp7)
    tmp9 = tl.full([1], 1, tl.int32)
    tmp10 = tmp9 / tmp8
    tmp11 = 1.0
    tmp12 = tmp10 * tmp11
    tmp13 = tmp3 * tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp13 * tmp15
    tmp18 = tmp17.to(tl.float32)
    tmp19 = tmp16 + tmp18
    tmp20 = tmp19.to(tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = tl.full([1], 0, tl.int32)
    tmp24 = triton_helpers.maximum(tmp23, tmp22)
    tl.store(out_ptr1 + (x5 + (49*idx_c) + (100352*idx_n)), tmp24, mask)


def get_args():
    arg_0 = rand_strided((8, 512, 7, 7), (25088, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((2048, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 2048, 7, 7), (100352, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_7 = rand_strided((8, 2048, 7, 7), (100352, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_8 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6, arg_7, arg_8,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_36.run(*args, grid=(7, 32, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_36.benchmark_all_configs(*args, grid=(7, 32, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.004104192
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/t7/ct7uzq3eii2wpjwfqatrgguwwn6uizsm35cwlav2dsk7aq5lipin.py
# Topologically Sorted Source Nodes: [out_157, out_158, out_159, x_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
# Source node to ATen node mapping:
#   out_157 => add_1360, convert_element_type_158, mul_812, mul_813, sub_300
#   out_158 => add_1376
#   out_159 => relu_48
#   x_4 => mean
# Graph fragment:
#   %sub_300 : [num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_52, %unsqueeze_417), kwargs = {})
#   %mul_812 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_300, %unsqueeze_419), kwargs = {})
#   %mul_813 : [num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_812, %unsqueeze_421), kwargs = {})
#   %add_1360 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_813, %unsqueeze_423), kwargs = {})
#   %convert_element_type_158 : [num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_1360, torch.float16), kwargs = {})
#   %add_1376 : [num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_158, %relu_45), kwargs = {})
#   %relu_48 : [num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_1376,), kwargs = {})
#   %mean : [num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_48, [-1, -2], True), kwargs = {})
triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37', '''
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
    size_hints=[16384, 64],
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: '*fp16', 5: '*fp16', 6: '*fp16', 7: 'i32', 8: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3, 4, 5, 6, 7), equal_to_1=())]},
    inductor_meta={'autotune_hints': set(), 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37', 'mutated_arg_names': [], 'no_x_dim': False, 'num_load': 6, 'num_reduction': 1, 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.003260416}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, xnumel, rnumel, XBLOCK : tl.constexpr):
    rnumel = 49
    RBLOCK: tl.constexpr = 64
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK, RBLOCK], True, tl.int1)
    rindex = tl.arange(0, RBLOCK)[None, :]
    roffset = 0
    rmask = rindex < rnumel
    r2 = rindex
    x3 = xindex
    x0 = xindex % 2048
    tmp0 = tl.load(in_ptr0 + (r2 + (49*x3)), rmask, other=0.0).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last').to(tl.float32)
    tmp5 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last').to(tl.float32)
    tmp15 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last').to(tl.float32)
    tmp18 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last').to(tl.float32)
    tmp22 = tl.load(in_ptr5 + (r2 + (49*x3)), rmask, other=0.0).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp1 - tmp3
    tmp6 = tmp5.to(tl.float32)
    tmp7 = 1e-05
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.sqrt(tmp8)
    tmp10 = tl.full([1, 1], 1, tl.int32)
    tmp11 = tmp10 / tmp9
    tmp12 = 1.0
    tmp13 = tmp11 * tmp12
    tmp14 = tmp4 * tmp13
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp14 * tmp16
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp17 + tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp23 = tmp21 + tmp22
    tmp24 = tl.full([1, 1], 0, tl.int32)
    tmp25 = triton_helpers.maximum(tmp24, tmp23)
    tmp26 = tmp25.to(tl.float32)
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK, RBLOCK])
    tmp29 = tl.where(rmask, tmp27, 0)
    tmp30 = tl.sum(tmp29, 1)[:, None]
    tmp31 = 49.0
    tmp32 = tmp30 / tmp31
    tmp33 = tmp32.to(tl.float32)
    tl.store(out_ptr1 + (x3), tmp33, None)


def get_args():
    arg_0 = rand_strided((8, 2048, 7, 7), (100352, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_4 = rand_strided((2048,), (1,), device='cuda:0', dtype=torch.float16)
    arg_5 = rand_strided((8, 2048, 7, 7), (100352, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg_6 = rand_strided((8, 2048, 1, 1), (2048, 1, 16384, 16384), device='cuda:0', dtype=torch.float16)
    return arg_0, arg_1, arg_2, arg_3, arg_4, arg_5, arg_6,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37.run(*args, 16384, 49, grid=grid(16384), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37.benchmark_all_configs(*args, 16384, 49, grid=grid(16384))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.003260416
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')


# kernel path: /tmp/torchinductor_huangs0/tmpucfgy4ao/vb/cvb5fznmzmkyoyzfwv5zkrgfoksnaql6bbdxzdfjzgfgtpcrrep3.py
# Topologically Sorted Source Nodes: [x_6], Original ATen: [aten.addmm]
# Source node to ATen node mapping:
#   x_6 => addmm
# Graph fragment:
#   %addmm : [num_users=1] = call_function[target=torch.ops.aten.addmm.default](args = (%arg268_1, %view, %permute), kwargs = {})
triton_tem_fused_addmm_38 = async_compile.triton('triton_tem_fused_addmm_38', '''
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
    num_warps=2,
    triton_meta={'signature': {0: '*fp16', 1: '*fp16', 2: '*fp16', 3: '*fp16', 4: 'i32'}, 'device': DeviceProperties(type='cuda', index=0, cc=80, major=8, regs_per_multiprocessor=65536, max_threads_per_multi_processor=2048, multi_processor_count=98), 'constants': {}, 'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2, 3), equal_to_1=())]},
    inductor_meta={'kernel_name': 'triton_tem_fused_addmm_38', 'backend_hash': '06E39E358EB92666B3B1A6EE52ECCCE89B5830EDF9379B7248061CF5470FE4E7', 'are_deterministic_algorithms_enabled': False, 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'max_autotune': True, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'kernel_num_gb': 0.004160768},
)
@triton.jit
def triton_tem_fused_addmm_38(in_ptr0, arg_A, arg_B, out_ptr0, ks0):
    GROUP_M : tl.constexpr = 8
    EVEN_K : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    B_PROLOGUE_CAST_TYPE : tl.constexpr = None
    BLOCK_M : tl.constexpr = 16
    BLOCK_N : tl.constexpr = 32
    BLOCK_K : tl.constexpr = 128
    A = arg_A
    B = arg_B

    M = ks0
    N = 1000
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
    xindex = idx_n + (1000*idx_m)
    tmp0 = tl.load(in_ptr0 + (tl.broadcast_to(idx_n, acc.shape)), mask, eviction_policy='evict_last').to(tl.float32)
    tmp1 = acc + tmp0
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, acc.shape)), tmp1, mask)


def get_args():
    arg_0 = rand_strided((1000,), (1,), device='cuda:0', dtype=torch.float16)
    arg_1 = rand_strided((8, 2048, 1, 1), (2048, 1, 16384, 16384), device='cuda:0', dtype=torch.float16)
    arg_2 = rand_strided((1000, 2048), (2048, 1), device='cuda:0', dtype=torch.float16)
    arg_3 = rand_strided((8, 1000), (1000, 1), device='cuda:0', dtype=torch.float16)
    arg_4 = 8
    return arg_0, arg_1, arg_2, arg_3, arg_4,


def call(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        stream0 = get_raw_stream(0)
        triton_tem_fused_addmm_38.run(*args, grid=(32, 1, 1), stream=stream0)


def benchmark_all_configs(args):
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        return triton_tem_fused_addmm_38.benchmark_all_configs(*args, grid=(32, 1, 1))


if __name__ == '__main__':
    from torch._inductor.runtime.benchmarking import benchmarker

    args = get_args()
    ms = benchmarker.benchmark_gpu(lambda: call(args), rep=40, fast_flush=True)
    num_gb = 0.004160768
    gb_per_s = num_gb / (ms / 1e3)
    print(f"{ms:.3f}ms    {num_gb:.3f}GB    {gb_per_s:.2f}GB/s")
''', device_str='cuda')
meta10 = {'GROUP_M': 8, 'EVEN_K': True, 'ALLOW_TF32': False, 'ACC_TYPE': 'tl.float32', 'B_PROLOGUE_CAST_TYPE': None, 'BLOCK_M': 16, 'BLOCK_N': 32, 'BLOCK_K': 128}


async_compile.wait(globals())
del async_compile

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1 = args
    args.clear()
    s0 = arg1_1
    assert_size_stride(arg0_1, (64, 3, 7, 7), (147, 49, 7, 1))
    assert_size_stride(arg2_1, (s0, 3, 224, 224), (150528, 50176, 224, 1))
    assert_size_stride(arg3_1, (64, ), (1, ))
    assert_size_stride(arg4_1, (64, ), (1, ))
    assert_size_stride(arg5_1, (64, ), (1, ))
    assert_size_stride(arg6_1, (64, ), (1, ))
    assert_size_stride(arg7_1, (64, 64, 1, 1), (64, 1, 1, 1))
    assert_size_stride(arg8_1, (64, ), (1, ))
    assert_size_stride(arg9_1, (64, ), (1, ))
    assert_size_stride(arg10_1, (64, ), (1, ))
    assert_size_stride(arg11_1, (64, ), (1, ))
    assert_size_stride(arg12_1, (64, 64, 3, 3), (576, 9, 3, 1))
    assert_size_stride(arg13_1, (64, ), (1, ))
    assert_size_stride(arg14_1, (64, ), (1, ))
    assert_size_stride(arg15_1, (64, ), (1, ))
    assert_size_stride(arg16_1, (64, ), (1, ))
    assert_size_stride(arg17_1, (256, 64, 1, 1), (64, 1, 1, 1))
    assert_size_stride(arg18_1, (256, ), (1, ))
    assert_size_stride(arg19_1, (256, ), (1, ))
    assert_size_stride(arg20_1, (256, ), (1, ))
    assert_size_stride(arg21_1, (256, ), (1, ))
    assert_size_stride(arg22_1, (256, 64, 1, 1), (64, 1, 1, 1))
    assert_size_stride(arg23_1, (256, ), (1, ))
    assert_size_stride(arg24_1, (256, ), (1, ))
    assert_size_stride(arg25_1, (256, ), (1, ))
    assert_size_stride(arg26_1, (256, ), (1, ))
    assert_size_stride(arg27_1, (64, 256, 1, 1), (256, 1, 1, 1))
    assert_size_stride(arg28_1, (64, ), (1, ))
    assert_size_stride(arg29_1, (64, ), (1, ))
    assert_size_stride(arg30_1, (64, ), (1, ))
    assert_size_stride(arg31_1, (64, ), (1, ))
    assert_size_stride(arg32_1, (64, 64, 3, 3), (576, 9, 3, 1))
    assert_size_stride(arg33_1, (64, ), (1, ))
    assert_size_stride(arg34_1, (64, ), (1, ))
    assert_size_stride(arg35_1, (64, ), (1, ))
    assert_size_stride(arg36_1, (64, ), (1, ))
    assert_size_stride(arg37_1, (256, 64, 1, 1), (64, 1, 1, 1))
    assert_size_stride(arg38_1, (256, ), (1, ))
    assert_size_stride(arg39_1, (256, ), (1, ))
    assert_size_stride(arg40_1, (256, ), (1, ))
    assert_size_stride(arg41_1, (256, ), (1, ))
    assert_size_stride(arg42_1, (64, 256, 1, 1), (256, 1, 1, 1))
    assert_size_stride(arg43_1, (64, ), (1, ))
    assert_size_stride(arg44_1, (64, ), (1, ))
    assert_size_stride(arg45_1, (64, ), (1, ))
    assert_size_stride(arg46_1, (64, ), (1, ))
    assert_size_stride(arg47_1, (64, 64, 3, 3), (576, 9, 3, 1))
    assert_size_stride(arg48_1, (64, ), (1, ))
    assert_size_stride(arg49_1, (64, ), (1, ))
    assert_size_stride(arg50_1, (64, ), (1, ))
    assert_size_stride(arg51_1, (64, ), (1, ))
    assert_size_stride(arg52_1, (256, 64, 1, 1), (64, 1, 1, 1))
    assert_size_stride(arg53_1, (256, ), (1, ))
    assert_size_stride(arg54_1, (256, ), (1, ))
    assert_size_stride(arg55_1, (256, ), (1, ))
    assert_size_stride(arg56_1, (256, ), (1, ))
    assert_size_stride(arg57_1, (128, 256, 1, 1), (256, 1, 1, 1))
    assert_size_stride(arg58_1, (128, ), (1, ))
    assert_size_stride(arg59_1, (128, ), (1, ))
    assert_size_stride(arg60_1, (128, ), (1, ))
    assert_size_stride(arg61_1, (128, ), (1, ))
    assert_size_stride(arg62_1, (128, 128, 3, 3), (1152, 9, 3, 1))
    assert_size_stride(arg63_1, (128, ), (1, ))
    assert_size_stride(arg64_1, (128, ), (1, ))
    assert_size_stride(arg65_1, (128, ), (1, ))
    assert_size_stride(arg66_1, (128, ), (1, ))
    assert_size_stride(arg67_1, (512, 128, 1, 1), (128, 1, 1, 1))
    assert_size_stride(arg68_1, (512, ), (1, ))
    assert_size_stride(arg69_1, (512, ), (1, ))
    assert_size_stride(arg70_1, (512, ), (1, ))
    assert_size_stride(arg71_1, (512, ), (1, ))
    assert_size_stride(arg72_1, (512, 256, 1, 1), (256, 1, 1, 1))
    assert_size_stride(arg73_1, (512, ), (1, ))
    assert_size_stride(arg74_1, (512, ), (1, ))
    assert_size_stride(arg75_1, (512, ), (1, ))
    assert_size_stride(arg76_1, (512, ), (1, ))
    assert_size_stride(arg77_1, (128, 512, 1, 1), (512, 1, 1, 1))
    assert_size_stride(arg78_1, (128, ), (1, ))
    assert_size_stride(arg79_1, (128, ), (1, ))
    assert_size_stride(arg80_1, (128, ), (1, ))
    assert_size_stride(arg81_1, (128, ), (1, ))
    assert_size_stride(arg82_1, (128, 128, 3, 3), (1152, 9, 3, 1))
    assert_size_stride(arg83_1, (128, ), (1, ))
    assert_size_stride(arg84_1, (128, ), (1, ))
    assert_size_stride(arg85_1, (128, ), (1, ))
    assert_size_stride(arg86_1, (128, ), (1, ))
    assert_size_stride(arg87_1, (512, 128, 1, 1), (128, 1, 1, 1))
    assert_size_stride(arg88_1, (512, ), (1, ))
    assert_size_stride(arg89_1, (512, ), (1, ))
    assert_size_stride(arg90_1, (512, ), (1, ))
    assert_size_stride(arg91_1, (512, ), (1, ))
    assert_size_stride(arg92_1, (128, 512, 1, 1), (512, 1, 1, 1))
    assert_size_stride(arg93_1, (128, ), (1, ))
    assert_size_stride(arg94_1, (128, ), (1, ))
    assert_size_stride(arg95_1, (128, ), (1, ))
    assert_size_stride(arg96_1, (128, ), (1, ))
    assert_size_stride(arg97_1, (128, 128, 3, 3), (1152, 9, 3, 1))
    assert_size_stride(arg98_1, (128, ), (1, ))
    assert_size_stride(arg99_1, (128, ), (1, ))
    assert_size_stride(arg100_1, (128, ), (1, ))
    assert_size_stride(arg101_1, (128, ), (1, ))
    assert_size_stride(arg102_1, (512, 128, 1, 1), (128, 1, 1, 1))
    assert_size_stride(arg103_1, (512, ), (1, ))
    assert_size_stride(arg104_1, (512, ), (1, ))
    assert_size_stride(arg105_1, (512, ), (1, ))
    assert_size_stride(arg106_1, (512, ), (1, ))
    assert_size_stride(arg107_1, (128, 512, 1, 1), (512, 1, 1, 1))
    assert_size_stride(arg108_1, (128, ), (1, ))
    assert_size_stride(arg109_1, (128, ), (1, ))
    assert_size_stride(arg110_1, (128, ), (1, ))
    assert_size_stride(arg111_1, (128, ), (1, ))
    assert_size_stride(arg112_1, (128, 128, 3, 3), (1152, 9, 3, 1))
    assert_size_stride(arg113_1, (128, ), (1, ))
    assert_size_stride(arg114_1, (128, ), (1, ))
    assert_size_stride(arg115_1, (128, ), (1, ))
    assert_size_stride(arg116_1, (128, ), (1, ))
    assert_size_stride(arg117_1, (512, 128, 1, 1), (128, 1, 1, 1))
    assert_size_stride(arg118_1, (512, ), (1, ))
    assert_size_stride(arg119_1, (512, ), (1, ))
    assert_size_stride(arg120_1, (512, ), (1, ))
    assert_size_stride(arg121_1, (512, ), (1, ))
    assert_size_stride(arg122_1, (256, 512, 1, 1), (512, 1, 1, 1))
    assert_size_stride(arg123_1, (256, ), (1, ))
    assert_size_stride(arg124_1, (256, ), (1, ))
    assert_size_stride(arg125_1, (256, ), (1, ))
    assert_size_stride(arg126_1, (256, ), (1, ))
    assert_size_stride(arg127_1, (256, 256, 3, 3), (2304, 9, 3, 1))
    assert_size_stride(arg128_1, (256, ), (1, ))
    assert_size_stride(arg129_1, (256, ), (1, ))
    assert_size_stride(arg130_1, (256, ), (1, ))
    assert_size_stride(arg131_1, (256, ), (1, ))
    assert_size_stride(arg132_1, (1024, 256, 1, 1), (256, 1, 1, 1))
    assert_size_stride(arg133_1, (1024, ), (1, ))
    assert_size_stride(arg134_1, (1024, ), (1, ))
    assert_size_stride(arg135_1, (1024, ), (1, ))
    assert_size_stride(arg136_1, (1024, ), (1, ))
    assert_size_stride(arg137_1, (1024, 512, 1, 1), (512, 1, 1, 1))
    assert_size_stride(arg138_1, (1024, ), (1, ))
    assert_size_stride(arg139_1, (1024, ), (1, ))
    assert_size_stride(arg140_1, (1024, ), (1, ))
    assert_size_stride(arg141_1, (1024, ), (1, ))
    assert_size_stride(arg142_1, (256, 1024, 1, 1), (1024, 1, 1, 1))
    assert_size_stride(arg143_1, (256, ), (1, ))
    assert_size_stride(arg144_1, (256, ), (1, ))
    assert_size_stride(arg145_1, (256, ), (1, ))
    assert_size_stride(arg146_1, (256, ), (1, ))
    assert_size_stride(arg147_1, (256, 256, 3, 3), (2304, 9, 3, 1))
    assert_size_stride(arg148_1, (256, ), (1, ))
    assert_size_stride(arg149_1, (256, ), (1, ))
    assert_size_stride(arg150_1, (256, ), (1, ))
    assert_size_stride(arg151_1, (256, ), (1, ))
    assert_size_stride(arg152_1, (1024, 256, 1, 1), (256, 1, 1, 1))
    assert_size_stride(arg153_1, (1024, ), (1, ))
    assert_size_stride(arg154_1, (1024, ), (1, ))
    assert_size_stride(arg155_1, (1024, ), (1, ))
    assert_size_stride(arg156_1, (1024, ), (1, ))
    assert_size_stride(arg157_1, (256, 1024, 1, 1), (1024, 1, 1, 1))
    assert_size_stride(arg158_1, (256, ), (1, ))
    assert_size_stride(arg159_1, (256, ), (1, ))
    assert_size_stride(arg160_1, (256, ), (1, ))
    assert_size_stride(arg161_1, (256, ), (1, ))
    assert_size_stride(arg162_1, (256, 256, 3, 3), (2304, 9, 3, 1))
    assert_size_stride(arg163_1, (256, ), (1, ))
    assert_size_stride(arg164_1, (256, ), (1, ))
    assert_size_stride(arg165_1, (256, ), (1, ))
    assert_size_stride(arg166_1, (256, ), (1, ))
    assert_size_stride(arg167_1, (1024, 256, 1, 1), (256, 1, 1, 1))
    assert_size_stride(arg168_1, (1024, ), (1, ))
    assert_size_stride(arg169_1, (1024, ), (1, ))
    assert_size_stride(arg170_1, (1024, ), (1, ))
    assert_size_stride(arg171_1, (1024, ), (1, ))
    assert_size_stride(arg172_1, (256, 1024, 1, 1), (1024, 1, 1, 1))
    assert_size_stride(arg173_1, (256, ), (1, ))
    assert_size_stride(arg174_1, (256, ), (1, ))
    assert_size_stride(arg175_1, (256, ), (1, ))
    assert_size_stride(arg176_1, (256, ), (1, ))
    assert_size_stride(arg177_1, (256, 256, 3, 3), (2304, 9, 3, 1))
    assert_size_stride(arg178_1, (256, ), (1, ))
    assert_size_stride(arg179_1, (256, ), (1, ))
    assert_size_stride(arg180_1, (256, ), (1, ))
    assert_size_stride(arg181_1, (256, ), (1, ))
    assert_size_stride(arg182_1, (1024, 256, 1, 1), (256, 1, 1, 1))
    assert_size_stride(arg183_1, (1024, ), (1, ))
    assert_size_stride(arg184_1, (1024, ), (1, ))
    assert_size_stride(arg185_1, (1024, ), (1, ))
    assert_size_stride(arg186_1, (1024, ), (1, ))
    assert_size_stride(arg187_1, (256, 1024, 1, 1), (1024, 1, 1, 1))
    assert_size_stride(arg188_1, (256, ), (1, ))
    assert_size_stride(arg189_1, (256, ), (1, ))
    assert_size_stride(arg190_1, (256, ), (1, ))
    assert_size_stride(arg191_1, (256, ), (1, ))
    assert_size_stride(arg192_1, (256, 256, 3, 3), (2304, 9, 3, 1))
    assert_size_stride(arg193_1, (256, ), (1, ))
    assert_size_stride(arg194_1, (256, ), (1, ))
    assert_size_stride(arg195_1, (256, ), (1, ))
    assert_size_stride(arg196_1, (256, ), (1, ))
    assert_size_stride(arg197_1, (1024, 256, 1, 1), (256, 1, 1, 1))
    assert_size_stride(arg198_1, (1024, ), (1, ))
    assert_size_stride(arg199_1, (1024, ), (1, ))
    assert_size_stride(arg200_1, (1024, ), (1, ))
    assert_size_stride(arg201_1, (1024, ), (1, ))
    assert_size_stride(arg202_1, (256, 1024, 1, 1), (1024, 1, 1, 1))
    assert_size_stride(arg203_1, (256, ), (1, ))
    assert_size_stride(arg204_1, (256, ), (1, ))
    assert_size_stride(arg205_1, (256, ), (1, ))
    assert_size_stride(arg206_1, (256, ), (1, ))
    assert_size_stride(arg207_1, (256, 256, 3, 3), (2304, 9, 3, 1))
    assert_size_stride(arg208_1, (256, ), (1, ))
    assert_size_stride(arg209_1, (256, ), (1, ))
    assert_size_stride(arg210_1, (256, ), (1, ))
    assert_size_stride(arg211_1, (256, ), (1, ))
    assert_size_stride(arg212_1, (1024, 256, 1, 1), (256, 1, 1, 1))
    assert_size_stride(arg213_1, (1024, ), (1, ))
    assert_size_stride(arg214_1, (1024, ), (1, ))
    assert_size_stride(arg215_1, (1024, ), (1, ))
    assert_size_stride(arg216_1, (1024, ), (1, ))
    assert_size_stride(arg217_1, (512, 1024, 1, 1), (1024, 1, 1, 1))
    assert_size_stride(arg218_1, (512, ), (1, ))
    assert_size_stride(arg219_1, (512, ), (1, ))
    assert_size_stride(arg220_1, (512, ), (1, ))
    assert_size_stride(arg221_1, (512, ), (1, ))
    assert_size_stride(arg222_1, (512, 512, 3, 3), (4608, 9, 3, 1))
    assert_size_stride(arg223_1, (512, ), (1, ))
    assert_size_stride(arg224_1, (512, ), (1, ))
    assert_size_stride(arg225_1, (512, ), (1, ))
    assert_size_stride(arg226_1, (512, ), (1, ))
    assert_size_stride(arg227_1, (2048, 512, 1, 1), (512, 1, 1, 1))
    assert_size_stride(arg228_1, (2048, ), (1, ))
    assert_size_stride(arg229_1, (2048, ), (1, ))
    assert_size_stride(arg230_1, (2048, ), (1, ))
    assert_size_stride(arg231_1, (2048, ), (1, ))
    assert_size_stride(arg232_1, (2048, 1024, 1, 1), (1024, 1, 1, 1))
    assert_size_stride(arg233_1, (2048, ), (1, ))
    assert_size_stride(arg234_1, (2048, ), (1, ))
    assert_size_stride(arg235_1, (2048, ), (1, ))
    assert_size_stride(arg236_1, (2048, ), (1, ))
    assert_size_stride(arg237_1, (512, 2048, 1, 1), (2048, 1, 1, 1))
    assert_size_stride(arg238_1, (512, ), (1, ))
    assert_size_stride(arg239_1, (512, ), (1, ))
    assert_size_stride(arg240_1, (512, ), (1, ))
    assert_size_stride(arg241_1, (512, ), (1, ))
    assert_size_stride(arg242_1, (512, 512, 3, 3), (4608, 9, 3, 1))
    assert_size_stride(arg243_1, (512, ), (1, ))
    assert_size_stride(arg244_1, (512, ), (1, ))
    assert_size_stride(arg245_1, (512, ), (1, ))
    assert_size_stride(arg246_1, (512, ), (1, ))
    assert_size_stride(arg247_1, (2048, 512, 1, 1), (512, 1, 1, 1))
    assert_size_stride(arg248_1, (2048, ), (1, ))
    assert_size_stride(arg249_1, (2048, ), (1, ))
    assert_size_stride(arg250_1, (2048, ), (1, ))
    assert_size_stride(arg251_1, (2048, ), (1, ))
    assert_size_stride(arg252_1, (512, 2048, 1, 1), (2048, 1, 1, 1))
    assert_size_stride(arg253_1, (512, ), (1, ))
    assert_size_stride(arg254_1, (512, ), (1, ))
    assert_size_stride(arg255_1, (512, ), (1, ))
    assert_size_stride(arg256_1, (512, ), (1, ))
    assert_size_stride(arg257_1, (512, 512, 3, 3), (4608, 9, 3, 1))
    assert_size_stride(arg258_1, (512, ), (1, ))
    assert_size_stride(arg259_1, (512, ), (1, ))
    assert_size_stride(arg260_1, (512, ), (1, ))
    assert_size_stride(arg261_1, (512, ), (1, ))
    assert_size_stride(arg262_1, (2048, 512, 1, 1), (512, 1, 1, 1))
    assert_size_stride(arg263_1, (2048, ), (1, ))
    assert_size_stride(arg264_1, (2048, ), (1, ))
    assert_size_stride(arg265_1, (2048, ), (1, ))
    assert_size_stride(arg266_1, (2048, ), (1, ))
    assert_size_stride(arg267_1, (1000, 2048), (2048, 1))
    assert_size_stride(arg268_1, (1000, ), (1, ))
    with torch.cuda._DeviceGuard(0):
        torch.cuda.set_device(0)
        buf0 = empty_strided_cuda((s0, 64, 112, 112), (802816, 12544, 112, 1), torch.float16)
        # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
        stream0 = get_raw_stream(0)
        triton_tem_fused_convolution_0.run(arg2_1, arg0_1, buf0, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 64, 112, 112, meta0), stream=stream0)
        del arg0_1
        del arg2_1
        buf1 = buf0; del buf0  # reuse
        # Topologically Sorted Source Nodes: [x_1, x_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_relu_1_xnumel = 802816*s0
        triton_poi_fused__native_batch_norm_legit_no_training_relu_1.run(buf1, arg3_1, arg4_1, arg5_1, arg6_1, triton_poi_fused__native_batch_norm_legit_no_training_relu_1_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_relu_1_xnumel), stream=stream0)
        del arg3_1
        del arg4_1
        del arg5_1
        del arg6_1
        buf2 = empty_strided_cuda((s0, 64, 56, 56), (200704, 3136, 56, 1), torch.float16)
        # Topologically Sorted Source Nodes: [x_1, x_2, x_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.max_pool2d_with_indices]
        triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_2_xnumel = 200704*s0
        triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_2.run(buf1, buf2, triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_2_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_2_xnumel), stream=stream0)
        buf4 = empty_strided_cuda((s0, 64, 56, 56), (200704, 3136, 56, 1), torch.float16)
        # Topologically Sorted Source Nodes: [out, out_1, out_2, out_3], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_3.run(buf2, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, buf4, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 64, 56, 56, meta1), stream=stream0)
        del arg10_1
        del arg11_1
        del arg7_1
        del arg8_1
        del arg9_1
        buf6 = empty_strided_cuda((s0, 64, 56, 56), (200704, 3136, 56, 1), torch.float16)
        # Topologically Sorted Source Nodes: [out_1, out_2, out_3, out_4, out_5, out_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_4.run(buf4, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, buf6, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 64, 56, 56, meta2), stream=stream0)
        del arg12_1
        del arg13_1
        del arg14_1
        del arg15_1
        del arg16_1
        del buf4
        buf7 = reinterpret_tensor(buf1, (s0, 256, 56, 56), (802816, 3136, 56, 1), 0); del buf1  # reuse
        # Topologically Sorted Source Nodes: [out_4, out_5, out_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_5.run(buf6, arg17_1, buf7, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 56, 56, meta3), stream=stream0)
        del arg17_1
        buf8 = empty_strided_cuda((s0, 256, 56, 56), (802816, 3136, 56, 1), torch.float16)
        # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_5.run(buf2, arg22_1, buf8, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 56, 56, meta3), stream=stream0)
        del arg22_1
        buf9 = buf7; del buf7  # reuse
        buf10 = buf9; del buf9  # reuse
        # Topologically Sorted Source Nodes: [out_7, input_2, out_8, out_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_6_xnumel = 802816*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_6.run(buf10, arg18_1, arg19_1, arg20_1, arg21_1, buf8, arg23_1, arg24_1, arg25_1, arg26_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_6_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_6_xnumel), stream=stream0)
        del arg18_1
        del arg19_1
        del arg20_1
        del arg21_1
        del arg23_1
        del arg24_1
        del arg25_1
        del arg26_1
        buf12 = buf2; del buf2  # reuse
        # Topologically Sorted Source Nodes: [out_10, out_11, out_12, out_13], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_7.run(buf10, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, buf12, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 64, 56, 56, meta4), stream=stream0)
        del arg27_1
        del arg28_1
        del arg29_1
        del arg30_1
        del arg31_1
        buf14 = buf6; del buf6  # reuse
        # Topologically Sorted Source Nodes: [out_11, out_12, out_13, out_14, out_15, out_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_4.run(buf12, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, buf14, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 64, 56, 56, meta2), stream=stream0)
        del arg32_1
        del arg33_1
        del arg34_1
        del arg35_1
        del arg36_1
        buf15 = buf8; del buf8  # reuse
        # Topologically Sorted Source Nodes: [out_14, out_15, out_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_5.run(buf14, arg37_1, buf15, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 56, 56, meta3), stream=stream0)
        del arg37_1
        buf16 = buf10; del buf10  # reuse
        # Topologically Sorted Source Nodes: [out_17, out_18, out_19], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8_xnumel = 802816*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8.run(buf16, buf15, arg38_1, arg39_1, arg40_1, arg41_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8_xnumel), stream=stream0)
        del arg38_1
        del arg39_1
        del arg40_1
        del arg41_1
        buf18 = buf14; del buf14  # reuse
        # Topologically Sorted Source Nodes: [out_20, out_21, out_22, out_23], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_7.run(buf16, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, buf18, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 64, 56, 56, meta4), stream=stream0)
        del arg42_1
        del arg43_1
        del arg44_1
        del arg45_1
        del arg46_1
        buf20 = buf12; del buf12  # reuse
        # Topologically Sorted Source Nodes: [out_21, out_22, out_23, out_24, out_25, out_26], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_4.run(buf18, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, buf20, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 64, 56, 56, meta2), stream=stream0)
        del arg47_1
        del arg48_1
        del arg49_1
        del arg50_1
        del arg51_1
        buf21 = buf15; del buf15  # reuse
        # Topologically Sorted Source Nodes: [out_24, out_25, out_26], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_5.run(buf20, arg52_1, buf21, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 56, 56, meta3), stream=stream0)
        del arg52_1
        buf22 = buf16; del buf16  # reuse
        # Topologically Sorted Source Nodes: [out_27, out_28, out_29], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8_xnumel = 802816*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8.run(buf22, buf21, arg53_1, arg54_1, arg55_1, arg56_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8_xnumel), stream=stream0)
        del arg53_1
        del arg54_1
        del arg55_1
        del arg56_1
        del buf21
        buf23 = empty_strided_cuda((s0, 128, 56, 56), (401408, 3136, 56, 1), torch.float16)
        # Topologically Sorted Source Nodes: [out_30], Original ATen: [aten.convolution]
        triton_tem_fused_convolution_9.run(buf22, arg57_1, buf23, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 128, 56, 56, meta3), stream=stream0)
        del arg57_1
        buf24 = buf23; del buf23  # reuse
        # Topologically Sorted Source Nodes: [out_31, out_32, out_33], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_10_xnumel = 401408*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_10.run(buf24, arg58_1, arg59_1, arg60_1, arg61_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_10_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_10_xnumel), stream=stream0)
        del arg58_1
        del arg59_1
        del arg60_1
        del arg61_1
        buf25 = empty_strided_cuda((s0, 128, 28, 28), (100352, 784, 28, 1), torch.float16)
        # Topologically Sorted Source Nodes: [out_31, out_32, out_33], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(buf24, arg62_1, buf25, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 128, 28, 28, meta5), stream=stream0)
        del arg62_1
        buf26 = buf25; del buf25  # reuse
        # Topologically Sorted Source Nodes: [out_34, out_35, out_36], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_12_xnumel = 100352*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_12.run(buf26, arg63_1, arg64_1, arg65_1, arg66_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_12_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_12_xnumel), stream=stream0)
        del arg63_1
        del arg64_1
        del arg65_1
        del arg66_1
        buf27 = reinterpret_tensor(buf24, (s0, 512, 28, 28), (401408, 784, 28, 1), 0); del buf24  # reuse
        # Topologically Sorted Source Nodes: [out_34, out_35, out_36], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_13.run(buf26, arg67_1, buf27, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 28, 28, meta1), stream=stream0)
        del arg67_1
        buf28 = empty_strided_cuda((s0, 512, 28, 28), (401408, 784, 28, 1), torch.float16)
        # Topologically Sorted Source Nodes: [input_3], Original ATen: [aten.convolution]
        triton_tem_fused_convolution_14.run(buf22, arg72_1, buf28, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 28, 28, meta6), stream=stream0)
        del arg72_1
        del buf22
        buf29 = buf27; del buf27  # reuse
        buf30 = buf29; del buf29  # reuse
        # Topologically Sorted Source Nodes: [out_37, input_4, out_38, out_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_15_xnumel = 401408*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_15.run(buf30, arg68_1, arg69_1, arg70_1, arg71_1, buf28, arg73_1, arg74_1, arg75_1, arg76_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_15_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_15_xnumel), stream=stream0)
        del arg68_1
        del arg69_1
        del arg70_1
        del arg71_1
        del arg73_1
        del arg74_1
        del arg75_1
        del arg76_1
        buf32 = buf26; del buf26  # reuse
        # Topologically Sorted Source Nodes: [out_40, out_41, out_42, out_43], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(buf30, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, buf32, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 128, 28, 28, meta1), stream=stream0)
        del arg77_1
        del arg78_1
        del arg79_1
        del arg80_1
        del arg81_1
        buf34 = empty_strided_cuda((s0, 128, 28, 28), (100352, 784, 28, 1), torch.float16)
        # Topologically Sorted Source Nodes: [out_41, out_42, out_43, out_44, out_45, out_46], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_17.run(buf32, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, buf34, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 128, 28, 28, meta2), stream=stream0)
        del arg82_1
        del arg83_1
        del arg84_1
        del arg85_1
        del arg86_1
        buf35 = buf28; del buf28  # reuse
        # Topologically Sorted Source Nodes: [out_44, out_45, out_46], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_13.run(buf34, arg87_1, buf35, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 28, 28, meta1), stream=stream0)
        del arg87_1
        buf36 = buf30; del buf30  # reuse
        # Topologically Sorted Source Nodes: [out_47, out_48, out_49], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18_xnumel = 401408*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18.run(buf36, buf35, arg88_1, arg89_1, arg90_1, arg91_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18_xnumel), stream=stream0)
        del arg88_1
        del arg89_1
        del arg90_1
        del arg91_1
        buf38 = buf34; del buf34  # reuse
        # Topologically Sorted Source Nodes: [out_50, out_51, out_52, out_53], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(buf36, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, buf38, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 128, 28, 28, meta1), stream=stream0)
        del arg92_1
        del arg93_1
        del arg94_1
        del arg95_1
        del arg96_1
        buf40 = buf32; del buf32  # reuse
        # Topologically Sorted Source Nodes: [out_51, out_52, out_53, out_54, out_55, out_56], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_17.run(buf38, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, buf40, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 128, 28, 28, meta2), stream=stream0)
        del arg100_1
        del arg101_1
        del arg97_1
        del arg98_1
        del arg99_1
        buf41 = buf35; del buf35  # reuse
        # Topologically Sorted Source Nodes: [out_54, out_55, out_56], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_13.run(buf40, arg102_1, buf41, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 28, 28, meta1), stream=stream0)
        del arg102_1
        buf42 = buf36; del buf36  # reuse
        # Topologically Sorted Source Nodes: [out_57, out_58, out_59], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18_xnumel = 401408*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18.run(buf42, buf41, arg103_1, arg104_1, arg105_1, arg106_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18_xnumel), stream=stream0)
        del arg103_1
        del arg104_1
        del arg105_1
        del arg106_1
        buf44 = buf40; del buf40  # reuse
        # Topologically Sorted Source Nodes: [out_60, out_61, out_62, out_63], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(buf42, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, buf44, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 128, 28, 28, meta1), stream=stream0)
        del arg107_1
        del arg108_1
        del arg109_1
        del arg110_1
        del arg111_1
        buf46 = buf38; del buf38  # reuse
        # Topologically Sorted Source Nodes: [out_61, out_62, out_63, out_64, out_65, out_66], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_17.run(buf44, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, buf46, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 128, 28, 28, meta2), stream=stream0)
        del arg112_1
        del arg113_1
        del arg114_1
        del arg115_1
        del arg116_1
        buf47 = buf41; del buf41  # reuse
        # Topologically Sorted Source Nodes: [out_64, out_65, out_66], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_13.run(buf46, arg117_1, buf47, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 28, 28, meta1), stream=stream0)
        del arg117_1
        buf48 = buf42; del buf42  # reuse
        # Topologically Sorted Source Nodes: [out_67, out_68, out_69], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18_xnumel = 401408*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18.run(buf48, buf47, arg118_1, arg119_1, arg120_1, arg121_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18_xnumel), stream=stream0)
        del arg118_1
        del arg119_1
        del arg120_1
        del arg121_1
        del buf47
        buf50 = reinterpret_tensor(buf20, (s0, 256, 28, 28), (200704, 784, 28, 1), 0); del buf20  # reuse
        # Topologically Sorted Source Nodes: [out_70, out_71, out_72, out_73], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_19.run(buf48, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, buf50, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 28, 28, meta1), stream=stream0)
        del arg122_1
        del arg123_1
        del arg124_1
        del arg125_1
        del arg126_1
        buf52 = empty_strided_cuda((s0, 256, 14, 14), (50176, 196, 14, 1), torch.float16)
        # Topologically Sorted Source Nodes: [out_71, out_72, out_73, out_74, out_75, out_76], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_20.run(buf50, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, buf52, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta7), stream=stream0)
        del arg127_1
        del arg128_1
        del arg129_1
        del arg130_1
        del arg131_1
        buf53 = reinterpret_tensor(buf50, (s0, 1024, 14, 14), (200704, 196, 14, 1), 0); del buf50  # reuse
        # Topologically Sorted Source Nodes: [out_74, out_75, out_76], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(buf52, arg132_1, buf53, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 1024, 14, 14, meta1), stream=stream0)
        del arg132_1
        buf54 = reinterpret_tensor(buf18, (s0, 1024, 14, 14), (200704, 196, 14, 1), 0); del buf18  # reuse
        # Topologically Sorted Source Nodes: [input_5], Original ATen: [aten.convolution]
        triton_tem_fused_convolution_22.run(buf48, arg137_1, buf54, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 1024, 14, 14, meta8), stream=stream0)
        del arg137_1
        del buf48
        buf55 = buf53; del buf53  # reuse
        buf56 = buf55; del buf55  # reuse
        # Topologically Sorted Source Nodes: [out_77, input_6, out_78, out_79], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23_xnumel = 200704*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23.run(buf56, arg133_1, arg134_1, arg135_1, arg136_1, buf54, arg138_1, arg139_1, arg140_1, arg141_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23_xnumel), stream=stream0)
        del arg133_1
        del arg134_1
        del arg135_1
        del arg136_1
        del arg138_1
        del arg139_1
        del arg140_1
        del arg141_1
        buf58 = buf52; del buf52  # reuse
        # Topologically Sorted Source Nodes: [out_80, out_81, out_82, out_83], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24.run(buf56, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, buf58, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta1), stream=stream0)
        del arg142_1
        del arg143_1
        del arg144_1
        del arg145_1
        del arg146_1
        buf59 = empty_strided_cuda((s0, 256, 14, 14), (50176, 196, 14, 1), torch.float16)
        # Topologically Sorted Source Nodes: [out_81, out_82, out_83], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(buf58, arg147_1, buf59, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta9), stream=stream0)
        del arg147_1
        buf60 = buf59; del buf59  # reuse
        # Topologically Sorted Source Nodes: [out_84, out_85, out_86], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel = 50176*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26.run(buf60, arg148_1, arg149_1, arg150_1, arg151_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel), stream=stream0)
        del arg148_1
        del arg149_1
        del arg150_1
        del arg151_1
        buf61 = buf54; del buf54  # reuse
        # Topologically Sorted Source Nodes: [out_84, out_85, out_86], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(buf60, arg152_1, buf61, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 1024, 14, 14, meta1), stream=stream0)
        del arg152_1
        buf62 = buf56; del buf56  # reuse
        # Topologically Sorted Source Nodes: [out_87, out_88, out_89], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel = 200704*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27.run(buf62, buf61, arg153_1, arg154_1, arg155_1, arg156_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel), stream=stream0)
        del arg153_1
        del arg154_1
        del arg155_1
        del arg156_1
        buf64 = buf60; del buf60  # reuse
        # Topologically Sorted Source Nodes: [out_90, out_91, out_92, out_93], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24.run(buf62, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, buf64, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta1), stream=stream0)
        del arg157_1
        del arg158_1
        del arg159_1
        del arg160_1
        del arg161_1
        buf65 = buf58; del buf58  # reuse
        # Topologically Sorted Source Nodes: [out_91, out_92, out_93], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(buf64, arg162_1, buf65, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta9), stream=stream0)
        del arg162_1
        buf66 = buf65; del buf65  # reuse
        # Topologically Sorted Source Nodes: [out_94, out_95, out_96], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel = 50176*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26.run(buf66, arg163_1, arg164_1, arg165_1, arg166_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel), stream=stream0)
        del arg163_1
        del arg164_1
        del arg165_1
        del arg166_1
        buf67 = buf61; del buf61  # reuse
        # Topologically Sorted Source Nodes: [out_94, out_95, out_96], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(buf66, arg167_1, buf67, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 1024, 14, 14, meta1), stream=stream0)
        del arg167_1
        buf68 = buf62; del buf62  # reuse
        # Topologically Sorted Source Nodes: [out_97, out_98, out_99], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel = 200704*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27.run(buf68, buf67, arg168_1, arg169_1, arg170_1, arg171_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel), stream=stream0)
        del arg168_1
        del arg169_1
        del arg170_1
        del arg171_1
        buf70 = buf66; del buf66  # reuse
        # Topologically Sorted Source Nodes: [out_100, out_101, out_102, out_103], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24.run(buf68, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, buf70, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta1), stream=stream0)
        del arg172_1
        del arg173_1
        del arg174_1
        del arg175_1
        del arg176_1
        buf71 = buf64; del buf64  # reuse
        # Topologically Sorted Source Nodes: [out_101, out_102, out_103], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(buf70, arg177_1, buf71, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta9), stream=stream0)
        del arg177_1
        buf72 = buf71; del buf71  # reuse
        # Topologically Sorted Source Nodes: [out_104, out_105, out_106], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel = 50176*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26.run(buf72, arg178_1, arg179_1, arg180_1, arg181_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel), stream=stream0)
        del arg178_1
        del arg179_1
        del arg180_1
        del arg181_1
        buf73 = buf67; del buf67  # reuse
        # Topologically Sorted Source Nodes: [out_104, out_105, out_106], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(buf72, arg182_1, buf73, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 1024, 14, 14, meta1), stream=stream0)
        del arg182_1
        buf74 = buf68; del buf68  # reuse
        # Topologically Sorted Source Nodes: [out_107, out_108, out_109], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel = 200704*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27.run(buf74, buf73, arg183_1, arg184_1, arg185_1, arg186_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel), stream=stream0)
        del arg183_1
        del arg184_1
        del arg185_1
        del arg186_1
        buf76 = buf72; del buf72  # reuse
        # Topologically Sorted Source Nodes: [out_110, out_111, out_112, out_113], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24.run(buf74, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, buf76, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta1), stream=stream0)
        del arg187_1
        del arg188_1
        del arg189_1
        del arg190_1
        del arg191_1
        buf77 = buf70; del buf70  # reuse
        # Topologically Sorted Source Nodes: [out_111, out_112, out_113], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(buf76, arg192_1, buf77, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta9), stream=stream0)
        del arg192_1
        buf78 = buf77; del buf77  # reuse
        # Topologically Sorted Source Nodes: [out_114, out_115, out_116], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel = 50176*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26.run(buf78, arg193_1, arg194_1, arg195_1, arg196_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel), stream=stream0)
        del arg193_1
        del arg194_1
        del arg195_1
        del arg196_1
        buf79 = buf73; del buf73  # reuse
        # Topologically Sorted Source Nodes: [out_114, out_115, out_116], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(buf78, arg197_1, buf79, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 1024, 14, 14, meta1), stream=stream0)
        del arg197_1
        buf80 = buf74; del buf74  # reuse
        # Topologically Sorted Source Nodes: [out_117, out_118, out_119], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel = 200704*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27.run(buf80, buf79, arg198_1, arg199_1, arg200_1, arg201_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel), stream=stream0)
        del arg198_1
        del arg199_1
        del arg200_1
        del arg201_1
        buf82 = buf78; del buf78  # reuse
        # Topologically Sorted Source Nodes: [out_120, out_121, out_122, out_123], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_24.run(buf80, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, buf82, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta1), stream=stream0)
        del arg202_1
        del arg203_1
        del arg204_1
        del arg205_1
        del arg206_1
        buf83 = buf76; del buf76  # reuse
        # Topologically Sorted Source Nodes: [out_121, out_122, out_123], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(buf82, arg207_1, buf83, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 256, 14, 14, meta9), stream=stream0)
        del arg207_1
        del buf82
        buf84 = buf83; del buf83  # reuse
        # Topologically Sorted Source Nodes: [out_124, out_125, out_126], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel = 50176*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26.run(buf84, arg208_1, arg209_1, arg210_1, arg211_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_26_xnumel), stream=stream0)
        del arg208_1
        del arg209_1
        del arg210_1
        del arg211_1
        buf85 = buf79; del buf79  # reuse
        # Topologically Sorted Source Nodes: [out_124, out_125, out_126], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(buf84, arg212_1, buf85, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 1024, 14, 14, meta1), stream=stream0)
        del arg212_1
        del buf84
        buf86 = buf80; del buf80  # reuse
        # Topologically Sorted Source Nodes: [out_127, out_128, out_129], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel = 200704*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27.run(buf86, buf85, arg213_1, arg214_1, arg215_1, arg216_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_27_xnumel), stream=stream0)
        del arg213_1
        del arg214_1
        del arg215_1
        del arg216_1
        del buf85
        buf88 = reinterpret_tensor(buf46, (s0, 512, 14, 14), (100352, 196, 14, 1), 0); del buf46  # reuse
        # Topologically Sorted Source Nodes: [out_130, out_131, out_132, out_133], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.relu]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_28.run(buf86, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, buf88, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 14, 14, meta1), stream=stream0)
        del arg217_1
        del arg218_1
        del arg219_1
        del arg220_1
        del arg221_1
        buf90 = empty_strided_cuda((s0, 512, 7, 7), (25088, 49, 7, 1), torch.float16)
        # Topologically Sorted Source Nodes: [out_131, out_132, out_133, out_134, out_135, out_136], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_29.run(buf88, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, buf90, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 7, 7, meta7), stream=stream0)
        del arg222_1
        del arg223_1
        del arg224_1
        del arg225_1
        del arg226_1
        buf91 = reinterpret_tensor(buf88, (s0, 2048, 7, 7), (100352, 49, 7, 1), 0); del buf88  # reuse
        # Topologically Sorted Source Nodes: [out_134, out_135, out_136], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_30.run(buf90, arg227_1, buf91, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 2048, 7, 7, meta1), stream=stream0)
        del arg227_1
        buf92 = reinterpret_tensor(buf44, (s0, 2048, 7, 7), (100352, 49, 7, 1), 0); del buf44  # reuse
        # Topologically Sorted Source Nodes: [input_7], Original ATen: [aten.convolution]
        triton_tem_fused_convolution_31.run(buf86, arg232_1, buf92, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 2048, 7, 7, meta8), stream=stream0)
        del arg232_1
        del buf86
        buf93 = buf91; del buf91  # reuse
        buf94 = buf93; del buf93  # reuse
        # Topologically Sorted Source Nodes: [out_137, input_8, out_138, out_139], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32_xnumel = 100352*s0
        triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32.run(buf94, arg228_1, arg229_1, arg230_1, arg231_1, buf92, arg233_1, arg234_1, arg235_1, arg236_1, triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32_xnumel), stream=stream0)
        del arg228_1
        del arg229_1
        del arg230_1
        del arg231_1
        del arg233_1
        del arg234_1
        del arg235_1
        del arg236_1
        buf95 = buf90; del buf90  # reuse
        # Topologically Sorted Source Nodes: [out_140], Original ATen: [aten.convolution]
        triton_tem_fused_convolution_33.run(buf94, arg237_1, buf95, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 7, 7, meta1), stream=stream0)
        del arg237_1
        buf96 = buf95; del buf95  # reuse
        # Topologically Sorted Source Nodes: [out_141, out_142, out_143], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel = 25088*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34.run(buf96, arg238_1, arg239_1, arg240_1, arg241_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel), stream=stream0)
        del arg238_1
        del arg239_1
        del arg240_1
        del arg241_1
        buf97 = empty_strided_cuda((s0, 512, 7, 7), (25088, 49, 7, 1), torch.float16)
        # Topologically Sorted Source Nodes: [out_141, out_142, out_143], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_35.run(buf96, arg242_1, buf97, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 7, 7, meta9), stream=stream0)
        del arg242_1
        buf98 = buf97; del buf97  # reuse
        # Topologically Sorted Source Nodes: [out_144, out_145, out_146], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel = 25088*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34.run(buf98, arg243_1, arg244_1, arg245_1, arg246_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel), stream=stream0)
        del arg243_1
        del arg244_1
        del arg245_1
        del arg246_1
        buf100 = buf92; del buf92  # reuse
        # Topologically Sorted Source Nodes: [out_144, out_145, out_146, out_147, out_148, out_149], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution, aten.add]
        triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_36.run(buf98, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, buf94, buf100, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 2048, 7, 7, meta1), stream=stream0)
        del arg247_1
        del arg248_1
        del arg249_1
        del arg250_1
        del arg251_1
        buf101 = buf98; del buf98  # reuse
        # Topologically Sorted Source Nodes: [out_150], Original ATen: [aten.convolution]
        triton_tem_fused_convolution_33.run(buf100, arg252_1, buf101, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 7, 7, meta1), stream=stream0)
        del arg252_1
        buf102 = buf101; del buf101  # reuse
        # Topologically Sorted Source Nodes: [out_151, out_152, out_153], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel = 25088*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34.run(buf102, arg253_1, arg254_1, arg255_1, arg256_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel), stream=stream0)
        del arg253_1
        del arg254_1
        del arg255_1
        del arg256_1
        buf103 = buf96; del buf96  # reuse
        # Topologically Sorted Source Nodes: [out_151, out_152, out_153], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_35.run(buf102, arg257_1, buf103, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 512, 7, 7, meta9), stream=stream0)
        del arg257_1
        del buf102
        buf104 = buf103; del buf103  # reuse
        # Topologically Sorted Source Nodes: [out_154, out_155, out_156], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel = 25088*s0
        triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34.run(buf104, arg258_1, arg259_1, arg260_1, arg261_1, triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel, grid=grid(triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_34_xnumel), stream=stream0)
        del arg258_1
        del arg259_1
        del arg260_1
        del arg261_1
        buf105 = buf94; del buf94  # reuse
        # Topologically Sorted Source Nodes: [out_154, out_155, out_156], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
        triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_30.run(buf104, arg262_1, buf105, s0, grid=torch._inductor.kernel.conv.conv2d_grid(s0, 2048, 7, 7, meta1), stream=stream0)
        del arg262_1
        del buf104
        buf107 = empty_strided_cuda((s0, 2048, 1, 1), (2048, 1, 2048*s0, 2048*s0), torch.float16)
        # Topologically Sorted Source Nodes: [out_157, out_158, out_159, x_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
        triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37_xnumel = 2048*s0
        triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37.run(buf105, arg263_1, arg264_1, arg265_1, arg266_1, buf100, buf107, triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37_xnumel, 49, grid=grid(triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37_xnumel), stream=stream0)
        del arg263_1
        del arg264_1
        del arg265_1
        del arg266_1
        del buf100
        del buf105
        buf108 = empty_strided_cuda((s0, 1000), (1000, 1), torch.float16)
        # Topologically Sorted Source Nodes: [x_6], Original ATen: [aten.addmm]
        triton_tem_fused_addmm_38.run(arg268_1, buf107, arg267_1, buf108, s0, grid=torch._inductor.kernel.mm_common.mm_grid(s0, 1000, meta10), stream=stream0)
        del arg267_1
        del arg268_1
        del buf107
    return (buf108, )


def benchmark_compiled_module(times=10, repeat=10):
    from torch._dynamo.testing import rand_strided
    from torch._inductor.utils import print_performance
    arg0_1 = rand_strided((64, 3, 7, 7), (147, 49, 7, 1), device='cuda:0', dtype=torch.float16)
    arg1_1 = 8
    arg2_1 = rand_strided((8, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float16)
    arg3_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg4_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg5_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg6_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg7_1 = rand_strided((64, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg8_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg9_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg10_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg11_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg12_1 = rand_strided((64, 64, 3, 3), (576, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg13_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg14_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg15_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg16_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg17_1 = rand_strided((256, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg18_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg19_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg20_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg21_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg22_1 = rand_strided((256, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg23_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg24_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg25_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg26_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg27_1 = rand_strided((64, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg28_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg29_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg30_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg31_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg32_1 = rand_strided((64, 64, 3, 3), (576, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg33_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg34_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg35_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg36_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg37_1 = rand_strided((256, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg38_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg39_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg40_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg41_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg42_1 = rand_strided((64, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg43_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg44_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg45_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg46_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg47_1 = rand_strided((64, 64, 3, 3), (576, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg48_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg49_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg50_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg51_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg52_1 = rand_strided((256, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg53_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg54_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg55_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg56_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg57_1 = rand_strided((128, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg58_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg59_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg60_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg61_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg62_1 = rand_strided((128, 128, 3, 3), (1152, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg63_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg64_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg65_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg66_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg67_1 = rand_strided((512, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg68_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg69_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg70_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg71_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg72_1 = rand_strided((512, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg73_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg74_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg75_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg76_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg77_1 = rand_strided((128, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg78_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg79_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg80_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg81_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg82_1 = rand_strided((128, 128, 3, 3), (1152, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg83_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg84_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg85_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg86_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg87_1 = rand_strided((512, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg88_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg89_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg90_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg91_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg92_1 = rand_strided((128, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg93_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg94_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg95_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg96_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg97_1 = rand_strided((128, 128, 3, 3), (1152, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg98_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg99_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg100_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg101_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg102_1 = rand_strided((512, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg103_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg104_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg105_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg106_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg107_1 = rand_strided((128, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg108_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg109_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg110_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg111_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg112_1 = rand_strided((128, 128, 3, 3), (1152, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg113_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg114_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg115_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg116_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg117_1 = rand_strided((512, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg118_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg119_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg120_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg121_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg122_1 = rand_strided((256, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg123_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg124_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg125_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg126_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg127_1 = rand_strided((256, 256, 3, 3), (2304, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg128_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg129_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg130_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg131_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg132_1 = rand_strided((1024, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg133_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg134_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg135_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg136_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg137_1 = rand_strided((1024, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg138_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg139_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg140_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg141_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg142_1 = rand_strided((256, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg143_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg144_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg145_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg146_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg147_1 = rand_strided((256, 256, 3, 3), (2304, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg148_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg149_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg150_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg151_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg152_1 = rand_strided((1024, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg153_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg154_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg155_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg156_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg157_1 = rand_strided((256, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg158_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg159_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg160_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg161_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg162_1 = rand_strided((256, 256, 3, 3), (2304, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg163_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg164_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg165_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg166_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg167_1 = rand_strided((1024, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg168_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg169_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg170_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg171_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg172_1 = rand_strided((256, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg173_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg174_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg175_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg176_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg177_1 = rand_strided((256, 256, 3, 3), (2304, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg178_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg179_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg180_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg181_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg182_1 = rand_strided((1024, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg183_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg184_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg185_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg186_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg187_1 = rand_strided((256, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg188_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg189_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg190_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg191_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg192_1 = rand_strided((256, 256, 3, 3), (2304, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg193_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg194_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg195_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg196_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg197_1 = rand_strided((1024, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg198_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg199_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg200_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg201_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg202_1 = rand_strided((256, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg203_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg204_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg205_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg206_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg207_1 = rand_strided((256, 256, 3, 3), (2304, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg208_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg209_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg210_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg211_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg212_1 = rand_strided((1024, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg213_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg214_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg215_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg216_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg217_1 = rand_strided((512, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg218_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg219_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg220_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg221_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg222_1 = rand_strided((512, 512, 3, 3), (4608, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg223_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg224_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg225_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg226_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg227_1 = rand_strided((2048, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg228_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg229_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg230_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg231_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg232_1 = rand_strided((2048, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg233_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg234_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg235_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg236_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg237_1 = rand_strided((512, 2048, 1, 1), (2048, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg238_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg239_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg240_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg241_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg242_1 = rand_strided((512, 512, 3, 3), (4608, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg243_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg244_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg245_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg246_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg247_1 = rand_strided((2048, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg248_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg249_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg250_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg251_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg252_1 = rand_strided((512, 2048, 1, 1), (2048, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg253_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg254_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg255_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg256_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg257_1 = rand_strided((512, 512, 3, 3), (4608, 9, 3, 1), device='cuda:0', dtype=torch.float16)
    arg258_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg259_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg260_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg261_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg262_1 = rand_strided((2048, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float16)
    arg263_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg264_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg265_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg266_1 = rand_strided((2048, ), (1, ), device='cuda:0', dtype=torch.float16)
    arg267_1 = rand_strided((1000, 2048), (2048, 1), device='cuda:0', dtype=torch.float16)
    arg268_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float16)
    fn = lambda: call([arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1])
    return print_performance(fn, times=1, repeat=1)


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    compiled_module_main('None', benchmark_compiled_module)
    print(f"max memory: {torch.cuda.max_memory_allocated(device=None)}")
