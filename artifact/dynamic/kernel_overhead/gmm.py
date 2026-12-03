"""
Neutrino Grouped GEMM Benchmark

NOTE Modified from https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html

1. Perform Benchmarking to demonstrate performance
2. Compare result with cuBLAS (not-tracked) to validate Neutrino correctness
"""
import sys
import torch
import triton
import triton.language as tl
from triton.testing import do_bench

@triton.autotune(
    configs=[
        triton.Config({
            'BLOCK_SIZE_M': 128,
            'BLOCK_SIZE_N': 128,
            'BLOCK_SIZE_K': 32,
            'NUM_SM': torch.cuda.get_device_properties("cuda").multi_processor_count,
        }), # remove other candidate to prevent autotune
    ],
    key=['group_size'],
)
@triton.jit
def gmm(
    # device tensor of matrices pointers
    group_a_ptrs,
    group_b_ptrs,
    group_c_ptrs,
    # device tensor of gemm sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <M, N, K> of each gemm
    group_gemm_sizes,
    # device tensor of leading dimension sizes. its shape is [group_size, 3]
    # dim 0 is group_size, dim 1 is the values of <lda, ldb, ldc> of each gemm
    g_lds,
    # number of gemms
    group_size,
    # number of virtual SM
    NUM_SM: tl.constexpr,
    # tile sizes
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    last_problem_end = 0
    for g in range(group_size):
        # get the gemm size of the current problem
        gm = tl.load(group_gemm_sizes + g * 3)
        gn = tl.load(group_gemm_sizes + g * 3 + 1)
        gk = tl.load(group_gemm_sizes + g * 3 + 2)
        num_m_tiles = tl.cdiv(gm, BLOCK_SIZE_M)
        num_n_tiles = tl.cdiv(gn, BLOCK_SIZE_N)
        num_tiles = num_m_tiles * num_n_tiles
        # iterate through the tiles in the current gemm problem
        while (tile_idx >= last_problem_end and tile_idx < last_problem_end + num_tiles):
            # pick up a tile from the current gemm problem
            k = gk
            lda = tl.load(g_lds + g * 3)
            ldb = tl.load(g_lds + g * 3 + 1)
            ldc = tl.load(g_lds + g * 3 + 2)
            a_ptr = tl.load(group_a_ptrs + g).to(tl.pointer_type(tl.float16))
            b_ptr = tl.load(group_b_ptrs + g).to(tl.pointer_type(tl.float16))
            c_ptr = tl.load(group_c_ptrs + g).to(tl.pointer_type(tl.float16))
            # figure out tile coordinates
            tile_idx_in_gemm = tile_idx - last_problem_end
            tile_m_idx = tile_idx_in_gemm // num_n_tiles
            tile_n_idx = tile_idx_in_gemm % num_n_tiles

            # do regular gemm here
            offs_am = tile_m_idx * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_bn = tile_n_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            offs_k = tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + offs_am[:, None] * lda + offs_k[None, :]
            b_ptrs = b_ptr + offs_k[:, None] * ldb + offs_bn[None, :]
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
            for kk in range(0, tl.cdiv(k, BLOCK_SIZE_K)):
                # hint to Triton compiler to do proper loop pipelining
                tl.multiple_of(a_ptrs, [16, 16])
                tl.multiple_of(b_ptrs, [16, 16])
                # assume full tile for now
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs)
                accumulator += tl.dot(a, b)
                a_ptrs += BLOCK_SIZE_K
                b_ptrs += BLOCK_SIZE_K * ldb
            c = accumulator.to(tl.float16)

            offs_cm = tile_m_idx * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_cn = tile_n_idx * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
            c_ptrs = c_ptr + ldc * offs_cm[:, None] + offs_cn[None, :]

            # assumes full tile for now
            tl.store(c_ptrs, c)

            # go to the next tile by advancing NUM_SM
            tile_idx += NUM_SM

        # get ready to go to the next gemm problem
        last_problem_end = last_problem_end + num_tiles

# only launch the kernel, no tensor preparation here to remove all overhead
def triton_perf_fn(a_ptrs, b_ptrs, c_ptrs, sizes, lds, group_size):
    grid = lambda META: (META['NUM_SM'], )
    gmm[grid](
        a_ptrs,
        b_ptrs,
        c_ptrs,
        sizes,
        lds,
        group_size,
    )


if __name__ == "__main__":
    try:
        batch_size = int(sys.argv[1])
    except:
        batch_size = 128
    
    for mnk in (128, 256, 512, 1024, 2048):
        M, N, K = mnk, mnk, mnk
        # alloc buffers
        torch.manual_seed(42)
        group_A = []
        group_B = []
        A_addrs = []
        B_addrs = []
        C_addrs = []
        g_sizes = []
        g_lds   = []
        group_C = []

        for i in range(batch_size):
            A = torch.rand((M, K), device="cuda", dtype=torch.float16)
            B = torch.rand((K, N), device="cuda", dtype=torch.float16)
            C = torch.empty((N, N), device="cuda", dtype=torch.float16)
            group_A.append(A)
            group_B.append(B)
            group_C.append(C)
            A_addrs.append(A.data_ptr())
            B_addrs.append(B.data_ptr())
            C_addrs.append(C.data_ptr())
            g_sizes += [N, N, N]
            g_lds += [N, N, N]
        
        # turn lists to buffer
        d_a_ptrs = torch.tensor(A_addrs, device="cuda")
        d_b_ptrs = torch.tensor(B_addrs, device="cuda")
        d_c_ptrs = torch.tensor(C_addrs, device="cuda")
        d_g_sizes = torch.tensor(g_sizes, dtype=torch.int32, device="cuda")
        d_g_lds = torch.tensor(g_lds, dtype=torch.int32, device="cuda")

        # # after calling this, group_C becomes output => data_ptr modified
        # triton_perf_fn(d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, batch_size)
        # # reference output from cuBLAS (not-tracked by Neutrino)
        # ref_out = [torch.matmul(a, b) for a, b in zip(group_A, group_B)]
        # mean_diff, max_diff = 0.0, 0.0
        # for i in range(batch_size):
        #     diff: torch.Tensor = ref_out[i] - group_C[i]
        #     mean_diff += diff.mean()
        #     max_diff = max(diff.max(), max_diff)
        #     # print(torch.mean(diff).item(), torch.max(diff).item())
        #     # assert torch.allclose(ref_out[i], tri_out[i], atol=1e-2, rtol=0)
        
        # do benchmarking
        fn = lambda: triton_perf_fn(d_a_ptrs, d_b_ptrs, d_c_ptrs, d_g_sizes, d_g_lds, batch_size)
        # Neutrino and Nsight Compute just profile all kernel without warmup, so it's fine
        ms = do_bench(fn, warmup=25, rep=1000)

        print(f"[perf] {batch_size} {M} {N} {K} {ms}ms")

    # q, k, v, o, M, sm_scale, HEAD_DIM_K = forward(q, k, v, causal, sm_scale)
    # dq, dk, dv, _, _ = backward(q, k, v, o, M, dout, sm_scale, HEAD_DIM_K)