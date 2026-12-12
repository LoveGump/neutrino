// Simple SGEMM for practicing the Neutrino workflow: C = A * B, row-major, fp32.
// Two kernels with the same math so their probe results can be compared:
//   gemm_naive : each thread reads A and B straight from global memory
//   gemm_tiled : blocks stage TILE x TILE tiles in shared memory, synced by __syncthreads
//
// Build (must embed PTX for sm_80, otherwise Neutrino cannot instrument it):
//   nvcc -O3 -gencode arch=compute_80,code=[sm_80,compute_80] gemm.cu -o gemm
// Run:
//   ./gemm [naive|tiled|both] [M N K] [iters]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>

#define TILE 16

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err_), __FILE__, __LINE__);            \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

__global__ void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

__global__ void gemm_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float acc = 0.f;
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int ak = t * TILE + tx, bk = t * TILE + ty;
        As[ty][tx] = (row < M && ak < K) ? A[row * K + ak] : 0.f;
        Bs[ty][tx] = (bk < K && col < N) ? B[bk * N + col] : 0.f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k)
            acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

static float run(const char* name, int M, int N, int K, int iters,
                 const float* dA, const float* dB, float* dC) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    bool naive = strcmp(name, "naive") == 0;
    cudaEvent_t s, e;
    CHECK(cudaEventCreate(&s));
    CHECK(cudaEventCreate(&e));
    float total = 0.f;
    for (int i = 0; i < iters; ++i) {
        CHECK(cudaEventRecord(s));
        if (naive) gemm_naive<<<grid, block>>>(dA, dB, dC, M, N, K);
        else       gemm_tiled<<<grid, block>>>(dA, dB, dC, M, N, K);
        CHECK(cudaEventRecord(e));
        CHECK(cudaEventSynchronize(e));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, s, e));
        if (i > 0 || iters == 1) total += ms;  // first launch includes Neutrino JIT, skip it
    }
    CHECK(cudaGetLastError());
    float avg = total / (iters > 1 ? iters - 1 : 1);
    printf("%-6s M=%d N=%d K=%d  avg %.3f ms  %.1f GFLOP/s\n", name, M, N, K, avg,
           2.0 * M * N * K / (avg * 1e6));
    return avg;
}

static void verify(const char* name, int M, int N, int K,
                   const std::vector<float>& A, const std::vector<float>& B, const float* dC) {
    std::vector<float> C((size_t)M * N);
    CHECK(cudaMemcpy(C.data(), dC, C.size() * sizeof(float), cudaMemcpyDeviceToHost));
    // spot-check 64 entries against a CPU dot product
    double max_err = 0;
    for (int t = 0; t < 64; ++t) {
        int r = (t * 7919) % M, c = (t * 104729) % N;
        double ref = 0;
        for (int k = 0; k < K; ++k) ref += (double)A[(size_t)r * K + k] * B[(size_t)k * N + c];
        max_err = fmax(max_err, fabs(ref - C[(size_t)r * N + c]));
    }
    printf("%-6s check: max abs err %.2e %s\n", name, max_err, max_err < 1e-2 ? "OK" : "FAIL");
}

int main(int argc, char** argv) {
    const char* which = argc > 1 ? argv[1] : "both";
    int M = argc > 4 ? atoi(argv[2]) : 1024;
    int N = argc > 4 ? atoi(argv[3]) : 1024;
    int K = argc > 4 ? atoi(argv[4]) : 1024;
    int iters = argc > 5 ? atoi(argv[5]) : 10;

    std::vector<float> A((size_t)M * K), B((size_t)K * N);
    srand(0);
    for (auto& x : A) x = rand() / (float)RAND_MAX - 0.5f;
    for (auto& x : B) x = rand() / (float)RAND_MAX - 0.5f;

    float *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, A.size() * sizeof(float)));
    CHECK(cudaMalloc(&dB, B.size() * sizeof(float)));
    CHECK(cudaMalloc(&dC, (size_t)M * N * sizeof(float)));
    CHECK(cudaMemcpy(dA, A.data(), A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));

    for (const char* k : {"naive", "tiled"}) {
        if (strcmp(which, "both") != 0 && strcmp(which, k) != 0) continue;
        run(k, M, N, K, iters, dA, dB, dC);
        verify(k, M, N, K, A, B, dC);
    }
    CHECK(cudaFree(dA));
    CHECK(cudaFree(dB));
    CHECK(cudaFree(dC));
    return 0;
}
