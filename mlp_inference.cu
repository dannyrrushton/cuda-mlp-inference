// mlp_inference.cu
//
// A minimal, self-contained CUDA inference example: the forward pass of a
// 2-layer MLP (784 -> 256 -> 10, MNIST-shaped) on a batch of inputs.
//
//   H      = ReLU(X  * W1 + b1)     kernel: linear_bias_act<true>
//   logits =      H  * W2 + b2      kernel: linear_bias_act<false>
//   P      = softmax(logits, dim=1) kernel: softmax_rows
//
// Weights are random (fixed seed); the point is the kernels, not the model.
// Every GPU result is checked against a straightforward CPU reference.
//
// Build:  nvcc -O3 -arch=native -o mlp_inference mlp_inference.cu
// Run:    ./mlp_inference [batch]

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// ---------------------------------------------------------------------------
// Error checking
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call,       \
                         __FILE__, __LINE__, cudaGetErrorString(err__));      \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Kernel 1: tiled GEMM with fused bias add and optional ReLU
//
//   Y[M,N] = act( X[M,K] * W[K,N] + b[N] )      (all row-major, fp32)
//
// Each 16x16 thread block computes one 16x16 tile of Y. It walks along K in
// TILE-wide steps, staging a tile of X and a tile of W in shared memory so
// each global element is loaded once per block instead of once per thread.
// The bias add and activation happen in registers before the single store,
// so the pre-activation never makes a round trip through global memory.
// ---------------------------------------------------------------------------
constexpr int TILE = 16;

template <bool kRelu>
__global__ void linear_bias_act(const float* __restrict__ X,
                                const float* __restrict__ W,
                                const float* __restrict__ b,
                                float* __restrict__ Y,
                                int M, int K, int N) {
    __shared__ float Xs[TILE][TILE];
    __shared__ float Ws[TILE][TILE];
    // No padding needed: in the inner loop Xs[ty][k] is a broadcast and
    // Ws[k][tx] is 16 consecutive words, so neither causes bank conflicts.

    const int row = blockIdx.y * TILE + threadIdx.y;  // output row (sample)
    const int col = blockIdx.x * TILE + threadIdx.x;  // output col (feature)

    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Cooperative, coalesced loads; zero-fill out-of-range elements so
        // ragged edges need no special case in the inner loop.
        const int xk = k0 + threadIdx.x;
        const int wk = k0 + threadIdx.y;
        Xs[threadIdx.y][threadIdx.x] = (row < M && xk < K) ? X[row * K + xk] : 0.0f;
        Ws[threadIdx.y][threadIdx.x] = (wk < K && col < N) ? W[wk * N + col] : 0.0f;
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k)
            acc += Xs[threadIdx.y][k] * Ws[k][threadIdx.x];
        __syncthreads();  // don't overwrite tiles others are still reading
    }

    if (row < M && col < N) {
        float v = acc + b[col];
        if (kRelu) v = fmaxf(v, 0.0f);
        Y[row * N + col] = v;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: numerically stable row-wise softmax, one warp per row
//
//   P[i,j] = exp(L[i,j] - max_j L[i,:]) / sum_j exp(L[i,j] - max_j L[i,:])
//
// Each warp owns one row. Lanes stride across the row, then combine partial
// max / sum values with __shfl_xor_sync butterfly reductions, so no shared
// memory or __syncthreads() is needed and every lane ends with the result.
// ---------------------------------------------------------------------------
constexpr int WARP = 32;

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = WARP / 2; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = WARP / 2; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__global__ void softmax_rows(const float* __restrict__ L,
                             float* __restrict__ P, int M, int N) {
    const int warps_per_block = blockDim.x / WARP;
    const int row  = blockIdx.x * warps_per_block + threadIdx.x / WARP;
    const int lane = threadIdx.x % WARP;
    if (row >= M) return;  // whole warp exits together: shuffles stay safe

    const float* in = L + row * N;
    float* out = P + row * N;

    float m = -INFINITY;
    for (int j = lane; j < N; j += WARP) m = fmaxf(m, in[j]);
    m = warp_max(m);

    float s = 0.0f;
    for (int j = lane; j < N; j += WARP) s += __expf(in[j] - m);
    s = warp_sum(s);

    const float inv = 1.0f / s;
    for (int j = lane; j < N; j += WARP) out[j] = __expf(in[j] - m) * inv;
}

// ---------------------------------------------------------------------------
// Launch helpers
// ---------------------------------------------------------------------------
template <bool kRelu>
void launch_linear(const float* X, const float* W, const float* b, float* Y,
                   int M, int K, int N, cudaStream_t s) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    linear_bias_act<kRelu><<<grid, block, 0, s>>>(X, W, b, Y, M, K, N);
}

void launch_softmax(const float* L, float* P, int M, int N, cudaStream_t s) {
    constexpr int kWarpsPerBlock = 4;
    dim3 block(kWarpsPerBlock * WARP);
    dim3 grid((M + kWarpsPerBlock - 1) / kWarpsPerBlock);
    softmax_rows<<<grid, block, 0, s>>>(L, P, M, N);
}

// ---------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------
static void cpu_linear(const std::vector<float>& X, const std::vector<float>& W,
                       const std::vector<float>& b, std::vector<float>& Y,
                       int M, int K, int N, bool relu) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double acc = b[j];
            for (int k = 0; k < K; ++k) acc += double(X[i * K + k]) * W[k * N + j];
            float v = float(acc);
            Y[i * N + j] = relu ? std::fmax(v, 0.0f) : v;
        }
}

static void cpu_softmax(const std::vector<float>& L, std::vector<float>& P,
                        int M, int N) {
    for (int i = 0; i < M; ++i) {
        float m = -INFINITY;
        for (int j = 0; j < N; ++j) m = std::fmax(m, L[i * N + j]);
        double s = 0.0;
        for (int j = 0; j < N; ++j) s += std::exp(double(L[i * N + j]) - m);
        for (int j = 0; j < N; ++j)
            P[i * N + j] = float(std::exp(double(L[i * N + j]) - m) / s);
    }
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) d = std::fmax(d, std::fabs(a[i] - b[i]));
    return d;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    const int B   = (argc > 1) ? std::atoi(argv[1]) : 64;  // batch size
    const int IN  = 784;                                   // 28x28 pixels
    const int HID = 256;
    const int OUT = 10;

    // --- Host data: inputs in [0,1), He-style scaled weights --------------
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> n01(0.0f, 1.0f);

    std::vector<float> hX(B * IN), hW1(IN * HID), hb1(HID), hW2(HID * OUT), hb2(OUT);
    for (auto& v : hX)  v = u01(rng);
    for (auto& v : hW1) v = n01(rng) * std::sqrt(2.0f / IN);
    for (auto& v : hb1) v = 0.01f * n01(rng);
    for (auto& v : hW2) v = n01(rng) * std::sqrt(2.0f / HID);
    for (auto& v : hb2) v = 0.01f * n01(rng);

    // --- Device buffers ----------------------------------------------------
    float *dX, *dW1, *db1, *dW2, *db2, *dH, *dL, *dP;
    CUDA_CHECK(cudaMalloc(&dX,  sizeof(float) * B * IN));
    CUDA_CHECK(cudaMalloc(&dW1, sizeof(float) * IN * HID));
    CUDA_CHECK(cudaMalloc(&db1, sizeof(float) * HID));
    CUDA_CHECK(cudaMalloc(&dW2, sizeof(float) * HID * OUT));
    CUDA_CHECK(cudaMalloc(&db2, sizeof(float) * OUT));
    CUDA_CHECK(cudaMalloc(&dH,  sizeof(float) * B * HID));
    CUDA_CHECK(cudaMalloc(&dL,  sizeof(float) * B * OUT));
    CUDA_CHECK(cudaMalloc(&dP,  sizeof(float) * B * OUT));

    CUDA_CHECK(cudaMemcpy(dX,  hX.data(),  sizeof(float) * hX.size(),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW1, hW1.data(), sizeof(float) * hW1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db1, hb1.data(), sizeof(float) * hb1.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW2, hW2.data(), sizeof(float) * hW2.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db2, hb2.data(), sizeof(float) * hb2.size(), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    auto forward = [&] {
        launch_linear<true >(dX, dW1, db1, dH, B, IN,  HID, stream);
        launch_linear<false>(dH, dW2, db2, dL, B, HID, OUT, stream);
        launch_softmax(dL, dP, B, OUT, stream);
    };

    // --- Warm up, check for launch errors ---------------------------------
    forward();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // --- Time the forward pass --------------------------------------------
    const int iters = 200;
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) forward();
    CUDA_CHECK(cudaEventRecord(t1, stream));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

    // --- Copy back and verify ---------------------------------------------
    std::vector<float> gH(B * HID), gL(B * OUT), gP(B * OUT);
    CUDA_CHECK(cudaMemcpy(gH.data(), dH, sizeof(float) * gH.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gL.data(), dL, sizeof(float) * gL.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gP.data(), dP, sizeof(float) * gP.size(), cudaMemcpyDeviceToHost));

    std::vector<float> rH(B * HID), rL(B * OUT), rP(B * OUT);
    cpu_linear(hX, hW1, hb1, rH, B, IN,  HID, /*relu=*/true);
    cpu_linear(rH, hW2, hb2, rL, B, HID, OUT, /*relu=*/false);
    cpu_softmax(rL, rP, B, OUT);

    const float eH = max_abs_diff(gH, rH);
    const float eL = max_abs_diff(gL, rL);
    const float eP = max_abs_diff(gP, rP);
    const bool ok = eH < 1e-3f && eL < 1e-3f && eP < 1e-4f;

    const double flops = 2.0 * B * (double(IN) * HID + double(HID) * OUT);
    const double us = 1000.0 * ms / iters;

    std::printf("MLP %d -> %d -> %d, batch %d\n", IN, HID, OUT, B);
    std::printf("forward pass: %.2f us/iter  (%.1f GFLOP/s)\n", us, flops / (us * 1e3));
    std::printf("max |gpu - cpu|: hidden %.2e  logits %.2e  probs %.2e\n", eH, eL, eP);
    std::printf("sample 0 prediction: class ");
    int arg = 0;
    for (int j = 1; j < OUT; ++j) if (gP[j] > gP[arg]) arg = j;
    std::printf("%d (p = %.3f)\n", arg, gP[arg]);
    std::printf("%s\n", ok ? "PASS" : "FAIL");

    // --- Cleanup -----------------------------------------------------------
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    for (float* p : {dX, dW1, db1, dW2, db2, dH, dL, dP}) CUDA_CHECK(cudaFree(p));
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
