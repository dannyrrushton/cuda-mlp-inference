# cuda-mlp-inference

A minimal, dependency-free CUDA example: the forward pass of a 2-layer MLP
(784 → 256 → 10) written as three hand-rolled kernels.

| Step | Kernel | Technique |
|---|---|---|
| `H = ReLU(X·W1 + b1)` | `linear_bias_act<true>` | 16×16 shared-memory tiled GEMM, bias + ReLU fused into the epilogue |
| `logits = H·W2 + b2` | `linear_bias_act<false>` | same kernel, activation compiled out |
| `P = softmax(logits)` | `softmax_rows` | one warp per row, `__shfl_xor_sync` max/sum reductions, max-subtracted for stability |

Every GPU result is checked against a CPU reference (double accumulation).

## Build and run

```bash
make            # or: nvcc -O3 -arch=native -o mlp_inference mlp_inference.cu
./mlp_inference          # batch 64
./mlp_inference 1024     # larger batch
```

Needs a CUDA toolkit (11.x or newer) and any GPU from Pascal (sm_60) onward.
Use `make ARCH=sm_86` (etc.) if your nvcc predates `-arch=native`.

Expected output shape:

```
MLP 784 -> 256 -> 10, batch 64
forward pass: XX.XX us/iter  (XX.X GFLOP/s)
max |gpu - cpu|: hidden ~1e-6  logits ~1e-6  probs ~1e-8
sample 0 prediction: class N (p = 0.xxx)
PASS
```

## Profiling

```bash
make profile    # Nsight Compute, full metric set
```

## Not included (on purpose)

Tensor cores / mixed precision, register tiling, vectorized loads, kernel
fusion across layers, CUDA Graphs. The accompanying post covers each as a
next step.
