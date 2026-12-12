# NeuroCore — Multi-Threaded Tensor & Inference Engine

A lightweight, zero-dependency deep learning inference runtime written in **C11** and **C++17**, designed for deterministic memory usage and low-latency edge execution without external BLAS or ML libraries.

## Key Architectural Highlights
- **Deterministic Arena Memory Planner:** Pre-calculates peak intermediate activation footprints and allocates a single 64-byte aligned contiguous buffer, eliminating per-layer `malloc`/`free` fragmentation.
- **Cache-Blocked GEMM Kernels:** Implements L1/L2 cache-tiled General Matrix Multiplication (`GEMM`) with loop unrolling and SIMD intrinsics (`AVX2`/`NEON`).
- **Operator Fusion Pipeline:** Merges `MatMul`/`Conv2D` layers with non-linear activations (`ReLU`, `GELU`) in-register to reduce memory bandwidth bottlenecks.
- **POSIX Thread Pool:** Static tile partitioning across worker threads with cache-line padding to prevent false sharing.

## Build & Run
```bash
mkdir build && cd build
cmake -O3 ..
make -j$(nproc)
./neurocore_bench --model sample_mlp.ncm --threads 4
