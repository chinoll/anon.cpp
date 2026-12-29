# Hy-MT3-1.8B Reference Backend Plugin (`libhymt_anon_plugin.so`)

Reference `anon::IModelBackend` `.so` plugin for **Hy-MT3-1.8B-FP8**, optimized for **NVIDIA RTX 5090 (`sm_120a`, CUDA >= 12.8)**.

- **Large-Batch (`M > M_cross`)**: Hybrid Safe FP8 + SM120 NVFP4 MLP (`L1..L30`), NVFP4 KV cache, SM120 native Tensor Core decode attention, bucketed CUDA Graphs, and L2-resident chunked `LM Head` (`16,384` chunks).
- **Small-Batch (`BS = 1`)**: Dedicated `*_small_batch_*` fused kernels with SM120 hardware PDL (`griddepcontrol`), row-major linear NVFP4 scale-factor cache (eliminating `128×4` swizzle `8×` sector amplification), dynamic-`amax` overflow-proof FP16 SMEM scaling, 64-block Split-KV decode attention, and zero-DRAM-write single-grid `Final RMSNorm + LM Head + Argmax`.

## Prerequisites

- Linux + `g++` (C++20) + CUDA Toolkit >= 12.8 (`nvcc`, `cublasLt`)
- Python package `flashinfer` installed (or explicitly pass `FI_INC=... CUT_INC=...` to `make`)
- Local HuggingFace checkpoint directory of `Hy-MT3-1.8B-FP8`

## Build

```bash
# 1. Build anon.cpp core with CUDA=1 (from repo root)
make -C ../../.. CUDA=1 -j$(nproc)

# 2. Build the plugin and benchmark binary
make -j$(nproc)
# Or specify custom CUDA / FlashInfer paths:
# make CUDA_HOME=/usr/local/cuda FI_INC=/path/to/flashinfer/data/include CUT_INC=/path/to/cutlass/include -j$(nproc)
```

## Serve via `anon_server`

```bash
../../../build/anon_server \
  --backend ./build/libhymt_anon_plugin.so \
  --model-dir /path/to/Hy-MT3-1.8B-FP8 \
  --gpus 0 \
  --port 8000 \
  --io-threads 64 \
  --max-batch 2048 \
  --prefill-chunk 8192 \
  --max-seq-len 1280 \
  --max-new-tokens 640 \
  --backend-opt '{"gemm_mode":4,"nvfp4_kv":true,"fp8_attn":true}'
```

*(Note: loading on a GPU other than RTX 5090 / `sm_120a` will automatically emit an `anon.cpp` hardware-target warning.)*
