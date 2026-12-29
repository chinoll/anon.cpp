# MiniCPM-V-4.7-35B-A3B Reference Backend Plugin (`libminicpm_anon_plugin.so`)

Reference `anon::IModelBackend` `.so` plugin for **MiniCPM-V-4.7-35B-A3B** (27-layer NaViT + 40-layer Qwen3.5-35B-A3B Hybrid 30-GDN + 10-Gated-Attn + 256-Expert MoE), optimized for **NVIDIA RTX 5090 (`sm_120a`, CUDA >= 12.8)**.

- Uses `KvManagement::BackendManaged` (backend manages hybrid GDN recurrent state + paged FP8 KV cache + multi-layer KV compression).
- Zero-Base64 raw binary image preprocessing (`nvJPEG` + GPU bicubic/normalize NaViT slicing inside `prepare_media`).
- Supports `16x` visual downsampling (`use_vit_merger=true`) and `4x` + `S5-R3-V12` visual pruning (`use_vit_merger=false, vit_prune_layer=12, vit_prune_ratio=3, vis_prune_layer=4, vis_prune_mode="drop2", fa_share_group=2`).

## Prerequisites

- Linux + `g++` (C++20) + CUDA Toolkit >= 12.8 (`nvcc`, `cublasLt`, `nvjpeg`)
- Python package `flashinfer` installed (or explicitly pass `FI_INC=... CUT_INC=...` to `make`)
- Local HuggingFace checkpoint directory of `MiniCPM-V-4.7-35B-A3B`

## Build & Pack Weights

```bash
# 1. Build anon.cpp core with CUDA=1 (from repo root)
make -C ../../.. CUDA=1 -j$(nproc)

# 2. Build plugin, benchmark, and offline NVFP4/MXFP8 weight packer
make -j$(nproc)

# 3. Pack HuggingFace safetensors into compact NVFP4/MXFP8 binary (one-time)
./build/pack_nvfp4 --model /path/to/MiniCPM-V-4.7-35B-A3B --out ./weights_inv_hybrid_hd4.bin --mode inv_hybrid --head-nvfp4
```

## Serve via `anon_server`

```bash
../../../build/anon_server \
  --backend ./build/libminicpm_anon_plugin.so \
  --model-dir /path/to/MiniCPM-V-4.7-35B-A3B \
  --packed-weights ./weights_inv_hybrid_hd4.bin \
  --gpus 0 \
  --port 8000 \
  --max-batch 960 \
  --prefill-chunk 4096 \
  --max-seq-len 1024 \
  --max-new-tokens 128 \
  --backend-opt '{"gdn_state":"hybrid_fp8_nv4","max_slices":9,"use_vit_merger":true}'
```
