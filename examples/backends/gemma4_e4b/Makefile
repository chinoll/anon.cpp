CUDA_HOME ?= /usr/local/cuda
NVCC      := $(CUDA_HOME)/bin/nvcc
CXX       := g++
PYTHON    ?= /data/ai-envs/minicpm47-fp8-vllm032-20261020/bin/python

ANON_DIR  ?= ../../..
NVCC_ARCH ?= -gencode=arch=compute_120a,code=sm_120a
BUILD_DIR := build
# Strictly opt-in SM120 post-compile SASS control-word optimizer (default 0 = untouched stock nvcc!)
ANON_SASS_OPT ?= 0
SASS_OPT_TOOL := $(ANON_DIR)/tools/anon_sass_opt.py

FLASHINFER_PKG ?= $(shell $(PYTHON) -c "import flashinfer, os; print(os.path.dirname(flashinfer.__file__))" 2>/dev/null)
FI_INC         ?= $(FLASHINFER_PKG)/data/include
CUT_INC        ?= $(FLASHINFER_PKG)/data/cutlass/include

NVCC_SASS_FLAGS := $(if $(filter 1,$(ANON_SASS_OPT)),--compress-mode=none,)
NVCC_FLAGS := -O3 -std=c++20 $(NVCC_ARCH) $(NVCC_SASS_FLAGS) --ftz=false --prec-div=false --prec-sqrt=false --fmad=true \
              --extra-device-vectorization --expt-relaxed-constexpr \
              -Xptxas --allow-expensive-optimizations=true \
              -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8 -DFLASHINFER_ENABLE_FP8_E4M3 \
              -DFLASHINFER_ENABLE_F16 \
              -DANON_ENABLE_CUDA -I$(ANON_DIR)/include \
              -I$(FI_INC) -I$(CUT_INC) -I$(CUT_INC)/../tools/util/include \
              -Xcompiler "-fPIC -march=native -Wall -Wextra -Wno-unused-parameter -pthread"

CXX_FLAGS := -O3 -std=c++20 -fPIC -march=native -Wall -Wextra -Wno-unused-parameter \
             -DANON_ENABLE_CUDA -I$(ANON_DIR)/include -I$(CUDA_HOME)/include
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lcublasLt -lcudart -lnvjpeg -Wl,-rpath,$(CUDA_HOME)/lib64 -lpthread -ldl -lm

.PHONY: all clean check-deps

all: check-deps $(BUILD_DIR)/libgemma4_e4b_anon_plugin.so $(BUILD_DIR)/verify_gemma4_parity $(BUILD_DIR)/bench_gemma4_e4b

check-deps:
	@test -d "$(FI_INC)" || { echo "ERROR: FlashInfer headers not found at FI_INC=$(FI_INC)"; exit 1; }
	@test -f "$(ANON_DIR)/build/libanon.a" || { echo "INFO: Building anon.cpp core (CUDA=1)..."; $(MAKE) -C "$(ANON_DIR)" CUDA=1 -j$$(nproc); }

$(BUILD_DIR)/gemma4_flashinfer.o: gemma4_flashinfer.cu gemma4_flashinfer.cuh | check-deps
	mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/gemma4_cutlass_geglu.o: gemma4_cutlass_geglu.cu gemma4_cutlass_geglu.cuh | check-deps
	mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@
	@if [ "$(ANON_SASS_OPT)" = "1" ]; then $(PYTHON) $(SASS_OPT_TOOL) --patch $@; fi

$(BUILD_DIR)/gemma4_backend_plugin.o: gemma4_backend_plugin.cu gemma4_config.hpp gemma4_kernels.cuh gemma4_fp8_attn_sm120.cuh gemma4_flashinfer.cuh gemma4_cutlass_geglu.cuh | check-deps
	mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@
	@if [ "$(ANON_SASS_OPT)" = "1" ]; then $(PYTHON) $(SASS_OPT_TOOL) --patch $@; fi

sass-audit: $(BUILD_DIR)/gemma4_backend_plugin.o $(BUILD_DIR)/gemma4_cutlass_geglu.o
	$(PYTHON) $(SASS_OPT_TOOL) --audit $(BUILD_DIR)/gemma4_backend_plugin.o
	$(PYTHON) $(SASS_OPT_TOOL) --audit $(BUILD_DIR)/gemma4_cutlass_geglu.o

$(BUILD_DIR)/libgemma4_e4b_anon_plugin.so: $(BUILD_DIR)/gemma4_backend_plugin.o $(BUILD_DIR)/gemma4_flashinfer.o $(BUILD_DIR)/gemma4_cutlass_geglu.o
	$(NVCC) -O3 -std=c++20 -shared $^ -L$(CUDA_HOME)/lib64 -lcublasLt -lcudart -lcuda -lpthread -ldl -lm -o $@

$(BUILD_DIR)/verify_gemma4_parity: verify_gemma4_parity.cpp $(ANON_DIR)/build/libanon.a
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -rdynamic $< $(ANON_DIR)/build/libanon.a -o $@ $(LDFLAGS)

$(BUILD_DIR)/bench_gemma4_e4b: bench_gemma4_e4b.cpp $(ANON_DIR)/build/libanon.a
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -rdynamic $< $(ANON_DIR)/build/libanon.a -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)
