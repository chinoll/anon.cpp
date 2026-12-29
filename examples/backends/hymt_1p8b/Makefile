CUDA_HOME ?= /usr/local/cuda
NVCC      := $(CUDA_HOME)/bin/nvcc
CXX       := g++
PYTHON    ?= python3

ANON_DIR   ?= ../../..
ENGINE_DIR := engine

FLASHINFER_PKG ?= $(if $(PYTHON),$(shell $(PYTHON) -c "import flashinfer, os; print(os.path.dirname(flashinfer.__file__))" 2>/dev/null))
FI_INC         ?= $(FLASHINFER_PKG)/data/include
CUT_INC        ?= $(FLASHINFER_PKG)/data/cutlass/include

# Target Blackwell sm_120a (required for block-scaled MXFP8/NVFP4 MMA instructions)
NVCC_ARCH ?= -gencode=arch=compute_120a,code=sm_120a

BUILD_DIR := build

NVCC_FLAGS := -O3 -std=c++20 $(NVCC_ARCH) --ftz=false --expt-relaxed-constexpr \
              -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8 -DFLASHINFER_ENABLE_FP8_E4M3 \
              -DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_FP4_E2M1 \
              -DANON_ENABLE_CUDA \
              -I$(BUILD_DIR)/hy_shim \
              -I$(ANON_DIR)/include \
              -I$(ENGINE_DIR)/include \
              -I$(FI_INC) -I$(CUT_INC) -I$(CUT_INC)/../tools/util/include \
              -Xcompiler "-fPIC -Wall -Wextra -Wno-unused-parameter -pthread"

CXX_FLAGS := -O3 -std=c++20 -fPIC -march=native -Wall -Wextra -Wno-unused-parameter \
             -DANON_ENABLE_CUDA -I$(ANON_DIR)/include -I$(CUDA_HOME)/include
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lcublasLt -lcudart -lnvjpeg -Wl,-rpath,$(CUDA_HOME)/lib64 -lpthread -ldl -lm

.PHONY: all clean check-deps

all: check-deps $(BUILD_DIR)/libhymt_anon_plugin.so $(BUILD_DIR)/bench_anon_hymt

check-deps:
	@test -d "$(FI_INC)" || { echo "ERROR: FlashInfer headers not found at FI_INC=$(FI_INC). Install flashinfer or pass FI_INC=... CUT_INC=..."; exit 1; }
	@test -f "$(ANON_DIR)/build/libanon.a" || { echo "INFO: Building anon.cpp core (CUDA=1)..."; $(MAKE) -C "$(ANON_DIR)" CUDA=1 -j$$(nproc); }

$(BUILD_DIR)/hy_shim/hy_engine.hpp: $(ENGINE_DIR)/include/hy_engine.hpp
	mkdir -p $(BUILD_DIR)/hy_shim
	sed 's/^private:/friend class HyMtAnonBackend;\nprivate:/' $< > $@

$(BUILD_DIR)/hy_shim/hy_engine_local.cu: $(ENGINE_DIR)/src/hy_engine.cu
	mkdir -p $(BUILD_DIR)/hy_shim
	awk '{print} /const void\* sfW = nullptr, const void\* sfX = nullptr\) \{/ {print "        if (M == 1 && try_hy_gemv_m1(N, K, dtype_mode, alpha, beta_one, W, X, Y, sfW, sfX, stream)) return;"}' $< > $@

$(BUILD_DIR)/hy_flashinfer.o: $(ENGINE_DIR)/src/hy_flashinfer.cu | check-deps
	mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/hymt_backend_plugin.o: hymt_backend_plugin.cu $(BUILD_DIR)/hy_shim/hy_engine.hpp $(BUILD_DIR)/hy_shim/hy_engine_local.cu | check-deps
	mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR)/libhymt_anon_plugin.so: $(BUILD_DIR)/hymt_backend_plugin.o $(BUILD_DIR)/hy_flashinfer.o
	$(NVCC) -O3 -std=c++20 -shared $^ -L$(CUDA_HOME)/lib64 -lcublasLt -lcudart -lpthread -ldl -lm -o $@

$(BUILD_DIR)/bench_anon_hymt: bench_anon_hymt.cpp $(ANON_DIR)/build/libanon.a
	mkdir -p $(BUILD_DIR)
	$(CXX) $(CXX_FLAGS) -rdynamic bench_anon_hymt.cpp $(ANON_DIR)/build/libanon.a -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)
