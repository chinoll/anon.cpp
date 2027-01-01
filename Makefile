CXX      ?= g++
CUDA     ?= 0
CUDA_DIR ?= /usr/local/cuda

CXXFLAGS := -O3 -std=c++20 -fPIC -Wall -Wextra -Wno-unused-parameter -MMD -MP -Iinclude
LDFLAGS  := -lpthread -ldl

ifeq ($(CUDA),1)
  CXXFLAGS += -DANON_ENABLE_CUDA -I$(CUDA_DIR)/include
  LDFLAGS  += -L$(CUDA_DIR)/lib64 -lcudart -lcublasLt -lnvjpeg -Wl,-rpath,$(CUDA_DIR)/lib64
endif

BUILD_DIR := build

LIB_SRCS := \
	src/json.cpp \
	src/config.cpp \
	src/weights.cpp \
	src/tokenizer.cpp \
	src/media.cpp \
	src/cuda_runtime.cpp \
	src/batch_router.cpp \
	src/kv_cache.cpp \
	src/scheduler.cpp \
	src/multi_gpu_pool.cpp \
	src/http_server.cpp \
	src/c_api.cpp

LIB_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/%.o,$(LIB_SRCS))
LIB_DEPS := $(LIB_OBJS:.o=.d)

.PHONY: all clean test sass-audit sass-opt

-include $(LIB_DEPS)

all: $(BUILD_DIR)/libanon.a $(BUILD_DIR)/libanon.so $(BUILD_DIR)/anon_server

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/libanon.a: $(LIB_OBJS)
	ar rcs $@ $^

$(BUILD_DIR)/libanon.so: $(LIB_OBJS)
	$(CXX) -shared $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/anon_server: src/server_main.cpp $(BUILD_DIR)/libanon.a
	$(CXX) $(CXXFLAGS) -rdynamic src/server_main.cpp $(BUILD_DIR)/libanon.a -o $@ $(LDFLAGS)

# Test-only dummy plugin (NOT a real inference backend; exists solely to test dlopen + HTTP/Scheduler plumbing)
$(BUILD_DIR)/libtest_stub_plugin.so: tests/stub_plugin.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared $< -o $@

$(BUILD_DIR)/test_framework: tests/test_framework.cpp $(BUILD_DIR)/libanon.a $(BUILD_DIR)/libtest_stub_plugin.so
	$(CXX) $(CXXFLAGS) -rdynamic tests/test_framework.cpp $(BUILD_DIR)/libanon.a -o $@ $(LDFLAGS)

test: $(BUILD_DIR)/test_framework $(BUILD_DIR)/libtest_stub_plugin.so
	./$(BUILD_DIR)/test_framework ./$(BUILD_DIR)/libtest_stub_plugin.so

# Opt-in SM120 post-compile SASS audit / safe control-word optimizer (disabled by default!)
PYTHON ?= python3
sass-audit:
	@test -n "$(TARGET)" || { echo "Usage: make sass-audit TARGET=path/to/plugin.o"; exit 1; }
	$(PYTHON) tools/anon_sass_opt.py --audit "$(TARGET)"

sass-opt:
	@test -n "$(TARGET)" || { echo "Usage: make sass-opt TARGET=path/to/plugin.o"; exit 1; }
	$(PYTHON) tools/anon_sass_opt.py --patch "$(TARGET)"

clean:
	rm -rf $(BUILD_DIR)
