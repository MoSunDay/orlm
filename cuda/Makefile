NVCC ?= /usr/local/cuda/bin/nvcc
AR ?= ar
NVCC_FLAGS = -O3 -arch=sm_70 --use_fast_math -Wno-deprecated-gpu-targets -std=c++17 -Xcompiler -fPIC -I.

SRCS = runtime.cu quant_dequant.cu quant_gemv.cu fp8_kernels.cu ops.cu attention.cu deltanet.cu qwen4_kernels.cu qsa.cu
OBJS = $(patsubst %.cu,build/%.o,$(SRCS))

all: build/liborlm_cuda.a

build:
	mkdir -p build

build/%.o: %.cu orlm_cuda.h orlm_cuda_internal.cuh quant_tables.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/liborlm_cuda.a: $(OBJS)
	$(AR) rcs $@ $(OBJS)

clean:
	rm -rf build
