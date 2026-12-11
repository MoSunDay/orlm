NVCC ?= /usr/local/cuda/bin/nvcc
AR ?= ar
NVCC_FLAGS = -O3 -arch=sm_70 --use_fast_math -Wno-deprecated-gpu-targets -std=c++17 -Xcompiler -fPIC -I. -Iquant

HDRS = orlm_cuda.h orlm_cuda_internal.cuh quant/quant_tables.cuh quant/gemv_dot.cuh \
       fp8/fp8_common.cuh attention/kv_common.cuh deltanet/deltanet_internal.cuh qwen4/qwen4_common.cuh

SRCS = \
	core/runtime.cu \
	core/ops.cu \
	quant/dequant.cu \
	quant/gemv.cu \
	fp8/fp8_gemv.cu \
	fp8/bf16_gemv.cu \
	fp8/int4_lm_head.cu \
	attention/kv_write.cu \
	attention/paged_decode.cu \
	attention/flash_prefill.cu \
	attention/qsa_index.cu \
	attention/qsa_attn.cu \
	deltanet/decode.cu \
	deltanet/prefill_chunked.cu \
	qwen4/hyper_conn.cu \
	qwen4/ple.cu \
	qwen4/moe_router.cu \
	qwen4/moe_decode.cu \
	qwen4/moe_prefill.cu \
	qwen4/shared_expert.cu

OBJS = $(patsubst %.cu,build/%.o,$(SRCS))

all: build/liborlm_cuda.a

build/%.o: %.cu $(HDRS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/liborlm_cuda.a: $(OBJS)
	$(AR) rcs $@ $(OBJS)

clean:
	rm -rf build
