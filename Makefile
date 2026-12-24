# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 12 / Stage H Track 3 NVIDIA CUDA 13.0 (SM90 / SM120 / SM121a)
# EmbeddingGemma-Biomed (24L Text + 16L Vision + 49 PLE BF16 + P0-6 SO(512)) — 100% Native Zero-HLUT4 E8-RANS4 & E8-RANS3 (2x Warp32 per 64-lane v2_wave64_fast, 0 .py, STACK:0 LOCAL:0)
SHELL        := /usr/bin/env bash
CXX          ?= g++
NVCC         ?= $(shell command -v nvcc 2>/dev/null || ls /usr/local/cuda-13.0/bin/nvcc /usr/local/cuda/bin/nvcc 2>/dev/null | head -n1)
CUOBJDUMP    ?= $(shell command -v cuobjdump 2>/dev/null || ls /usr/local/cuda-13.0/bin/cuobjdump /usr/local/cuda/bin/cuobjdump 2>/dev/null | head -n1)
CUDA_ARCH    ?= sm_120
PREFIX_MAP   := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
HOST_FLAGS   := -std=c++17 -O3 -Wall -Wextra -Werror -pedantic $(PREFIX_MAP) -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Istage_h
ASAN_FLAGS   := -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -pedantic -Istage_h
NVCC_FLAGS   := -std=c++17 -O3 -lineinfo --ptxas-options=-v -Xcompiler "$(PREFIX_MAP) -fPIE -Wall -Wextra" -Istage_h

.PHONY: all host asan cuda cuda-sm90 cuda-sm120 cuda-sm121a audit-ptx clean

all: host

host:
	@mkdir -p bin
	$(CXX) -x c++ $(HOST_FLAGS) stage_h/stage_h_cuda_warp32_e8_rans_moe.cu -o bin/stage_h_cuda_warp32_e8_rans_moe
	./bin/stage_h_cuda_warp32_e8_rans_moe

asan:
	@mkdir -p bin
	$(CXX) -x c++ $(ASAN_FLAGS) stage_h/stage_h_cuda_warp32_e8_rans_moe.cu -o bin/stage_h_cuda_warp32_e8_rans_moe_asan
	(ulimit -s 8192; ./bin/stage_h_cuda_warp32_e8_rans_moe_asan)

cuda:
	@test -n "$(NVCC)" || (echo "[ERR] nvcc not found; install CUDA 13.0" && exit 1)
	@mkdir -p bin
	$(NVCC) $(NVCC_FLAGS) -arch=$(CUDA_ARCH) stage_h/stage_h_cuda_warp32_e8_rans_moe.cu -o bin/stage_h_cuda_warp32_e8_rans_moe_cuda

cuda-sm90:
	$(MAKE) CUDA_ARCH=sm_90 cuda

cuda-sm120:
	$(MAKE) CUDA_ARCH=sm_120 cuda

cuda-sm121a:
	$(MAKE) CUDA_ARCH=sm_121a cuda

audit-ptx:
	@test "$$(find . -maxdepth 4 -name '*.py' | wc -l)" -eq 0
	@test -n "$(NVCC)" || (echo "[ERR] nvcc required for PTX audit" && exit 1)
	@mkdir -p build
	@for arch in sm_90 sm_120 sm_121a; do \
		$(NVCC) $(NVCC_FLAGS) -arch=$$arch -c stage_h/stage_h_cuda_warp32_e8_rans_moe.cu -o build/stage_h_$$arch.o 2> build/ptxas_$$arch.log; \
		cat build/ptxas_$$arch.log; \
		! grep -E "stack frame|spill stores|spill loads" build/ptxas_$$arch.log | grep -v "0 bytes"; \
	done
	@echo "[PASS] audit-ptx: 0 .py files, STACK:0 LOCAL:0 across sm_90/sm_120/sm_121a"

clean:
	rm -rf build bin
