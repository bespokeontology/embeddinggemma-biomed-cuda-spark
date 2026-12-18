# SPDX-License-Identifier: Apache-2.0
# Pure-C++17 host build + optional CUDA 13.0 build for embeddinggemma-biomed Track 3:
#   NVIDIA Blackwell RTX PRO 6000 (x86_64, sm_120) and DGX Spark GB10 (aarch64, sm_121a).
# The host build never requires nvcc. CUDA code is compiled only when nvcc is found or `make cuda`
# is requested. No Python, no build artifacts in the source tree (build/, bin/, bin_net/ are
# created on demand and removed by `make clean`).

CXX ?= g++
NVCC ?= $(shell command -v nvcc 2>/dev/null || ls /usr/local/cuda-13.0/bin/nvcc /usr/local/cuda/bin/nvcc 2>/dev/null | head -n1)
CUOBJDUMP ?= $(shell command -v cuobjdump 2>/dev/null || ls /usr/local/cuda-13.0/bin/cuobjdump /usr/local/cuda/bin/cuobjdump 2>/dev/null | head -n1)
HOST_ARCH ?= $(shell $(CXX) -dumpmachine 2>/dev/null || uname -m)

CUDA_HOME ?= $(shell if [ -n "$(NVCC)" ]; then dirname "$$(dirname "$(NVCC)")"; elif [ -d /usr/local/cuda-13.0 ]; then echo /usr/local/cuda-13.0; else echo /usr/local/cuda; fi)
ENABLE_CUDA ?= $(if $(NVCC),1,0)

# Reproducible-build timestamp pin (SHA-512(Build_A) == SHA-512(Build_B)).
export SOURCE_DATE_EPOCH := 1765152000

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
BASE_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror $(PREFIX_MAP) -Isrc -Icuda -pthread

ifeq ($(findstring aarch64,$(HOST_ARCH)),)
  ARCH_FLAGS := -msse4.2
else
  ARCH_FLAGS := -march=armv8.2-a+crc
endif

CXXFLAGS := $(BASE_CXXFLAGS) $(ARCH_FLAGS)
PIE_LD   := -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1
LDFLAGS  := $(PIE_LD) -pthread -lz

# CUDA targets: RTX PRO 6000 Blackwell = sm_120; DGX Spark GB10 = sm_121a.
# The gencode pair below is the multi-target equivalent of -arch=sm_120 and -arch=sm_121a:
#   -gencode arch=compute_120,code=sm_120  == -arch=sm_120  (RTX PRO 6000 Blackwell)
#   -gencode arch=compute_121a,code=sm_121a == -arch=sm_121a (DGX Spark GB10)
# `make audit-ptx` compiles each target separately with literal -arch=sm_120 / -arch=sm_121a.
CUDA_GENCODE ?= -gencode arch=compute_120,code=sm_120 -gencode arch=compute_121a,code=sm_121a
NVCCFLAGS := -std=c++17 -O3 -lineinfo --ptxas-options=-v \
             -Xcompiler "$(PREFIX_MAP) -fPIE -Wall -Wextra -Werror" \
             -DEG_ENABLE_CUDA=1 -Isrc -Icuda $(CUDA_GENCODE)

ifeq ($(ENABLE_CUDA),1)
  CUDA_OBJS     := build/eg_wht128_kernels.o build/eg_cuda_backend.o
  CUDA_LDFLAGS  := -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart
  FE_BACKEND_OBJ := build/eg_cuda_backend.o
  FE_EXTRA_OBJS := build/eg_wht128_kernels.o
else
  CUDA_OBJS     :=
  CUDA_LDFLAGS  :=
  FE_BACKEND_OBJ := build/eg_wht128_kernels_stub.o
  FE_EXTRA_OBJS :=
endif

BUILD := build
BIN   := bin
BIN_NET := bin_net

HOST_OBJS := build/eg_spark_runtime.o build/eg_sc_canonical_serializer.o

BINS := $(BIN)/eg_cuda_spark_fe \
        $(BIN)/eg_cuda_offline_verify \
        $(BIN)/eg_sc_parity_test \
        $(BIN_NET)/eg_hf_pull

.PHONY: all host cuda audit-ptx repro-check verify clean dirs

all: dirs $(BINS)

host: dirs
	$(MAKE) ENABLE_CUDA=0 $(BINS)

cuda: dirs
	@test -n "$(NVCC)" || (echo "[ERR] nvcc not found; install CUDA 13.0 or pass NVCC=..." && exit 1)
	$(MAKE) ENABLE_CUDA=1 $(BINS)

dirs:
	@mkdir -p $(BUILD) $(BIN) $(BIN_NET)

# ---------------------------------------------------------------------------
# Host objects (always compiled with g++ and EG_ENABLE_CUDA=0)
# ---------------------------------------------------------------------------
$(BUILD)/eg_spark_runtime.o: src/eg_spark_runtime.cpp src/eg_spark_runtime.hpp | dirs
	$(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=0 -c $< -o $@

$(BUILD)/eg_sc_canonical_serializer.o: src/eg_sc_canonical_serializer.cpp src/eg_sc_canonical_serializer.hpp | dirs
	$(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=0 -c $< -o $@

$(BUILD)/eg_wht128_kernels_stub.o: cuda/eg_wht128_kernels_stub.cpp cuda/eg_wht128_kernels.cuh src/eg_cuda_backend.hpp src/eg_image.hpp | dirs
	$(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=0 -c $< -o $@

# ---------------------------------------------------------------------------
# CUDA objects (only built when ENABLE_CUDA=1)
# ---------------------------------------------------------------------------
$(BUILD)/eg_wht128_kernels.o: cuda/eg_wht128_kernels.cu cuda/eg_wht128_kernels.cuh | dirs
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/eg_cuda_backend.o: cuda/eg_cuda_backend.cu cuda/eg_cuda_runtime.cuh cuda/eg_wht128_kernels.cuh src/eg_cuda_backend.hpp src/eg_spark_runtime.hpp src/eg_hlut4.hpp | dirs
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

# ---------------------------------------------------------------------------
# Binaries
# ---------------------------------------------------------------------------
$(BIN)/eg_cuda_spark_fe: src/eg_cuda_spark_fe.cpp $(HOST_OBJS) $(FE_BACKEND_OBJ) $(FE_EXTRA_OBJS) | dirs
	$(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=$(ENABLE_CUDA) -Isrc -Icuda $< $(HOST_OBJS) $(FE_BACKEND_OBJ) $(FE_EXTRA_OBJS) -o $@ $(LDFLAGS) $(CUDA_LDFLAGS)

# The offline verifier is always a CPU-only host tool; it links the host stub backend.
$(BIN)/eg_cuda_offline_verify: tools/eg_cuda_offline_verify.cpp $(HOST_OBJS) build/eg_wht128_kernels_stub.o src/eg_platform_crc32.hpp src/eg_http_guards.hpp src/eg_hlut4.hpp src/fips205_slh_dsa_sha2_256s.hpp src/eg_spark_runtime.hpp | dirs
	$(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=0 -Isrc -Icuda $< $(HOST_OBJS) build/eg_wht128_kernels_stub.o -o $@ $(LDFLAGS)

$(BIN)/eg_sc_parity_test: src/eg_sc_parity_test.cpp build/eg_sc_canonical_serializer.o src/eg_sc_canonical_serializer.hpp | dirs
	$(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=0 -Isrc $< build/eg_sc_canonical_serializer.o -o $@ $(PIE_LD) -pthread

# Network helper is kept out of bin/ so the offline binaries stay network-free.
$(BIN_NET)/eg_hf_pull: tools/eg_hf_pull.cpp | dirs
	$(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=0 -Isrc $< -o $@ $(PIE_LD) -pthread

# ---------------------------------------------------------------------------
# PTXAS resource audit (requires nvcc; run on a CUDA 13.0 host)
# ---------------------------------------------------------------------------
audit-ptx: dirs
	@test -n "$(NVCC)" || (echo "[ERR] nvcc not found; PTXAS resource audit requires CUDA 13.0" && exit 1)
	@echo "=== Checking zero .py files in the source tree ==="
	@test "$$(find . -maxdepth 4 -name '*.py' | wc -l)" -eq 0
	@echo "=== Auditing sm_120 (RTX PRO 6000) ==="
	@$(NVCC) -std=c++17 -O3 --ptxas-options=-v -Xptxas -v -arch=sm_120 \
	  -DEG_ENABLE_CUDA=1 -Isrc -Icuda -c cuda/eg_wht128_kernels.cu -o $(BUILD)/eg_wht128_kernels_sm120.o \
	  2> $(BUILD)/ptxas_sm120.log
	@cat $(BUILD)/ptxas_sm120.log
	@echo "=== Auditing sm_121a (DGX Spark GB10) ==="
	@$(NVCC) -std=c++17 -O3 --ptxas-options=-v -Xptxas -v -arch=sm_121a \
	  -DEG_ENABLE_CUDA=1 -Isrc -Icuda -c cuda/eg_wht128_kernels.cu -o $(BUILD)/eg_wht128_kernels_sm121a.o \
	  2> $(BUILD)/ptxas_sm121a.log
	@cat $(BUILD)/ptxas_sm121a.log
	@for arch in sm120 sm121a; do \
	  log=$(BUILD)/ptxas_$$arch.log; \
	  zero=$$(grep -c '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' $$log || true); \
	  smem=$$(grep -c '0 bytes smem' $$log || true); \
	  echo "[AUDIT-PTX] $$arch zero_stack_spill_lines=$$zero zero_smem_lines=$$smem"; \
	  test "$$zero" -ge 3; \
	  test "$$smem" -ge 3; \
	  ! grep -E 'stack frame|spill stores|spill loads' $$log | grep -v '0 bytes'; \
	done
	@echo "[PASS] audit-ptx: 0 stack frame, 0 spill stores, 0 spill loads, 0 smem on sm_120 and sm_121a"
	@rm -f $(BUILD)/eg_wht128_kernels_sm120.o $(BUILD)/eg_wht128_kernels_sm121a.o

# ---------------------------------------------------------------------------
# Reproducible build check (host-only, no nvcc required)
# ---------------------------------------------------------------------------
repro-check: dirs
	@set -e; \
	mkdir -p /dev/shm/eg_repro_a /dev/shm/eg_repro_b; \
	for t in eg_cuda_offline_verify eg_sc_parity_test eg_cuda_spark_fe eg_hf_pull; do \
	  for side in a b; do \
	    out=/dev/shm/eg_repro_$$side/$$t; \
	    case $$t in \
	      eg_cuda_offline_verify) \
	        $(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=0 -Isrc -Icuda tools/eg_cuda_offline_verify.cpp \
	          src/eg_spark_runtime.cpp src/eg_sc_canonical_serializer.cpp cuda/eg_wht128_kernels_stub.cpp \
	          -o $$out $(PIE_LD) -pthread -lz ;; \
	      eg_sc_parity_test) \
	        $(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=0 -Isrc src/eg_sc_parity_test.cpp \
	          src/eg_sc_canonical_serializer.cpp -o $$out $(PIE_LD) -pthread ;; \
	      eg_cuda_spark_fe) \
	        $(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=0 -Isrc -Icuda src/eg_cuda_spark_fe.cpp \
	          src/eg_spark_runtime.cpp src/eg_sc_canonical_serializer.cpp cuda/eg_wht128_kernels_stub.cpp \
	          -o $$out $(PIE_LD) -pthread -lz ;; \
	      eg_hf_pull) \
	        $(CXX) $(CXXFLAGS) -DEG_ENABLE_CUDA=0 -Isrc tools/eg_hf_pull.cpp \
	          -o $$out $(PIE_LD) -pthread ;; \
	    esac; \
	  done; \
	  ha=$$(sha512sum /dev/shm/eg_repro_a/$$t | awk '{print $$1}'); \
	  hb=$$(sha512sum /dev/shm/eg_repro_b/$$t | awk '{print $$1}'); \
	  test "$$ha" = "$$hb"; \
	  echo "[REPRO-CHECK PASS] $$t SHA512(Build_A)==SHA512(Build_B)=$$ha"; \
	done; \
	rm -rf /dev/shm/eg_repro_a /dev/shm/eg_repro_b

# ---------------------------------------------------------------------------
# Local CPU-only verification
# ---------------------------------------------------------------------------
verify: all
	@mkdir -p receipts
	@if [ -n "$${ST_PATH:-}" ]; then \
	  ./$(BIN)/eg_cuda_offline_verify --safetensors "$$ST_PATH" --json receipts/eg_cuda_offline_verify_receipt.json; \
	else \
	  ./$(BIN)/eg_cuda_offline_verify --json receipts/eg_cuda_offline_verify_receipt.json; \
	fi
	./$(BIN)/eg_sc_parity_test --canonical-genes fixtures/canonical_genes.tsv --json-out receipts/eg_sc_parity_receipt.json
	./$(BIN)/eg_cuda_spark_fe --self-test-guards

clean:
	rm -rf $(BUILD) $(BIN) $(BIN_NET)
