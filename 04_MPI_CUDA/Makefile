ARCH ?= sm_60
HOST_COMP ?= mpicc
MPICXX ?= mpicxx
CXX = $(MPICXX)
NVCC ?= nvcc
CXXFLAGS = -O3 -std=c++98
OMPFLAG ?= -fopenmp
NVFLAGS = -O3 -std=c++11 --fmad=false -arch=$(ARCH) -ccbin=$(HOST_COMP)
CUDA_ROOT ?= $(shell dirname $$(dirname $$(readlink -f $$(command -v $(NVCC)))))
CUDA_LIBDIR ?= $(patsubst %/libcudart.so,%,$(firstword $(wildcard $(CUDA_ROOT)/lib64/libcudart.so $(CUDA_ROOT)/targets/ppc64le-linux/lib/libcudart.so $(CUDA_ROOT)/lib/libcudart.so)))
CUDA_LDLIBS = -L$(CUDA_LIBDIR) -Wl,-rpath,$(CUDA_LIBDIR) -lcudart

all: poisson_serial poisson_omp poisson_mpi_profile poisson_hybrid

poisson_serial: poisson_serial.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

poisson_mpi_profile: poisson_mpi_profile.cpp
	$(MPICXX) $(CXXFLAGS) -o $@ $<

poisson_hybrid: poisson_hybrid.cpp
	$(MPICXX) $(CXXFLAGS) $(OMPFLAG) -o $@ $<

poisson_omp: poisson_omp.cpp
	$(CXX) $(CXXFLAGS) $(OMPFLAG) -o $@ $<

cuda: poisson_cuda probe_gpu

poisson_cuda: poisson_cuda.o Makefile
	@test -n "$(CUDA_LIBDIR)" || (echo "CUDA runtime library not found; set CUDA_LIBDIR"; exit 1)
	$(MPICXX) -o $@ poisson_cuda.o $(CUDA_LDLIBS)

poisson_cuda.o: poisson_cuda.cu Makefile
	$(NVCC) $(NVFLAGS) -c -o $@ $<

probe_gpu: probe_gpu.o Makefile
	@test -n "$(CUDA_LIBDIR)" || (echo "CUDA runtime library not found; set CUDA_LIBDIR"; exit 1)
	$(MPICXX) -o $@ probe_gpu.o $(CUDA_LDLIBS)

probe_gpu.o: probe_gpu.cu Makefile
	$(NVCC) $(NVFLAGS) -c -o $@ $<

.PHONY: all cuda
