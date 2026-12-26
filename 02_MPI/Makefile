CXX = mpicxx
CXXFLAGS = -O3 -std=c++98

all: poisson_seq poisson_mpi

poisson_seq: poisson_seq.cpp
	$(CXX) $(CXXFLAGS) -o $@ poisson_seq.cpp

poisson_mpi: poisson_mpi.cpp
	$(CXX) $(CXXFLAGS) -o $@ poisson_mpi.cpp
