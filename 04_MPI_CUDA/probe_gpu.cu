#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);int rank;MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    int n=0;cudaError_t e=cudaGetDeviceCount(&n);
    if(e!=cudaSuccess||n<1){std::fprintf(stderr,"No usable CUDA device: %s\n",cudaGetErrorString(e));MPI_Abort(MPI_COMM_WORLD,1);}
    for(int i=0;i<n;++i){cudaDeviceProp p;cudaSetDevice(i);cudaGetDeviceProperties(&p,i);
        size_t freeB,totalB;cudaMemGetInfo(&freeB,&totalB);
        std::printf("GPU_PROBE rank=%d device=%d cc=%d%d free_bytes=%llu total_bytes=%llu name=%s\n",
                    rank,i,p.major,p.minor,(unsigned long long)freeB,(unsigned long long)totalB,p.name);
    }
    int driver=0,runtime=0;cudaDriverGetVersion(&driver);cudaRuntimeGetVersion(&runtime);
    if(!rank)std::printf("cuda_driver=%d cuda_runtime=%d visible=%d\n",driver,runtime,n);
    MPI_Finalize();return 0;
}
