#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>

namespace problem {
template<class T> __host__ __device__ inline T max_value(T a,T b) { return a>b?a:b; }
template<class T> __host__ __device__ inline T min_value(T a,T b) { return a<b?a:b; }

const double R2 = 2.0;
const double R  = 1.4142135623730951;
const double YS = 1.0;

const double A1 = -1.5, B1 = 1.5;
const double A2 = -1.1, B2 = 1.1;

__host__ __device__ inline double f(double, double)  { return 1.0; }
__host__ __device__ inline double v0(double x, double y) { return ::sin(x + y); }

__host__ __device__ inline bool inD(double x, double y) { return x * x + y * y < R2 && ::fabs(y) < YS; }

__host__ __device__ inline double prim_s(double y) {
    double t = y / R;
    if (t > 1.0) t = 1.0;
    if (t < -1.0) t = -1.0;
    double s = R2 - y * y;
    s = s > 0.0 ? ::sqrt(s) : 0.0;
    return 0.5 * (y * s + R2 * ::asin(t));
}

__host__ __device__ inline double s_of(double y) {
    double s = R2 - y * y;
    return s > 0.0 ? ::sqrt(s) : 0.0;
}

__host__ __device__ inline double area(double xa, double xb, double ya, double yb) {
    ya = max_value(ya, -YS);
    yb = min_value(yb, YS);
    if (yb <= ya || xb <= xa) return 0.0;

    double pts[8];
    int n = 0;
    pts[n++] = ya;
    pts[n++] = yb;
    const double xs[2] = { xa, xb };
    for (int k = 0; k < 2; ++k) {
        double d = R2 - xs[k] * xs[k];
        if (d > 0.0) {
            double yy = ::sqrt(d);
            if (yy > ya && yy < yb) pts[n++] = yy;
            if (-yy > ya && -yy < yb) pts[n++] = -yy;
        }
    }

    for (int k = 1; k < n; ++k) {
        double v = pts[k]; int j = k;
        while (j > 0 && pts[j-1] > v) { pts[j] = pts[j-1]; --j; }
        pts[j] = v;
    }

    double S = 0.0;
    for (int k = 0; k + 1 < n; ++k) {
        double a = pts[k], b = pts[k + 1];
        if (b <= a) continue;
        double ym = 0.5 * (a + b);
        double sm = s_of(ym);
        bool rightIsS = sm < xb;
        bool leftIsS  = -sm > xa;
        double right = rightIsS ? sm : xb;
        double left  = leftIsS ? -sm : xa;
        if (right <= left) continue;
        double Is = prim_s(b) - prim_s(a);
        double len = b - a;
        double IR = rightIsS ? Is : xb * len;
        double IL = leftIsS ? -Is : xa * len;
        S += IR - IL;
    }
    return S;
}

struct Grid {
    int M, N;
    double h1, h2, eps;
    __host__ __device__ Grid(int M_, int N_) : M(M_), N(N_) {
        h1 = (B1 - A1) / M;
        h2 = (B2 - A2) / N;
        double h = max_value(h1, h2);
        eps = h * h;
    }
    __host__ __device__ double x(int i) const { return A1 + i * h1; }
    __host__ __device__ double y(int j) const { return A2 + j * h2; }
};

__host__ __device__ inline void coeffs(const Grid& g, int i, int j, double& Q, double& B, double& Dg) {
    const double h1 = g.h1, h2 = g.h2;
    const double xi = g.x(i), yj = g.y(j);
    const double S = area(xi - 0.5 * h1, xi + 0.5 * h1, yj - 0.5 * h2, yj + 0.5 * h2);
    const double cell = h1 * h2;
    const double frac = S / cell;
    Q = (1.0 - frac) / (g.eps * g.eps);
    if (Q < 0.0) Q = 0.0;
    const double F = frac * f(xi, yj);
    B = F + Q * v0(xi, yj);

    const double ih1 = 1.0 / (h1 * h1), ih2 = 1.0 / (h2 * h2);
    if (i == 1)       B += ih1 * v0(g.x(0), yj);
    if (i == g.M - 1) B += ih1 * v0(g.x(g.M), yj);
    if (j == 1)       B += ih2 * v0(xi, g.y(0));
    if (j == g.N - 1) B += ih2 * v0(xi, g.y(g.N));
    Dg = 2.0 * ih1 + 2.0 * ih2 + Q;
}

}


#include <mpi.h>
#include <cstdio>
using namespace problem;
static void split1d(int n, int p, int rank, int& start, int& cnt) {
    int base = n / p, rem = n % p;
    cnt = base + (rank < rem ? 1 : 0);
    start = rank * base + (rank < rem ? rank : rem);
}

static void domainRange(int n, int parts, int& lo, int& hi) {
    lo = n + 2; hi = 0;
    for (int c = 0; c < parts; ++c) {
        int start, count;
        split1d(n, parts, c, start, count);
        int nodes = count + 1 + (c == parts - 1 ? 1 : 0);
        lo = std::min(lo, nodes); hi = std::max(hi, nodes);
    }
}

static bool chooseGrid(int nx, int ny, int P, int& Px, int& Py) {
    double best = 1e300;
    bool found = false;
    for (int px = 1; px <= P; ++px) {
        if (P % px) continue;
        const int py = P / px;
        if (px > nx || py > ny) continue;
        int xmin, xmax, ymin, ymax;
        domainRange(nx, px, xmin, xmax);
        domainRange(ny, py, ymin, ymax);
        const double rmin = (double)xmin / ymax;
        const double rmax = (double)xmax / ymin;
        if (rmin < 0.5 || rmax > 2.0 || xmax-xmin > 1 || ymax-ymin > 1) continue;
        const double score = std::max(std::fabs(std::log(rmin)), std::fabs(std::log(rmax)));
        if (!found || score < best) {
            found = true; best = score; Px = px; Py = py;
        }
    }
    return found;
}


#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cfloat>
#include <vector>
#include <time.h>

using namespace problem;
#define CU(call) do { cudaError_t e=(call); if(e!=cudaSuccess) { \
    std::fprintf(stderr,"CUDA: %s (%s:%d)\n",cudaGetErrorString(e),__FILE__,__LINE__); \
    MPI_Abort(MPI_COMM_WORLD,20); } } while(0)

static const int THREADS=256;
static double clockNow() { struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9; }
static int blocks(int n) { return std::min(1024,(n+THREADS-1)/THREADS); }

__device__ double shuffle_down(double v,int offset) {
    int lo=__double2loint(v),hi=__double2hiint(v);
#if CUDART_VERSION >= 9000
    lo=__shfl_down_sync(0xffffffffu,lo,offset);
    hi=__shfl_down_sync(0xffffffffu,hi,offset);
#else
    lo=__shfl_down(lo,offset);hi=__shfl_down(hi,offset);
#endif
    return __hiloint2double(hi,lo);
}
__device__ void emit_pair(double a,double b,double2* out) {
    for(int s=16;s;s/=2) { a+=shuffle_down(a,s);b+=shuffle_down(b,s); }
    if((threadIdx.x&31)==0) out[(blockIdx.x*blockDim.x+threadIdx.x)/32]=make_double2(a,b);
}

__global__ void init_coeff(Grid g,int i0,int j0,int nx,int ny,int ld,double* Q,double* B,double* D) {
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<nx*ny;q+=blockDim.x*gridDim.x) {
        int i=q/ny+1,j=q%ny+1,k=i*ld+j;
        coeffs(g,i0+i-1,j0+j-1,Q[k],B[k],D[k]);
    }
}
__global__ void stencil(int nx,int ny,int ld,double a,double b,const double* Q,const double* x,double* y) {
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<nx*ny;q+=blockDim.x*gridDim.x) {
        int k=(q/ny+1)*ld+q%ny+1;
        y[k]=-a*(x[k+ld]-2*x[k]+x[k-ld])-b*(x[k+1]-2*x[k]+x[k-1])+Q[k]*x[k];
    }
}
__global__ void restart_vec(int nx,int ny,int ld,const double* B,const double* D,const double* Aw,
                            double* r,double* z,double* p,double2* out) {
    double sum=0;
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<nx*ny;q+=blockDim.x*gridDim.x) {
        int k=(q/ny+1)*ld+q%ny+1;r[k]=B[k]-Aw[k];z[k]=r[k]/D[k];p[k]=z[k];sum+=z[k]*r[k];
    }
    emit_pair(sum,0,out);
}
__global__ void dot_vec(int nx,int ny,int ld,const double* a,const double* p,double2* out) {
    double aa=0,pp=0;
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<nx*ny;q+=blockDim.x*gridDim.x) {
        int k=(q/ny+1)*ld+q%ny+1;aa+=a[k]*p[k];pp+=p[k]*p[k];
    }
    emit_pair(aa,pp,out);
}
__global__ void update_vec(int nx,int ny,int ld,double alpha,const double* p,const double* Ap,
                           const double* B,const double* D,double* w,double* r,double* z,double2* out) {
    double zr=0,jdot=0;
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<nx*ny;q+=blockDim.x*gridDim.x) {
        int k=(q/ny+1)*ld+q%ny+1;
        w[k]+=alpha*p[k];r[k]-=alpha*Ap[k];z[k]=r[k]/D[k];
        zr+=z[k]*r[k];jdot+=(B[k]+r[k])*w[k];
    }
    emit_pair(zr,jdot,out);
}
__global__ void direction_vec(int nx,int ny,int ld,double beta,const double* z,double* p) {
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<nx*ny;q+=blockDim.x*gridDim.x) {
        int k=(q/ny+1)*ld+q%ny+1;p[k]=z[k]+beta*p[k];
    }
}
__global__ void rollback_vec(int nx,int ny,int ld,double alpha,const double* p,double* w) {
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<nx*ny;q+=blockDim.x*gridDim.x) {
        int k=(q/ny+1)*ld+q%ny+1;w[k]-=alpha*p[k];
    }
}
__global__ void residual_vec(int nx,int ny,int ld,const double* B,const double* Aw,double2* out) {
    double sum=0;
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<nx*ny;q+=blockDim.x*gridDim.x) {
        int k=(q/ny+1)*ld+q%ny+1;double d=B[k]-Aw[k];sum+=d*d;
    }
    emit_pair(sum,0,out);
}
__global__ void reduce_pairs(int n,const double2* in,double2* out) {
    double a=0,b=0;
    for(int q=blockIdx.x*blockDim.x+threadIdx.x;q<n;q+=blockDim.x*gridDim.x) { a+=in[q].x;b+=in[q].y; }
    emit_pair(a,b,out);
}
__global__ void pack_edges(int nx,int ny,int ld,const double* x,double* edges) {
    int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q<ny) { edges[q]=x[ld+q+1];edges[ny+q]=x[nx*ld+q+1]; }
    if(q<nx) { edges[2*ny+q]=x[(q+1)*ld+1];edges[2*ny+nx+q]=x[(q+1)*ld+ny]; }
}
__global__ void unpack_edges(int nx,int ny,int ld,double* x,const double* edges,int W,int E,int S,int N) {
    int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q<ny) { if(W)x[q+1]=edges[q];if(E)x[(nx+1)*ld+q+1]=edges[ny+q]; }
    if(q<nx) { if(S)x[(q+1)*ld]=edges[2*ny+q];if(N)x[(q+1)*ld+ny+1]=edges[2*ny+nx+q]; }
}

enum Phase { INIT, COEFF, STENCIL, RESTART, DOT, UPDATE, DIRECTION, ROLLBACK, PACK,
             REDUCTION, H2D, D2H, MPIHALO, MPIREDUCE, OUTPUT, FINISH, NPHASE };
static const char* names[NPHASE]={"init","coeff","stencil","restart_vector","dot","update",
    "direction","rollback","packing","gpu_reduction","h2d","d2h","mpi_halo","mpi_reduce","output","finalize"};
static double phase[NPHASE]={0};
struct KernelTimer {
    cudaEvent_t a,b;int key;
    KernelTimer(int k):key(k) { CU(cudaEventCreate(&a));CU(cudaEventCreate(&b));CU(cudaEventRecord(a)); }
    ~KernelTimer() { CU(cudaGetLastError());CU(cudaEventRecord(b));CU(cudaEventSynchronize(b));
        float ms;CU(cudaEventElapsedTime(&ms,a,b));phase[key]+=ms*.001;CU(cudaEventDestroy(a));CU(cudaEventDestroy(b)); }
};

struct GPU {
    Grid g;MPI_Comm cart;
    int rank,size,Px,Py,cx,cy,i0,j0,nx,ny,ld,W,E,S,N,nb;
    size_t cells,bytes;
    double *Q,*B,*D,*w,*r,*z,*p,*Ap,*edgeSend,*edgeRecv,*hostSend,*hostRecv;
    double2 *partialA,*partialB;
    GPU(int M,int NN):g(M,NN) {
        double t=MPI_Wtime();MPI_Comm_size(MPI_COMM_WORLD,&size);
        if(!chooseGrid(M-1,NN-1,size,Px,Py)) { std::fprintf(stderr,"Invalid decomposition\n");MPI_Abort(MPI_COMM_WORLD,2); }
        int dims[2]={Px,Py},periods[2]={0,0};MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&cart);
        MPI_Comm_rank(cart,&rank);int coords[2];MPI_Cart_coords(cart,rank,2,coords);cx=coords[0];cy=coords[1];
        MPI_Cart_shift(cart,0,1,&W,&E);MPI_Cart_shift(cart,1,1,&S,&N);
        int sx,sy;split1d(M-1,Px,cx,sx,nx);split1d(NN-1,Py,cy,sy,ny);i0=sx+1;j0=sy+1;
        ld=ny+2;cells=(size_t)(nx+2)*(ny+2);bytes=cells*sizeof(double);nb=blocks(nx*ny);
        MPI_Comm local;MPI_Comm_split_type(cart,MPI_COMM_TYPE_SHARED,rank,MPI_INFO_NULL,&local);
        int localRank;MPI_Comm_rank(local,&localRank);MPI_Comm_free(&local);
        int count;CU(cudaGetDeviceCount(&count));if(count<1)MPI_Abort(cart,21);
        int device=localRank%count;CU(cudaSetDevice(device));
        char pci[64],host[MPI_MAX_PROCESSOR_NAME];int hostlen;
        CU(cudaDeviceGetPCIBusId(pci,sizeof(pci),device));MPI_Get_processor_name(host,&hostlen);
        char binding[256]={0};std::snprintf(binding,sizeof(binding),"%s/%s",host,pci);
        std::vector<char> bindings(256*size);MPI_Allgather(binding,256,MPI_CHAR,&bindings[0],256,MPI_CHAR,cart);
        for(int i=0;i<size;++i)for(int j=0;j<i;++j)if(std::strcmp(&bindings[256*i],&bindings[256*j])==0) {
            std::fprintf(stderr,"Two ranks selected the same GPU\n");MPI_Abort(cart,22);
        }
        cudaDeviceProp prop;CU(cudaGetDeviceProperties(&prop,device));
        if(prop.major<3 || (prop.major==3 && prop.minor<5))MPI_Abort(cart,23);
        size_t freeMem,totalMem;CU(cudaMemGetInfo(&freeMem,&totalMem));
        size_t required=8*bytes+2*(2*nx+2*ny)*sizeof(double)+2*8192*sizeof(double2);
        if(required>(size_t)(freeMem*.92)) { std::fprintf(stderr,"GPU memory requirement too large: %llu\n",(unsigned long long)required);MPI_Abort(cart,24); }
        std::printf("gpu_rank=%d device=%d binding=%s name=%s cc=%d%d bytes=%llu total_bytes=%llu utilization=%.4f\n",
                    rank,device,binding,prop.name,prop.major,prop.minor,(unsigned long long)required,
                    (unsigned long long)totalMem,(double)required/totalMem);
        double** arrays[8]={&Q,&B,&D,&w,&r,&z,&p,&Ap};
        for(int i=0;i<8;++i) { CU(cudaMalloc((void**)arrays[i],bytes));CU(cudaMemset(*arrays[i],0,bytes)); }
        size_t eb=(2*nx+2*ny)*sizeof(double);
        CU(cudaMalloc((void**)&edgeSend,eb));CU(cudaMalloc((void**)&edgeRecv,eb));
        CU(cudaMallocHost((void**)&hostSend,eb));CU(cudaMallocHost((void**)&hostRecv,eb));
        std::memset(hostRecv,0,eb);
        CU(cudaMalloc((void**)&partialA,8192*sizeof(double2)));CU(cudaMalloc((void**)&partialB,8192*sizeof(double2)));
        CU(cudaDeviceSynchronize());phase[INIT]+=MPI_Wtime()-t;
        { KernelTimer timer(COEFF);init_coeff<<<nb,THREADS>>>(g,i0,j0,nx,ny,ld,Q,B,D); }
    }
    void exchange(double* x) {
        int count=2*nx+2*ny;int ne=(std::max(nx,ny)+THREADS-1)/THREADS;
        { KernelTimer timer(PACK);pack_edges<<<ne,THREADS>>>(nx,ny,ld,x,edgeSend); }
        double t=MPI_Wtime();CU(cudaMemcpy(hostSend,edgeSend,count*sizeof(double),cudaMemcpyDeviceToHost));phase[D2H]+=MPI_Wtime()-t;
        t=MPI_Wtime();
        MPI_Sendrecv(hostSend+ny,ny,MPI_DOUBLE,E,0,hostRecv,ny,MPI_DOUBLE,W,0,cart,MPI_STATUS_IGNORE);
        MPI_Sendrecv(hostSend,ny,MPI_DOUBLE,W,1,hostRecv+ny,ny,MPI_DOUBLE,E,1,cart,MPI_STATUS_IGNORE);
        MPI_Sendrecv(hostSend+2*ny+nx,nx,MPI_DOUBLE,N,2,hostRecv+2*ny,nx,MPI_DOUBLE,S,2,cart,MPI_STATUS_IGNORE);
        MPI_Sendrecv(hostSend+2*ny,nx,MPI_DOUBLE,S,3,hostRecv+2*ny+nx,nx,MPI_DOUBLE,N,3,cart,MPI_STATUS_IGNORE);
        phase[MPIHALO]+=MPI_Wtime()-t;
        t=MPI_Wtime();CU(cudaMemcpy(edgeRecv,hostRecv,count*sizeof(double),cudaMemcpyHostToDevice));phase[H2D]+=MPI_Wtime()-t;
        { KernelTimer timer(PACK);unpack_edges<<<ne,THREADS>>>(nx,ny,ld,x,edgeRecv,W!=MPI_PROC_NULL,E!=MPI_PROC_NULL,S!=MPI_PROC_NULL,N!=MPI_PROC_NULL); }
    }
    void apply(double* x) {
        exchange(x);
        KernelTimer timer(STENCIL);stencil<<<nb,THREADS>>>(nx,ny,ld,1/(g.h1*g.h1),1/(g.h2*g.h2),Q,x,Ap);
    }
    double2 sums() {
        int count=nb*THREADS/32;double2* in=partialA;double2* out=partialB;
        { KernelTimer timer(REDUCTION);
          while(count>1) {
              int threads=count<=32?32:THREADS,grid=std::min(1024,(count+threads-1)/threads);
              reduce_pairs<<<grid,threads>>>(count,in,out);count=grid*threads/32;std::swap(in,out);
          }
        }
        double2 local;double t=MPI_Wtime();CU(cudaMemcpy(&local,in,sizeof(local),cudaMemcpyDeviceToHost));phase[D2H]+=MPI_Wtime()-t;
        double a[2]={local.x,local.y},b[2];t=MPI_Wtime();MPI_Allreduce(a,b,2,MPI_DOUBLE,MPI_SUM,cart);phase[MPIREDUCE]+=MPI_Wtime()-t;
        return make_double2(b[0]*g.h1*g.h2,b[1]*g.h1*g.h2);
    }
    double restart() {
        apply(w);
        { KernelTimer timer(RESTART);restart_vec<<<nb,THREADS>>>(nx,ny,ld,B,D,Ap,r,z,p,partialA); }
        return sums().x;
    }
    int solve(double delta,int limit,int& restarts,double& diff) {
        double zr=restart(),previous=0;int it=0,since=0;restarts=0;diff=0;
        while(it<limit) {
            apply(p);
            { KernelTimer timer(DOT);dot_vec<<<nb,THREADS>>>(nx,ny,ld,Ap,p,partialA); }
            double2 scalar=sums();
            if(!(scalar.x>0) || scalar.x>DBL_MAX || !(zr>0) || zr>DBL_MAX)MPI_Abort(cart,25);
            double alpha=zr/scalar.x,pp=scalar.y;
            { KernelTimer timer(UPDATE);update_vec<<<nb,THREADS>>>(nx,ny,ld,alpha,p,Ap,B,D,w,r,z,partialA); }
            double2 next=sums();double J=-.5*next.y;++it;++since;diff=::fabs(alpha)*::sqrt(pp);
            if(J>previous+1e-12*::fabs(previous) && since>1) {
                { KernelTimer timer(ROLLBACK);rollback_vec<<<nb,THREADS>>>(nx,ny,ld,alpha,p,w); }
                ++restarts;zr=restart();since=0;continue;
            }
            previous=J;if(diff<delta)break;if(next.x==0){diff=0;break;}
            double beta=next.x/zr;zr=next.x;
            { KernelTimer timer(DIRECTION);direction_vec<<<nb,THREADS>>>(nx,ny,ld,beta,z,p); }
        }
        return it;
    }
    double residual() {
        apply(w);
        { KernelTimer timer(DOT);residual_vec<<<nb,THREADS>>>(nx,ny,ld,B,Ap,partialA); }
        return ::sqrt(sums().x);
    }
    void write(const char* name) {
        double t=MPI_Wtime();std::vector<double> allLocal(cells);CU(cudaMemcpy(&allLocal[0],w,bytes,cudaMemcpyDeviceToHost));phase[D2H]+=MPI_Wtime()-t;
        t=MPI_Wtime();std::vector<double> blk((size_t)nx*ny);
        for(int i=1;i<=nx;++i)for(int j=1;j<=ny;++j)blk[(size_t)(i-1)*ny+j-1]=allLocal[(size_t)i*ld+j];
        int hdr[4]={i0,j0,nx,ny};
        if(rank) { MPI_Send(hdr,4,MPI_INT,0,10,cart);MPI_Send(&blk[0],nx*ny,MPI_DOUBLE,0,11,cart); }
        else {
            std::vector<double> all((size_t)(g.M+1)*(g.N+1),0);
            for(int src=0;src<size;++src) {
                int h[4];std::vector<double> b;
                if(src==0){for(int k=0;k<4;++k)h[k]=hdr[k];b=blk;}
                else { MPI_Recv(h,4,MPI_INT,src,10,cart,MPI_STATUS_IGNORE);b.resize((size_t)h[2]*h[3]);MPI_Recv(&b[0],h[2]*h[3],MPI_DOUBLE,src,11,cart,MPI_STATUS_IGNORE); }
                for(int i=0;i<h[2];++i)for(int j=0;j<h[3];++j)all[(size_t)(h[0]+i)*(g.N+1)+h[1]+j]=b[(size_t)i*h[3]+j];
            }
            FILE* f=std::fopen(name,"w");if(!f)MPI_Abort(cart,26);std::fprintf(f,"# M=%d N=%d\n",g.M,g.N);
            for(int i=0;i<=g.M;++i)for(int j=0;j<=g.N;++j){double x=g.x(i),y=g.y(j);double val=(i==0||j==0||i==g.M||j==g.N)?v0(x,y):all[(size_t)i*(g.N+1)+j];std::fprintf(f,"%.6f %.6f %.16e %d\n",x,y,val,inD(x,y)?1:0);}
            std::fclose(f);
        }
        phase[OUTPUT]+=MPI_Wtime()-t;
    }
    void release() {
        double t=MPI_Wtime();
        double* arrays[8]={Q,B,D,w,r,z,p,Ap};for(int i=0;i<8;++i)CU(cudaFree(arrays[i]));
        CU(cudaFree(edgeSend));CU(cudaFree(edgeRecv));CU(cudaFree(partialA));CU(cudaFree(partialB));
        CU(cudaFreeHost(hostSend));CU(cudaFreeHost(hostRecv));phase[FINISH]+=MPI_Wtime()-t;
    }
};

int main(int argc,char** argv) {
    double lifecycleStart=clockNow();MPI_Init(&argc,&argv);double mpiInit=clockNow()-lifecycleStart;
    int rank;MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    if(argc<3){if(!rank)std::fprintf(stderr,"usage: M N [delta] [file|-] [benchmark_steps]\n");MPI_Finalize();return 1;}
    int M=std::atoi(argv[1]),N=std::atoi(argv[2]);double delta=argc>3?std::atof(argv[3]):1e-6;
    int steps=argc>5?std::atoi(argv[5]):0;
    if(M<2||N<2||M>50000||N>50000||(long long)(M+1)*(N+1)>1000000000LL||!(delta>0)||delta>1||steps<0||steps>(M-1)*(N-1))MPI_Abort(MPI_COMM_WORLD,27);
    MPI_Barrier(MPI_COMM_WORLD);double t=MPI_Wtime();GPU solver(M,N);
    int restarts=0;double diff=0;int iterations=solver.solve(delta,steps?steps:(M-1)*(N-1),restarts,diff);
    CU(cudaDeviceSynchronize());MPI_Barrier(solver.cart);double elapsed=MPI_Wtime()-t,maxTime;
    MPI_Reduce(&elapsed,&maxTime,1,MPI_DOUBLE,MPI_MAX,0,solver.cart);
    double solvePhases[NPHASE];for(int i=0;i<NPHASE;++i)solvePhases[i]=phase[i];
    t=MPI_Wtime();double res=solver.residual();double validation=MPI_Wtime()-t;
    if(argc>4&&std::strcmp(argv[4],"-")!=0)solver.write(argv[4]);
    solver.release();double maximum[NPHASE];MPI_Reduce(phase,maximum,NPHASE,MPI_DOUBLE,MPI_MAX,0,solver.cart);
    double solveMaximum[NPHASE];MPI_Reduce(solvePhases,solveMaximum,NPHASE,MPI_DOUBLE,MPI_MAX,0,solver.cart);
    if(!rank) {
        std::printf("mode=cuda procs=%d threads=1 grid=%dx%d\n",solver.size,solver.Px,solver.Py);
        std::printf("M=%d N=%d delta=%.1e iters=%d restarts=%d time=%.6f s last_diff=%.6e residual=%.6e\n",M,N,delta,iterations,restarts,maxTime,diff,res);
        for(int i=0;i<NPHASE;++i)std::printf("phase_%s=%.9f solve_%s=%.9f\n",names[i],maximum[i],names[i],solveMaximum[i]);
        std::printf("benchmark=%d converged=%d validation=%.9f\n",steps>0,diff<delta,validation);
    }
    MPI_Comm_free(&solver.cart);double finalizeStart=clockNow();MPI_Finalize();
    if(!rank)std::printf("mpi_init=%.9f mpi_finalize=%.9f lifecycle=%.9f\n",mpiInit,clockNow()-finalizeStart,clockNow()-lifecycleStart);
    return (diff<delta||steps>0)?0:2;
}
