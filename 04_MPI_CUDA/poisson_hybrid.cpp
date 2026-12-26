#include <cmath>
#include <algorithm>

namespace problem {

const double R2 = 2.0;
const double R  = 1.4142135623730951;
const double YS = 1.0;

const double A1 = -1.5, B1 = 1.5;
const double A2 = -1.1, B2 = 1.1;

inline double f(double, double)  { return 1.0; }
inline double v0(double x, double y) { return std::sin(x + y); }

inline bool inD(double x, double y) { return x * x + y * y < R2 && std::fabs(y) < YS; }

inline double prim_s(double y) {
    double t = y / R;
    if (t > 1.0) t = 1.0;
    if (t < -1.0) t = -1.0;
    double s = R2 - y * y;
    s = s > 0.0 ? std::sqrt(s) : 0.0;
    return 0.5 * (y * s + R2 * std::asin(t));
}

inline double s_of(double y) {
    double s = R2 - y * y;
    return s > 0.0 ? std::sqrt(s) : 0.0;
}

inline double area(double xa, double xb, double ya, double yb) {
    ya = std::max(ya, -YS);
    yb = std::min(yb, YS);
    if (yb <= ya || xb <= xa) return 0.0;

    double pts[8];
    int n = 0;
    pts[n++] = ya;
    pts[n++] = yb;
    const double xs[2] = { xa, xb };
    for (int k = 0; k < 2; ++k) {
        double d = R2 - xs[k] * xs[k];
        if (d > 0.0) {
            double yy = std::sqrt(d);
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
    Grid(int M_, int N_) : M(M_), N(N_) {
        h1 = (B1 - A1) / M;
        h2 = (B2 - A2) / N;
        double h = std::max(h1, h2);
        eps = h * h;
    }
    double x(int i) const { return A1 + i * h1; }
    double y(int j) const { return A2 + j * h2; }
};

inline void coeffs(const Grid& g, int i, int j, double& Q, double& B, double& Dg) {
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
#include <omp.h>

enum Part { COEFF, STENCIL, RESTART_VEC, DOT, UPDATE, ROLLBACK, DIRECTION,
            PACK, HALO, REDUCE, ALLOC, OUTPUT, VALIDATE, COUNT };
static double parts[COUNT] = {0};
static const char* partNames[COUNT] = {"coeff", "stencil", "restart_vector", "dot",
    "update", "rollback", "direction", "packing", "mpi_halo", "mpi_reduce",
    "allocation", "output", "validation"};
struct Scope {
    int part; double t;
    Scope(int p) : part(p), t(omp_get_wtime()) {}
    ~Scope() { parts[part] += omp_get_wtime()-t; }
};

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <vector>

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

struct Local {
    Grid g;
    int M, N;
    MPI_Comm cart;
    int rank, size, Px, Py, cx, cy;
    int nbW, nbE, nbS, nbN;
    int i0, nx, j0, ny;
    int ld;
    std::vector<double> Q, B, Dg, w, r, z, p, Ap;
    std::vector<double> sendSouth, sendNorth, recvSouth, recvNorth;

    Local(int M_, int N_, MPI_Comm comm) : g(M_, N_), M(M_), N(N_) {
        MPI_Comm_size(comm, &size);
        int nxAll = M - 1, nyAll = N - 1;
        Px = 1; Py = size;
        int wr; MPI_Comm_rank(comm, &wr);
        if (!chooseGrid(nxAll, nyAll, size, Px, Py)) {
            if (wr == 0) std::fprintf(stderr, "No valid nonempty decomposition for M=%d N=%d P=%d\n", M, N, size);
            MPI_Abort(comm, 2);
        }
        int dims[2] = { Px, Py }, periods[2] = { 0, 0 };
        MPI_Cart_create(comm, 2, dims, periods, 0, &cart);
        MPI_Comm_rank(cart, &rank);
        int coords[2];
        MPI_Cart_coords(cart, rank, 2, coords);
        cx = coords[0]; cy = coords[1];
        MPI_Cart_shift(cart, 0, 1, &nbW, &nbE);
        MPI_Cart_shift(cart, 1, 1, &nbS, &nbN);

        int sx, sy;
        split1d(nxAll, Px, cx, sx, nx);
        split1d(nyAll, Py, cy, sy, ny);
        i0 = sx + 1; j0 = sy + 1;
        ld = ny + 2;
        size_t sz = (size_t)(nx + 2) * (ny + 2);
        Q.assign(sz, 0.0); B.assign(sz, 0.0); Dg.assign(sz, 1.0);
        w.assign(sz, 0.0); r.assign(sz, 0.0); z.assign(sz, 0.0);
        p.assign(sz, 0.0); Ap.assign(sz, 0.0);
        sendSouth.resize(nx); sendNorth.resize(nx); recvSouth.resize(nx); recvNorth.resize(nx);
    }

    inline int idx(int li, int lj) const { return li * ld + lj; }

    void init() {
        { Scope watch(COEFF);
#pragma omp parallel for schedule(static)
for (int li = 1; li <= nx; ++li)
            for (int lj = 1; lj <= ny; ++lj) {
                double q, b, d;
                coeffs(g, i0 + li - 1, j0 + lj - 1, q, b, d);
                int k = idx(li, lj);
                Q[k] = q; B[k] = b; Dg[k] = d;
            }
}
    }

    void exchange(std::vector<double>& x) {
        double* X = &x[0];

        { Scope watch(HALO); MPI_Sendrecv(X + idx(nx, 1), ny, MPI_DOUBLE, nbE, 0,
                     X + idx(0, 1),  ny, MPI_DOUBLE, nbW, 0, cart, MPI_STATUS_IGNORE); }
        { Scope watch(HALO); MPI_Sendrecv(X + idx(1, 1),      ny, MPI_DOUBLE, nbW, 1,
                     X + idx(nx + 1, 1), ny, MPI_DOUBLE, nbE, 1, cart, MPI_STATUS_IGNORE); }

        for (int li = 1; li <= nx; ++li) { sendNorth[li - 1] = X[idx(li, ny)]; sendSouth[li - 1] = X[idx(li, 1)]; }
        { Scope watch(HALO); MPI_Sendrecv(&sendNorth[0], nx, MPI_DOUBLE, nbN, 2,
                     &recvSouth[0], nx, MPI_DOUBLE, nbS, 2, cart, MPI_STATUS_IGNORE); }
        { Scope watch(HALO); MPI_Sendrecv(&sendSouth[0], nx, MPI_DOUBLE, nbS, 3,
                     &recvNorth[0], nx, MPI_DOUBLE, nbN, 3, cart, MPI_STATUS_IGNORE); }
        if (nbS != MPI_PROC_NULL) for (int li = 1; li <= nx; ++li) X[idx(li, 0)] = recvSouth[li - 1];
        if (nbN != MPI_PROC_NULL) for (int li = 1; li <= nx; ++li) X[idx(li, ny + 1)] = recvNorth[li - 1];
    }

    int checkHalo() {
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j)
                w[idx(i,j)] = (double)(i0+i-1) * (N+1) + j0+j-1;
        exchange(w);
        int errors = 0;
        for (int j = 1; j <= ny; ++j) {
            double west = nbW == MPI_PROC_NULL ? 0.0 : (double)(i0-1)*(N+1)+j0+j-1;
            double east = nbE == MPI_PROC_NULL ? 0.0 : (double)(i0+nx)*(N+1)+j0+j-1;
            if (w[idx(0,j)] != west) ++errors;
            if (w[idx(nx+1,j)] != east) ++errors;
        }
        for (int i = 1; i <= nx; ++i) {
            double south = nbS == MPI_PROC_NULL ? 0.0 : (double)(i0+i-1)*(N+1)+j0-1;
            double north = nbN == MPI_PROC_NULL ? 0.0 : (double)(i0+i-1)*(N+1)+j0+ny;
            if (w[idx(i,0)] != south) ++errors;
            if (w[idx(i,ny+1)] != north) ++errors;
        }
        int total = 0;
        { Scope watch(REDUCE); MPI_Allreduce(&errors, &total, 1, MPI_INT, MPI_SUM, cart); }
        return total;
    }

    void applyA(std::vector<double>& x, std::vector<double>& y) {
        exchange(x);
        const double ih1 = 1.0 / (g.h1 * g.h1), ih2 = 1.0 / (g.h2 * g.h2);
        const double* X = &x[0];
        double* Y = &y[0];
        const int L = ld;
        { Scope watch(STENCIL);
#pragma omp parallel for schedule(static)
for (int li = 1; li <= nx; ++li)
            for (int lj = 1; lj <= ny; ++lj) {
                int k = li * L + lj;
                Y[k] = -ih1 * (X[k + L] - 2.0 * X[k] + X[k - L])
                       -ih2 * (X[k + 1] - 2.0 * X[k] + X[k - 1])
                       + Q[k] * X[k];
            }
}
    }

    double restart() {
        applyA(w, Ap);
        double s = 0.0;
        { Scope watch(RESTART_VEC);
#pragma omp parallel for schedule(static) reduction(+:s)
for (int li = 1; li <= nx; ++li)
            for (int lj = 1; lj <= ny; ++lj) {
                int k = li * ld + lj;
                r[k] = B[k] - Ap[k];
                z[k] = r[k] / Dg[k];
                p[k] = z[k];
                s += z[k] * r[k];
            }
}
        double gs = 0.0;
        { Scope watch(REDUCE); MPI_Allreduce(&s, &gs, 1, MPI_DOUBLE, MPI_SUM, cart); }
        return gs * g.h1 * g.h2;
    }

    int solve(double delta, int maxIter, int& restarts, double& lastDiff) {
        const double cell = g.h1 * g.h2;
        double zr = restart();
        double Jprev = 0.0;
        restarts = 0;
        lastDiff = 0.0;
        int k = 0, sinceRestart = 0;
        while (k < maxIter) {
            applyA(p, Ap);
            double loc[2] = { 0.0, 0.0 }, glob[2];
            double App = 0.0, pp = 0.0;
            const double* P = &p[0];
            const double* AP = &Ap[0];
            { Scope watch(DOT);
#pragma omp parallel for schedule(static) reduction(+:App,pp)
for (int li = 1; li <= nx; ++li)
                for (int lj = 1; lj <= ny; ++lj) {
                    int q = li * ld + lj;
                    App += AP[q] * P[q];
                    pp  += P[q] * P[q];
                }
}
            loc[0] = App; loc[1] = pp;
            { Scope watch(REDUCE); MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, cart); }
            App = glob[0] * cell; pp = glob[1] * cell;
            if (!(App > 0.0) || App > DBL_MAX || !(zr > 0.0) || zr > DBL_MAX) {
                std::fprintf(stderr, "CG breakdown: invalid scalar product\n"); MPI_Abort(cart, 3);
            }
            const double alpha = zr / App;

            double zrNew = 0.0, Jdot = 0.0;
            double* W = &w[0];
            double* Rr = &r[0];
            double* Z = &z[0];
            { Scope watch(UPDATE);
#pragma omp parallel for schedule(static) reduction(+:zrNew,Jdot)
for (int li = 1; li <= nx; ++li)
                for (int lj = 1; lj <= ny; ++lj) {
                    int q = li * ld + lj;
                    W[q]  += alpha * P[q];
                    Rr[q] -= alpha * AP[q];
                    Z[q]   = Rr[q] / Dg[q];
                    zrNew += Z[q] * Rr[q];
                    Jdot  += (B[q] + Rr[q]) * W[q];
                }
}
            loc[0] = zrNew; loc[1] = Jdot;
            { Scope watch(REDUCE); MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, cart); }
            zrNew = glob[0] * cell;
            const double J = -0.5 * glob[1] * cell;
            ++k; ++sinceRestart;
            lastDiff = std::fabs(alpha) * std::sqrt(pp);

            if (J > Jprev + 1e-12 * std::fabs(Jprev) && sinceRestart > 1) {
                { Scope watch(ROLLBACK);
#pragma omp parallel for schedule(static)
for (int li = 1; li <= nx; ++li)
                    for (int lj = 1; lj <= ny; ++lj) {
                        int q = li * ld + lj;
                        W[q] -= alpha * P[q];
                    }
}
                ++restarts;
                zr = restart();
                sinceRestart = 0;
                continue;
            }
            Jprev = J;
            if (lastDiff < delta) break;
            if (zrNew == 0.0) { lastDiff = 0.0; break; }

            const double beta = zrNew / zr;
            zr = zrNew;
            { Scope watch(DIRECTION);
#pragma omp parallel for schedule(static)
for (int li = 1; li <= nx; ++li)
                for (int lj = 1; lj <= ny; ++lj) {
                    int q = li * ld + lj;
                    p[q] = Z[q] + beta * p[q];
                }
}
        }
        return k;
    }

    double residualNorm() {
        applyA(w, Ap);
        double s = 0.0;
        { Scope watch(VALIDATE);
#pragma omp parallel for schedule(static) reduction(+:s)
for (int li = 1; li <= nx; ++li)
            for (int lj = 1; lj <= ny; ++lj) {
                int k = idx(li, lj);
                double d = B[k] - Ap[k];
                s += d * d;
            }
}
        double gs = 0.0;
        { Scope watch(REDUCE); MPI_Allreduce(&s, &gs, 1, MPI_DOUBLE, MPI_SUM, cart); }
        return std::sqrt(gs * g.h1 * g.h2);
    }

    void write(const char* fname) {

        std::vector<double> blk((size_t)nx * ny);
        for (int li = 1; li <= nx; ++li)
            for (int lj = 1; lj <= ny; ++lj) blk[(size_t)(li - 1) * ny + (lj - 1)] = w[idx(li, lj)];
        int hdr[4] = { i0, j0, nx, ny };
        if (rank != 0) {
            MPI_Send(hdr, 4, MPI_INT, 0, 10, cart);
            MPI_Send(&blk[0], nx * ny, MPI_DOUBLE, 0, 11, cart);
            return;
        }
        std::vector<double> all((size_t)(M + 1) * (N + 1), 0.0);
        for (int src = 0; src < size; ++src) {
            int h[4];
            std::vector<double> b;
            if (src == 0) { for (int t = 0; t < 4; ++t) h[t] = hdr[t]; b = blk; }
            else {
                MPI_Recv(h, 4, MPI_INT, src, 10, cart, MPI_STATUS_IGNORE);
                b.resize((size_t)h[2] * h[3]);
                MPI_Recv(&b[0], h[2] * h[3], MPI_DOUBLE, src, 11, cart, MPI_STATUS_IGNORE);
            }
            for (int a = 0; a < h[2]; ++a)
                for (int c = 0; c < h[3]; ++c)
                    all[(size_t)(h[0] + a) * (N + 1) + (h[1] + c)] = b[(size_t)a * h[3] + c];
        }
        FILE* fo = std::fopen(fname, "w");
        if (!fo) { std::perror(fname); MPI_Abort(cart, 4); }
        std::fprintf(fo, "# M=%d N=%d\n", M, N);
        for (int i = 0; i <= M; ++i)
            for (int j = 0; j <= N; ++j) {
                double x = g.x(i), y = g.y(j);
                bool bnd = (i == 0 || i == M || j == 0 || j == N);
                double val = bnd ? v0(x, y) : all[(size_t)i * (N + 1) + j];
                std::fprintf(fo, "%.6f %.6f %.16e %d\n", x, y, val, inD(x, y) ? 1 : 0);
            }
        std::fclose(fo);
    }
};

int main(int argc, char** argv) {
    double lifecycleStart=omp_get_wtime();
    int provided=0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 8);
    double mpiInit=omp_get_wtime()-lifecycleStart;
    omp_set_dynamic(0);
    int wrank;
    MPI_Comm_rank(MPI_COMM_WORLD, &wrank);
    if (argc < 3) {
        if (wrank == 0) std::fprintf(stderr, "usage: %s M N [delta] [out_file]\n", argv[0]);
        MPI_Finalize();
        return 1;
    }
    const bool haloTest = std::strcmp(argv[1], "--check-halo") == 0;
    const int offset = haloTest ? 1 : 0;
    if (argc < 3 + offset) { MPI_Finalize(); return 1; }
    const int M = std::atoi(argv[1+offset]);
    const int N = std::atoi(argv[2+offset]);
    const double delta = !haloTest && argc > 3 ? std::atof(argv[3]) : 1e-6;
    const char* out = !haloTest && argc > 4 ? argv[4] : 0;

    if (M < 2 || N < 2 || M > 50000 || N > 50000 || (long long)(M+1)*(N+1)>1000000000LL || !(delta > 0.0) || delta > 1.0) {
        if (wrank == 0) std::fprintf(stderr, "Require 2<=M,N<=50000 and (M+1)*(N+1)<=1000000000 and 0<delta<=1\n");
        MPI_Finalize(); return 1;
    }
    int threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        threads=omp_get_num_threads();
    }
    const int steps=argc>5 ? std::atoi(argv[5]) : 0;
    if(steps<0 || steps>(M-1)*(N-1)) MPI_Abort(MPI_COMM_WORLD,9);

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    double allocStart=omp_get_wtime();
    Local* ptr=new Local(M,N,MPI_COMM_WORLD); Local& s=*ptr;
    parts[ALLOC]=omp_get_wtime()-allocStart;
    if (haloTest) {
        int errors = s.checkHalo();
        if (s.rank == 0) std::printf("halo_errors=%d grid=%dx%d\n", errors, s.Px, s.Py);
        MPI_Comm_free(&s.cart); delete ptr; MPI_Finalize(); return errors ? 1 : 0;
    }
    s.init();
    int restarts = 0;
    double diff = 0.0;
    int iters = s.solve(delta, steps>0 ? steps : (M - 1) * (N - 1), restarts, diff);
    MPI_Barrier(s.cart);
    double elapsed = MPI_Wtime() - t0;
    double maxElapsed = 0.0;
    MPI_Reduce(&elapsed, &maxElapsed, 1, MPI_DOUBLE, MPI_MAX, 0, s.cart);

    double solveParts[COUNT];for(int i=0;i<COUNT;++i)solveParts[i]=parts[i];
    double validationStart=omp_get_wtime();
    double res=s.residualNorm();
    double validation=omp_get_wtime()-validationStart;

    int myd[2] = { s.nx + 1 + (s.cx == s.Px-1 ? 1 : 0),
                   s.ny + 1 + (s.cy == s.Py-1 ? 1 : 0) };
    std::vector<int> alld(2 * s.size);
    MPI_Gather(myd, 2, MPI_INT, &alld[0], 2, MPI_INT, 0, s.cart);
    if (s.rank == 0) {
        int xmin = 1 << 30, xmax = 0, ymin = 1 << 30, ymax = 0;
        double rmin = 1e30, rmax = 0;
        for (int q = 0; q < s.size; ++q) {
            int a = alld[2 * q], b = alld[2 * q + 1];
            xmin = std::min(xmin, a); xmax = std::max(xmax, a);
            ymin = std::min(ymin, b); ymax = std::max(ymax, b);
            rmin = std::min(rmin, (double)a / b); rmax = std::max(rmax, (double)a / b);
        }
        std::printf("mode=%s procs=%d threads=%d grid=%dx%d domains_with_boundary_nodes: x %d..%d, y %d..%d, ratio %.3f..%.3f\n",
                    "hybrid",
                    s.size, threads, s.Px, s.Py, xmin, xmax, ymin, ymax, rmin, rmax);
        std::printf("owned_interior_x=%d..%d owned_interior_y=%d..%d\n", (M-1)/s.Px, (M-2+s.Px)/s.Px, (N-1)/s.Py, (N-2+s.Py)/s.Py);
        std::printf("M=%d N=%d delta=%.1e iters=%d restarts=%d time=%.4f s last_diff=%.3e residual=%.3e\n",
                    M, N, delta, iters, restarts, maxElapsed, diff, res);
    }
    if (out && std::strcmp(out,"-")!=0) { Scope watch(OUTPUT); s.write(out); }
    double maxima[COUNT];
    MPI_Reduce(parts,maxima,COUNT,MPI_DOUBLE,MPI_MAX,0,s.cart);
    double solveMax[COUNT];MPI_Reduce(solveParts,solveMax,COUNT,MPI_DOUBLE,MPI_MAX,0,s.cart);
    if(s.rank==0) {
        for(int i=0;i<COUNT;++i) std::printf("phase_%s=%.9f solve_%s=%.9f\n",partNames[i],maxima[i],partNames[i],solveMax[i]);
        std::printf("benchmark=%d converged=%d mpi_init=%.9f validation=%.9f\n",steps>0,diff<delta,mpiInit,validation);
    }

    MPI_Comm_free(&s.cart);
    double finishStart=omp_get_wtime(); delete ptr;
    MPI_Finalize();
    if(wrank==0) std::printf("finalize=%.9f lifecycle=%.9f\n",omp_get_wtime()-finishStart,omp_get_wtime()-lifecycleStart);
    return (diff < delta || steps>0) ? 0 : 2;
}
