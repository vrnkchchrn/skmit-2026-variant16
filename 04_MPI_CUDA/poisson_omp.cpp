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

#include <cstdio>
#include <omp.h>
#include <time.h>
static double wtime();
#include <cstring>

enum Part { COEFF, STENCIL, RESTART_VEC, DOT, UPDATE, ROLLBACK, DIRECTION,
            PACK, HALO, REDUCE, ALLOC, OUTPUT, VALIDATE, COUNT };
static double parts[COUNT] = {0};
static const char* partNames[COUNT] = {"coeff", "stencil", "restart_vector", "dot",
    "update", "rollback", "direction", "packing", "mpi_halo", "mpi_reduce",
    "allocation", "output", "validation"};
struct Scope {
    int part; double t;
    Scope(int p) : part(p), t(wtime()) {}
    ~Scope() { parts[part] += wtime()-t; }
};

#include <cstdlib>
#include <vector>
#include <cmath>
#include <cfloat>
#include <time.h>

using namespace problem;

static double wtime() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

struct Solver {
    Grid g;
    int M, N, ld;
    std::vector<double> Q, B, Dg, w, r, z, p, Ap;

    Solver(int M_, int N_) : g(M_, N_), M(M_), N(N_), ld(N_ + 1) {
        size_t sz = (size_t)(M + 1) * (N + 1);
        Q.assign(sz, 0.0); B.assign(sz, 0.0); Dg.assign(sz, 1.0);
        w.assign(sz, 0.0); r.assign(sz, 0.0); z.assign(sz, 0.0);
        p.assign(sz, 0.0); Ap.assign(sz, 0.0);
    }
    inline int idx(int i, int j) const { return i * ld + j; }

    void init() {
        { Scope watch(COEFF);
#pragma omp parallel for schedule(static)
for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                double q, b, d;
                coeffs(g, i, j, q, b, d);
                Q[idx(i, j)] = q; B[idx(i, j)] = b; Dg[idx(i, j)] = d;
            }
}
    }

    void applyA(const std::vector<double>& x, std::vector<double>& y) const {
        const double ih1 = 1.0 / (g.h1 * g.h1), ih2 = 1.0 / (g.h2 * g.h2);
        const double* X = &x[0];
        double* Y = &y[0];
        { Scope watch(STENCIL);
#pragma omp parallel for schedule(static)
for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                int k = i * ld + j;
                Y[k] = -ih1 * (X[k + ld] - 2.0 * X[k] + X[k - ld])
                       -ih2 * (X[k + 1]  - 2.0 * X[k] + X[k - 1])
                       + Q[k] * X[k];
            }
}
    }

    double dot(const std::vector<double>& a, const std::vector<double>& b) const {
        double s = 0.0;
        const double* A_ = &a[0];
        const double* B_ = &b[0];
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                int k = i * ld + j;
                s += A_[k] * B_[k];
            }
        return s * g.h1 * g.h2;
    }

    double restart() {
        applyA(w, Ap);
        double s = 0.0;
        { Scope watch(RESTART_VEC);
#pragma omp parallel for schedule(static) reduction(+:s)
for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                int k = i * ld + j;
                r[k] = B[k] - Ap[k];
                z[k] = r[k] / Dg[k];
                p[k] = z[k];
                s += z[k] * r[k];
            }
}
        return s * g.h1 * g.h2;
    }

    int solve(double delta, int maxIter, int& restarts, double& lastDiff) {
        const double cell = g.h1 * g.h2;
        double zr = restart();
        double Jprev = 0.0;
        restarts = 0;
        lastDiff = 0.0;
        if (zr == 0.0) return 0;
        int k = 0;
        int sinceRestart = 0;
        while (k < maxIter) {
            applyA(p, Ap);
            double App = 0.0, pp = 0.0;
            const double* P = &p[0];
            const double* AP = &Ap[0];
            { Scope watch(DOT);
#pragma omp parallel for schedule(static) reduction(+:App,pp)
for (int i = 1; i < M; ++i)
                for (int j = 1; j < N; ++j) {
                    int q = i * ld + j;
                    App += AP[q] * P[q];
                    pp  += P[q] * P[q];
                }
}
            App *= cell; pp *= cell;
            if (!(App > 0.0) || App > DBL_MAX || !(zr > 0.0) || zr > DBL_MAX) {
                std::fprintf(stderr, "CG breakdown: invalid scalar product\n"); std::exit(3);
            }
            const double alpha = zr / App;

            double zrNew = 0.0, Jdot = 0.0;
            double* W = &w[0];
            double* Rr = &r[0];
            double* Z = &z[0];
            { Scope watch(UPDATE);
#pragma omp parallel for schedule(static) reduction(+:zrNew,Jdot)
for (int i = 1; i < M; ++i)
                for (int j = 1; j < N; ++j) {
                    int q = i * ld + j;
                    W[q]  += alpha * P[q];
                    Rr[q] -= alpha * AP[q];
                    Z[q]   = Rr[q] / Dg[q];
                    zrNew += Z[q] * Rr[q];
                    Jdot  += (B[q] + Rr[q]) * W[q];
                }
}
            zrNew *= cell;
            const double J = -0.5 * Jdot * cell;
            ++k;
            ++sinceRestart;

            lastDiff = std::fabs(alpha) * std::sqrt(pp);

            if (J > Jprev + 1e-12 * std::fabs(Jprev) && sinceRestart > 1) {

                { Scope watch(ROLLBACK);
#pragma omp parallel for schedule(static)
for (int i = 1; i < M; ++i)
                    for (int j = 1; j < N; ++j) {
                        int q = i * ld + j;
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
for (int i = 1; i < M; ++i)
                for (int j = 1; j < N; ++j) {
                    int q = i * ld + j;
                    p[q] = Z[q] + beta * p[q];
                }
}
        }
        return k;
    }

    void write(const char* fname) const {
        FILE* fo = std::fopen(fname, "w");
        if (!fo) { std::perror(fname); std::exit(4); }
        std::fprintf(fo, "# M=%d N=%d\n", M, N);
        for (int i = 0; i <= M; ++i)
            for (int j = 0; j <= N; ++j) {
                double x = g.x(i), y = g.y(j);
                bool bnd = (i == 0 || i == M || j == 0 || j == N);
                double val = bnd ? v0(x, y) : w[idx(i, j)];
                std::fprintf(fo, "%.6f %.6f %.16e %d\n", x, y, val, inD(x, y) ? 1 : 0);
            }
        std::fclose(fo);
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s M N [delta] [out_file]\n", argv[0]);
        return 1;
    }
    const int M = std::atoi(argv[1]);
    const int N = std::atoi(argv[2]);
    const double delta = argc > 3 ? std::atof(argv[3]) : 1e-6;
    const char* out = argc > 4 ? argv[4] : 0;

    omp_set_dynamic(0);
    int threads=1;
    #pragma omp parallel
    {
        #pragma omp single
        threads=omp_get_num_threads();
    }

    if (M < 2 || N < 2 || M > 50000 || N > 50000 || (long long)(M+1)*(N+1)>1000000000LL || !(delta > 0.0) || delta > 1.0) {
        std::fprintf(stderr, "Require 2<=M,N<=50000 and (M+1)*(N+1)<=1000000000 and 0<delta<=1\n"); return 1;
    }
    double t0 = wtime();
    double allocStart=wtime(); Solver* ptr=new Solver(M,N); Solver& s=*ptr;
    parts[ALLOC]=wtime()-allocStart;
    s.init();
    const int steps=argc>5 ? std::atoi(argv[5]):0;
    const int maxIter=steps>0 ? steps:(M-1)*(N-1);
    int restarts = 0;
    double diff = 0.0;
    int iters = s.solve(delta, maxIter, restarts, diff);
    double t1 = wtime();
    double solveParts[COUNT]; for(int i=0;i<COUNT;++i)solveParts[i]=parts[i];
    double validationStart=wtime();

    s.applyA(s.w, s.Ap);
    double res = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            int k = s.idx(i, j);
            double d = s.B[k] - s.Ap[k];
            res += d * d;
        }
    res = std::sqrt(res * s.g.h1 * s.g.h2);

    std::printf("mode=%s threads=%d M=%d N=%d delta=%.1e iters=%d restarts=%d "
                "time=%.4f s last_diff=%.3e residual=%.3e\n",
                "openmp",
                threads, M, N, delta, iters, restarts, t1 - t0, diff, res);

    double validation=wtime()-validationStart;
    if (out && std::strcmp(out,"-")!=0) { Scope watch(OUTPUT); s.write(out); }
    for(int i=0;i<COUNT;++i) std::printf("phase_%s=%.9f solve_%s=%.9f\n",partNames[i],parts[i],partNames[i],solveParts[i]);
    std::printf("benchmark=%d converged=%d\n",steps>0,diff<delta);
    double finishStart=wtime(); delete ptr;
    std::printf("finalize=%.9f lifecycle=%.9f validation=%.9f\n",wtime()-finishStart,wtime()-t0,validation);
    return (diff < delta || steps>0) ? 0 : 2;
}
