#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#else
#include <sys/time.h>
int omp_get_max_threads() { return 1; }
double omp_get_wtime() {
    timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}
#endif

using namespace std;

// вариант 16: D = {x^2 + y^2 < 2, |y| < 1}
// Пи = [-1.5, 1.5] x [-1.1, 1.1]
const double A1 = -1.5, B1 = 1.5;
const double A2 = -1.1, B2 = 1.1;

int M, N;
double h1, h2, eps;
vector<double> a_Q, a_B, a_D;   // Q_ij, правая часть B_ij, диагональ D
vector<double> w, r, z, p, Ap;

inline int ind(int i, int j) { return i * (N + 1) + j; }

double phi(double x, double y) { return sin(x + y); }

// половина ширины области на высоте y
double half(double y) {
    double t = 2 - y * y;
    if (t < 0) return 0;
    return sqrt(t);
}

// первообразная sqrt(2 - y^2)
double I(double y) {
    double t = y / sqrt(2.0);
    if (t > 1) t = 1;
    if (t < -1) t = -1;
    return 0.5 * (y * half(y) + 2 * asin(t));
}

// площадь пересечения прямоугольника [x1,x2]x[y1,y2] с D
double area(double x1, double x2, double y1, double y2) {
    if (y1 < -1) y1 = -1;
    if (y2 > 1) y2 = 1;
    if (y1 >= y2) return 0;

    // точки, где граница круга пересекает x = x1 и x = x2
    vector<double> ys;
    ys.push_back(y1);
    ys.push_back(y2);
    double xx[2] = {x1, x2};
    for (int k = 0; k < 2; k++) {
        double t = 2 - xx[k] * xx[k];
        if (t <= 0) continue;
        t = sqrt(t);
        if (t > y1 && t < y2) ys.push_back(t);
        if (-t > y1 && -t < y2) ys.push_back(-t);
    }
    sort(ys.begin(), ys.end());

    double S = 0;
    for (size_t k = 0; k + 1 < ys.size(); k++) {
        double a = ys[k], b = ys[k + 1];
        double s = half((a + b) / 2);
        double right = min(x2, s), left = max(x1, -s);
        if (right <= left) continue;
        // на отрезке [a,b] правая граница либо x2, либо дуга, левая - либо x1, либо дуга
        double integ = I(b) - I(a);
        double R = (s < x2) ? integ : x2 * (b - a);
        double L = (-s > x1) ? -integ : x1 * (b - a);
        S += R - L;
    }
    return S;
}

void init() {
    h1 = (B1 - A1) / M;
    h2 = (B2 - A2) / N;
    double h = max(h1, h2);
    eps = h * h;

    int size = (M + 1) * (N + 1);
    a_Q.assign(size, 0);
    a_B.assign(size, 0);
    a_D.assign(size, 1);
    w.assign(size, 0);
    r.assign(size, 0);
    z.assign(size, 0);
    p.assign(size, 0);
    Ap.assign(size, 0);

    #pragma omp parallel for
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            double x = A1 + i * h1, y = A2 + j * h2;
            double S = area(x - h1 / 2, x + h1 / 2, y - h2 / 2, y + h2 / 2);
            double Q = (h1 * h2 - S) / (h1 * h2) / (eps * eps);
            double F = S / (h1 * h2);   // f = 1
            double b = F + Q * phi(x, y);
            // граничные узлы переносим в правую часть
            if (i == 1) b += phi(A1, y) / (h1 * h1);
            if (i == M - 1) b += phi(B1, y) / (h1 * h1);
            if (j == 1) b += phi(x, A2) / (h2 * h2);
            if (j == N - 1) b += phi(x, B2) / (h2 * h2);
            a_Q[ind(i, j)] = Q;
            a_B[ind(i, j)] = b;
            a_D[ind(i, j)] = 2 / (h1 * h1) + 2 / (h2 * h2) + Q;
        }
    }
}

// y = A x, формула (12)
void mulA(vector<double>& x, vector<double>& y) {
    #pragma omp parallel for
    for (int i = 1; i < M; i++) {
        for (int j = 1; j < N; j++) {
            int k = ind(i, j);
            double wxx = (x[ind(i + 1, j)] - 2 * x[k] + x[ind(i - 1, j)]) / (h1 * h1);
            double wyy = (x[ind(i, j + 1)] - 2 * x[k] + x[ind(i, j - 1)]) / (h2 * h2);
            y[k] = -wxx - wyy + a_Q[k] * x[k];
        }
    }
}

// скалярное произведение (8)
double dot(vector<double>& u, vector<double>& v) {
    double s = 0;
    #pragma omp parallel for reduction(+:s)
    for (int i = 1; i < M; i++)
        for (int j = 1; j < N; j++)
            s += u[ind(i, j)] * v[ind(i, j)];
    return s * h1 * h2;
}

int solve(double delta) {
    // w0 = 0, r0 = B, D z0 = r0, p1 = z0
    #pragma omp parallel for
    for (int i = 1; i < M; i++)
        for (int j = 1; j < N; j++) {
            int k = ind(i, j);
            r[k] = a_B[k];
            z[k] = r[k] / a_D[k];
            p[k] = z[k];
        }
    double zr = dot(z, r);

    int maxit = (M - 1) * (N - 1);
    int it = 0;
    while (it < maxit) {
        mulA(p, Ap);
        double alpha = zr / dot(Ap, p);

        #pragma omp parallel for
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++) {
                int k = ind(i, j);
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = r[k] / a_D[k];
            }
        it++;

        // критерий (16): ||w(k+1) - w(k)|| = |alpha| * ||p||
        double diff = fabs(alpha) * sqrt(dot(p, p));
        if (diff < delta) break;

        double zr_new = dot(z, r);
        double beta = zr_new / zr;
        zr = zr_new;

        #pragma omp parallel for
        for (int i = 1; i < M; i++)
            for (int j = 1; j < N; j++)
                p[ind(i, j)] = z[ind(i, j)] + beta * p[ind(i, j)];
    }
    return it;
}

void save(const char* name) {
    FILE* f = fopen(name, "w");
    for (int i = 0; i <= M; i++)
        for (int j = 0; j <= N; j++) {
            double x = A1 + i * h1, y = A2 + j * h2;
            double val = w[ind(i, j)];
            if (i == 0 || i == M || j == 0 || j == N) val = phi(x, y);
            fprintf(f, "%f %f %e\n", x, y, val);
        }
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: %s M N [delta] [file]\n", argv[0]);
        return 1;
    }
    M = atoi(argv[1]);
    N = atoi(argv[2]);
    double delta = 1e-6;
    if (argc > 3) delta = atof(argv[3]);

    double t = omp_get_wtime();
    init();
    int it = solve(delta);
    t = omp_get_wtime() - t;

    printf("threads=%d M=%d N=%d iters=%d time=%.4f\n", omp_get_max_threads(), M, N, it, t);
    if (argc > 4) save(argv[4]);
    return 0;
}
