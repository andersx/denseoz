/*
 * test_denseoz [symm|syr2k|trmm|potrf|potrs|trtri|potri|api|all] [quick]
 *
 * Every error is componentwise: |computed - reference| / (sum of the absolute values of the terms).
 * Products are compared with native cuBLAS; factorizations, solves and inverses through their
 * residuals. Whatever a routine must not use holds NaN (opposite triangle, padding, the diagonal of
 * a unit triangle, C when beta = 0) and is compared bit by bit afterwards.
 *
 * Automatic precision must pass everywhere. Fixed precision works relative to the largest element of
 * each row and column, so small elements next to a large diagonal lose digits: with 55 bits the
 * componentwise limit is 100 times larger, and on data scaled over 8 decades, which fixed precision
 * is not meant for, the error is only reported.
 */
#include <denseoz.h>

#include <cusolverDn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#define CK(x) do { int e_ = (int)(x); if (e_) { printf("error %d at line %d: %s\n", e_, __LINE__, #x); exit(2); } } while (0)
static int fails = 0, runs = 0;
static double worst = 0, worst_55 = 0, worst_bad = 0;
#define EXPECT(c, ...) do { if (!(c)) { ++fails; printf("FAIL: line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)
#define OK(x) do { int s_ = (int)(x); EXPECT(s_ == 0, "%s -> %s", #x, denseozStatusString((denseozStatus_t)s_)); } while (0)

static denseozHandle_t H;
static cublasHandle_t  cb;
static cublasFillMode_t LO = CUBLAS_FILL_MODE_LOWER, UP = CUBLAS_FILL_MODE_UPPER;
static bool quick = false;

// ---------------------------------------------------------------- device matrices
struct Mat {
  double* p; int m, n; long ld;
  Mat(int m_, int n_, int pad = 0) : m(m_), n(n_), ld(std::max(1, m_) + pad) { CK(cudaMalloc(&p, 8 * ld * std::max(1, n))); }
  Mat(const Mat& o) : m(o.m), n(o.n), ld(o.ld) { CK(cudaMalloc(&p, bytes())); copy(o); }
  Mat& operator=(const Mat&) = delete;
  ~Mat() { cudaFree(p); }
  size_t bytes() const { return 8 * ld * std::max(1, n); }
  void copy(const Mat& o) { CK(cudaMemcpy(p, o.p, bytes(), cudaMemcpyDeviceToDevice)); }
};
enum Part { FULL = 0, LOWER = 1, UPPER = 2 };
__host__ __device__ static inline bool in_part(int part, bool unit, int i, int j) {
  if (part == FULL) return true;
  if (i == j) return !unit;
  return part == LOWER ? i > j : i < j;
}
__host__ __device__ static inline uint64_t mix(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31);
}
__host__ __device__ static inline double scale(double dec, uint64_t seed, int i) {
  return exp(2.302585092994046 * dec * ((mix(seed * 77 + i * 0x9E3779B97F4A7C15ull) >> 11) * 0x1p-53 - 0.5));
}
#define EACH(M_, N_) for (long q = blockIdx.x * (long)blockDim.x + threadIdx.x, i, j; i = q % (M_), j = q / (M_), q < (long)(M_) * (N_); q += (long)gridDim.x * blockDim.x)
// random in (-0.5, 0.5) + shift on the diagonal; sym: a(i,j) = a(j,i); scaled by d_i e_j over dec decades
__global__ void k_fill(double* p, int m, int n, long ld, uint64_t seed, bool sym, double shift, double dec) {
  EACH(m, n) {
    long a = sym && i < j ? j : i, b = sym && i < j ? i : j;
    double v = (mix(seed + a * 0x9E3779B97F4A7C15ull + b * 0xC2B2AE3D27D4EB4Full) >> 11) * 0x1p-53 - 0.5;
    if (i == j) v += shift;
    if (dec > 0) v *= scale(dec, seed, i) * scale(dec, sym ? seed : seed + 1, j);
    p[i + j * ld] = v;
  }
}
// everything outside the used part, including the padding, becomes NaN
__global__ void k_poison(double* p, int m, int n, long ld, int part, bool unit) {
  EACH(ld, n) if (i >= m || !in_part(part, unit, i, j)) p[q] = __longlong_as_double(0x7ff8000000000000ll + (q & 0xffff));
}
// dense copy of a triangle: zeros (or the mirror image) elsewhere, ones on a unit diagonal, |.| if abs
__global__ void k_expand(const double* A, long lda, double* D, long ldd, int n, int part, bool unit, bool sym, bool abs) {
  EACH(n, n) {
    double v = 0;
    if (i == j && unit) v = 1;
    else if (in_part(part, false, i, j)) v = A[i + j * lda];
    else if (sym) v = A[j + i * lda];
    D[i + j * ldd] = abs ? fabs(v) : v;
  }
}
__global__ void k_abs(double* p, long len) {
  for (long q = blockIdx.x * (long)blockDim.x + threadIdx.x; q < len; q += (long)gridDim.x * blockDim.x) p[q] = fabs(p[q]);
}
// bits(X) == bits(Y) wherever the element is outside the used part (or everywhere if part < 0)
__global__ void k_same(const double* X, const double* Y, int m, int n, long ld, int part, bool unit, int* bad) {
  EACH(ld, n) if (part < 0 || i >= m || !in_part(part, unit, i, j))
    if (__double_as_longlong(X[q]) != __double_as_longlong(Y[q])) atomicAdd(bad, 1);
}
__global__ void k_maxerr(const double* X, long ldx, const double* R, long ldr, const double* B, long ldb, int m, int n, int part,
                         unsigned long long* mx) {
  unsigned long long w = 0;
  EACH(m, n) if (in_part(part, false, i, j)) {
    double x = X[i + j * ldx], r = R[i + j * ldr], b = B[i + j * ldb], e = fabs(x - r);
    e = (e == 0) ? 0 : e / b;
    if (!(e <= 1e300)) e = 1e300;
    unsigned long long u = (unsigned long long)__double_as_longlong(e);  // order-preserving for e >= 0
    if (u > w) w = u;
  }
  atomicMax(mx, w);
}
#define LAUNCH(k, ...) do { k<<<2048, 256>>>(__VA_ARGS__); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); } while (0)
static void fill(Mat& A, uint64_t seed, bool sym = false, double shift = 0, double dec = 0) { LAUNCH(k_fill, A.p, A.m, A.n, A.ld, seed, sym, shift, dec); }
static void poison(Mat& A, int part = FULL, bool unit = false) { LAUNCH(k_poison, A.p, A.m, A.n, A.ld, part, unit); }
static void make_nan(Mat& A) { LAUNCH(k_poison, A.p, 0, A.n, A.ld, FULL, false); }
static Mat expand(const Mat& A, int part, bool unit, bool sym, bool abs = false) {
  Mat D(A.n, A.n); LAUNCH(k_expand, A.p, A.ld, D.p, D.ld, A.n, part, unit, sym, abs); return D;
}
static Mat absm(const Mat& A) { Mat D(A); LAUNCH(k_abs, D.p, (long)(D.bytes() / 8)); return D; }
static int  diff(const Mat& X, const Mat& Y, int part = -1, bool unit = false) {
  int* bad; int h = 0; CK(cudaMalloc(&bad, 4)); CK(cudaMemset(bad, 0, 4));
  LAUNCH(k_same, X.p, Y.p, X.m, X.n, X.ld, part, unit, bad);
  CK(cudaMemcpy(&h, bad, 4, cudaMemcpyDeviceToHost)); cudaFree(bad); return h;
}
static double maxerr(const Mat& X, const Mat& R, const Mat& B, int part = FULL) {
  unsigned long long *d, h; CK(cudaMalloc(&d, 8)); CK(cudaMemset(d, 0, 8));
  LAUNCH(k_maxerr, X.p, X.ld, R.p, R.ld, B.p, B.ld, X.m, X.n, part, d);
  CK(cudaMemcpy(&h, d, 8, cudaMemcpyDeviceToHost)); cudaFree(d);
  double e; memcpy(&e, &h, 8); return e;
}
static void gemm(cublasOperation_t ta, cublasOperation_t tb, double a, const Mat& A, const Mat& B, double b, Mat& C) {
  CK(cublasDgemm(cb, ta, tb, C.m, C.n, ta == CUBLAS_OP_N ? A.n : A.m, &a, A.p, A.ld, B.p, B.ld, &b, C.p, C.ld));
}

static void check(double e, double tol, int bits, double dec, const char* what) {
  ++runs;
  if (bits > 0) tol *= 100;
  double& w = bits <= 0 ? worst : dec == 0 ? worst_55 : worst_bad;
  w = std::max(w, e);
  if (bits <= 0 || dec == 0) EXPECT(e <= tol, "%s: error %.2e > %.1e", what, e, tol);
}

// ---------------------------------------------------------------- option variants
struct Variant { denseozOpts_t o; int bits; const char* name; };
static std::vector<Variant> variants(int n) {
  std::vector<Variant> v;
  denseozOpts_t d; denseozOptsDefault(&d);
  auto add = [&](int bits, int min_size, int tile, size_t ws, const char* nm) {
    denseozOpts_t o = d; o.mantissa_bits = bits; o.min_size = min_size; o.tile = tile; o.workspace_bytes = ws; v.push_back({o, bits, nm});
  };
  add(0, 0, 0, 0, "auto");
  add(55, 0, n > 600 ? 256 : 3, 0, "55-bit small tiles");
  if (n < 2100) add(-1, -1, 0, 0, "defaults");
  if (n > 2500) add(0, 0, 0, (size_t)64 << 20, "auto 64 MB workspace");
  return v;
}
static std::vector<int> sizes() {
  std::vector<int> v = {1, 2, 5, 64, 257, 1100};
  if (!quick) { v.push_back(2049); v.push_back(4500); }
  return v;
}
static const double DECADES[2] = {0, 8};
// 5% of the textbook error bound n * 2^-53 of conventional FP64 sums of length n, but at least 5e-15
static double TOL(int n) { return std::max(5e-15, 0.05 * n * 0x1p-53); }
#define NAME(...) char what[256]; snprintf(what, sizeof(what), __VA_ARGS__)

// ---------------------------------------------------------------- products
static void t_symm() {
  for (int n : sizes()) for (int nrhs : {n > 2000 ? 700 : 1, n > 2000 ? 1500 : 130}) for (int left = 0; left < 2; ++left) for (int up = 0; up < 2; ++up)
    for (double dec : DECADES) {
      int m_ = left ? n : nrhs, n_ = left ? nrhs : n;
      cublasSideMode_t side = left ? CUBLAS_SIDE_LEFT : CUBLAS_SIDE_RIGHT; cublasFillMode_t uplo = up ? UP : LO;
      Mat A(n, n, 3), B(m_, n_, 2), C(m_, n_, 5);
      fill(A, 1, true, 0, dec); fill(B, 2, false, 0, dec); fill(C, 3);
      Mat aA = absm(A), aB = absm(B), aC = absm(C);
      poison(A, up ? UPPER : LOWER); poison(B); poison(C);
      for (int cas = 0; cas < 2; ++cas) {
        double al = cas ? -0.7 : 1.0, be = cas ? 1.3 : 0.0, aal = fabs(al);
        Mat R(C), Q(aC);
        CK(cublasDsymm(cb, side, uplo, m_, n_, &al, A.p, A.ld, B.p, B.ld, &be, R.p, R.ld));
        CK(cublasDsymm(cb, side, uplo, m_, n_, &aal, aA.p, aA.ld, aB.p, aB.ld, &be, Q.p, Q.ld));
        for (auto& v : variants(n)) {
          Mat X(C), A0(A), B0(B); if (!cas) make_nan(X);
          Mat X0(X);
          OK(DsymmOz(H, side, uplo, m_, n_, &al, A.p, A.ld, B.p, B.ld, &be, X.p, X.ld, &v.o));
          NAME("symm n=%d nrhs=%d left=%d up=%d dec=%g beta=%g %s", n, nrhs, left, up, dec, be, v.name);
          check(maxerr(X, R, Q), TOL(n), v.bits, dec, what);
          EXPECT(diff(A, A0) + diff(B, B0) + diff(X, X0, FULL) == 0, "%s: wrote outside C", what);
        }
      }
    }
}
static void t_syr2k() {
  for (int n : sizes()) for (int k : {n > 2000 ? 700 : 3, n > 2000 ? 4300 : 200}) for (int up = 0; up < 2; ++up) for (int tr = 0; tr < 2; ++tr)
    for (double dec : DECADES) {
      cublasFillMode_t uplo = up ? UP : LO; cublasOperation_t op = tr ? CUBLAS_OP_T : CUBLAS_OP_N;
      Mat A(tr ? k : n, tr ? n : k, 3), B(tr ? k : n, tr ? n : k, 1), C(n, n, 5);
      fill(A, 1, false, 0, dec); fill(B, 2, false, 0, dec); fill(C, 3, true);
      Mat aA = absm(A), aB = absm(B), aC = absm(C);
      poison(A); poison(B); poison(C, up ? UPPER : LOWER);
      for (int cas = 0; cas < 2; ++cas) {
        double al = cas ? -0.7 : 1.0, be = cas ? 1.3 : 0.0, aal = fabs(al);
        Mat R(C), Q(aC);
        CK(cublasDsyr2k(cb, uplo, op, n, k, &al, A.p, A.ld, B.p, B.ld, &be, R.p, R.ld));
        CK(cublasDsyr2k(cb, uplo, op, n, k, &aal, aA.p, aA.ld, aB.p, aB.ld, &be, Q.p, Q.ld));
        for (auto& v : variants(n)) {
          Mat X(C), A0(A), B0(B); if (!cas) make_nan(X);
          Mat X0(X);
          OK(Dsyr2kOz(H, uplo, op, n, k, &al, A.p, A.ld, B.p, B.ld, &be, X.p, X.ld, &v.o));
          NAME("syr2k n=%d k=%d up=%d trans=%d dec=%g beta=%g %s", n, k, up, tr, dec, be, v.name);
          check(maxerr(X, R, Q, up ? UPPER : LOWER), TOL(std::max(n, k)), v.bits, dec, what);
          EXPECT(diff(A, A0) + diff(B, B0) + diff(X, X0, up ? UPPER : LOWER) == 0, "%s: wrote outside the triangle", what);
        }
      }
    }
}
static void t_trmm() {
  for (int n : sizes()) for (int nrhs : {n > 2000 ? 600 : 130}) for (int left = 0; left < 2; ++left) for (int up = 0; up < 2; ++up)
    for (int tr = 0; tr < 2; ++tr) for (int unit = 0; unit < 2; ++unit) for (double dec : DECADES) {
      int m_ = left ? n : nrhs, n_ = left ? nrhs : n;
      cublasSideMode_t side = left ? CUBLAS_SIDE_LEFT : CUBLAS_SIDE_RIGHT; cublasFillMode_t uplo = up ? UP : LO;
      cublasOperation_t op = tr ? CUBLAS_OP_T : CUBLAS_OP_N; cublasDiagType_t di = unit ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;
      Mat A(n, n, 3), B(m_, n_, 2);
      fill(A, 1, false, 0, dec); fill(B, 2, false, 0, dec);
      Mat aA = absm(A), aB = absm(B), R(m_, n_), Q(m_, n_);
      poison(A, up ? UPPER : LOWER, unit); poison(B);
      double al = -0.7, aal = 0.7;
      CK(cublasDtrmm(cb, side, uplo, op, di, m_, n_, &al, A.p, A.ld, B.p, B.ld, R.p, R.ld));
      CK(cublasDtrmm(cb, side, uplo, op, di, m_, n_, &aal, aA.p, aA.ld, aB.p, aB.ld, Q.p, Q.ld));
      int in_place = 0;
      for (auto& v : variants(n)) {
        in_place ^= 1;
        Mat A0(A), B0(B), X(m_, n_, in_place ? 2 : 4); if (in_place) X.copy(B); else make_nan(X);
        Mat X0(X);
        OK(DtrmmOz(H, side, uplo, op, di, m_, n_, &al, A.p, A.ld, in_place ? X.p : B.p, B.ld, X.p, X.ld, &v.o));
        NAME("trmm n=%d nrhs=%d left=%d up=%d trans=%d unit=%d dec=%g in_place=%d %s", n, nrhs, left, up, tr, unit, dec, in_place, v.name);
        check(maxerr(X, R, Q), TOL(n), v.bits, dec, what);
        EXPECT(diff(A, A0) + diff(B, B0) + diff(X, X0, FULL) == 0, "%s: wrote outside C", what);
      }
    }
}

// ---------------------------------------------------------------- Cholesky family
static double potrf_error(const Mat& F, const Mat& A, bool up) {  // |A - L L^T| / (|L| |L^T|)
  Mat L = expand(F, up ? UPPER : LOWER, false, false), aL = absm(L), R(F.n, F.n), Q(F.n, F.n);
  cublasOperation_t a = up ? CUBLAS_OP_T : CUBLAS_OP_N, b = up ? CUBLAS_OP_N : CUBLAS_OP_T;
  gemm(a, b, 1, L, L, 0, R); gemm(a, b, 1, aL, aL, 0, Q);
  return maxerr(A, R, Q, up ? UPPER : LOWER);
}
static double identity_error(const Mat& M, const Mat& A) {  // |M A - I| / (|M| |A|)
  Mat aM = absm(M), aA = absm(A), R(M.n, M.n), Q(M.n, M.n), I(M.n, M.n);
  gemm(CUBLAS_OP_N, CUBLAS_OP_N, 1, M, A, 0, R); gemm(CUBLAS_OP_N, CUBLAS_OP_N, 1, aM, aA, 0, Q);
  CK(cudaMemset(I.p, 0, I.bytes())); std::vector<double> one(M.n, 1.0);
  CK(cudaMemcpy2D(I.p, 8 * (I.ld + 1), one.data(), 8, 8, M.n, cudaMemcpyHostToDevice));
  return maxerr(R, I, Q);
}
static void t_potrf() {
  for (int n : sizes()) for (int up = 0; up < 2; ++up) for (double dec : DECADES) {
    Mat A(n, n, 3); fill(A, 5, true, 0.5 * n + 1, dec);
    Mat P(A); poison(P, up ? UPPER : LOWER);
    for (auto& v : variants(n)) {
      Mat F(P); int info = -9; NAME("potrf n=%d up=%d dec=%g %s", n, up, dec, v.name);
      OK(DpotrfOz(H, up ? UP : LO, n, F.p, F.ld, &info, &v.o)); EXPECT(info == 0, "%s: info %d", what, info);
      check(potrf_error(F, A, up), TOL(n), v.bits, dec, what);
      EXPECT(diff(F, P, up ? UPPER : LOWER) == 0, "%s: wrote outside the triangle", what);
    }
  }
}
static Mat factor(const Mat& A, bool up) {  // native factor, used as input for the solves and inverses
  cusolverDnHandle_t cs; int lw = 0, info = 0; double* w; int* di; Mat F(A);
  CK(cusolverDnCreate(&cs)); CK(cusolverDnDpotrf_bufferSize(cs, up ? UP : LO, A.n, F.p, F.ld, &lw));
  CK(cudaMalloc(&w, 8 * (lw + 1))); CK(cudaMalloc(&di, 4));
  CK(cusolverDnDpotrf(cs, up ? UP : LO, A.n, F.p, F.ld, w, lw, di)); CK(cudaMemcpy(&info, di, 4, cudaMemcpyDeviceToHost)); CK(info);
  cudaFree(w); cudaFree(di); cusolverDnDestroy(cs); poison(F, up ? UPPER : LOWER); return F;
}
static void t_potrs() {
  for (int n : sizes()) for (int up = 0; up < 2; ++up) for (double dec : DECADES) {
    Mat A(n, n, 3); fill(A, 5, true, 0.5 * n + 1, dec);
    Mat F = factor(A, up), aA = absm(A);
    for (int nrhs : {n > 2000 ? 600 : 1, n > 2000 ? 5000 : 140}) {
      Mat B(n, nrhs, 2); fill(B, 6, false, 0, dec); Mat aB = absm(B); poison(B);
      for (auto& v : variants(n)) {
        Mat X(B), F0(F); NAME("potrs n=%d nrhs=%d up=%d dec=%g %s", n, nrhs, up, dec, v.name);
        OK(DpotrsOz(H, up ? UP : LO, n, nrhs, F.p, F.ld, X.p, X.ld, &v.o));
        EXPECT(diff(F, F0) + diff(X, B, FULL) == 0, "%s: wrote outside X", what);
        Mat R(n, nrhs), aX = absm(X), Q(aB);  // |A X - B| / (|A| |X| + |B|)
        gemm(CUBLAS_OP_N, CUBLAS_OP_N, 1, A, X, 0, R); gemm(CUBLAS_OP_N, CUBLAS_OP_N, 1, aA, aX, 1, Q);
        check(maxerr(R, B, Q), 4 * TOL(n), v.bits, dec, what);
      }
    }
  }
}
static void t_trtri() {
  for (int n : sizes()) for (int up = 0; up < 2; ++up) for (int unit = 0; unit < 2; ++unit) for (double dec : DECADES) {
    Mat A(n, n, 3); fill(A, 5, true, 0.5 * n + 1, dec);
    // a well-conditioned triangle: the factor, or for a unit diagonal small off-diagonal elements
    Mat F = factor(A, up);
    if (unit) { fill(F, 8, false, 0, 0); double s = 1.0 / n; for (int j = 0; j < n; j += 1 << 20) CK(cublasDscal_64(cb, F.ld * n, &s, F.p, 1)); poison(F, up ? UPPER : LOWER, true); }
    int part = up ? UPPER : LOWER;
    Mat L = expand(F, part, unit, false);
    for (auto& v : variants(n)) {
      Mat X(F); int info = -9; NAME("trtri n=%d up=%d unit=%d dec=%g %s", n, up, unit, dec, v.name);
      OK(DtrtriOz(H, up ? UP : LO, unit ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT, n, X.p, X.ld, &info, &v.o)); EXPECT(info == 0, "%s: info %d", what, info);
      EXPECT(diff(X, F, part, unit) == 0, "%s: wrote outside the triangle", what);
      check(identity_error(expand(X, part, unit, false), L), 4 * TOL(n), v.bits, dec, what);
    }
  }
}
static void t_potri() {
  for (int n : sizes()) for (int up = 0; up < 2; ++up) for (double dec : DECADES) {
    Mat A(n, n, 3); fill(A, 5, true, 0.5 * n + 1, dec);
    Mat F = factor(A, up); int part = up ? UPPER : LOWER;
    for (auto& v : variants(n)) {
      Mat X(F); int info = -9; NAME("potri n=%d up=%d dec=%g %s", n, up, dec, v.name);
      OK(DpotriOz(H, up ? UP : LO, n, X.p, X.ld, &info, &v.o)); EXPECT(info == 0, "%s: info %d", what, info);
      EXPECT(diff(X, F, part) == 0, "%s: wrote outside the triangle", what);
      check(identity_error(expand(X, part, false, true), A), 4 * TOL(n), v.bits, dec, what);
    }
  }
}

// ---------------------------------------------------------------- arguments, info, handle behaviour
static void set1(Mat& A, int i, double v) { CK(cudaMemcpy(A.p + i + i * A.ld, &v, 8, cudaMemcpyHostToDevice)); }
static void t_api() {
  double one = 1, zero = 0, al = 0.5; int info = -9, bits = -9, ver = 0;
  cublasSideMode_t L = CUBLAS_SIDE_LEFT; cublasOperation_t N = CUBLAS_OP_N; cublasDiagType_t NU = CUBLAS_DIAG_NON_UNIT;
  const denseozStatus_t INV = DENSEOZ_STATUS_INVALID_VALUE;
  int n = 1500, k = 300;
  Mat A(n, n), S(n, n), B(n, k), C(n, k), D(n, n);
  fill(A, 5, true, 0.5 * n); fill(S, 7, true); fill(B, 2); fill(C, 3);
#define BAD(x, want) do { ++runs; int s_ = (int)(x); EXPECT(s_ == (int)(want), "%s -> %d, expected %d", #x, s_, (int)(want)); } while (0)
  BAD(denseozCreate(nullptr), INV); BAD(denseozDestroy(nullptr), DENSEOZ_STATUS_NOT_INITIALIZED);
  BAD(DsymmOz(nullptr, L, LO, n, k, &one, S.p, n, B.p, n, &zero, C.p, n, nullptr), DENSEOZ_STATUS_NOT_INITIALIZED);
  BAD(DsymmOz(H, L, LO, -1, k, &one, S.p, n, B.p, n, &zero, C.p, n, nullptr), INV);
  BAD(DsymmOz(H, L, LO, n, k, &one, S.p, n - 1, B.p, n, &zero, C.p, n, nullptr), INV);
  BAD(DsymmOz(H, L, LO, n, k, nullptr, S.p, n, B.p, n, &zero, C.p, n, nullptr), INV);
  BAD(DsymmOz(H, L, LO, n, k, &one, nullptr, n, B.p, n, &zero, C.p, n, nullptr), INV);
  BAD(DsymmOz(H, L, LO, (int64_t)1 << 31, k, &one, S.p, (int64_t)1 << 32, B.p, (int64_t)1 << 32, &zero, C.p, (int64_t)1 << 32, nullptr), INV);
  BAD(DsymmOz(H, L, (cublasFillMode_t)7, n, k, &one, S.p, n, B.p, n, &zero, C.p, n, nullptr), INV);
  BAD(Dsyr2kOz(H, LO, CUBLAS_OP_T, n, k, &one, B.p, k - 1, B.p, n, &zero, D.p, n, nullptr), INV);
  BAD(DtrmmOz(H, L, LO, N, (cublasDiagType_t)9, n, k, &one, S.p, n, B.p, n, C.p, n, nullptr), INV);
  BAD(DtrmmOz(H, L, LO, N, NU, n, k, &one, S.p, n, B.p, n, B.p, n + 1, nullptr), INV);
  BAD(DpotrfOz(H, LO, n, A.p, n, nullptr, nullptr), INV); BAD(DpotrfOz(H, LO, n, A.p, n - 1, &info, nullptr), INV);
  BAD(DpotrsOz(H, LO, n, -1, A.p, n, B.p, n, nullptr), INV); BAD(DtrtriOz(H, LO, (cublasDiagType_t)9, n, A.p, n, &info, nullptr), INV);
  BAD(DpotriOz(nullptr, LO, n, A.p, n, &info, nullptr), DENSEOZ_STATUS_NOT_INITIALIZED);
  denseozOpts_t o; denseozOptsDefault(&o); o.tile = -1; BAD(DpotrfOz(H, LO, n, A.p, n, &info, &o), INV);
  // empty problems do nothing
  BAD(DsymmOz(H, L, LO, 0, k, &one, S.p, n, B.p, n, &zero, C.p, n, nullptr), 0); BAD(Dsyr2kOz(H, LO, N, 0, k, &one, B.p, n, B.p, n, &zero, D.p, n, nullptr), 0);
  BAD(DtrmmOz(H, L, LO, N, NU, n, 0, &one, S.p, n, B.p, n, C.p, n, nullptr), 0); BAD(DpotrfOz(H, LO, 0, nullptr, 1, &info, nullptr), 0); EXPECT(info == 0, "info %d", info);
  BAD(DpotrsOz(H, LO, n, 0, A.p, n, B.p, n, nullptr), 0); BAD(DtrtriOz(H, LO, NU, 0, nullptr, 1, &info, nullptr), 0); BAD(DpotriOz(H, LO, 0, nullptr, 1, &info, nullptr), 0);
  { // alpha = 0 and k = 0 only scale C; A and B are not used
    Mat X(C), R(C), Z(n, k); make_nan(Z); CK(cublasDscal_64(cb, (int64_t)n * k, &al, R.p, 1));
    OK(DsymmOz(H, L, LO, n, k, &zero, S.p, n, Z.p, n, &al, X.p, n, nullptr)); ++runs; EXPECT(diff(X, R) == 0, "alpha = 0: not beta * C");
    Mat Y(S), T(S); CK(cublasDscal_64(cb, (int64_t)n * n, &al, T.p, 1));
    OK(Dsyr2kOz(H, UP, N, n, 0, &one, nullptr, n, nullptr, n, &al, Y.p, n, nullptr)); ++runs; EXPECT(diff(Y, S, UPPER) == 0 && maxerr(Y, T, absm(T), UPPER) == 0, "k = 0: not beta * C");
  }
  // failing pivots, in both triangles and across tile and block boundaries
  int np = quick ? 3000 : 5000; Mat P(np, np); fill(P, 5, true, 0.5 * np); CK(0);
  for (int bad : {1, 64, 512, 513, 2048, 2500, np}) for (int up = 0; up < 2; ++up) for (int min_size : {0, 1 << 20}) {
    Mat F(P); set1(F, bad - 1, -1.0); denseozOptsDefault(&o); o.min_size = min_size;
    OK(DpotrfOz(H, up ? UP : LO, np, F.p, np, &info, &o)); ++runs; EXPECT(info == bad, "potrf: info %d, expected %d (native %d)", info, bad, min_size != 0);
  }
  for (int m : {64, 512, 1024, 4096}) for (int bad : {m, m - 1, 64}) for (int up = 0; up < 2; ++up) for (int min_size : {0, -1}) {  // last pivot
    if (m > np) continue;
    Mat F(m, m); fill(F, 5, true, 0.5 * m + 1); set1(F, bad - 1, -1.0); denseozOptsDefault(&o); o.min_size = min_size;
    OK(DpotrfOz(H, up ? UP : LO, m, F.p, m, &info, &o)); ++runs; EXPECT(info == bad, "potrf n=%d up=%d: info %d, expected %d (min_size %d)", m, up, info, bad, min_size);
  }
  { Mat F = factor(P, false); OK(DpotrfOz(H, LO, np, P.p, np, &info, nullptr)); EXPECT(info == 0, "factorization after a failed one"); }
  for (int min_size : {0, 1 << 20}) for (int bad : {1, 700, n}) {
    denseozOptsDefault(&o); o.min_size = min_size;
    Mat F(A); set1(F, bad - 1, 0.0); Mat F0(F), X(B);
    OK(DtrtriOz(H, LO, NU, n, F.p, n, &info, &o)); ++runs; EXPECT(info == bad && diff(F, F0) == 0, "trtri: info %d, expected %d", info, bad);
    OK(DpotriOz(H, UP, n, F.p, n, &info, &o)); ++runs; EXPECT(info == bad && diff(F, F0) == 0, "potri: info %d, expected %d", info, bad);
    BAD(DpotrsOz(H, LO, n, k, F.p, n, X.p, n, &o), DENSEOZ_STATUS_ZERO_PIVOT); EXPECT(diff(X, B) == 0, "potrs changed B");
  }
  // precision setting, statistics, streams, cache
  BAD(denseozSetMantissaBits(H, -1), INV); OK(denseozSetMantissaBits(H, 55)); OK(denseozGetMantissaBits(H, &bits)); EXPECT(bits == 55, "bits %d", bits);
  denseozStats_t st; denseozOptsDefault(&o); o.stats = &st;
  OK(DsymmOz(H, L, LO, n, k, &one, S.p, n, B.p, n, &zero, C.p, n, &o)); ++runs; EXPECT(st.emu_bits_min == 55 && st.emu_bits_max == 55 && !st.used_native, "handle bits: used %d-%d", st.emu_bits_min, st.emu_bits_max);
  o.mantissa_bits = 0; OK(DsymmOz(H, L, LO, n, k, &one, S.p, n, B.p, n, &zero, C.p, n, &o)); ++runs; EXPECT(st.emu_bits_max > 55, "automatic: used %d-%d", st.emu_bits_min, st.emu_bits_max);
  OK(denseozSetMantissaBits(H, 0));
  { // a call with statistics must not leave a pointer behind that later calls write to
    const int words = 1 << 16; std::vector<int*> bufs(128); std::vector<int> v(words); int changed = 0;  // size of the freed buffer
    for (int*& b : bufs) { CK(cudaMallocAsync((void**)&b, 4 * words, (cudaStream_t)0)); CK(cudaMemsetAsync(b, 0x5a, 4 * words, (cudaStream_t)0)); }
    denseozOpts_t p; denseozOptsDefault(&p);
    OK(DsymmOz(H, L, LO, n, k, &one, S.p, n, B.p, n, &zero, C.p, n, &p)); ++runs;
    for (int* b : bufs) { CK(cudaMemcpy(v.data(), b, 4 * words, cudaMemcpyDeviceToHost)); for (int x : v) changed += x != 0x5a5a5a5a; CK(cudaFreeAsync(b, (cudaStream_t)0)); }
    EXPECT(changed == 0, "a call without statistics overwrote %d words of foreign memory", changed);
    size_t bytes = 0; OK(denseozGetCacheSize(H, &bytes)); EXPECT(bytes >= (size_t)1 << 30, "cache size %zu", bytes);
    // running out of memory has its own error code and does not disturb the next call
    p.workspace_bytes = (size_t)1 << 42; p.min_size = 0; Mat Q(A);
    BAD(DpotrfOz(H, LO, n, Q.p, n, &info, &p), DENSEOZ_STATUS_ALLOC_FAILED);
    p.workspace_bytes = 0; p.min_size = 1 << 20; OK(DpotrfOz(H, LO, n, Q.p, n, &info, &p)); ++runs; EXPECT(info == 0, "native call after a failed one: info %d", info);
  }
  OK(DsymmOz(H, L, LO, n, 20, &one, S.p, n, B.p, n, &zero, C.p, n, &o)); ++runs; EXPECT(st.used_native == 1, "20 right-hand sides should run natively");
  o.emulate = 0; { Mat R(C); OK(DsymmOz(H, L, LO, n, k, &one, S.p, n, B.p, n, &zero, R.p, n, &o)); ++runs; EXPECT(st.emu_bits_max == 0, "emulate = 0 used emulation"); }
  cudaStream_t s, g; CK(cudaStreamCreate(&s)); Mat R(C), X(C);
  OK(DsymmOz(H, L, LO, n, k, &one, S.p, n, B.p, n, &zero, R.p, n, nullptr));
  OK(denseozSetStream(H, s)); OK(denseozGetStream(H, &g)); EXPECT(g == s, "stream");
  OK(DsymmOz(H, L, LO, n, k, &one, S.p, n, B.p, n, &zero, X.p, n, nullptr)); ++runs; EXPECT(diff(X, R) == 0, "result depends on the stream");
  OK(denseozSetStream(H, 0)); CK(cudaStreamDestroy(s));
  OK(denseozGetCublasVersion(H, &ver)); EXPECT(ver >= 130700, "cuBLAS version %d", ver);
  size_t f0, f1, tot; OK(denseozReleaseCache(H)); CK(cudaMemGetInfo(&f0, &tot));
  for (int i = 0; i < 3; ++i) { OK(DpotrfOz(H, LO, np, P.p, np, &info, nullptr)); OK(denseozReleaseCache(H)); }
  CK(cudaMemGetInfo(&f1, &tot)); ++runs; EXPECT(f1 + ((size_t)64 << 20) >= f0, "memory not returned: %zu MB", (f0 - f1) >> 20);
  if (!quick) {  // too little memory: a clear error, not slow native code, and the matrix can be used afterwards
    void* hog = nullptr; CK(cudaMemGetInfo(&f0, &tot)); size_t left = (size_t)700 << 20;
    if (f0 > left && cudaMalloc(&hog, f0 - left) == cudaSuccess) {
      Mat Q(A); BAD(DpotrfOz(H, LO, n, Q.p, n, &info, [] { static denseozOpts_t t; denseozOptsDefault(&t); t.min_size = 0; return &t; }()), DENSEOZ_STATUS_ALLOC_FAILED);
      EXPECT(diff(Q, A) == 0, "matrix changed"); cudaFree(hog);
      OK(DpotrfOz(H, LO, n, Q.p, n, &info, nullptr)); EXPECT(info == 0, "info %d", info);
    }
  }
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  std::string r = argc > 1 ? argv[1] : "all"; quick = argc > 2 && !strcmp(argv[2], "quick");
  CK(cublasCreate(&cb)); CK(denseozCreate(&H));
  struct { const char* n; void (*f)(); } T[] = {{"symm", t_symm}, {"syr2k", t_syr2k}, {"trmm", t_trmm}, {"potrf", t_potrf}, {"potrs", t_potrs}, {"trtri", t_trtri}, {"potri", t_potri}, {"api", t_api}};
  bool found = false;
  for (auto& t : T) if (r == "all" || r == t.n) { found = true; t.f(); }
  if (!found) { printf("unknown routine %s\n", r.c_str()); return 2; }
  OK(denseozDestroy(H)); cublasDestroy(cb);
  printf("%s: %d runs, worst error: automatic %.1e, 55 bits %.1e (badly scaled data: %.1e, not enforced), %d failures\n%s\n", r.c_str(), runs, worst, worst_55, worst_bad, fails, fails ? "FAILED" : "PASSED");
  return fails != 0;
}
