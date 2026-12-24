// Speed, peak GPU memory and accuracy of DenseOz against native FP64 and NVIDIA's built-in emulation.
//   bench_denseoz ROUTINE N [K] [methods] [reps] [decades]
// ROUTINE: symm syr2k trmm potrf potrs trtri potri. K: right-hand sides / inner dimension (default N).
// methods: comma list of native, nvidia (built-in emulation switched on), and mantissa bits for
// DenseOz (0 = automatic; append :T for another tile size), which never switch to native code;
// "default" = DenseOz with default options. Prints CSV. Times are the best of reps.
// Accuracy: 2000 sampled entries recomputed in double-double; |entry - exact| / sum |terms| for
// products, the same for the residuals of the factorization, solve and inverses.
#include <denseoz.h>

#include <cusolverDn.h>
#include <nvml.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { int e_ = (int)(x); if (e_) { printf("error %d at line %d: %s\n", e_, __LINE__, #x); exit(2); } } while (0)
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Watch {  // peak memory of the GPU, and whether another compute process was there
  std::atomic<bool> run{true}, other{false}; std::atomic<unsigned long long> peak{0}; std::thread th; nvmlDevice_t d;
  Watch() {
    CK(nvmlInit()); CK(nvmlDeviceGetHandleByIndex(0, &d));
    th = std::thread([this] { while (run) {
      nvmlMemory_t m; if (nvmlDeviceGetMemoryInfo(d, &m) == NVML_SUCCESS && m.used > peak) peak = m.used;
      unsigned c = 32; nvmlProcessInfo_t p[32];
      if (nvmlDeviceGetComputeRunningProcesses(d, &c, p) == NVML_SUCCESS) for (unsigned i = 0; i < c; ++i) if (p[i].pid != (unsigned)getpid()) other = true;
      usleep(500); } });
  }
  unsigned long long used() { nvmlMemory_t m; CK(nvmlDeviceGetMemoryInfo(d, &m)); return m.used; }
  ~Watch() { run = false; th.join(); }
};
// symmetric test matrix (random, diagonally dominant) and rectangular ones, scaled over dec decades
struct Gen {
  int kind, n; double dec;  // 0: random, 1: symmetric with diagonal n/2
  __host__ __device__ static uint64_t mix(uint64_t x) { x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31); }
  __host__ __device__ static double u(uint64_t a) { return (mix(a) >> 11) * 0x1p-53 - 0.5; }
  __device__ double operator()(long i, long j, uint64_t seed) const {
    if (kind && i < j) { long t = i; i = j; j = t; }
    double v = u(seed + i * 0x9E3779B97F4A7C15ull + j * 0xC2B2AE3D27D4EB4Full);
    if (kind && i == j) v += 0.5 * n;
    if (dec > 0) v *= exp(2.302585092994046 * dec * (u(77 * (i + 1)) + (kind ? u(77 * (j + 1)) : u(78 * (j + 1)))));
    return v;
  }
};
__global__ void k_fill(double* p, long m, long n, uint64_t seed, Gen g) {
  for (long q = blockIdx.x * (long)blockDim.x + threadIdx.x; q < m * n; q += (long)gridDim.x * blockDim.x) p[q] = g(q % m, q / m, seed);
}
struct dd { double hi, lo; };
__device__ static inline dd fma_dd(dd a, double x, double y) {
  double p = x * y, pe = fma(x, y, -p), s = a.hi + p, bb = s - a.hi, e = (a.hi - (s - bb)) + (p - bb) + a.lo + pe, hi = s + e;
  return {hi, e - (hi - s)};
}
enum { SYMM, SYR2K, TRMM, POTRF, POTRS, TRTRI, POTRI };
struct Ctx {  // all with uplo = lower
  int r, n, k; const double *A, *B, *X; Gen g;
  __device__ double sy(const double* a, long i, long j) const { return i >= j ? a[i + j * n] : a[j + i * n]; }
  __device__ double lo(const double* a, long i, long j) const { return i >= j ? a[i + j * n] : 0.0; }
  __device__ void term(int t, int i, int j, double& x, double& y) const {
    switch (r) {
      case SYMM:  x = sy(A, i, t); y = B[t + (long)j * n]; break;
      case SYR2K: if (t < k) { x = A[i + (long)t * n]; y = B[j + (long)t * n]; } else { x = B[i + (long)(t - k) * n]; y = A[j + (long)(t - k) * n]; } break;
      case TRMM:  x = lo(A, i, t); y = B[t + (long)j * n]; break;
      case POTRF: x = lo(X, i, t); y = lo(X, j, t); break;
      case POTRS: x = g(i, t, 1); y = X[t + (long)j * n]; break;
      case TRTRI: x = lo(X, i, t); y = lo(A, t, j); break;
      default:    x = sy(X, i, t); y = g(t, j, 1);
    }
  }
  __device__ double target(int i, int j) const {
    switch (r) { case POTRF: return g(i, j, 1); case POTRS: return B[i + (long)j * n]; case TRTRI: case POTRI: return i == j; default: return X[i + (long)j * n]; }
  }
};
__global__ void k_err(Ctx c, const int2* ij, double* out) {
  int i = ij[blockIdx.x].x, j = ij[blockIdx.x].y, L = c.r == SYR2K ? 2 * c.k : c.n; dd a{0, 0}; double ab = 0;
  for (int t = threadIdx.x; t < L; t += blockDim.x) { double x, y; c.term(t, i, j, x, y); a = fma_dd(a, x, y); ab += fabs(x * y); }
  __shared__ double h[256], l[256], s[256]; h[threadIdx.x] = a.hi; l[threadIdx.x] = a.lo; s[threadIdx.x] = ab; __syncthreads();
  if (threadIdx.x) return;
  dd t{0, 0}; double w = 0, v = c.target(i, j);
  for (int q = 0; q < 256; ++q) { t = fma_dd(t, h[q], 1.0); t = fma_dd(t, l[q], 1.0); w += s[q]; }
  if (c.r == POTRS) w += fabs(v);
  out[blockIdx.x] = fabs((v - t.hi) - t.lo) / w;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 3) { puts("bench_denseoz ROUTINE N [K] [methods] [reps] [decades]"); return 2; }
  const char* names[] = {"symm", "syr2k", "trmm", "potrf", "potrs", "trtri", "potri"}; int r = -1;
  for (int i = 0; i < 7; ++i) if (!strcmp(argv[1], names[i])) r = i;
  if (r < 0) { puts("unknown routine"); return 2; }
  long n = atol(argv[2]), k = argc > 3 && atol(argv[3]) > 0 ? atol(argv[3]) : n; std::string methods = argc > 4 ? argv[4] : "native,nvidia,0,63,55";
  int reps = argc > 5 ? atoi(argv[5]) : 3; double dec = argc > 6 ? atof(argv[6]) : 0;
  Watch W; cublasHandle_t cb; cusolverDnHandle_t cs; cusolverDnParams_t par; denseozHandle_t H; CK(cublasCreate(&cb)); CK(cusolverDnCreate(&cs)); CK(cusolverDnCreateParams(&par)); CK(denseozCreate(&H));
  const cublasFillMode_t LO = CUBLAS_FILL_MODE_LOWER; const cublasSideMode_t LE = CUBLAS_SIDE_LEFT; const cublasOperation_t N_ = CUBLAS_OP_N; const cublasDiagType_t NU = CUBLAS_DIAG_NON_UNIT;
  bool hasB = r <= TRMM || r == POTRS, hasC = r <= TRMM, factor_in = r >= POTRS; double one = 1, zero = 0; int info = 0, *di; CK(cudaMalloc(&di, 4));
  auto alloc = [](long c) { double* p; if (cudaMalloc(&p, 8 * c) != cudaSuccess) { puts("does not fit in GPU memory"); exit(3); } return p; };
  double *A = alloc(n * (r == SYR2K ? k : n)), *B = hasB ? alloc(n * k) : nullptr, *C = hasC ? alloc(r == SYR2K ? n * n : n * k) : nullptr;
  Gen gs{r != SYR2K, (int)n, dec}, gr{0, (int)n, dec};
  auto fill = [&](double* p, long m, long c, uint64_t seed, Gen g) { k_fill<<<4096, 256>>>(p, m, c, seed, g); CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); };
  auto prepare = [&] {
    fill(A, n, r == SYR2K ? k : n, 1, gs); if (hasB) fill(B, n, k, 2, gr);
    if (factor_in) { denseozOpts_t o; denseozOptsDefault(&o); CK(DpotrfOz(H, LO, n, A, n, &info, &o)); CK(info); CK(denseozReleaseCache(H)); }
  };
  auto stock = [&](bool emu) -> double {  // seconds
    cublasMath_t bm = emu ? CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH : CUBLAS_DEFAULT_MATH; cusolverMathMode_t sm = emu ? CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH : CUSOLVER_DEFAULT_MATH;
    CK(cublasSetMathMode(cb, bm)); CK(cublasSetEmulationStrategy(cb, CUBLAS_EMULATION_STRATEGY_EAGER)); CK(cusolverDnSetMathMode(cs, sm)); CK(cusolverDnSetEmulationStrategy(cs, CUDA_EMULATION_STRATEGY_EAGER));
    void* w = nullptr; size_t a = 0, b = 0; std::vector<char> hw; int lw = 0;
    auto wk = [&] { if (a && cudaMalloc(&w, a) != cudaSuccess) return false; hw.resize(b + 8); return true; };
    if (r == POTRF) CK(cusolverDnXpotrf_bufferSize(cs, par, LO, n, CUDA_R_64F, A, n, CUDA_R_64F, &a, &b));
    if (r == TRTRI) CK(cusolverDnXtrtri_bufferSize(cs, LO, NU, n, CUDA_R_64F, A, n, &a, &b));
    if (r == POTRI) { CK(cusolverDnDpotri_bufferSize(cs, LO, n, A, n, &lw)); a = 8ull * lw; }
    if (!wk()) return -1;
    double t = now(); int e = 0;
    switch (r) {
      case SYMM:  e = cublasDsymm(cb, LE, LO, n, k, &one, A, n, B, n, &zero, C, n); break;
      case SYR2K: e = cublasDsyr2k(cb, LO, N_, n, k, &one, A, n, B, n, &zero, C, n); break;
      case TRMM:  e = cublasDtrmm(cb, LE, LO, N_, NU, n, k, &one, A, n, B, n, C, n); break;
      case POTRF: e = cusolverDnXpotrf(cs, par, LO, n, CUDA_R_64F, A, n, CUDA_R_64F, w, a, hw.data(), b, di); break;
      case POTRS: e = cusolverDnXpotrs(cs, par, LO, n, k, CUDA_R_64F, A, n, CUDA_R_64F, B, n, di); break;
      case TRTRI: e = cusolverDnXtrtri(cs, LO, NU, n, CUDA_R_64F, A, n, w, a, hw.data(), b, di); break;
      case POTRI: e = cusolverDnDpotri(cs, LO, n, A, n, (double*)w, lw, di); break;
    }
    CK(cudaDeviceSynchronize()); t = now() - t; if (w) cudaFree(w); return e ? -1 : t;
  };
  auto ours = [&](const denseozOpts_t& o) -> double {
    double t = now(); int e = 0;
    switch (r) {
      case SYMM:  e = DsymmOz(H, LE, LO, n, k, &one, A, n, B, n, &zero, C, n, &o); break;
      case SYR2K: e = Dsyr2kOz(H, LO, N_, n, k, &one, A, n, B, n, &zero, C, n, &o); break;
      case TRMM:  e = DtrmmOz(H, LE, LO, N_, NU, n, k, &one, A, n, B, n, C, n, &o); break;
      case POTRF: e = DpotrfOz(H, LO, n, A, n, &info, &o); break;
      case POTRS: e = DpotrsOz(H, LO, n, k, A, n, B, n, &o); break;
      case TRTRI: e = DtrtriOz(H, LO, NU, n, A, n, &info, &o); break;
      case POTRI: e = DpotriOz(H, LO, n, A, n, &info, &o); break;
    }
    t = now() - t; if (e) printf("# %s\n", denseozStatusString((denseozStatus_t)e)); return e ? -1 : t;
  };
  double nn = n, kk = k, fl[] = {2 * nn * nn * kk, 2 * nn * nn * kk, nn * nn * kk, nn * nn * nn / 3, 2 * nn * nn * kk, nn * nn * nn / 3, 2 * nn * nn * nn / 3};
  int ns = 2000; std::vector<int2> ij(ns); srand(7);
  int2* dij; double* de; CK(cudaMalloc(&dij, 8 * ns)); CK(cudaMalloc(&de, 8 * ns));
  bool tri_out = r == SYR2K || r >= POTRF, inv = r == TRTRI || r == POTRI; long cols = r == SYMM || r == TRMM || r == POTRS ? k : n;
  for (int q = 0; q < ns; ++q) { long i = rand() % n, j = rand() % cols; if (inv && q % 4 == 0) j = i; if (tri_out && r != POTRS && r != POTRI && i < j) std::swap(i, j); ij[q] = {(int)i, (int)j}; }
  CK(cudaMemcpy(dij, ij.data(), 8 * ns, cudaMemcpyHostToDevice));
  std::stringstream ss(methods); std::string m;
  while (std::getline(ss, m, ',')) {
    CK(denseozReleaseCache(H)); cublasDestroy(cb); CK(cublasCreate(&cb)); CK(cudaMemPoolTrimTo([] { cudaMemPool_t p; cudaDeviceGetMemPool(&p, 0); return p; }(), 0));
    prepare(); size_t f0, tot; CK(cudaMemGetInfo(&f0, &tot)); unsigned long long base = W.used(); W.peak = 0; W.other = false;
    bool st = m == "native" || m == "nvidia"; denseozOpts_t o; denseozOptsDefault(&o);
    if (!st && m != "default") { o.min_size = 0; o.mantissa_bits = atoi(m.c_str()); auto c = m.find(':'); if (c != std::string::npos) o.tile = atoi(m.c_str() + c + 1); }
    double best = -1;
    unsigned long long peak = 0;
    for (int q = 0; q < reps; ++q) {
      if (q && !hasC) { if (factor_in && r != POTRS) prepare(); else if (r == POTRF) fill(A, n, n, 1, gs); else fill(B, n, k, 2, gr); }
      W.peak = 0; double t = st ? stock(m == "nvidia") : ours(o); peak = std::max<unsigned long long>(peak, W.peak); if (t < 0) { best = -1; break; }
      best = best < 0 ? t : std::min(best, t); if (st && t > 4) break;
    }
    double emax = -1, emed = -1;
    if (best > 0) {
      if (!st) { size_t f; CK(denseozReleaseCache(H)); CK(cudaMemGetInfo(&f, &tot)); }
      double *A2 = A, *B2 = B, *X = r == POTRF || inv ? A : (r == POTRS ? B : C), *tmp = nullptr;
      bool ok = true;
      if (r == POTRS || r == TRTRI) {  // the original right-hand sides / factor are needed as well
        ok = cudaMalloc(&tmp, 8 * n * (r == POTRS ? k : n)) == cudaSuccess;
        if (ok && r == POTRS) { fill(tmp, n, k, 2, gr); B2 = tmp; }
        if (ok && r == TRTRI) { fill(tmp, n, n, 1, gs); CK(DpotrfOz(H, LO, n, tmp, n, &info, nullptr)); CK(denseozReleaseCache(H)); A2 = tmp; }
      }
      if (ok) {
        k_err<<<ns, 256>>>(Ctx{r, (int)n, (int)k, A2, B2, X, gs}, dij, de); CK(cudaGetLastError()); std::vector<double> e(ns); CK(cudaMemcpy(e.data(), de, 8 * ns, cudaMemcpyDeviceToHost));
        std::sort(e.begin(), e.end()); emax = e.back(); emed = e[ns / 2];
      }
      if (tmp) cudaFree(tmp);
    }
    printf("%s,%ld,%ld,%g,%s,%.4f,%.3f,%.2f,%.1e,%.1e%s\n", names[r], n, k, dec, m.c_str(), best, best > 0 ? fl[r] / best / 1e12 : 0, (peak > base ? peak - base : 0) / 1e9, emed, emax, W.other ? ",SHARED-GPU" : "");
  }
}
