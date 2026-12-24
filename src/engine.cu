/* Shared engine of the DenseOz routines: device kernels and call set-up/clean-up. See engine.h. */
#include "engine.h"

namespace {

__device__ __forceinline__ double &at(double *p, long ld, bool t, int i, int j) {
    return t ? p[j + (long)i * ld] : p[i + (long)j * ld];
}

// D(i,j) = S(i,j) for i >= j, or i > j if skip_diag
__global__ void k_tri_set(double *Dp, long ldD, bool Dt, int c, const double *S, long ldS, bool skip_diag) {
    for (int j = blockIdx.y; j < c; j += gridDim.y)
        for (int i = j + skip_diag + blockIdx.x * blockDim.x + threadIdx.x; i < c; i += gridDim.x * blockDim.x)
            at(Dp, ldD, Dt, i, j) = S[i + (long)j * ldS];
}
// D(i,j) = beta * D(i,j) + S(i,j) + S(j,i) for i >= j   (beta = 0 does not read D)
__global__ void k_tri_sym_add(double *Dp, long ldD, bool Dt, int c, const double *S, long ldS, double beta) {
    for (int j = blockIdx.y; j < c; j += gridDim.y)
        for (int i = j + blockIdx.x * blockDim.x + threadIdx.x; i < c; i += gridDim.x * blockDim.x) {
            double &d = at(Dp, ldD, Dt, i, j);
            double  v = S[i + (long)j * ldS] + S[j + (long)i * ldS];
            d = (beta == 0.0) ? v : beta * d + v;
        }
}
// W(i,j) = L(i,j) for i >= j; above the diagonal 0, or L(j,i) if sym; ones on the diagonal if unit
__global__ void k_tri_to_dense(double *Lp, long ldL, bool Lt, int c, double *W, long ldW, bool sym, bool unit) {
    for (int j = blockIdx.y; j < c; j += gridDim.y)
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < c; i += gridDim.x * blockDim.x) {
            double v = 0.0;
            if (i == j && unit) v = 1.0;
            else if (i >= j) v = at(Lp, ldL, Lt, i, j);
            else if (sym) v = at(Lp, ldL, Lt, j, i);
            W[i + (long)j * ldW] = v;
        }
}
// X(i,j) = T(i,j)
__global__ void k_dense_to_view(const double *T, long ldT, double *Xp, long ldX, bool Xt, int m, int c) {
    if (Xt) {  // coalesce on the stored layout
        for (int i = blockIdx.y; i < m; i += gridDim.y)
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < c; j += gridDim.x * blockDim.x)
                Xp[j + (long)i * ldX] = T[i + (long)j * ldT];
    } else {
        for (int j = blockIdx.y; j < c; j += gridDim.y)
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x)
                Xp[i + (long)j * ldX] = T[i + (long)j * ldT];
    }
}

__global__ void k_scale(double *Xp, long ldX, bool Xt, int m, int c, double beta, bool lower_only) {
    int fast = Xt ? c : m, slow = Xt ? m : c;
    for (int q = blockIdx.y; q < slow; q += gridDim.y)
        for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < fast; p += gridDim.x * blockDim.x) {
            if (lower_only && (Xt ? q < p : p < q)) continue;
            double &x = Xp[p + (long)q * ldX];
            x = (beta == 0.0) ? 0.0 : beta * x;
        }
}
__global__ void k_first_bad(const double *Dp, long ldD, int c, bool zero, int *out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < c; i += gridDim.x * blockDim.x) {
        double d = Dp[i + (long)i * ldD];
        if (zero ? d == 0.0 : !(d > 0.0)) atomicMin(out, i + 1);
    }
}

dim3 grid2(int fast, int slow) {
    return dim3((unsigned)std::max(1, std::min((fast + 255) / 256, 64)), (unsigned)std::max(1, std::min(slow, 4096)));
}

}  // namespace

namespace denseoz {

void tri_set(View D, const double *S, long ldS, bool skip_diag, cudaStream_t s) {
    k_tri_set<<<grid2(D.c, D.c), 256, 0, s>>>(D.p, D.ld, D.t, D.c, S, ldS, skip_diag);
    OZ_CU(cudaGetLastError());
}
void tri_sym_add(View D, const double *S, long ldS, double beta, cudaStream_t s) {
    k_tri_sym_add<<<grid2(D.c, D.c), 256, 0, s>>>(D.p, D.ld, D.t, D.c, S, ldS, beta);
    OZ_CU(cudaGetLastError());
}
void tri_to_dense(View L, double *W, long ldW, bool unit, cudaStream_t s) {
    k_tri_to_dense<<<grid2(L.c, L.c), 256, 0, s>>>(L.p, L.ld, L.t, L.c, W, ldW, false, unit);
    OZ_CU(cudaGetLastError());
}
void sym_to_dense(View L, double *W, long ldW, cudaStream_t s) {
    k_tri_to_dense<<<grid2(L.c, L.c), 256, 0, s>>>(L.p, L.ld, L.t, L.c, W, ldW, true, false);
    OZ_CU(cudaGetLastError());
}
void dense_to_view(const double *T, long ldT, View X, cudaStream_t s) {
    k_dense_to_view<<<X.t ? grid2(X.c, X.m) : grid2(X.m, X.c), 256, 0, s>>>(T, ldT, X.p, X.ld, X.t, X.m, X.c);
    OZ_CU(cudaGetLastError());
}

void scale(View X, double beta, bool lower_only, cudaStream_t s) {
    if (beta == 1.0) return;
    k_scale<<<X.t ? grid2(X.c, X.m) : grid2(X.m, X.c), 256, 0, s>>>(X.p, X.ld, X.t, X.m, X.c, beta, lower_only);
    OZ_CU(cudaGetLastError());
}
static void first_pivot(View D, bool zero, int *out, cudaStream_t s) {
    OZ_CU(cudaMemsetAsync(out, 0x7f, sizeof(int), s));  // larger than any index
    k_first_bad<<<std::max(1, std::min((D.c + 255) / 256, 1024)), 256, 0, s>>>(D.p, D.ld, D.c, zero, out);
    OZ_CU(cudaGetLastError());
}
void first_zero_pivot(View D, int *out, cudaStream_t s) { first_pivot(D, true, out, s); }
void first_bad_pivot(View D, int *out, cudaStream_t s) { first_pivot(D, false, out, s); }

denseozStatus_t cache_get(denseozHandle_t handle, Cache **out) {
    int dev = 0;
    DENSEOZ_CHECK_CUDA(cudaGetDevice(&dev));
    if (handle->cache && handle->cache->device != dev) { delete handle->cache; handle->cache = nullptr; }
    if (!handle->cache) {
        handle->cache = new Cache;
        handle->cache->device = dev;
    }
    *out = handle->cache;
    return DENSEOZ_STATUS_SUCCESS;
}

void Pool::raise(int dev) {
    OZ_CU(cudaDeviceGetMemPool(&pool, dev));
    OZ_CU(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &old));
    uint64_t keep = UINT64_MAX;
    OZ_CU(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep));
    set = true;
}

// Sizes and allocates the emulation workspace (one buffer from the current mempool, reused by every
// GEMM). n is the largest dimension of the problem. Measured for cuRFP's Cholesky on an RTX 5070 Ti:
// 1 GiB loses nothing up to n = 16384; above that, 2 GiB costs ~3% against 4 GiB, and 1 GiB needs
// GEMM splitting (~10%).
void start(Core &z, int n, size_t scratch, size_t *wsb_out) {
    denseozOpts_t &o   = z.o;
    const size_t   GiB = (size_t)1 << 30;
    size_t         wsb = o.workspace_bytes;
    if (wsb == 0) {
        if (o.mem_budget_bytes)
            wsb = std::min(std::max(o.mem_budget_bytes > scratch ? o.mem_budget_bytes - scratch : 0, GiB), 4 * GiB);
        else
            wsb = n <= 16384 ? GiB : 2 * GiB;
        size_t fr = 0, tot = 0;
        OZ_CU(cudaMemGetInfo(&fr, &tot));
        fr += z.lt.ws ? z.lt.wsb : 0;  // a cached workspace would be reused
        size_t margin = (size_t)768 << 20;
        wsb = std::min(wsb, fr > margin ? fr - margin : 0);
        wsb &= ~(((size_t)64 << 20) - 1);
        // Without room for the workspace large GEMMs would silently run natively, ~10x slower
        if (o.emulate && n >= 1024 && wsb < ((size_t)128 << 20)) throw Error{DENSEOZ_STATUS_ALLOC_FAILED};
    }
    if (!o.emulate) wsb = std::min(wsb, (size_t)64 << 20);
    if (o.emulate && wsb < 2 * GiB && n > 16384) { z.chunk_m = 8192; z.chunk_k = 4096; }
    if (z.lt.ws && z.lt.wsb != wsb) { OZ_CU(cudaFreeAsync(z.lt.ws, z.s)); z.lt.ws = nullptr; }
    z.lt.configure(z.s, o.emulate != 0, wsb, o.mantissa_bits);
    if (o.stats && o.emulate) {
        z.lt.nbits_cap = 1 << 16;
        OZ_CU(cudaMallocAsync((void **)&z.lt.d_bits, sizeof(int) * z.lt.nbits_cap, z.s));
        OZ_CU(cudaMemsetAsync(z.lt.d_bits, 0xff, sizeof(int) * z.lt.nbits_cap, z.s));
    }
    z.acquire_ws();
    *wsb_out = wsb;
}

void collect_stats(Core &z, size_t wsb, size_t scratch) {
    denseozStats_t *S = z.o.stats;
    z.prof.resolve(S);
    S->workspace_bytes = wsb;
    S->scratch_bytes   = scratch;
    S->gemm_splits     = z.splits;
    if (z.lt.d_bits && z.lt.nbits) {
        std::vector<int> b(std::min(z.lt.nbits, z.lt.nbits_cap));
        OZ_CU(cudaMemcpy(b.data(), z.lt.d_bits, sizeof(int) * b.size(), cudaMemcpyDeviceToHost));
        for (int v : b) {
            if (v <= 0) { S->emu_fallbacks++; continue; }
            S->emu_bits_min = S->emu_bits_min ? std::min(S->emu_bits_min, v) : v;
            S->emu_bits_max = std::max(S->emu_bits_max, v);
        }
    }
}

denseozStatus_t get_opts(denseozHandle_t handle, const denseozOpts_t *opts, denseozOpts_t *out) {
    if (opts) *out = *opts; else denseozOptsDefault(out);
    if (out->mantissa_bits < 0) out->mantissa_bits = handle->mantissa_bits;
    if (out->tile < 0 || out->outer_nb < 0) return DENSEOZ_STATUS_INVALID_VALUE;
    int v = 0;
    DENSEOZ_CHECK_CUBLAS(cublasGetVersion(handle->cublas, &v));
    if (out->emulate && v < 130700) return DENSEOZ_STATUS_CUBLAS_TOO_OLD;
    return DENSEOZ_STATUS_SUCCESS;
}

}  // namespace denseoz
