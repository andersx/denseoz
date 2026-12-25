/*
 * Shared engine of the DenseOz routines: FP64 linear algebra on triangles and rectangles built from
 * large GEMMs in emulated FP64 (cuBLASLt, Ozaki-II).
 *
 *   View     strided view of a sub-block, stored normally or transposed. An upper triangle is the
 *            transposed view of a lower one, so every algorithm is written for lower only.
 *   LtGemm   cuBLASLt GEMM with a caller-owned workspace and cached algorithm choices
 *   Cache    state kept in the handle between calls
 *   Core     GEMM (split when it cannot be emulated within the workspace), SYRK, tile products
 *   Tri      recursive triangular solve and multiply with a lower triangle
 *   run      common set-up, clean-up and statistics of one call
 *
 * Derived from the engine of cuRFP (https://github.com/andersx/curfp).
 */
#ifndef DENSEOZ_ENGINE_H
#define DENSEOZ_ENGINE_H

#include <cublasLt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <tuple>
#include <vector>

#include "internal.h"

namespace denseoz {

// ---------------------------------------------------------------------------
// A logical m x c block X, stored normally (X(i,j) at p[i + j*ld]) or transposed (at p[j + i*ld])
// ---------------------------------------------------------------------------
struct View {
    double *p;
    long    ld;
    int     m, c;
    bool    t;
    View sub(int i, int j, int mm, int cc) const {
        View v = *this;
        v.p    = t ? p + j + (long)i * ld : p + i + (long)j * ld;
        v.m    = mm;
        v.c    = cc;
        return v;
    }
    View T() const { return View{p, ld, c, m, !t}; }  // the transposed logical block, same storage
};
// The lower triangle L of a symmetric matrix, or L with A = L (lower) or A = L^T (upper)
inline View lower_view(cublasFillMode_t uplo, int64_t n, const double *A, int64_t lda) {
    return View{const_cast<double *>(A), (long)lda, (int)n, (int)n, uplo == CUBLAS_FILL_MODE_UPPER};
}

// ---------------------------------------------------------------------------
// Small device kernels (engine.cu). Of the square views D and L only the lower triangle is read or
// written; S and W are dense column-major scratch.
// ---------------------------------------------------------------------------
void tri_set(View D, const double *S, long ldS, bool skip_diag, cudaStream_t s);       // D = S
void tri_sym_add(View D, const double *S, long ldS, double beta, cudaStream_t s);     // D = beta * D + S + S^T
void tri_to_dense(View L, double *W, long ldW, bool unit, cudaStream_t s);            // W = L, zero above
void sym_to_dense(View L, double *W, long ldW, cudaStream_t s);                       // W = L mirrored
void dense_to_view(const double *T, long ldT, View X, cudaStream_t s);                // X = T (rectangular)
void scale(View X, double beta, bool lower_only, cudaStream_t s);                     // X = beta * X (0: X not read)
void first_zero_pivot(View D, int *out, cudaStream_t s);  // the same for the first element equal to 0
void first_bad_pivot(View D, int *out, cudaStream_t s);  // *out = 1-based first diagonal element not > 0, or a huge value

// ---------------------------------------------------------------------------
// Error plumbing
// ---------------------------------------------------------------------------
struct Error { denseozStatus_t st; };
inline void report(const char *what, int code, int line) {
    if (getenv("DENSEOZ_DEBUG")) fprintf(stderr, "denseoz: %s failed (code %d) at line %d\n", what, code, line);
}
#define OZ_CB(x)                                                                         \
    do {                                                                                 \
        cublasStatus_t s_ = (x);                                                         \
        if (s_ != CUBLAS_STATUS_SUCCESS) { report("cuBLAS", (int)s_, __LINE__); throw Error{from_cublas_status(s_)}; } \
    } while (0)
#define OZ_CS(x)                                                                         \
    do {                                                                                 \
        cusolverStatus_t s_ = (x);                                                       \
        if (s_ != CUSOLVER_STATUS_SUCCESS) { report("cuSOLVER", (int)s_, __LINE__); throw Error{from_cusolver_status(s_)}; } \
    } while (0)
#define OZ_CU(x)                                                                         \
    do {                                                                                 \
        cudaError_t e_ = (x);                                                            \
        if (e_ != cudaSuccess) {                                                         \
            report(cudaGetErrorString(e_), (int)e_, __LINE__);                           \
            throw Error{e_ == cudaErrorMemoryAllocation ? DENSEOZ_STATUS_ALLOC_FAILED : DENSEOZ_STATUS_EXECUTION_FAILED}; \
        }                                                                                \
    } while (0)

// ---------------------------------------------------------------------------
// Statistics: CUDA event pairs per call, resolved at the end
// ---------------------------------------------------------------------------
struct Prof {
    bool                                        on = false;
    bool                                        emulated = false;
    cudaStream_t                                s  = 0;
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> ev;
    std::vector<int>                            cat;
    std::vector<double>                         evflops;
    std::vector<cudaEvent_t>                    pool;
    double                                      flops[DENSEOZ_T_COUNT] = {};
    int                                         calls[DENSEOZ_T_COUNT] = {};

    cudaEvent_t get() {
        if (!pool.empty()) { cudaEvent_t e = pool.back(); pool.pop_back(); return e; }
        cudaEvent_t e;
        OZ_CU(cudaEventCreate(&e));
        return e;
    }
    void begin(int c, double fl) {
        flops[c] += fl;
        calls[c]++;
        if (!on) return;
        cudaEvent_t a = get(), b = get();
        OZ_CU(cudaEventRecord(a, s));
        ev.push_back({a, b});
        cat.push_back(c);
        evflops.push_back(fl);
    }
    void end() {
        if (!on) return;
        OZ_CU(cudaEventRecord(ev.back().second, s));
    }
    void resolve(denseozStats_t *st) {
        for (int c = 0; c < DENSEOZ_T_COUNT; ++c) { st->flops[c] = flops[c]; st->calls[c] = calls[c]; }
        if (!on) return;
        cudaStreamSynchronize(s);
        for (size_t i = 0; i < ev.size(); ++i) {
            float ms = 0;
            cudaEventElapsedTime(&ms, ev[i].first, ev[i].second);
            st->seconds[cat[i]] += ms * 1e-3;
            bool emu_cat = cat[i] == DENSEOZ_T_GEMM || cat[i] == DENSEOZ_T_DIAG || cat[i] == DENSEOZ_T_TILE;
            if (emulated && emu_cat && evflops[i] >= 4e10 && evflops[i] / (ms * 1e-3) < 1e12) st->emu_slow_calls++;
        }
    }
    ~Prof() {
        for (auto &e : ev) { cudaEventDestroy(e.first); cudaEventDestroy(e.second); }
        for (auto e : pool) cudaEventDestroy(e);
    }
};

// ---------------------------------------------------------------------------
// cuBLASLt GEMM with explicit workspace (no allocations inside cuBLAS).
// C = alpha * op(A) * op(B) + beta * C
// ---------------------------------------------------------------------------
struct LtGemm {
    cublasLtHandle_t        lt   = nullptr;
    cublasLtMatmulDesc_t    desc[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cublasLtEmulationDesc_t edesc = nullptr;
    cudaStream_t            s    = 0;
    void                   *ws   = nullptr;
    size_t                  wsb  = 0;
    bool                    emulate = true;
    int                    *d_bits = nullptr;  // profile: one slot per emulated call
    int                     nbits_cap = 0, nbits = 0;
    struct Algo { cublasLtMatmulAlgo_t algo; size_t ws; };
    std::map<std::tuple<int, int, int, int, int, long, long, long>, Algo> cache;

    int    cfg_emu = -1, cfg_bits = -1;
    size_t cache_wsb = 0;
    // Called at the start of every routine: keeps the handle, descriptors and algorithm
    // cache from earlier calls when the configuration is unchanged.
    void configure(cudaStream_t stream, bool emu, size_t wb, int bits) {
        s = stream; wsb = wb;
        d_bits = nullptr; nbits = 0; nbits_cap = 0;
        if (!lt) OZ_CB(cublasLtCreate(&lt));
        if (cfg_emu != (int)emu || cfg_bits != bits) {
            destroy_descs();
            emulate = emu;
            init_descs(bits);
            cfg_emu = emu; cfg_bits = bits;
            cache.clear();
        }
        if (cache_wsb != wb) { cache.clear(); cache_wsb = wb; }
    }
    // bits > 0: fixed mantissa control with that many bits; bits == 0: automatic
    void init_descs(int bits) {
        if (emulate) {
            OZ_CB(cublasLtEmulationDescCreate(&edesc));
            cublasEmulationStrategy_t strat = CUBLAS_EMULATION_STRATEGY_EAGER;
            OZ_CB(cublasLtEmulationDescSetAttribute(edesc, CUBLASLT_EMULATION_DESC_STRATEGY, &strat, sizeof(strat)));
            cudaEmulationMantissaControl ctl = bits > 0 ? CUDA_EMULATION_MANTISSA_CONTROL_FIXED : CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC;
            OZ_CB(cublasLtEmulationDescSetAttribute(edesc, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL, &ctl, sizeof(ctl)));
            if (bits > 0) {
                int32_t b = bits;
                OZ_CB(cublasLtEmulationDescSetAttribute(edesc, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT, &b, sizeof(b)));
            }
        }
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                OZ_CB(cublasLtMatmulDescCreate(&desc[a][b], emulate ? CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT : CUBLAS_COMPUTE_64F, CUDA_R_64F));
                cublasOperation_t ta = a ? CUBLAS_OP_T : CUBLAS_OP_N, tb = b ? CUBLAS_OP_T : CUBLAS_OP_N;
                OZ_CB(cublasLtMatmulDescSetAttribute(desc[a][b], CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
                OZ_CB(cublasLtMatmulDescSetAttribute(desc[a][b], CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
                if (emulate)
                    OZ_CB(cublasLtMatmulDescSetAttribute(desc[a][b], CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, &edesc, sizeof(edesc)));
            }
    }
    // Must be called before d_bits is freed: the descriptors outlive the call and would otherwise
    // keep writing bit counts to its address.
    void detach_bits() {
        if (!d_bits) return;
        d_bits = nullptr;
        if (!edesc) return;
        int *none = nullptr;
        bool ok = cublasLtEmulationDescSetAttribute(edesc, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, &none,
                                                    sizeof(none)) == CUBLAS_STATUS_SUCCESS;
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                ok = ok && cublasLtMatmulDescSetAttribute(desc[a][b], CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, &edesc,
                                                          sizeof(edesc)) == CUBLAS_STATUS_SUCCESS;
        if (!ok) destroy_descs();  // rebuilt by the next configure()
    }
    void destroy_descs() {
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                if (desc[a][b]) { cublasLtMatmulDescDestroy(desc[a][b]); desc[a][b] = nullptr; }
        if (edesc) { cublasLtEmulationDescDestroy(edesc); edesc = nullptr; }
        cfg_emu = -1;
    }
    void destroy() {
        destroy_descs();
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
        cache.clear();
    }
    static void make_layouts(bool ta, bool tb, int m, int n, int k, long lda, long ldb, long ldc,
                             cublasLtMatrixLayout_t &la, cublasLtMatrixLayout_t &lb, cublasLtMatrixLayout_t &lc) {
        OZ_CB(cublasLtMatrixLayoutCreate(&la, CUDA_R_64F, ta ? k : m, ta ? m : k, lda));
        OZ_CB(cublasLtMatrixLayoutCreate(&lb, CUDA_R_64F, tb ? n : k, tb ? k : n, ldb));
        OZ_CB(cublasLtMatrixLayoutCreate(&lc, CUDA_R_64F, m, n, ldc));
    }
    // Algorithm for this shape (heuristic on first use, cached afterwards)
    const Algo &find(bool ta, bool tb, int m, int n, int k, long lda, long ldb, long ldc) {
        auto key = std::make_tuple((int)ta, (int)tb, m, n, k, lda, ldb, ldc);
        auto it  = cache.find(key);
        if (it != cache.end()) return it->second;
        cublasLtMatmulDesc_t d = desc[ta][tb];
        cublasLtMatrixLayout_t la, lb, lc;
        make_layouts(ta, tb, m, n, k, lda, ldb, ldc, la, lb, lc);
        cublasLtMatmulPreference_t pref;
        OZ_CB(cublasLtMatmulPreferenceCreate(&pref));
        OZ_CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb)));
        uint32_t al = 8;  // sub-blocks may be only 8-byte aligned
        OZ_CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &al, sizeof(al)));
        OZ_CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al, sizeof(al)));
        OZ_CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al, sizeof(al)));
        OZ_CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al, sizeof(al)));
        cublasLtMatmulHeuristicResult_t res;
        int nres = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, d, la, lb, lc, lc, pref, 1, &res, &nres);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
        if (hs != CUBLAS_STATUS_SUCCESS || nres == 0) {
            if (getenv("DENSEOZ_DEBUG"))
                fprintf(stderr, "denseoz: no cuBLASLt algo (status %d) for ta=%d tb=%d m=%d n=%d k=%d lda=%ld ldb=%ld ldc=%ld emu=%d\n",
                        (int)hs, (int)ta, (int)tb, m, n, k, lda, ldb, ldc, (int)emulate);
            throw Error{DENSEOZ_STATUS_EXECUTION_FAILED};
        }
        if (getenv("DENSEOZ_DEBUG"))
            fprintf(stderr, "denseoz: m=%d n=%d k=%d workspace requested %zu of %zu\n", m, n, k, res.workspaceSize, wsb);
        return cache.emplace(key, Algo{res.algo, res.workspaceSize}).first->second;
    }
    // False when emulation is on but cuBLASLt can only offer a native algorithm for this (large)
    // shape within the workspace: an emulated algorithm always asks for workspace.
    bool fits(bool ta, bool tb, int m, int n, int k, long lda, long ldb, long ldc) {
        if (!emulate || std::min({m, n, k}) < 512 || 2.0 * m * n * k < 2e9) return true;
        return find(ta, tb, m, n, k, lda, ldb, ldc).ws > 0;
    }
    void run(bool ta, bool tb, int m, int n, int k, double alpha, const double *A, long lda, const double *B, long ldb,
             double beta, double *C, long ldc) {
        if (m <= 0 || n <= 0) return;
        if (k <= 0) {  // pure scaling; only beta=0 or 1 is used here
            if (beta == 1.0) return;
            throw Error{DENSEOZ_STATUS_INVALID_VALUE};
        }
        cublasLtMatmulDesc_t d = desc[ta][tb];
        if (emulate && d_bits) {
            int *slot = d_bits + std::min(nbits, nbits_cap - 1);
            nbits++;
            OZ_CB(cublasLtEmulationDescSetAttribute(edesc, CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER, &slot, sizeof(slot)));
            OZ_CB(cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR, &edesc, sizeof(edesc)));
        }
        const Algo &al = find(ta, tb, m, n, k, lda, ldb, ldc);
        cublasLtMatrixLayout_t la, lb, lc;
        make_layouts(ta, tb, m, n, k, lda, ldb, ldc, la, lb, lc);
        cublasStatus_t st = cublasLtMatmul(lt, d, &alpha, A, la, B, lb, &beta, C, lc, C, lc, &al.algo, ws, wsb, s);
        cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(lc);
        OZ_CB(st);
    }
};

// ---------------------------------------------------------------------------
// State kept in the handle between calls. Setting it up on every call would dominate small problems.
// ---------------------------------------------------------------------------
struct Buf { void *p = nullptr; size_t n = 0; };
struct Cache {
    int    device = -1;
    LtGemm lt;
    Buf    diag, tiles, tmp, trtri, potrf, dinfo;
    std::vector<Buf *> bufs() { return {&diag, &tiles, &tmp, &trtri, &potrf, &dinfo}; }
    ~Cache() {
        cudaDeviceSynchronize();
        lt.destroy();
        if (lt.ws) cudaFreeAsync(lt.ws, 0);
        for (Buf *b : bufs())
            if (b->p) cudaFreeAsync(b->p, 0);
        cudaDeviceSynchronize();
    }
};
// Grow-only buffer from the stream-ordered allocator
template <class T> T *ensure(Buf &b, size_t bytes, cudaStream_t s) {
    if (b.n < bytes) {
        if (b.p) OZ_CU(cudaFreeAsync(b.p, s));
        b.p = nullptr; b.n = 0;
        cudaError_t e = cudaMallocAsync(&b.p, bytes, s);
        if (e == cudaErrorMemoryAllocation) throw Error{DENSEOZ_STATUS_ALLOC_FAILED};
        OZ_CU(e);
        b.n = bytes;
    }
    return (T *)b.p;
}

// ---------------------------------------------------------------------------
// Building blocks shared by all routines
// ---------------------------------------------------------------------------
struct Core {
    Cache             &C;
    LtGemm            &lt;
    explicit Core(Cache &c) : C(c), lt(c.lt) {}
    denseozOpts_t      o;
    cublasHandle_t     cb;
    cusolverDnHandle_t cs;
    cudaStream_t       s;
    Prof               prof;
    int                chunk_m = 0, chunk_k = 0;  // GEMM chunk sizes, set for small workspaces
    int                splits  = 0;

    // The workspace lives in the device's current mempool, so it can be lent to cuBLAS's emulated
    // SYRK, which allocates from that same pool, and taken back afterwards.
    void release_ws() {
        if (lt.ws) { OZ_CU(cudaFreeAsync(lt.ws, s)); lt.ws = nullptr; }
    }
    void acquire_ws() {
        if (lt.ws || !lt.wsb) return;
        cudaError_t e = cudaMallocAsync(&lt.ws, lt.wsb, s);
        if (e == cudaErrorMemoryAllocation) throw Error{DENSEOZ_STATUS_ALLOC_FAILED};
        OZ_CU(e);
    }

    double *tmp  = nullptr; long tmp_rows = 0;  // row-chunk buffer for out-of-place products
    double *diag = nullptr; long diag_ld = 0;   // scratch for one diagonal tile
    void alloc_tmp(int nb, long max_rows) {     // nb columns x up to 256 MB worth of rows
        tmp_rows = std::max<long>(1, std::min<long>(max_rows, std::max<long>(nb, (32l << 20) / nb)));
        tmp      = ensure<double>(C.tmp, sizeof(double) * nb * (size_t)tmp_rows, s);
    }
    void alloc_diag(int c) {
        diag_ld = c;
        diag    = ensure<double>(C.diag, sizeof(double) * c * (size_t)c, s);
    }

    // ---- GEMM on views: C(m x c) = alpha * A(m x k) * B(c x k)^T + beta * C -------------------
    static int half(int x) { int h = ((x / 2 + 255) / 256) * 256; return (h > 0 && h < x) ? h : x / 2; }
    static int nchunks(int len, int maxlen) { return (maxlen > 0 && len > maxlen) ? (len + maxlen - 1) / maxlen : 1; }
    void gemm(View C, View A, View B, double alpha, double beta, int cat) {
        int m = C.m, k = A.c, cm = nchunks(m, chunk_m), ck = nchunks(k, chunk_k);
        for (int a = 0; a < cm; ++a) {
            int r0 = (int)((long)m * a / cm), r1 = (int)((long)m * (a + 1) / cm);
            for (int b = 0; b < ck; ++b) {
                int k0 = (int)((long)k * b / ck), k1 = (int)((long)k * (b + 1) / ck);
                gemm1(C.sub(r0, 0, r1 - r0, C.c), A.sub(r0, k0, r1 - r0, k1 - k0), B.sub(0, k0, B.m, k1 - k0), alpha,
                      b ? 1.0 : beta, cat);
            }
        }
    }
    void gemm1(View C, View A, View B, double alpha, double beta, int cat) {
        int m = C.m, c = C.c, k = A.c;
        if (m <= 0 || c <= 0 || k <= 0) return;
        bool ok = !C.t ? lt.fits(A.t, !B.t, m, c, k, A.ld, B.ld, C.ld) : lt.fits(B.t, !A.t, c, m, k, B.ld, A.ld, C.ld);
        if (!ok) {  // the workspace is too small to emulate this shape: halve the largest dimension
            splits++;
            if (k >= m && k >= c) {
                int h = half(k);
                gemm1(C, A.sub(0, 0, m, h), B.sub(0, 0, c, h), alpha, beta, cat);
                gemm1(C, A.sub(0, h, m, k - h), B.sub(0, h, c, k - h), alpha, 1.0, cat);
            } else if (m >= c) {
                int h = half(m);
                gemm1(C.sub(0, 0, h, c), A.sub(0, 0, h, k), B, alpha, beta, cat);
                gemm1(C.sub(h, 0, m - h, c), A.sub(h, 0, m - h, k), B, alpha, beta, cat);
            } else {
                int h = half(c);
                gemm1(C.sub(0, 0, m, h), A, B.sub(0, 0, h, k), alpha, beta, cat);
                gemm1(C.sub(0, h, m, c - h), A, B.sub(h, 0, c - h, k), alpha, beta, cat);
            }
            return;
        }
        prof.begin(cat, 2.0 * m * c * k);
        if (!C.t)
            lt.run(A.t, !B.t, m, c, k, alpha, A.p, A.ld, B.p, B.ld, beta, C.p, C.ld);
        else  // C^T = alpha * B * A^T + beta * C^T
            lt.run(B.t, !A.t, c, m, k, alpha, B.p, B.ld, A.p, A.ld, beta, C.p, C.ld);
        prof.end();
    }

    // ---- D (lower) = alpha * A * A^T + beta * D -------------------------------------------------
    // One cublasDsyrk, issued in chunks of the inner dimension, which bounds the memory cuBLAS takes
    void syrk(View D, View A, double alpha, double beta) {
        const int kmax = 4096;
        release_ws();
        if (o.emulate) {
            OZ_CB(cublasSetMathMode(cb, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
            OZ_CB(cublasSetEmulationStrategy(cb, CUBLAS_EMULATION_STRATEGY_EAGER));
            bool fixed = o.mantissa_bits > 0;
            OZ_CB(cublasSetFixedPointEmulationMantissaControl(
                cb, fixed ? CUDA_EMULATION_MANTISSA_CONTROL_FIXED : CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC));
            if (fixed) OZ_CB(cublasSetFixedPointEmulationMaxMantissaBitCount(cb, o.mantissa_bits));
        }
        for (int k0 = 0; k0 < A.c; k0 += kmax) {
            View Ak = A.sub(0, k0, A.m, std::min(kmax, A.c - k0));
            double b = k0 ? 1.0 : beta;
            prof.begin(DENSEOZ_T_DIAG, (double)D.c * D.c * Ak.c);
            OZ_CB(cublasDsyrk(cb, D.t ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER, A.t ? CUBLAS_OP_T : CUBLAS_OP_N,
                              D.c, Ak.c, &alpha, Ak.p, A.ld, &b, D.p, D.ld));
            prof.end();
        }
        OZ_CB(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
        acquire_ws();
    }
    // Any size: off-diagonal halves by GEMM in place, diagonal tiles by DSYRK
    void syrk_rec(View D, View A, double alpha, double beta, int tile) {
        int c = D.c;
        if (c <= 0 || A.c <= 0) return;
        if (c <= tile) { syrk(D, A, alpha, beta); return; }
        int  h  = half(c);
        View A1 = A.sub(0, 0, h, A.c), A2 = A.sub(h, 0, c - h, A.c);
        syrk_rec(D.sub(0, 0, h, h), A1, alpha, beta, tile);
        gemm(D.sub(h, 0, c - h, h), A2, A1, alpha, beta, DENSEOZ_T_GEMM);
        syrk_rec(D.sub(h, h, c - h, c - h), A2, alpha, beta, tile);
    }

    // ---- triangular tiles ------------------------------------------------------------------------
    int              *dinfo = nullptr;  // device info values of the native tile routines
    std::vector<char> trtri_hws;
    void alloc_info(int count) {
        dinfo = ensure<int>(C.dinfo, sizeof(int) * count, s);
        OZ_CU(cudaMemsetAsync(dinfo, 0, sizeof(int) * count, s));
    }
    std::vector<int> read_info(int count) {
        std::vector<int> h(count);
        OZ_CU(cudaMemcpyAsync(h.data(), dinfo, sizeof(int) * count, cudaMemcpyDeviceToHost, s));
        OZ_CU(cudaStreamSynchronize(s));
        return h;
    }
    // W = L^{-1} (dense, zero above the diagonal) by native TRTRI
    void invert_tile(View L, double *W, long ldW, bool unit, int *info) {
        int c = L.c;
        prof.begin(DENSEOZ_T_AUX, 0);
        tri_to_dense(L, W, ldW, unit, s);
        prof.end();
        prof.begin(DENSEOZ_T_TRTRI, (double)c * c * c / 3.0);
        size_t dws = 0, hws = 0;
        OZ_CS(cusolverDnXtrtri_bufferSize(cs, CUBLAS_FILL_MODE_LOWER, CUBLAS_DIAG_NON_UNIT, c, CUDA_R_64F, W, ldW, &dws, &hws));
        void *dw = ensure<void>(C.trtri, std::max<size_t>(dws, 8), s);
        if (hws > trtri_hws.size()) trtri_hws.resize(hws);
        OZ_CS(cusolverDnXtrtri(cs, CUBLAS_FILL_MODE_LOWER, CUBLAS_DIAG_NON_UNIT, c, CUDA_R_64F, W, ldW, dw, dws,
                               hws ? trtri_hws.data() : nullptr, hws, info));
        prof.end();
    }
    // X := alpha * X * W^T, out of place in row chunks via tmp
    void times_tile(View X, View W, double alpha = 1.0) {
        for (int r0 = 0; r0 < X.m; r0 += (int)tmp_rows) {
            int  r  = std::min<int>((int)tmp_rows, X.m - r0);
            View Xr = X.sub(r0, 0, r, X.c);
            gemm(View{tmp, r, r, X.c, false}, Xr, W, alpha, 0.0, DENSEOZ_T_TILE);
            prof.begin(DENSEOZ_T_AUX, 0);
            dense_to_view(tmp, r, Xr, s);
            prof.end();
        }
    }
};

// ---------------------------------------------------------------------------
// Recursive operations with a lower triangle L. Ranges [i0, i1) start on a multiple of nb.
// With inverses = true, W holds the inverse of every diagonal tile (nb x nb each); otherwise the
// tiles of L itself are used, expanded one at a time into the diagonal scratch.
// ---------------------------------------------------------------------------
struct Tri : Core {
    explicit Tri(Cache &c) : Core(c) {}
    View    L{};
    int     nb   = 0;
    bool    unit = false, inverses = false;
    double *W    = nullptr;

    int  ntiles() const { return (L.c + nb - 1) / nb; }
    bool one_tile(int i0, int i1) const { return i1 - i0 <= nb; }
    int  split(int i0, int i1) const { return i0 + (((i1 - i0 + nb - 1) / nb + 1) / 2) * nb; }
    View block(int i0, int j0, int m, int c) const { return L.sub(i0, j0, m, c); }
    View winv(int i0, int c) const { return View{W + (size_t)(i0 / nb) * nb * nb, nb, c, c, false}; }
    View tile(int i0, int c) {
        if (inverses) return winv(i0, c);
        prof.begin(DENSEOZ_T_AUX, 0);
        tri_to_dense(block(i0, i0, c, c), diag, diag_ld, unit, s);
        prof.end();
        return View{diag, diag_ld, c, c, false};
    }
    void alloc_tiles() {
        W = ensure<double>(C.tiles, sizeof(double) * ntiles() * (size_t)nb * nb, s);
        alloc_info(ntiles());
    }
    // Invert every diagonal tile into W. Returns the 1-based position of a zero diagonal element, or 0.
    int invert_tiles() {
        for (int i0 = 0; i0 < L.c; i0 += nb) {
            int c = std::min(nb, L.c - i0);
            invert_tile(block(i0, i0, c, c), winv(i0, c).p, nb, unit, dinfo + i0 / nb);
        }
        inverses = true;
        std::vector<int> h = read_info(ntiles());
        for (size_t i = 0; i < h.size(); ++i)
            if (h[i] != 0) return (int)i * nb + std::max(h[i], 1);
        return 0;
    }

    // X := L[i0:i1, i0:i1]^{-1} * X      (X has i1 - i0 rows; needs the tile inverses)
    void solve_n(int i0, int i1, View X) {
        if (one_tile(i0, i1)) { times_tile(X.T(), winv(i0, X.m)); return; }
        int  m = split(i0, i1), h = m - i0;
        View X1 = X.sub(0, 0, h, X.c), X2 = X.sub(h, 0, i1 - m, X.c);
        solve_n(i0, m, X1);
        gemm(X2, block(m, i0, i1 - m, h), X1.T(), -1.0, 1.0, DENSEOZ_T_GEMM);
        solve_n(m, i1, X2);
    }
    // X := L[i0:i1, i0:i1]^{-T} * X
    void solve_t(int i0, int i1, View X) {
        if (one_tile(i0, i1)) { times_tile(X.T(), winv(i0, X.m).T()); return; }
        int  m = split(i0, i1), h = m - i0;
        View X1 = X.sub(0, 0, h, X.c), X2 = X.sub(h, 0, i1 - m, X.c);
        solve_t(m, i1, X2);
        gemm(X1, block(m, i0, i1 - m, h).T(), X2.T(), -1.0, 1.0, DENSEOZ_T_GEMM);
        solve_t(i0, m, X1);
    }
    // X := alpha * L[i0:i1, i0:i1] * X
    void mult_n(int i0, int i1, View X, double alpha) {
        if (one_tile(i0, i1)) { times_tile(X.T(), tile(i0, X.m), alpha); return; }
        int  m = split(i0, i1), h = m - i0;
        View X1 = X.sub(0, 0, h, X.c), X2 = X.sub(h, 0, i1 - m, X.c);
        mult_n(m, i1, X2, alpha);
        gemm(X2, block(m, i0, i1 - m, h), X1.T(), alpha, 1.0, DENSEOZ_T_GEMM);
        mult_n(i0, m, X1, alpha);
    }
    // X := alpha * L[i0:i1, i0:i1]^T * X
    void mult_t(int i0, int i1, View X, double alpha) {
        if (one_tile(i0, i1)) { times_tile(X.T(), tile(i0, X.m).T(), alpha); return; }
        int  m = split(i0, i1), h = m - i0;
        View X1 = X.sub(0, 0, h, X.c), X2 = X.sub(h, 0, i1 - m, X.c);
        mult_t(i0, m, X1, alpha);
        gemm(X1, block(m, i0, i1 - m, h).T(), X2.T(), alpha, 1.0, DENSEOZ_T_GEMM);
        mult_t(m, i1, X2, alpha);
    }
};

// ---------------------------------------------------------------------------
// One call: cache, workspace, statistics, clean-up.
//   setup(z)  allocate scratch with ensure()      work(z)  the computation
// ---------------------------------------------------------------------------
denseozStatus_t cache_get(denseozHandle_t handle, Cache **out);
void start(Core &z, int n, size_t scratch, size_t *wsb_out);
void collect_stats(Core &z, size_t wsb, size_t scratch);
denseozStatus_t get_opts(denseozHandle_t handle, const denseozOpts_t *opts, denseozOpts_t *out);

struct Pool {  // keep lent-out workspace memory in the pool while we run; restore the policy after
    cudaMemPool_t pool = nullptr;
    uint64_t      old  = 0;
    bool          set  = false;
    void          raise(int dev);
    ~Pool() { if (set) cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &old); }
};
struct Wall {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
};

template <class Z, class Setup, class Work>
denseozStatus_t run(denseozHandle_t handle, const denseozOpts_t &opts, int n, Setup setup, Work work) {
    Wall wall;
    if (opts.stats) memset(opts.stats, 0, sizeof(*opts.stats));
    Cache          *cache = nullptr;
    denseozStatus_t st    = cache_get(handle, &cache);
    if (st != DENSEOZ_STATUS_SUCCESS) return st;
    Z z(*cache);
    z.o  = opts;
    z.cb = handle->cublas;
    z.cs = handle->cusolver;
    DENSEOZ_CHECK_CUBLAS(cublasGetStream(z.cb, &z.s));
    z.prof.on       = (opts.stats != NULL);
    z.prof.emulated = (opts.emulate != 0);
    z.prof.s        = z.s;
    {
        Pool pool;
        try {
            pool.raise(cache->device);
            setup(z);
            size_t scratch = 0, wsb = 0;
            for (Buf *b : cache->bufs()) scratch += b->n;
            start(z, n, scratch, &wsb);
            work(z);
            OZ_CU(cudaStreamSynchronize(z.s));
            if (z.o.stats) collect_stats(z, wsb, scratch);
        } catch (Error &e) {
            st = e.st;
            cublasSetMathMode(z.cb, CUBLAS_DEFAULT_MATH);
            // CUDA keeps the error until it is read; the launch check of a later call would report it
            cudaGetLastError();
        }
        if (int *bits = z.lt.d_bits) { z.lt.detach_bits(); cudaFreeAsync(bits, z.s); }
        cudaStreamSynchronize(z.s);
        // a zero pivot is a property of the data; after any other failure, start afresh next time
        if (st != DENSEOZ_STATUS_SUCCESS && st != DENSEOZ_STATUS_ZERO_PIVOT) {
            delete cache;
            handle->cache = nullptr;
        }
    }
    cudaStreamSynchronize(z.s);  // releases what the pool kept beyond the caller's threshold
    if (opts.stats) opts.stats->total_seconds = wall.seconds();
    return st;
}

// Run the native cuBLAS/cuSOLVER routine instead: f(stream) returns a denseozStatus_t
template <class F> denseozStatus_t run_native(denseozHandle_t handle, const denseozOpts_t &o, F f) {
    Wall wall;
    if (o.stats) memset(o.stats, 0, sizeof(*o.stats));
    cudaStream_t s;
    DENSEOZ_CHECK_CUBLAS(cublasGetStream(handle->cublas, &s));
    denseozStatus_t st;
    try { st = f(s); } catch (Error &e) { st = e.st; cudaGetLastError(); }
    DENSEOZ_CHECK_CUDA(cudaStreamSynchronize(s));
    if (o.stats) { o.stats->used_native = 1; o.stats->total_seconds = wall.seconds(); }
    return st;
}
// Where emulation starts to pay off: the order of the matrix and the other dimension (right-hand
// sides, k), with automatic precision and with a fixed one of up to 63 bits, which is cheaper.
// Measured on an RTX 5070 Ti against native cuBLAS and cuSOLVER 13.11 (bench/crossover.csv).
struct Crossover { int order, order_fixed, other, other_fixed; };
inline bool too_small(const denseozOpts_t &o, const Crossover &x, int64_t order, int64_t other = INT64_MAX) {
    if (o.min_size >= 0) return std::min(order, other) < o.min_size;
    const bool fixed = o.mantissa_bits > 0 && o.mantissa_bits <= 63;
    return order < (fixed ? x.order_fixed : x.order) || other < (fixed ? x.other_fixed : x.other);
}

}  // namespace denseoz

#endif
