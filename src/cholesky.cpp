/*
 * DpotrfOz, DpotrsOz, DtrtriOz, DpotriOz — Cholesky factorization, solve and inverses, built from
 * emulated GEMMs. Only the small diagonal tiles are factored or inverted in native FP64.
 *
 * Factorization (after OSLA, Algorithm 2), on the lower view:
 *   for each outer block column J = [j0, j1)
 *       A(j0:n, J) -= A(j0:n, 0:j0) * A(J, 0:j0)^T       one large GEMM + SYRK
 *       for each panel P = [p0, p1) in J
 *           A(P, P)    = chol(A(P, P))                   native POTRF
 *           A(p1:n, P) = A(p1:n, P) * L(P, P)^-T         native TRTRI + GEMM
 *           A(p1:n, p1:j1) -= A(p1:n, P) * A(p1:j1, P)^T GEMM + SYRK
 */
#include "engine.h"

using namespace denseoz;

namespace {

bool bad_args(cublasFillMode_t uplo, int64_t n, int64_t lda) {
    return (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) || n < 0 || n > INT32_MAX ||
           lda < std::max<int64_t>(1, n);
}

struct Chol : Core {
    using Core::Core;
    View             L{};
    int              nb = 0, outer = 0, lwork = 0;
    double          *W = nullptr, *work = nullptr;
    std::vector<int> panels;

    // A(c0:n, [c0,c1)) -= A(c0:n, [k0,k1)) * A([c0,c1), [k0,k1))^T
    void update(int c0, int c1, int k0, int k1) {
        int w = c1 - c0, k = k1 - k0, below = L.c - c1;
        if (k <= 0 || w <= 0) return;
        View top = L.sub(c0, k0, w, k);
        syrk(L.sub(c0, c0, w, w), top, -1.0, 1.0);
        gemm(L.sub(c1, c0, below, w), L.sub(c1, k0, below, k), top, -1.0, 1.0, DENSEOZ_T_GEMM);
    }
    void panel(int p0, int p1) {
        int  c = p1 - p0;
        View D = L.sub(p0, p0, c, c);
        int *info = dinfo + panels.size();
        panels.push_back(p0);
        prof.begin(DENSEOZ_T_POTRF, (double)c * c * c / 3.0);
        OZ_CS(cusolverDnDpotrf(cs, D.t ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER, c, D.p, (int)D.ld, work, lwork, info));
        prof.end();
        if (p1 >= L.c) return;
        invert_tile(D, W, c, false, dinfo - 1);  // slot -1 is scratch: a failure here implies one in POTRF
        times_tile(L.sub(p1, p0, L.c - p1, c), View{W, c, c, c, false});
    }
    void factor() {
        for (int j0 = 0; j0 < L.c; j0 += outer) {
            int j1 = std::min(j0 + outer, L.c);
            update(j0, j1, 0, j0);
            for (int p0 = j0; p0 < j1; p0 += nb) {
                int p1 = std::min(p0 + nb, j1);
                panel(p0, p1);
                update(p1, j1, p0, p1);
            }
        }
    }
};

// The order of the first leading minor that is not positive definite, or 0. infos holds the values
// cuSOLVER returned, already offset to positions in the whole matrix (0 = success).
// cuSOLVER (13.11, lower) reports a failure at every 64th row one position late, and as success if it
// is the last pivot, so the diagonal of the factor is checked as well.
int failed_minor(View L, const std::vector<int> &infos, int *slot, cudaStream_t s) {
    int first = 0;
    first_bad_pivot(L, slot, s);
    OZ_CU(cudaMemcpyAsync(&first, slot, sizeof(int), cudaMemcpyDeviceToHost, s));
    OZ_CU(cudaStreamSynchronize(s));
    for (int v : infos) if (v > 0) first = std::min(first, v);
    return first <= L.c ? first : 0;
}

struct Inv : Tri {
    using Tri::Tri;
    // L[i0:i1, i0:i1] := its inverse. Off-diagonal: M21 = -M22 * L21 * L11^{-1}, solving with the not
    // yet inverted L11. The tile inverses are already in W.
    void trtri(int i0, int i1) {
        if (one_tile(i0, i1)) {
            int c = i1 - i0;
            prof.begin(DENSEOZ_T_AUX, 0);
            tri_set(block(i0, i0, c, c), winv(i0, c).p, nb, unit, s);
            prof.end();
            return;
        }
        int  m   = split(i0, i1);
        View L21 = block(m, i0, i1 - m, m - i0);
        trtri(m, i1);
        mult_n(m, i1, L21, -1.0);
        solve_t(i0, m, L21.T());
        trtri(i0, m);
    }
    // lower(M[i0:i1, i0:i1]) := lower(M^T * M)
    void lauum(int i0, int i1) {
        if (one_tile(i0, i1)) {
            int  c  = i1 - i0;
            View Wt = winv(i0, c).T();
            gemm(View{diag, diag_ld, c, c, false}, Wt, Wt, 1.0, 0.0, DENSEOZ_T_DIAG);
            prof.begin(DENSEOZ_T_AUX, 0);
            tri_set(block(i0, i0, c, c), diag, diag_ld, false, s);
            prof.end();
            return;
        }
        int  m   = split(i0, i1), h = m - i0;
        View M21 = block(m, i0, i1 - m, h);
        lauum(i0, m);
        syrk_rec(block(i0, i0, h, h), M21.T(), 1.0, 1.0, 4096);
        mult_t(m, i1, M21, 1.0);
        lauum(m, i1);
    }
};

// Work space and info value of a native cuSOLVER call
struct NativeWork {
    Cache            *cache = nullptr;
    cudaStream_t      s;
    void             *dev  = nullptr;
    int              *info = nullptr;
    std::vector<char> host;
    NativeWork(denseozHandle_t handle, cudaStream_t s_) : s(s_) {
        denseozStatus_t e = cache_get(handle, &cache);
        if (e != DENSEOZ_STATUS_SUCCESS) throw Error{e};
        info = ensure<int>(cache->dinfo, sizeof(int), s);
    }
    void alloc(size_t dws, size_t hws) {
        dev = ensure<void>(cache->potrf, std::max<size_t>(dws, 8), s);
        host.resize(hws + 1);
    }
    int read_info() {
        int h = 0;
        OZ_CU(cudaMemcpyAsync(&h, info, sizeof(int), cudaMemcpyDeviceToHost, s));
        OZ_CU(cudaStreamSynchronize(s));
        return h;
    }
};

denseozStatus_t inverse(denseozHandle_t handle, cublasFillMode_t uplo, bool unit, int64_t n, double *A, int64_t lda,
                        int *info, const denseozOpts_t *opts, bool potri) {
    DENSEOZ_CHECK_HANDLE(handle);
    if (bad_args(uplo, n, lda) || !info || (n > 0 && !A)) return DENSEOZ_STATUS_INVALID_VALUE;
    *info = 0;
    denseozOpts_t   o;
    denseozStatus_t st = get_opts(handle, opts, &o);
    if (st != DENSEOZ_STATUS_SUCCESS || n == 0) return st;
    // cuSOLVER's TRTRI overwrites the diagonal of a unit triangle, so those never go there
    if (!unit && too_small(o, potri ? Crossover{1280, 1024, 0, 0} : Crossover{1536, 1280, 0, 0}, n))
        return run_native(handle, o, [&](cudaStream_t s) {
            const auto cs = handle->cusolver;
            NativeWork w(handle, s);
            first_zero_pivot(lower_view(uplo, n, A, lda), w.info, s);  // before anything is overwritten
            int first = w.read_info();
            if (first <= n) { *info = first; return DENSEOZ_STATUS_SUCCESS; }
            if (potri) {
                int lwork = 0;
                OZ_CS(cusolverDnDpotri_bufferSize(cs, uplo, (int)n, A, (int)lda, &lwork));
                w.alloc(sizeof(double) * lwork, 0);
                OZ_CS(cusolverDnDpotri(cs, uplo, (int)n, A, (int)lda, (double *)w.dev, lwork, w.info));
            } else {
                size_t dws = 0, hws = 0;
                const cublasDiagType_t d = CUBLAS_DIAG_NON_UNIT;
                OZ_CS(cusolverDnXtrtri_bufferSize(cs, uplo, d, n, CUDA_R_64F, A, lda, &dws, &hws));
                w.alloc(dws, hws);
                OZ_CS(cusolverDnXtrtri(cs, uplo, d, n, CUDA_R_64F, A, lda, w.dev, dws, w.host.data(), hws, w.info));
            }
            *info = w.read_info();
            return DENSEOZ_STATUS_SUCCESS;
        });
    st = run<Inv>(
        handle, o, (int)n,
        [&](Inv &z) {
            z.L    = lower_view(uplo, n, A, lda);
            z.unit = unit;
            z.nb   = (int)std::min<int64_t>(o.tile ? o.tile : (n < 16384 ? 512 : 1024), n);
            z.alloc_tiles();
            z.alloc_tmp(z.nb, (long)n);
            if (potri) z.alloc_diag(z.nb);
        },
        [&](Inv &z) {
            if ((*info = z.invert_tiles()) != 0) throw Error{DENSEOZ_STATUS_ZERO_PIVOT};
            z.trtri(0, (int)n);
            if (potri) z.lauum(0, (int)n);
        });
    return st == DENSEOZ_STATUS_ZERO_PIVOT ? DENSEOZ_STATUS_SUCCESS : st;  // reported through info
}

}  // namespace

extern "C" denseozStatus_t DpotrfOz(denseozHandle_t handle, cublasFillMode_t uplo, int64_t n, double *A, int64_t lda,
                                    int *info, const denseozOpts_t *opts) {
    DENSEOZ_CHECK_HANDLE(handle);
    if (bad_args(uplo, n, lda) || !info || (n > 0 && !A)) return DENSEOZ_STATUS_INVALID_VALUE;
    *info = 0;
    denseozOpts_t   o;
    denseozStatus_t st = get_opts(handle, opts, &o);
    if (st != DENSEOZ_STATUS_SUCCESS || n == 0) return st;
    if (too_small(o, Crossover{3072, 2816, 0, 0}, n))
        return run_native(handle, o, [&](cudaStream_t s) {
            size_t       dws = 0, hws = 0;
            const auto   cs = handle->cusolver;
            const View   L  = lower_view(uplo, n, A, lda);
            NativeWork   w(handle, s);
            OZ_CS(cusolverDnXpotrf_bufferSize(cs, handle->params, uplo, n, CUDA_R_64F, A, lda, CUDA_R_64F, &dws, &hws));
            w.alloc(dws, hws);
            OZ_CS(cusolverDnXpotrf(cs, handle->params, uplo, n, CUDA_R_64F, A, lda, CUDA_R_64F, w.dev, dws, w.host.data(), hws, w.info));
            *info = failed_minor(L, {w.read_info()}, w.info, s);
            return DENSEOZ_STATUS_SUCCESS;
        });

    return run<Chol>(
        handle, o, (int)n,
        [&](Chol &z) {
            z.L     = lower_view(uplo, n, A, lda);
            z.outer = o.outer_nb ? o.outer_nb : 4096;
            // measured on an RTX 5070 Ti: less native work with 512, wider GEMMs with 1024
            z.nb    = (int)std::min<int64_t>(std::min(o.tile ? o.tile : (n <= 12288 ? 512 : 1024), z.outer), n);
            z.W     = ensure<double>(z.C.tiles, sizeof(double) * z.nb * (size_t)z.nb, z.s);
            z.alloc_tmp(z.nb, (long)n);
            OZ_CS(cusolverDnDpotrf_bufferSize(z.cs, uplo, z.nb, A, (int)lda, &z.lwork));
            z.work = ensure<double>(z.C.potrf, sizeof(double) * std::max(z.lwork, 1), z.s);
            int np = 0;
            for (int j0 = 0; j0 < n; j0 += z.outer) np += (std::min(z.outer, (int)n - j0) + z.nb - 1) / z.nb;
            z.alloc_info(np + 1);
            z.dinfo += 1;
        },
        [&](Chol &z) {
            z.factor();
            std::vector<int> h = z.read_info((int)z.panels.size());
            for (size_t i = 0; i < h.size(); ++i)
                if (h[i] > 0) h[i] += z.panels[i];
            *info = failed_minor(z.L, h, z.dinfo, z.s);
        });
}

extern "C" denseozStatus_t DpotrsOz(denseozHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t nrhs, const double *A,
                                    int64_t lda, double *B, int64_t ldb, const denseozOpts_t *opts) {
    DENSEOZ_CHECK_HANDLE(handle);
    if (bad_args(uplo, n, lda) || nrhs < 0 || nrhs > INT32_MAX || ldb < std::max<int64_t>(1, n))
        return DENSEOZ_STATUS_INVALID_VALUE;
    denseozOpts_t   o;
    denseozStatus_t st = get_opts(handle, opts, &o);
    if (st != DENSEOZ_STATUS_SUCCESS || n == 0 || nrhs == 0) return st;
    if (!A || !B) return DENSEOZ_STATUS_INVALID_VALUE;
    if (too_small(o, Crossover{1024, 768, 192, 96}, n, nrhs))
        return run_native(handle, o, [&](cudaStream_t s) {
            const double one = 1.0;
            const bool   up  = (uplo == CUBLAS_FILL_MODE_UPPER);
            NativeWork   w(handle, s);
            first_zero_pivot(lower_view(uplo, n, A, lda), w.info, s);
            if (w.read_info() <= n) return DENSEOZ_STATUS_ZERO_PIVOT;
            for (int k = 0; k < 2; ++k)
                DENSEOZ_CHECK_CUBLAS(cublasDtrsm_64(handle->cublas, CUBLAS_SIDE_LEFT, uplo, (k == 0) == up ? CUBLAS_OP_T : CUBLAS_OP_N,
                                                    CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, A, lda, B, ldb));
            return DENSEOZ_STATUS_SUCCESS;
        });

    return run<Tri>(
        handle, o, (int)std::max(n, nrhs),
        [&](Tri &z) {
            z.L  = lower_view(uplo, n, A, lda);
            z.nb = (int)std::min<int64_t>(o.tile ? o.tile : 512, n);
            z.alloc_tiles();
            z.alloc_tmp(z.nb, (long)nrhs);
        },
        [&](Tri &z) {
            if (z.invert_tiles() != 0) throw Error{DENSEOZ_STATUS_ZERO_PIVOT};
            View X{B, (long)ldb, (int)n, (int)nrhs, false};
            z.solve_n(0, (int)n, X);
            z.solve_t(0, (int)n, X);
        });
}

extern "C" denseozStatus_t DtrtriOz(denseozHandle_t handle, cublasFillMode_t uplo, cublasDiagType_t diag, int64_t n,
                                    double *A, int64_t lda, int *info, const denseozOpts_t *opts) {
    if (diag != CUBLAS_DIAG_UNIT && diag != CUBLAS_DIAG_NON_UNIT) return DENSEOZ_STATUS_INVALID_VALUE;
    return inverse(handle, uplo, diag == CUBLAS_DIAG_UNIT, n, A, lda, info, opts, false);
}

extern "C" denseozStatus_t DpotriOz(denseozHandle_t handle, cublasFillMode_t uplo, int64_t n, double *A, int64_t lda,
                                    int *info, const denseozOpts_t *opts) {
    return inverse(handle, uplo, false, n, A, lda, info, opts, true);
}
