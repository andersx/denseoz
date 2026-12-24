/*
 * DsymmOz, Dsyr2kOz, DtrmmOz — products with a symmetric or triangular matrix, built from emulated
 * GEMMs. The triangle is halved recursively; its off-diagonal halves are used in place, and only
 * diagonal tiles go through one dense scratch tile. A right-side product is the left-side one on
 * transposed views.
 */
#include "engine.h"

using namespace denseoz;

namespace {

bool bad_dim(int64_t x) { return x < 0 || x > INT32_MAX; }
bool bad_side(cublasSideMode_t s) { return s != CUBLAS_SIDE_LEFT && s != CUBLAS_SIDE_RIGHT; }
bool bad_uplo(cublasFillMode_t u) { return u != CUBLAS_FILL_MODE_LOWER && u != CUBLAS_FILL_MODE_UPPER; }
bool bad_op(cublasOperation_t t) { return t != CUBLAS_OP_N && t != CUBLAS_OP_T && t != CUBLAS_OP_C; }
bool bad_ld(int64_t ld, int64_t rows) { return ld < std::max<int64_t>(1, rows); }

struct Symm : Core {
    using Core::Core;
    // Y = alpha * S * X + beta * Y, S symmetric (given by its lower view)
    void rec(View Y, View S, View X, double alpha, double beta) {
        int d = S.c;
        if (d <= diag_ld) {
            prof.begin(DENSEOZ_T_AUX, 0);
            sym_to_dense(S, diag, diag_ld, s);
            prof.end();
            gemm(Y, View{diag, diag_ld, d, d, false}, X.T(), alpha, beta, DENSEOZ_T_DIAG);
            return;
        }
        int  h  = half(d);
        View X1 = X.sub(0, 0, h, X.c), X2 = X.sub(h, 0, d - h, X.c);
        View Y1 = Y.sub(0, 0, h, X.c), Y2 = Y.sub(h, 0, d - h, X.c);
        View S21 = S.sub(h, 0, d - h, h);
        rec(Y1, S.sub(0, 0, h, h), X1, alpha, beta);
        rec(Y2, S.sub(h, h, d - h, d - h), X2, alpha, beta);
        gemm(Y1, S21.T(), X2.T(), alpha, 1.0, DENSEOZ_T_GEMM);
        gemm(Y2, S21, X1.T(), alpha, 1.0, DENSEOZ_T_GEMM);
    }
};

struct Syr2k : Core {
    using Core::Core;
    // D = alpha * (A * B^T + B * A^T) + beta * D. A diagonal tile is S = alpha * A * B^T into scratch,
    // then D = beta * D + S + S^T, which wastes no flops.
    void rec(View D, View A, View B, double alpha, double beta) {
        int c = D.c;
        if (c <= diag_ld) {
            gemm(View{diag, diag_ld, c, c, false}, A, B, alpha, 0.0, DENSEOZ_T_DIAG);
            prof.begin(DENSEOZ_T_AUX, 0);
            tri_sym_add(D, diag, diag_ld, beta, s);
            prof.end();
            return;
        }
        int  h  = half(c);
        View A1 = A.sub(0, 0, h, A.c), A2 = A.sub(h, 0, c - h, A.c);
        View B1 = B.sub(0, 0, h, B.c), B2 = B.sub(h, 0, c - h, B.c);
        View D21 = D.sub(h, 0, c - h, h);
        rec(D.sub(0, 0, h, h), A1, B1, alpha, beta);
        gemm(D21, A2, B1, alpha, beta, DENSEOZ_T_GEMM);
        gemm(D21, B2, A1, alpha, 1.0, DENSEOZ_T_GEMM);
        rec(D.sub(h, h, c - h, c - h), A2, B2, alpha, beta);
    }
};

}  // namespace

extern "C" denseozStatus_t DsymmOz(denseozHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int64_t m,
                                   int64_t n, const double *alpha, const double *A, int64_t lda, const double *B,
                                   int64_t ldb, const double *beta, double *C, int64_t ldc, const denseozOpts_t *opts) {
    DENSEOZ_CHECK_HANDLE(handle);
    const bool    left = (side == CUBLAS_SIDE_LEFT);
    const int64_t na = left ? m : n, nrhs = left ? n : m;
    if (bad_side(side) || bad_uplo(uplo) || bad_dim(m) || bad_dim(n) || !alpha || !beta || bad_ld(lda, na) ||
        bad_ld(ldb, m) || bad_ld(ldc, m))
        return DENSEOZ_STATUS_INVALID_VALUE;
    denseozOpts_t   o;
    denseozStatus_t st = get_opts(handle, opts, &o);
    if (st != DENSEOZ_STATUS_SUCCESS) return st;
    if (m == 0 || n == 0) return DENSEOZ_STATUS_SUCCESS;
    if (!A || !B || !C) return DENSEOZ_STATUS_INVALID_VALUE;
    if (*alpha == 0.0)  // A and B are not used; cuBLAS would pass on their NaNs
        return run_native(handle, o, [&](cudaStream_t s) {
            scale(View{C, (long)ldc, (int)m, (int)n, false}, *beta, false, s);
            return DENSEOZ_STATUS_SUCCESS;
        });
    if (too_small(o, Crossover{384, 256, 96, 48}, na, nrhs))
        return run_native(handle, o, [&](cudaStream_t) {
            return from_cublas_status(cublasDsymm_64(handle->cublas, side, uplo, m, n, alpha, A, lda, B, ldb, beta, C, ldc));
        });

    View S = lower_view(uplo, na, A, lda);
    View X{const_cast<double *>(B), (long)ldb, (int)m, (int)n, false}, Y{C, (long)ldc, (int)m, (int)n, false};
    if (!left) { X = X.T(); Y = Y.T(); }
    return run<Symm>(
        handle, o, (int)std::max(m, n),
        [&](Symm &z) { z.alloc_diag((int)std::min<int64_t>(o.tile ? o.tile : 4096, na)); },
        [&](Symm &z) { z.rec(Y, S, X, *alpha, *beta); });
}

extern "C" denseozStatus_t Dsyr2kOz(denseozHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n,
                                    int64_t k, const double *alpha, const double *A, int64_t lda, const double *B,
                                    int64_t ldb, const double *beta, double *C, int64_t ldc, const denseozOpts_t *opts) {
    DENSEOZ_CHECK_HANDLE(handle);
    const bool t = (trans != CUBLAS_OP_N);
    if (bad_uplo(uplo) || bad_op(trans) || bad_dim(n) || bad_dim(k) || !alpha || !beta || bad_ld(lda, t ? k : n) ||
        bad_ld(ldb, t ? k : n) || bad_ld(ldc, n))
        return DENSEOZ_STATUS_INVALID_VALUE;
    denseozOpts_t   o;
    denseozStatus_t st = get_opts(handle, opts, &o);
    if (st != DENSEOZ_STATUS_SUCCESS) return st;
    if (n == 0) return DENSEOZ_STATUS_SUCCESS;
    if (!C || (k > 0 && (!A || !B))) return DENSEOZ_STATUS_INVALID_VALUE;
    if (*alpha == 0.0 || k == 0)
        return run_native(handle, o, [&](cudaStream_t s) {
            scale(lower_view(uplo, n, C, ldc), *beta, true, s);
            return DENSEOZ_STATUS_SUCCESS;
        });
    if (too_small(o, Crossover{384, 320, 48, 32}, n, k))
        return run_native(handle, o, [&](cudaStream_t) {
            return from_cublas_status(cublasDsyr2k_64(handle->cublas, uplo, trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc));
        });

    View Av{const_cast<double *>(A), (long)lda, (int)n, (int)k, t}, Bv{const_cast<double *>(B), (long)ldb, (int)n, (int)k, t};
    return run<Syr2k>(
        handle, o, (int)std::max(n, k),
        [&](Syr2k &z) { z.alloc_diag((int)std::min<int64_t>(o.tile ? o.tile : 4096, n)); },
        [&](Syr2k &z) { z.rec(lower_view(uplo, n, C, ldc), Av, Bv, *alpha, *beta); });
}

extern "C" denseozStatus_t DtrmmOz(denseozHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo,
                                   cublasOperation_t trans, cublasDiagType_t diag, int64_t m, int64_t n,
                                   const double *alpha, const double *A, int64_t lda, const double *B, int64_t ldb,
                                   double *C, int64_t ldc, const denseozOpts_t *opts) {
    DENSEOZ_CHECK_HANDLE(handle);
    const bool    left = (side == CUBLAS_SIDE_LEFT);
    const int64_t na = left ? m : n, nrhs = left ? n : m;
    if (bad_side(side) || bad_uplo(uplo) || bad_op(trans) || (diag != CUBLAS_DIAG_UNIT && diag != CUBLAS_DIAG_NON_UNIT) ||
        bad_dim(m) || bad_dim(n) || !alpha || bad_ld(lda, na) || bad_ld(ldb, m) || bad_ld(ldc, m) || (B == C && ldb != ldc))
        return DENSEOZ_STATUS_INVALID_VALUE;
    denseozOpts_t   o;
    denseozStatus_t st = get_opts(handle, opts, &o);
    if (st != DENSEOZ_STATUS_SUCCESS) return st;
    if (m == 0 || n == 0) return DENSEOZ_STATUS_SUCCESS;
    if (!A || !B || !C) return DENSEOZ_STATUS_INVALID_VALUE;
    if (*alpha == 0.0)
        return run_native(handle, o, [&](cudaStream_t s) {
            scale(View{C, (long)ldc, (int)m, (int)n, false}, 0.0, false, s);
            return DENSEOZ_STATUS_SUCCESS;
        });
    if (too_small(o, Crossover{448, 320, 128, 48}, na, nrhs))
        return run_native(handle, o, [&](cudaStream_t) {
            return from_cublas_status(
                cublasDtrmm_64(handle->cublas, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, C, ldc));
        });

    // B * op(A) = (op(A)^T * B^T)^T, and an upper A is L^T
    const bool t = (trans != CUBLAS_OP_N) ^ (uplo == CUBLAS_FILL_MODE_UPPER) ^ !left;
    View       X{C, (long)ldc, (int)m, (int)n, false};
    if (!left) X = X.T();
    return run<Tri>(
        handle, o, (int)std::max(m, n),
        [&](Tri &z) {
            z.L    = lower_view(uplo, na, A, lda);
            z.unit = (diag == CUBLAS_DIAG_UNIT);
            z.nb   = (int)std::min<int64_t>(o.tile ? o.tile : 2048, na);
            z.alloc_diag(z.nb);
            z.alloc_tmp(z.nb, (long)nrhs);
        },
        [&](Tri &z) {
            if (B != C) {
                z.prof.begin(DENSEOZ_T_AUX, 0);
                OZ_CU(cudaMemcpy2DAsync(C, ldc * sizeof(double), B, ldb * sizeof(double), m * sizeof(double), n,
                                        cudaMemcpyDeviceToDevice, z.s));
                z.prof.end();
            }
            if (t) z.mult_t(0, (int)na, X, *alpha);
            else z.mult_n(0, (int)na, X, *alpha);
        });
}
