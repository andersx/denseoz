/*
 * DenseOz — FP64 linear algebra for ordinary dense matrices, built from large GEMMs in NVIDIA's
 * emulated FP64 (Ozaki scheme, cuBLAS >= 13.7). For GPUs whose native FP64 is slow.
 *
 * Every routine takes the same arguments, in the same order, as its cuBLAS/cuSOLVER/LAPACK
 * counterpart, plus an options struct (NULL = defaults). Matrices are column-major on the device;
 * alpha, beta and info are host pointers. Only the triangle named by uplo is read or written.
 * All routines return when the GPU work is finished.
 */
#ifndef DENSEOZ_H
#define DENSEOZ_H

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    DENSEOZ_STATUS_SUCCESS          = 0,
    DENSEOZ_STATUS_NOT_INITIALIZED  = 1,
    DENSEOZ_STATUS_ALLOC_FAILED     = 2, /* not enough free GPU memory                        */
    DENSEOZ_STATUS_INVALID_VALUE    = 3,
    DENSEOZ_STATUS_EXECUTION_FAILED = 4,
    DENSEOZ_STATUS_ZERO_PIVOT       = 5, /* DpotrsOz: zero on the diagonal of the factor      */
    DENSEOZ_STATUS_CUBLAS_TOO_OLD   = 6  /* the cuBLAS loaded at run time predates 13.7       */
} denseozStatus_t;

const char *denseozStatusString(denseozStatus_t status);

typedef struct denseozContext *denseozHandle_t;

denseozStatus_t denseozCreate(denseozHandle_t *handle);
denseozStatus_t denseozDestroy(denseozHandle_t handle);
denseozStatus_t denseozSetStream(denseozHandle_t handle, cudaStream_t stream);
denseozStatus_t denseozGetStream(denseozHandle_t handle, cudaStream_t *stream);

/* Default precision of all calls on this handle: 0 = automatic (the initial value), > 0 = a fixed
 * number of mantissa bits. Fixed precision is faster, but only accurate for well-scaled data. */
denseozStatus_t denseozSetMantissaBits(denseozHandle_t handle, int bits);
denseozStatus_t denseozGetMantissaBits(denseozHandle_t handle, int *bits);

/* The handle keeps its emulation workspace (1-2 GiB) and scratch buffers between calls. This frees
 * them; denseozDestroy also does. */
denseozStatus_t denseozReleaseCache(denseozHandle_t handle);
/* Device memory currently kept that way, in bytes. */
denseozStatus_t denseozGetCacheSize(denseozHandle_t handle, size_t *bytes);

/* Version of the cuBLAS library loaded at run time, e.g. 131100 for 13.11.0. */
denseozStatus_t denseozGetCublasVersion(denseozHandle_t handle, int *version);

/* Where the time went, by kind of work */
enum {
    DENSEOZ_T_GEMM = 0, /* emulated off-diagonal GEMMs                                        */
    DENSEOZ_T_DIAG,     /* emulated work on diagonal tiles                                    */
    DENSEOZ_T_TILE,     /* emulated products with triangular tiles or their inverses          */
    DENSEOZ_T_POTRF,    /* native POTRF of diagonal tiles                                     */
    DENSEOZ_T_TRTRI,    /* native inverses of diagonal tiles                                  */
    DENSEOZ_T_AUX,      /* copies and triangular adds                                         */
    DENSEOZ_T_COUNT
};

typedef struct {
    double seconds[DENSEOZ_T_COUNT];
    double flops[DENSEOZ_T_COUNT];
    int    calls[DENSEOZ_T_COUNT];
    int    used_native;                /* 1: the whole call went to the native routine        */
    int    emu_fallbacks;              /* GEMMs that cuBLASLt reported as run natively        */
    int    emu_slow_calls;             /* large emulated calls below 1 TFLOPS                 */
    int    gemm_splits;                /* GEMMs split to fit the workspace                    */
    int    emu_bits_min, emu_bits_max; /* mantissa bits used                                  */
    double total_seconds;              /* wall time                                           */
    size_t workspace_bytes, scratch_bytes;
} denseozStats_t;

typedef struct {
    int    mantissa_bits;    /* -1 (default): the handle's setting; 0: automatic; > 0: fixed      */
    size_t workspace_bytes;  /* emulation workspace; 0 (default): 1 GiB up to n = 16384, 2 GiB
                                above, or derived from mem_budget_bytes; limited to free memory.
                                GEMMs that do not fit are split, never run natively.              */
    size_t mem_budget_bytes; /* target for all extra device memory, if workspace_bytes is 0       */
    int    min_size;         /* call the native routine when the smallest matrix dimension is
                                below this; -1 (default): where native code was measured to be
                                faster, 0: never                                                  */
    int    tile;             /* diagonal tile size; 0 (default): automatic                        */
    int    outer_nb;         /* DpotrfOz: outer block size; 0 (default): 4096                     */
    int    emulate;          /* 1 (default); 0: same algorithm in native FP64, for comparison     */
    denseozStats_t *stats;   /* optional statistics; measuring them adds some overhead            */
} denseozOpts_t;

void denseozOptsDefault(denseozOpts_t *opts);

/* C = alpha * A * B + beta * C (side left) or alpha * B * A + beta * C, A symmetric */
denseozStatus_t DsymmOz(denseozHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, int64_t m, int64_t n,
                        const double *alpha, const double *A, int64_t lda, const double *B, int64_t ldb,
                        const double *beta, double *C, int64_t ldc, const denseozOpts_t *opts);

/* C = alpha * (op(A) * op(B)^T + op(B) * op(A)^T) + beta * C, C symmetric n x n, op(A) n x k */
denseozStatus_t Dsyr2kOz(denseozHandle_t handle, cublasFillMode_t uplo, cublasOperation_t trans, int64_t n, int64_t k,
                         const double *alpha, const double *A, int64_t lda, const double *B, int64_t ldb,
                         const double *beta, double *C, int64_t ldc, const denseozOpts_t *opts);

/* C = alpha * op(A) * B (side left) or alpha * B * op(A), A triangular. C may be B (in place, with
 * ldc == ldb); otherwise they must not overlap. */
denseozStatus_t DtrmmOz(denseozHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans,
                        cublasDiagType_t diag, int64_t m, int64_t n, const double *alpha, const double *A, int64_t lda,
                        const double *B, int64_t ldb, double *C, int64_t ldc, const denseozOpts_t *opts);

/* Cholesky factorization in place, A = L * L^T or U^T * U. info > 0: the leading minor of that
 * order is not positive definite, and the contents of the triangle are undefined. */
denseozStatus_t DpotrfOz(denseozHandle_t handle, cublasFillMode_t uplo, int64_t n, double *A, int64_t lda, int *info,
                         const denseozOpts_t *opts);

/* Solve A * X = B in place in B, from the factor of DpotrfOz */
denseozStatus_t DpotrsOz(denseozHandle_t handle, cublasFillMode_t uplo, int64_t n, int64_t nrhs, const double *A,
                         int64_t lda, double *B, int64_t ldb, const denseozOpts_t *opts);

/* Inverse of a triangular matrix, in place. info > 0: that diagonal element is zero; A is unchanged. */
denseozStatus_t DtrtriOz(denseozHandle_t handle, cublasFillMode_t uplo, cublasDiagType_t diag, int64_t n, double *A,
                         int64_t lda, int *info, const denseozOpts_t *opts);

/* Inverse of a symmetric positive definite matrix in place, from the factor of DpotrfOz.
 * info > 0: that diagonal element of the factor is zero; A is unchanged. */
denseozStatus_t DpotriOz(denseozHandle_t handle, cublasFillMode_t uplo, int64_t n, double *A, int64_t lda, int *info,
                         const denseozOpts_t *opts);

#ifdef __cplusplus
}
#endif
#endif
