#ifndef DENSEOZ_INTERNAL_H
#define DENSEOZ_INTERNAL_H

#include <cublas_v2.h>
#include <cusolverDn.h>
#include "denseoz.h"

namespace denseoz { struct Cache; }

struct denseozContext {
    cublasHandle_t      cublas;
    cusolverDnHandle_t  cusolver;
    cusolverDnParams_t  params;
    denseoz::Cache     *cache;         /* state kept between calls (NULL until first use) */
    int                 mantissa_bits; /* default precision, 0 = automatic */
};

/* ---------------------------------------------------------------------------
 * Map cuBLAS status to denseoz status
 * ---------------------------------------------------------------------------*/
static inline denseozStatus_t from_cublas_status(cublasStatus_t s)
{
    if (s == CUBLAS_STATUS_SUCCESS)         return DENSEOZ_STATUS_SUCCESS;
    if (s == CUBLAS_STATUS_NOT_INITIALIZED) return DENSEOZ_STATUS_NOT_INITIALIZED;
    if (s == CUBLAS_STATUS_ALLOC_FAILED)    return DENSEOZ_STATUS_ALLOC_FAILED;
    if (s == CUBLAS_STATUS_INVALID_VALUE)   return DENSEOZ_STATUS_INVALID_VALUE;
    return DENSEOZ_STATUS_EXECUTION_FAILED;
}

/* ---------------------------------------------------------------------------
 * Map cuSOLVER status to denseoz status
 * ---------------------------------------------------------------------------*/
static inline denseozStatus_t from_cusolver_status(cusolverStatus_t s)
{
    if (s == CUSOLVER_STATUS_SUCCESS)         return DENSEOZ_STATUS_SUCCESS;
    if (s == CUSOLVER_STATUS_NOT_INITIALIZED) return DENSEOZ_STATUS_NOT_INITIALIZED;
    if (s == CUSOLVER_STATUS_ALLOC_FAILED)    return DENSEOZ_STATUS_ALLOC_FAILED;
    if (s == CUSOLVER_STATUS_INVALID_VALUE)   return DENSEOZ_STATUS_INVALID_VALUE;
    return DENSEOZ_STATUS_EXECUTION_FAILED;
}

/* ---------------------------------------------------------------------------
 * Convenience macros for returning on error
 * ---------------------------------------------------------------------------*/
#define DENSEOZ_CHECK_HANDLE(h)                                       \
    do {                                                             \
        if (!(h)) return DENSEOZ_STATUS_NOT_INITIALIZED;              \
    } while (0)

#define DENSEOZ_CHECK_CUBLAS(expr)                                     \
    do {                                                             \
        cublasStatus_t _s = (expr);                                  \
        if (_s != CUBLAS_STATUS_SUCCESS)                             \
            return from_cublas_status(_s);                           \
    } while (0)

#define DENSEOZ_CHECK_CUSOLVER(expr)                                   \
    do {                                                             \
        cusolverStatus_t _s = (expr);                                \
        if (_s != CUSOLVER_STATUS_SUCCESS)                           \
            return from_cusolver_status(_s);                         \
    } while (0)

#define DENSEOZ_CHECK_CUDA(expr)                                       \
    do {                                                             \
        cudaError_t _e = (expr);                                     \
        if (_e != cudaSuccess) return DENSEOZ_STATUS_EXECUTION_FAILED; \
    } while (0)

#endif /* DENSEOZ_INTERNAL_H */
