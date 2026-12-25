/* Handle, options and status strings */
#include "engine.h"

extern "C" denseozStatus_t denseozCreate(denseozHandle_t *handle) {
    if (!handle) return DENSEOZ_STATUS_INVALID_VALUE;
    *handle = nullptr;
    denseozContext *h = new denseozContext{};
    cublasStatus_t  cb = cublasCreate(&h->cublas);
    if (cb != CUBLAS_STATUS_SUCCESS) { delete h; return from_cublas_status(cb); }
    cusolverStatus_t cs = cusolverDnCreate(&h->cusolver);
    if (cs == CUSOLVER_STATUS_SUCCESS) cs = cusolverDnCreateParams(&h->params);
    if (cs != CUSOLVER_STATUS_SUCCESS) {
        if (h->cusolver) cusolverDnDestroy(h->cusolver);
        cublasDestroy(h->cublas);
        delete h;
        return from_cusolver_status(cs);
    }
    *handle = h;
    return DENSEOZ_STATUS_SUCCESS;
}

extern "C" denseozStatus_t denseozDestroy(denseozHandle_t handle) {
    DENSEOZ_CHECK_HANDLE(handle);
    delete handle->cache;
    cusolverDnDestroyParams(handle->params);
    cusolverDnDestroy(handle->cusolver);
    cublasDestroy(handle->cublas);
    delete handle;
    return DENSEOZ_STATUS_SUCCESS;
}

extern "C" denseozStatus_t denseozSetStream(denseozHandle_t handle, cudaStream_t stream) {
    DENSEOZ_CHECK_HANDLE(handle);
    DENSEOZ_CHECK_CUBLAS(cublasSetStream(handle->cublas, stream));
    DENSEOZ_CHECK_CUSOLVER(cusolverDnSetStream(handle->cusolver, stream));
    return DENSEOZ_STATUS_SUCCESS;
}

extern "C" denseozStatus_t denseozGetStream(denseozHandle_t handle, cudaStream_t *stream) {
    DENSEOZ_CHECK_HANDLE(handle);
    if (!stream) return DENSEOZ_STATUS_INVALID_VALUE;
    DENSEOZ_CHECK_CUBLAS(cublasGetStream(handle->cublas, stream));
    return DENSEOZ_STATUS_SUCCESS;
}

extern "C" denseozStatus_t denseozSetMantissaBits(denseozHandle_t handle, int bits) {
    DENSEOZ_CHECK_HANDLE(handle);
    if (bits < 0) return DENSEOZ_STATUS_INVALID_VALUE;
    handle->mantissa_bits = bits;
    return DENSEOZ_STATUS_SUCCESS;
}

extern "C" denseozStatus_t denseozGetMantissaBits(denseozHandle_t handle, int *bits) {
    DENSEOZ_CHECK_HANDLE(handle);
    if (!bits) return DENSEOZ_STATUS_INVALID_VALUE;
    *bits = handle->mantissa_bits;
    return DENSEOZ_STATUS_SUCCESS;
}

extern "C" denseozStatus_t denseozReleaseCache(denseozHandle_t handle) {
    DENSEOZ_CHECK_HANDLE(handle);
    delete handle->cache;
    handle->cache = nullptr;
    return DENSEOZ_STATUS_SUCCESS;
}

extern "C" denseozStatus_t denseozGetCacheSize(denseozHandle_t handle, size_t *bytes) {
    DENSEOZ_CHECK_HANDLE(handle);
    if (!bytes) return DENSEOZ_STATUS_INVALID_VALUE;
    *bytes = 0;
    if (handle->cache) {
        if (handle->cache->lt.ws) *bytes += handle->cache->lt.wsb;
        for (auto *b : handle->cache->bufs()) *bytes += b->n;
    }
    return DENSEOZ_STATUS_SUCCESS;
}

extern "C" denseozStatus_t denseozGetCublasVersion(denseozHandle_t handle, int *version) {
    DENSEOZ_CHECK_HANDLE(handle);
    if (!version) return DENSEOZ_STATUS_INVALID_VALUE;
    DENSEOZ_CHECK_CUBLAS(cublasGetVersion(handle->cublas, version));
    return DENSEOZ_STATUS_SUCCESS;
}

extern "C" void denseozOptsDefault(denseozOpts_t *o) {
    if (!o) return;
    memset(o, 0, sizeof(*o));
    o->mantissa_bits = -1;
    o->min_size      = -1;
    o->emulate       = 1;
}

extern "C" const char *denseozStatusString(denseozStatus_t s) {
    switch (s) {
        case DENSEOZ_STATUS_SUCCESS:          return "success";
        case DENSEOZ_STATUS_NOT_INITIALIZED:  return "handle not initialized";
        case DENSEOZ_STATUS_ALLOC_FAILED:     return "not enough free GPU memory";
        case DENSEOZ_STATUS_INVALID_VALUE:    return "invalid argument";
        case DENSEOZ_STATUS_EXECUTION_FAILED: return "execution failed";
        case DENSEOZ_STATUS_ZERO_PIVOT:       return "zero on the diagonal of the triangular factor";
        case DENSEOZ_STATUS_CUBLAS_TOO_OLD:   return "cuBLAS 13.7 or later (CUDA 13.4) is needed";
    }
    return "unknown status";
}
