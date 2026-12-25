/* Thin pybind11 layer: device pointers as integers, options as plain arguments. See __init__.py. */
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

#include "denseoz.h"

namespace py = pybind11;

namespace {

double       *ptr(int64_t p) { return reinterpret_cast<double *>(p); }
cublasFillMode_t  fill(bool upper) { return upper ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER; }
cublasSideMode_t  side(bool left) { return left ? CUBLAS_SIDE_LEFT : CUBLAS_SIDE_RIGHT; }
cublasOperation_t op(bool trans) { return trans ? CUBLAS_OP_T : CUBLAS_OP_N; }
cublasDiagType_t  diag(bool unit) { return unit ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT; }

void check(denseozStatus_t s) {
    if (s == DENSEOZ_STATUS_SUCCESS) return;
    if (s == DENSEOZ_STATUS_INVALID_VALUE) throw std::invalid_argument(denseozStatusString(s));
    throw std::runtime_error(std::string("denseoz: ") + denseozStatusString(s));
}

struct Handle {
    denseozHandle_t h = nullptr;
    Handle() { check(denseozCreate(&h)); }
    ~Handle() { denseozDestroy(h); }
    Handle(const Handle &) = delete;
    Handle &operator=(const Handle &) = delete;
};

denseozOpts_t opts(int bits, size_t ws, size_t budget, int min_size) {
    denseozOpts_t o;
    denseozOptsDefault(&o);
    o.mantissa_bits = bits; o.workspace_bytes = ws; o.mem_budget_bytes = budget; o.min_size = min_size;
    return o;
}
#define OPT_ARGS int bits, size_t ws, size_t budget, int min_size
#define OPTS opts(bits, ws, budget, min_size)

void dsymm(Handle &H, bool left, bool upper, int64_t m, int64_t n, double alpha, int64_t A, int64_t lda, int64_t B,
           int64_t ldb, double beta, int64_t C, int64_t ldc, OPT_ARGS) {
    denseozOpts_t o = OPTS;
    check(DsymmOz(H.h, side(left), fill(upper), m, n, &alpha, ptr(A), lda, ptr(B), ldb, &beta, ptr(C), ldc, &o));
}
void dsyr2k(Handle &H, bool upper, bool trans, int64_t n, int64_t k, double alpha, int64_t A, int64_t lda, int64_t B,
            int64_t ldb, double beta, int64_t C, int64_t ldc, OPT_ARGS) {
    denseozOpts_t o = OPTS;
    check(Dsyr2kOz(H.h, fill(upper), op(trans), n, k, &alpha, ptr(A), lda, ptr(B), ldb, &beta, ptr(C), ldc, &o));
}
void dtrmm(Handle &H, bool left, bool upper, bool trans, bool unit, int64_t m, int64_t n, double alpha, int64_t A,
           int64_t lda, int64_t B, int64_t ldb, int64_t C, int64_t ldc, OPT_ARGS) {
    denseozOpts_t o = OPTS;
    check(DtrmmOz(H.h, side(left), fill(upper), op(trans), diag(unit), m, n, &alpha, ptr(A), lda, ptr(B), ldb, ptr(C), ldc, &o));
}
int dpotrf(Handle &H, bool upper, int64_t n, int64_t A, int64_t lda, OPT_ARGS) {
    denseozOpts_t o = OPTS; int info = 0;
    check(DpotrfOz(H.h, fill(upper), n, ptr(A), lda, &info, &o));
    return info;
}
void dpotrs(Handle &H, bool upper, int64_t n, int64_t nrhs, int64_t A, int64_t lda, int64_t B, int64_t ldb, OPT_ARGS) {
    denseozOpts_t o = OPTS;
    check(DpotrsOz(H.h, fill(upper), n, nrhs, ptr(A), lda, ptr(B), ldb, &o));
}
int dtrtri(Handle &H, bool upper, bool unit, int64_t n, int64_t A, int64_t lda, OPT_ARGS) {
    denseozOpts_t o = OPTS; int info = 0;
    check(DtrtriOz(H.h, fill(upper), diag(unit), n, ptr(A), lda, &info, &o));
    return info;
}
int dpotri(Handle &H, bool upper, int64_t n, int64_t A, int64_t lda, OPT_ARGS) {
    denseozOpts_t o = OPTS; int info = 0;
    check(DpotriOz(H.h, fill(upper), n, ptr(A), lda, &info, &o));
    return info;
}

}  // namespace

PYBIND11_MODULE(_denseoz_C, m) {
    using release = py::call_guard<py::gil_scoped_release>;
    py::class_<Handle>(m, "Handle")
        .def(py::init<>())
        .def("set_stream", [](Handle &H, int64_t s) { check(denseozSetStream(H.h, reinterpret_cast<cudaStream_t>(s))); })
        .def("set_mantissa_bits", [](Handle &H, int b) { check(denseozSetMantissaBits(H.h, b)); })
        .def("get_mantissa_bits", [](Handle &H) { int b = 0; check(denseozGetMantissaBits(H.h, &b)); return b; })
        .def("release_cache", [](Handle &H) { check(denseozReleaseCache(H.h)); })
        .def("cache_size", [](Handle &H) { size_t b = 0; check(denseozGetCacheSize(H.h, &b)); return b; })
        .def("cublas_version", [](Handle &H) { int v = 0; check(denseozGetCublasVersion(H.h, &v)); return v; });
    m.def("dsymm", &dsymm, release());
    m.def("dsyr2k", &dsyr2k, release());
    m.def("dtrmm", &dtrmm, release());
    m.def("dpotrf", &dpotrf, release());
    m.def("dpotrs", &dpotrs, release());
    m.def("dtrtri", &dtrtri, release());
    m.def("dpotri", &dpotri, release());
}
