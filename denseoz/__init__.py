"""DenseOz: FP64 linear algebra on dense PyTorch tensors, built from emulated FP64 GEMMs.

For GPUs with slow native FP64 (such as GeForce cards). Needs a PyTorch built for CUDA 13.4 or later.

All functions take ordinary 2-D float64 CUDA tensors. Rows or columns must be contiguous in memory,
so transposes and sub-matrix views such as ``A[:n, :n]`` work without copies. ``uplo`` names the
triangle as you index it in Python; the other triangle is never read or written.

Common keyword arguments:

``mantissa_bits``
    None: the setting of :func:`set_mantissa_bits` (automatic unless changed); 0: automatic
    precision; > 0: a fixed number of bits, e.g. 55. Fixed precision is faster, but only accurate
    for well-scaled data.
``workspace_bytes``, ``mem_budget_bytes``
    Limits for the extra GPU memory; 0 (default) uses 1-2 GiB.
``min_size``
    None: native code where it was measured to be faster (small matrices, few right-hand sides);
    0: always emulated.
"""

import threading as _threading

import torch  # loads the cuBLAS and cuSOLVER that the extension then shares

from . import _denseoz_C as _C

__version__ = "0.1.0"
__all__ = [
    "dsymm_oz", "dsyr2k_oz", "dtrmm_oz", "dpotrf_oz", "dpotrs_oz", "dtrtri_oz", "dpotri_oz",
    "set_mantissa_bits", "get_mantissa_bits", "release_cache", "available", "cublas_version",
]

_MIN_CUBLAS = 130700
_handles = {}
_lock = _threading.RLock()


# ---------------------------------------------------------------------------
# Handles and settings
# ---------------------------------------------------------------------------
def _handle(device=None):
    index = torch.cuda.current_device() if device is None else device.index
    if index not in _handles:
        with torch.cuda.device(index):
            _handles[index] = _C.Handle()
    return _handles[index]


def cublas_version() -> tuple:
    """Version of the cuBLAS library in use, e.g. ``(13, 10, 0)``."""
    with _lock:
        v = _handle().cublas_version()
    return (v // 10000, v // 100 % 100, v % 100)


def available() -> bool:
    """True if the loaded cuBLAS supports the emulation DenseOz needs (13.7 or later)."""
    a, b, c = cublas_version()
    return a * 10000 + b * 100 + c >= _MIN_CUBLAS


def _check_version(v: int) -> None:
    if v < _MIN_CUBLAS:
        raise RuntimeError(
            f"DenseOz needs cuBLAS 13.7 or later (CUDA 13.4), but cuBLAS {v // 10000}."
            f"{v // 100 % 100} is loaded. PyTorch loads the cuBLAS it was installed with (this "
            f"PyTorch: CUDA {torch.version.cuda}); install a build for CUDA 13.4 or later, e.g. "
            f"pip install torch --index-url https://download.pytorch.org/whl/cu135"
        )


def set_mantissa_bits(bits: int = 0) -> None:
    """Default precision on the current device: 0 = automatic, > 0 = fixed number of bits."""
    if bits < 0:
        raise ValueError(f"bits must be >= 0, got {bits}")
    with _lock:
        _handle().set_mantissa_bits(int(bits))


def get_mantissa_bits() -> int:
    """The value set with :func:`set_mantissa_bits`."""
    with _lock:
        return _handle().get_mantissa_bits()


def release_cache() -> None:
    """Free the GPU memory DenseOz keeps between calls on the current device."""
    with _lock:
        _handle().release_cache()


# ---------------------------------------------------------------------------
# Tensors as column-major matrices
# ---------------------------------------------------------------------------
def _matrix(t, name):
    if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype != torch.float64:
        raise ValueError(f"{name} must be a float64 CUDA tensor")
    if t.ndim != 2:
        raise ValueError(f"{name} must be a 2-D tensor, got shape {tuple(t.shape)}")
    if t.is_conj() or t.is_neg():
        raise ValueError(f"{name} must not be a lazily negated tensor")


def _square(t, name):
    _matrix(t, name)
    if t.shape[0] != t.shape[1]:
        raise ValueError(f"{name} must be square, got shape {tuple(t.shape)}")


def _ld(t, row_major):
    """Leading dimension of t in this layout, or None if it is not stored that way."""
    (m, n), (s0, s1) = t.shape, t.stride()
    if not row_major:
        m, n, s0, s1 = n, m, s1, s0
    # now: m vectors of length n, elements s1 apart, vectors s0 apart
    if (n > 1 and s1 != 1) or (m > 1 and s0 < max(n, 1)):
        return None
    return s0 if m > 1 else max(n, 1)


def _layout(t, name):
    """(row_major, leading dimension)"""
    for row_major in (True, False):
        ld = _ld(t, row_major)
        if ld is not None:
            return row_major, ld
    raise ValueError(f"the rows or the columns of {name} must be contiguous in memory")


def _same_layout(t, row_major):
    """t and its leading dimension in the given layout; an input may be copied for that."""
    ld = _ld(t, row_major)
    if ld is None:
        t = t.contiguous() if row_major else t.t().contiguous().t()
        ld = _ld(t, row_major)
    return t, ld


def _flag(value, name, true, false):
    v = str(value).upper()
    if v not in (true, false):
        raise ValueError(f"{name} must be {false!r} or {true!r}, got {value!r}")
    return v == true


def _output(C, shape, like, beta, name="C"):
    if C is None:
        if beta != 0:
            raise ValueError(f"beta != 0 needs {name}")
        return torch.empty(shape, dtype=torch.float64, device=like.device)
    _matrix(C, name)
    if tuple(C.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(C.shape)}")
    return C


def _call(fn, tensors, args, mantissa_bits, workspace_bytes, mem_budget_bytes, min_size):
    device = tensors[0].device
    if any(t.device != device for t in tensors):
        raise ValueError("all tensors must be on the same device")
    if mantissa_bits is not None and mantissa_bits < 0:
        raise ValueError(f"mantissa_bits must be None or >= 0, got {mantissa_bits}")
    if min_size is not None and min_size < 0:
        raise ValueError(f"min_size must be None or >= 0, got {min_size}")
    with _lock, torch.cuda.device(device):
        h = _handle(device)
        _check_version(h.cublas_version())
        h.set_stream(torch.cuda.current_stream().cuda_stream)
        # PyTorch keeps freed tensors cached, which the library sees as used memory. The library's own
        # workspace and scratch from earlier calls are reused.
        default = (1 << 30) if max(max(t.shape) for t in tensors) <= 16384 else (2 << 30)
        want = max(int(workspace_bytes), int(mem_budget_bytes), default) + (1 << 30)
        have = torch.cuda.mem_get_info()[0] + h.cache_size()
        if have < want and torch.cuda.memory_reserved() > torch.cuda.memory_allocated():
            torch.cuda.empty_cache()
        return fn(
            h, *args, -1 if mantissa_bits is None else int(mantissa_bits), int(workspace_bytes),
            int(mem_budget_bytes), -1 if min_size is None else int(min_size),
        )


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------
def dsymm_oz(A, B, C=None, *, alpha=1.0, beta=0.0, side="L", uplo="L", mantissa_bits=None,
             workspace_bytes=0, mem_budget_bytes=0, min_size=None):
    """``C = alpha * A @ B + beta * C`` (side 'L') or ``alpha * B @ A + beta * C`` (side 'R') with
    a symmetric A, of which only the ``uplo`` triangle is used. Returns C, created if not given."""
    _square(A, "A")
    _matrix(B, "B")
    left, upper = _flag(side, "side", "L", "R"), _flag(uplo, "uplo", "U", "L")
    m, n = B.shape
    if A.shape[0] != (m if left else n):
        raise ValueError(f"A is {tuple(A.shape)}, but B is {tuple(B.shape)} with side={side!r}")
    C = _output(C, (m, n), B, beta)
    ra, lda = _layout(A, "A")
    rc, ldc = _layout(C, "C")
    B, ldb = _same_layout(B, rc)
    if rc:  # a row-major matrix is its transpose in column-major order: (A B)^T = B^T A
        left, m, n = not left, n, m
    args = (left, upper != ra, m, n, float(alpha), A.data_ptr(), lda, B.data_ptr(), ldb, float(beta), C.data_ptr(), ldc)
    _call(_C.dsymm, (A, B, C), args, mantissa_bits, workspace_bytes, mem_budget_bytes, min_size)
    return C


def dsyr2k_oz(A, B, C=None, *, alpha=1.0, beta=0.0, uplo="L", trans="N", mantissa_bits=None,
              workspace_bytes=0, mem_budget_bytes=0, min_size=None):
    """``C = alpha * (A @ B.T + B @ A.T) + beta * C`` (trans 'N') or
    ``alpha * (A.T @ B + B.T @ A) + beta * C`` (trans 'T'), in the ``uplo`` triangle of C only.
    Returns C, created if not given (its other triangle is then uninitialized)."""
    _matrix(A, "A")
    _matrix(B, "B")
    if A.shape != B.shape:
        raise ValueError(f"A and B must have the same shape, got {tuple(A.shape)} and {tuple(B.shape)}")
    upper, t = _flag(uplo, "uplo", "U", "L"), _flag(trans, "trans", "T", "N")
    n, k = (A.shape[1], A.shape[0]) if t else tuple(A.shape)
    C = _output(C, (n, n), A, beta)
    ra, lda = _layout(A, "A")
    B, ldb = _same_layout(B, ra)
    rc, ldc = _layout(C, "C")
    args = (upper != rc, t != ra, n, k, float(alpha), A.data_ptr(), lda, B.data_ptr(), ldb, float(beta), C.data_ptr(), ldc)
    _call(_C.dsyr2k, (A, B, C), args, mantissa_bits, workspace_bytes, mem_budget_bytes, min_size)
    return C


def dtrmm_oz(A, B, C=None, *, alpha=1.0, side="L", uplo="L", trans="N", unit=False,
             mantissa_bits=None, workspace_bytes=0, mem_budget_bytes=0, min_size=None):
    """``C = alpha * op(A) @ B`` (side 'L') or ``alpha * B @ op(A)`` (side 'R') with a triangular A;
    ``op(A)`` is ``A.T`` for trans 'T'. With ``unit``, the diagonal of A is taken as ones and not
    read. C may be B itself. Returns C, created if not given."""
    _square(A, "A")
    _matrix(B, "B")
    left, upper, t = _flag(side, "side", "L", "R"), _flag(uplo, "uplo", "U", "L"), _flag(trans, "trans", "T", "N")
    m, n = B.shape
    if A.shape[0] != (m if left else n):
        raise ValueError(f"A is {tuple(A.shape)}, but B is {tuple(B.shape)} with side={side!r}")
    C = _output(C, (m, n), B, 0)
    ra, lda = _layout(A, "A")
    rc, ldc = _layout(C, "C")
    B, ldb = _same_layout(B, rc)
    if B.data_ptr() == C.data_ptr() and ldb != ldc:
        raise ValueError("B and C overlap without being the same matrix")
    if rc:  # (op(A) B)^T = B^T op(A)^T
        left, t, m, n = not left, not t, n, m
    args = (left, upper != ra, t != ra, bool(unit), m, n, float(alpha), A.data_ptr(), lda, B.data_ptr(), ldb, C.data_ptr(), ldc)
    _call(_C.dtrmm, (A, B, C), args, mantissa_bits, workspace_bytes, mem_budget_bytes, min_size)
    return C


# ---------------------------------------------------------------------------
# Cholesky and inverses
# ---------------------------------------------------------------------------
def dpotrf_oz(A, *, uplo="L", check=True, mantissa_bits=None, workspace_bytes=0, mem_budget_bytes=0,
              min_size=None) -> int:
    """Cholesky factorization in place: ``A = L @ L.T`` (uplo 'L') or ``U.T @ U`` (uplo 'U'). Only
    that triangle is replaced; use ``torch.tril``/``triu`` for a clean factor. Returns 0, or the
    order of the first leading minor that is not positive definite, which raises
    ``torch.linalg.LinAlgError`` unless ``check=False``."""
    _square(A, "A")
    row, lda = _layout(A, "A")
    info = _call(_C.dpotrf, (A,), (_flag(uplo, "uplo", "U", "L") != row, A.shape[0], A.data_ptr(), lda),
                 mantissa_bits, workspace_bytes, mem_budget_bytes, min_size)
    if info and check:
        raise torch.linalg.LinAlgError(
            f"dpotrf_oz: the leading minor of order {info} is not positive definite")
    return info


def dpotrs_oz(A, B, *, uplo="L", mantissa_bits=None, workspace_bytes=0, mem_budget_bytes=0, min_size=None):
    """Solve ``A @ X = B`` from the factor of :func:`dpotrf_oz`. X replaces B, which may also be a
    vector, and is returned. Row-major right-hand sides need a temporary copy."""
    _square(A, "A")
    B2 = B.unsqueeze(1) if isinstance(B, torch.Tensor) and B.ndim == 1 else B
    _matrix(B2, "B")
    n = A.shape[0]
    if B2.shape[0] != n:
        raise ValueError(f"B must have {n} rows, got shape {tuple(B.shape)}")
    row, lda = _layout(A, "A")
    X, ldx = _same_layout(B2, False)
    _call(_C.dpotrs, (A, X), (_flag(uplo, "uplo", "U", "L") != row, n, B2.shape[1], A.data_ptr(), lda, X.data_ptr(), ldx),
          mantissa_bits, workspace_bytes, mem_budget_bytes, min_size)
    if X is not B2:
        B2.copy_(X)
    return B


def _inverse_info(name, info):
    if info:
        raise torch.linalg.LinAlgError(f"{name}: element {info - 1} of the diagonal is zero")


def dtrtri_oz(A, *, uplo="L", unit=False, mantissa_bits=None, workspace_bytes=0, mem_budget_bytes=0, min_size=None):
    """Replace the ``uplo`` triangle of A by the inverse of that triangular matrix. Returns A.
    With ``unit``, the diagonal is taken as ones and neither read nor written."""
    _square(A, "A")
    row, lda = _layout(A, "A")
    _inverse_info("dtrtri_oz", _call(
        _C.dtrtri, (A,), (_flag(uplo, "uplo", "U", "L") != row, bool(unit), A.shape[0], A.data_ptr(), lda),
        mantissa_bits, workspace_bytes, mem_budget_bytes, min_size))
    return A


def dpotri_oz(A, *, uplo="L", mantissa_bits=None, workspace_bytes=0, mem_budget_bytes=0, min_size=None):
    """Replace the factor of :func:`dpotrf_oz` by the same triangle of the inverse of the original
    matrix. Returns A."""
    _square(A, "A")
    row, lda = _layout(A, "A")
    _inverse_info("dpotri_oz", _call(
        _C.dpotri, (A,), (_flag(uplo, "uplo", "U", "L") != row, A.shape[0], A.data_ptr(), lda),
        mantissa_bits, workspace_bytes, mem_budget_bytes, min_size))
    return A
