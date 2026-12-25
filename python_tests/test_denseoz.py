"""Tests of the PyTorch interface: layouts, views, options and errors. The numerics are covered in
detail by the C++ tests."""

import pytest
import torch

import denseoz as oz

KW = dict(dtype=torch.float64, device="cuda")
SIZES = [1, 6, 130, 1500]
BITS = [None, 0, 55]


def rand(m, n, seed, layout="row"):
    """layout: row, col (transposed storage), view (rows inside a larger matrix)"""
    g = torch.Generator("cuda").manual_seed(seed)
    x = torch.rand(m, n, generator=g, **KW) - 0.5
    return place(x, layout)


def place(x, layout):
    if layout == "col":
        return x.t().clone(memory_format=torch.contiguous_format).t()
    if layout == "view":
        big = torch.full((x.shape[0] + 3, x.shape[1] + 5), float("nan"), **KW)
        big[1:-2, 2:-3] = x
        return big[1:-2, 2:-3]
    return x.clone()


def sym(n, seed, shift=0.0):
    a = rand(n, n, seed)
    return (a + a.T) / 2 + shift * torch.eye(n, **KW)


def tri(x, uplo, unit=False):
    x = torch.tril(x) if uplo == "L" else torch.triu(x)
    return x - torch.diag(torch.diag(x)) + torch.eye(len(x), **KW) if unit else x


def hide(x, uplo, layout, unit=False):
    """x with NaN in everything that must not be used"""
    keep = tri(torch.ones_like(x), uplo).bool()
    if unit:
        keep.fill_diagonal_(False)
    return place(torch.where(keep, x, float("nan")), layout), keep


def close(a, b, tol=1e-12):
    torch.testing.assert_close(a, b, rtol=tol, atol=tol * max(1.0, float(b.abs().max())))


LAYOUTS = [("row", "row", "row"), ("col", "row", "row"), ("row", "col", "row"), ("row", "row", "col"), ("view", "view", "view")]


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("side", "LR")
@pytest.mark.parametrize("uplo", "LU")
@pytest.mark.parametrize("la,lb,lc", LAYOUTS)
def test_dsymm(n, side, uplo, la, lb, lc):
    S = sym(n, 1)
    A, _ = hide(S, uplo, la)
    shape = (n, 200) if side == "L" else (200, n)
    B, C = rand(*shape, 2, lb), rand(*shape, 3, lc)
    AB = S @ B if side == "L" else B @ S
    want = 0.7 * AB - 2 * C
    for min_size in (None, 0):
        close(oz.dsymm_oz(A, B, side=side, uplo=uplo, min_size=min_size), AB)
    assert oz.dsymm_oz(A, B, C, alpha=0.7, beta=-2, side=side, uplo=uplo, min_size=0) is C
    close(C, want)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("trans", "NT")
@pytest.mark.parametrize("uplo", "LU")
@pytest.mark.parametrize("la,lb,lc", LAYOUTS)
def test_dsyr2k(n, trans, uplo, la, lb, lc):
    shape = (n, 200) if trans == "N" else (200, n)
    A, B = rand(*shape, 1, la), rand(*shape, 2, lb)
    P = A @ B.T if trans == "N" else A.T @ B
    C, keep = hide(sym(n, 3), uplo, lc)
    want = 0.7 * (P + P.T) - 2 * C
    oz.dsyr2k_oz(A, B, C, alpha=0.7, beta=-2, uplo=uplo, trans=trans, min_size=0)
    close(C[keep], want[keep])
    assert torch.isnan(C[~keep]).all()
    close(oz.dsyr2k_oz(A, B, uplo=uplo, trans=trans)[keep], (P + P.T)[keep])


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("side", "LR")
@pytest.mark.parametrize("uplo", "LU")
@pytest.mark.parametrize("trans", "NT")
@pytest.mark.parametrize("unit", [False, True])
@pytest.mark.parametrize("la,lb,lc", LAYOUTS)
def test_dtrmm(n, side, uplo, trans, unit, la, lb, lc):
    X = rand(n, n, 1)
    T = tri(X, uplo, unit)
    T = T if trans == "N" else T.T
    A, _ = hide(X, uplo, la, unit)
    shape = (n, 200) if side == "L" else (200, n)
    B, C = rand(*shape, 2, lb), rand(*shape, 3, lc)
    want = 0.7 * (T @ B if side == "L" else B @ T)
    kw = dict(alpha=0.7, side=side, uplo=uplo, trans=trans, unit=unit, min_size=0)
    assert oz.dtrmm_oz(A, B, C, **kw) is C
    close(C, want)
    assert oz.dtrmm_oz(A, B, B, **kw) is B  # in place
    close(B, want)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("uplo", "LU")
@pytest.mark.parametrize("layout", ["row", "col", "view"])
@pytest.mark.parametrize("bits", BITS)
def test_cholesky_family(n, uplo, layout, bits):
    S = sym(n, 1, shift=n)
    kw = dict(uplo=uplo, mantissa_bits=bits)
    for min_size in (None, 0):
        kw["min_size"] = min_size
        F, keep = hide(S, uplo, layout)
        assert oz.dpotrf_oz(F, **kw) == 0
        T = tri(torch.nan_to_num(F), uplo)
        close(T @ T.T if uplo == "L" else T.T @ T, S)
        for shape, lb in [((n,), None), ((n, 1), "row"), ((n, 200), "row"), ((n, 200), "col"), ((n, 200), "view")]:
            B = rand(n, shape[1], 5, lb) if lb else rand(n, 1, 5)[:, 0]
            X = B.clone() if lb != "view" else place(B, "view")
            assert oz.dpotrs_oz(F, X, **kw) is X
            close(S @ X, B)
        I = torch.eye(n, **KW)
        M = place(F, layout)
        assert oz.dtrtri_oz(M, **kw) is M
        close(tri(torch.nan_to_num(M), uplo) @ T, I)
        oz.dpotri_oz(F, **kw)
        V = torch.nan_to_num(F)
        close((V + V.T - torch.diag(torch.diag(V))) @ S, I)
        assert torch.isnan(F[~keep]).all() and torch.isnan(M[~keep]).all()


@pytest.mark.parametrize("uplo", "LU")
def test_unit_inverse(uplo):
    n = 1500
    X = rand(n, n, 1) / n
    A, keep = hide(X, uplo, "row", unit=True)
    oz.dtrtri_oz(A, uplo=uplo, unit=True)
    close(tri(torch.nan_to_num(A), uplo, True) @ tri(X, uplo, True), torch.eye(n, **KW))
    assert torch.isnan(A[~keep]).all()


def test_errors():
    n = 1500
    S = sym(n, 1, shift=n)
    bad = S.clone()
    bad[700, 700] = -1
    with pytest.raises(torch.linalg.LinAlgError, match="701"):
        oz.dpotrf_oz(bad.clone())
    assert oz.dpotrf_oz(bad.clone(), check=False, min_size=0) == 701
    zero = S.clone()
    zero[700, 700] = 0
    for f in (oz.dtrtri_oz, oz.dpotri_oz):
        z = zero.clone()
        with pytest.raises(torch.linalg.LinAlgError, match="element 700"):
            f(z)
        assert torch.equal(z, zero)
    with pytest.raises(RuntimeError, match="zero on the diagonal"):
        oz.dpotrs_oz(zero, rand(n, 300, 1))
    B = rand(n, 10, 1)
    for call in (
        lambda: oz.dsymm_oz(S.cpu(), B), lambda: oz.dsymm_oz(S.float(), B), lambda: oz.dsymm_oz(S, B, side="R"),
        lambda: oz.dsymm_oz(S, B, side="X"), lambda: oz.dsymm_oz(S, B, uplo="X"), lambda: oz.dsymm_oz(S, B, beta=1.0),
        lambda: oz.dsymm_oz(S, B, rand(n, 11, 1)), lambda: oz.dsymm_oz(S[::2, ::2], B[::2]), lambda: oz.dsyr2k_oz(B, B[:, 1:]),
        lambda: oz.dtrmm_oz(S, B.T), lambda: oz.dpotrf_oz(B), lambda: oz.dpotrs_oz(S, B[1:]),
        lambda: oz.dpotrf_oz(S, mantissa_bits=-1), lambda: oz.set_mantissa_bits(-1),
    ):
        with pytest.raises(ValueError):
            call()
    with pytest.raises(RuntimeError, match="cuBLAS 13.7 or later.*13.1 is loaded"):
        oz._check_version(130100)
    assert oz.available() and oz.cublas_version() >= (13, 7, 0)


def test_empty():
    e = torch.empty(0, 0, **KW)
    assert oz.dpotrf_oz(e) == 0
    assert oz.dsymm_oz(e, torch.empty(0, 5, **KW)).shape == (0, 5)
    assert oz.dtrmm_oz(rand(5, 5, 1), torch.empty(5, 0, **KW)).shape == (5, 0)


def test_mantissa_setting():
    S, B = sym(1500, 1), rand(1500, 400, 2)
    want = oz.dsymm_oz(S, B, mantissa_bits=40)
    oz.set_mantissa_bits(40)
    try:
        assert oz.get_mantissa_bits() == 40
        assert torch.equal(oz.dsymm_oz(S, B), want)
        assert not torch.equal(oz.dsymm_oz(S, B, mantissa_bits=0), want)
    finally:
        oz.set_mantissa_bits(0)


def test_stream():
    S, B = sym(1500, 1), rand(1500, 400, 2)
    want = oz.dsymm_oz(S, B)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.default_stream())
        assert torch.equal(oz.dsymm_oz(S, B), want)


def test_cache_kept_when_workspace_is_reused(monkeypatch):
    """PyTorch's cache is left alone when the library's own cached workspace is enough."""
    A = torch.randn(1500, 1500, dtype=torch.float64, device="cuda")
    oz.dsyr2k_oz(A, A, min_size=0)
    tmp = torch.randn(1000, 1000, dtype=torch.float64, device="cuda")
    del tmp  # something for empty_cache to free
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: ((3 << 30) // 2, 16 << 30))
    oz.dsyr2k_oz(A, A, min_size=0)
    assert not calls
    oz.release_cache()
    oz.dsyr2k_oz(A, A, min_size=0)
    assert calls


def test_makes_room_in_torch_cache():
    """Memory that PyTorch only has cached must not starve the workspace."""
    oz.release_cache()
    torch.cuda.empty_cache()
    S = sym(1500, 1, shift=1500)
    x = torch.empty(max(torch.cuda.mem_get_info()[0] - (600 << 20), 0), dtype=torch.uint8, device="cuda")
    F = S.clone()
    with pytest.raises(RuntimeError, match="not enough free GPU memory"):
        oz.dpotrf_oz(F, min_size=0)
    assert torch.equal(F, S)
    del x  # still reserved by PyTorch
    oz.dpotrf_oz(F, min_size=0)
    L = torch.tril(F)
    close(L @ L.T, S)
