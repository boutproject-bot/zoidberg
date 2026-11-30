"""The ARPACK screening of the perpendicular-operator stability check must
give the same stable/unstable decision as the dense eigenvalues, also when
the rightmost eigenvalue is just above or just below the tolerance, or far
off the real axis."""

import numpy as np
import pytest
import scipy.sparse as sp

import zoidberg.unstructured as us

TOL = 1e-10  # default stability_tol of _plane_dagp


@pytest.fixture(scope="module")
def real_operator():
    """Evolving block of a real, stable perpendicular operator (Dirichlet
    walls, jittered slab, 4th order, the default beta): > krylov_min rows"""
    pol = us.UnstructuredPoloidalGrid.slab(
        26,
        26,
        1.0,
        1.0,
        R0=0.0,
        jitter=0.2,
        jitter_dirs="rz",
        periodic_R=False,
        periodic_Z=True,
        seed=23,
        r_on_walls=True,
    )
    grid = us.UnstructuredGrid(pol, np.array([0.0]), 1.0, dirichlet_walls=True)
    seen = []
    orig = us._max_real_eigenvalue

    def capture(L, *args, **kwargs):
        seen.append(L.tocsr())
        return orig(L, *args, **kwargs)

    us._max_real_eigenvalue = capture
    try:
        b = us._plane_dagp(pol, order=4, evolving=grid.interior)
    finally:
        us._max_real_eigenvalue = orig
    assert b["beta"] == 1.0 and len(seen) == 1
    L0 = seen[0]
    assert L0.shape[0] > 512
    return L0


def _scale(L):
    return abs(L).sum(axis=1).max()


def _append_block(L0, B):
    """S [[L0, C], [0, B]] S^-1: the eigenvalues of L0 and B. C couples the
    block weakly into a few rows of L0; the similarity S = I + 0.2 P (P a
    random permutation, condition <= 1.5) mixes it into all rows"""
    n, m = L0.shape[0], B.shape[0]
    C = sp.lil_matrix((n, m))
    s0 = _scale(L0)
    for k in range(m):
        C[(37 * k + 11) % n, k] = 1e-3 * s0
    M = sp.bmat([[L0, C], [None, sp.csr_matrix(B)]]).toarray()
    P = np.eye(n + m)[np.random.default_rng(7).permutation(n + m)]
    S = np.eye(n + m) + 0.2 * P
    return sp.csr_matrix(S @ M @ np.linalg.inv(S))


def _cases(L0):
    """(name, matrix): rightmost eigenvalue relative to the norm close to the
    tolerance on both sides, far from the real axis, or not at all"""
    s0 = _scale(L0)
    cases = {"base": L0}

    def add(name, block):
        # the norm hardly depends on the O(tol) entries: take it at a = 0
        s = _scale(_append_block(L0, block(0.0)))
        for side, f in (("above", 1.01), ("below", 0.99)):
            cases[f"{name}_{side}"] = _append_block(L0, block(f * TOL * s))

    # real eigenvalue just above / below the tolerance
    add("real", lambda a: np.array([[a]]))
    # complex pair a +- 0.5i * norm (far from the real axis)
    b = 0.5 * s0
    add("pair", lambda a: np.array([[a, b], [-b, a]]))
    # non-normal 2x2 block (eigenvector condition ~10)
    add("nonnormal", lambda a: np.array([[a, 0.3 * s0], [0.0, a - 0.03 * s0]]))
    # clearly unstable mode far from the real axis
    a = 1e-3 * s0
    cases["pair_unstable"] = _append_block(L0, np.array([[a, b], [-b, a]]))
    return cases


def _dense(L):
    return np.linalg.eigvals(L.toarray()).real.max() / _scale(L)


def _new(L):
    # krylov_min=0: the base operator would otherwise also be screened (it has
    # > 512 rows), but make sure every case may take the ARPACK path
    return us._max_real_eigenvalue(L, threshold=TOL, krylov_min=0)


def _mismatches(method, L0):
    out = []
    for name, L in _cases(L0).items():
        ref = _dense(L) <= TOL
        if (method(L) <= TOL) != ref:
            out.append(name)
    return out


def test_cases_are_discriminating(real_operator):
    # The dense decisions are those the construction intends
    dec = {name: _dense(L) <= TOL for name, L in _cases(real_operator).items()}
    for name, stable in dec.items():
        assert stable == (name == "base" or name.endswith("_below")), name


def test_screened_check_same_decision_as_dense(real_operator):
    assert _mismatches(_new, real_operator) == []


def test_screened_check_skips_dense_on_real_operator(real_operator, monkeypatch):
    # The real operator is decided by ARPACK alone, with the dense value
    ref = _dense(real_operator)
    assert ref < -1e-6  # well inside the stable side

    def no_dense(*args, **kwargs):
        raise AssertionError("dense eigenvalues used")

    monkeypatch.setattr(np.linalg, "eigvals", no_dense)
    assert abs(_new(real_operator) - ref) <= 1e-10 * abs(ref)


def test_weakened_checks_fail(real_operator):
    # Negative controls: methods that look plausible but are not good
    # enough must give a different decision on at least one case
    from scipy.sparse.linalg import eigs

    def shift_invert(L):
        # eigenvalues closest to 0 only: misses the pair far off the axis
        ev = eigs(L.tocsc(), k=6, sigma=0.0, which="LM", return_eigenvectors=False)
        return ev.real.max() / _scale(L)

    def single_precision(L):
        # dense, but too inaccurate to resolve the tolerance
        A = L.toarray().astype(np.float32)
        return float(np.linalg.eigvals(A).real.max()) / _scale(L)

    def no_fallback(L):
        # ARPACK screening value used even when it is not decisive, from a
        # run that may stop early (partly converged values accepted)
        from scipy.sparse.linalg import ArpackNoConvergence

        try:
            ev = eigs(
                L, k=1, which="LR", return_eigenvectors=False, maxiter=2, tol=1e-2
            )
        except ArpackNoConvergence as err:
            ev = err.eigenvalues
        return ev.real.max() / _scale(L) if ev.size else -np.inf

    for weak in (shift_invert, single_precision, no_fallback):
        assert _mismatches(weak, real_operator), weak.__name__
