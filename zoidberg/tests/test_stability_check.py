"""Stability check of the perpendicular operator.

The check uses the dense eigenvalues for up to dense_limit rows and never
calls ARPACK there; above, one fully converged ARPACK run decides (retried
once), and partly converged values are never used."""

import warnings
from typing import ClassVar

import numpy as np
import pytest
import scipy.sparse as sp

import zoidberg.unstructured as us
import zoidberg.unstructured_perp as us_perp
from zoidberg.tests._test_unstructured_helpers import needs_fork

TOL = 1e-10  # default stability_tol of _plane_dagp


@pytest.fixture(scope="module")
def real_operator():
    """Evolving block of a real, stable perpendicular operator (Dirichlet
    walls, jittered slab, 4th order, the default beta): > 512 rows"""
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
    orig = us_perp._max_real_eigenvalue

    def capture(L, *args, **kwargs):
        seen.append(L.tocsr())
        return orig(L, *args, **kwargs)

    us_perp._max_real_eigenvalue = capture
    try:
        b = us_perp._plane_dagp(pol, order=4, evolving=grid.evolving)
    finally:
        us_perp._max_real_eigenvalue = orig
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


def _full(L):
    return us_perp._max_real_eigenvalue(L)


def test_cases_are_discriminating(real_operator):
    # The dense decisions are those the construction intends
    dec = {name: _dense(L) <= TOL for name, L in _cases(real_operator).items()}
    for name, stable in dec.items():
        assert stable == (name == "base" or name.endswith("_below")), name


def _block_diagonal(lams, seed=5):
    """Normal matrix with the eigenvalues ``lams`` (2x2 rotation blocks for
    complex ones, i.e. the pair l, conj(l)), randomly permuted"""
    blocks = [
        sp.csr_matrix([[lam.real, lam.imag], [-lam.imag, lam.real]])
        if lam.imag
        else sp.csr_matrix([[lam.real]])
        for lam in lams
    ]
    A = sp.block_diag(blocks, format="csr")
    p = np.random.default_rng(seed).permutation(A.shape[0])
    return A[p][:, p]


def _crowded(n, pairs, shift, unstable, width=0.5):
    """``pairs`` complex pairs -shift - 1e-4 (k/pairs)^2 +- i width k/pairs
    close to the imaginary axis, one unstable eigenvalue (a pair if
    complex), the other rows real in [-1, -0.1] (norm 1)"""
    k = np.arange(1, pairs + 1)
    lams = list(-shift - 1e-4 * (k / pairs) ** 2 + 1j * width * k / pairs)
    lams.append(complex(unstable))
    rest = n - 2 * pairs - (2 if complex(unstable).imag else 1)
    lams += list(-np.linspace(0.1, 1.0, rest))
    return _block_diagonal(lams)


# An unstable eigenvalue just right of stable pairs with large imaginary
# parts: ARPACK runs can converge to the stable pairs and miss it
CROWDED_MISSED = {
    "pair": (600, 8, 1e-5, 1e-5 + 0.2j),
    "real": (600, 8, 1e-3, 1e-3),
}


@pytest.fixture
def no_arpack(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("ARPACK called")

    import scipy.sparse.linalg

    monkeypatch.setattr(scipy.sparse.linalg, "eigs", fail)


def test_full_never_calls_arpack(real_operator, no_arpack):
    # n <= dense_limit: the dense value, without ARPACK
    mats = dict(_cases(real_operator))
    mats.update({name: _crowded(*a) for name, a in CROWDED_MISSED.items()})
    for name, L in mats.items():
        assert _full(L) == _dense(L), name
        assert us_perp._max_real_eigenvalue(L) == _dense(L), name
    # also through _plane_dagp on a plane with > 512 evolving rows
    pol = us.UnstructuredPoloidalGrid.slab(
        24, 24, 1.0, 1.0, R0=0.0, jitter=0.2, jitter_dirs="rz", seed=3
    )
    assert pol.n_nodes > 512
    b = us_perp._plane_dagp(pol, order=4)
    assert b["beta"] == 1.0 and np.isfinite(b["max_re"])


@pytest.mark.parametrize("name", sorted(CROWDED_MISSED))
def test_full_detects_documented_class(name):
    # The dense eigenvalues detect the unstable eigenvalue
    L = _crowded(*CROWDED_MISSED[name])
    assert _dense(L) > 1e-6
    assert _full(L) == _dense(L)


def _wall_slab(seed, nx=33):
    """Plane of test_dirichlet_walls_layout_and_order: 992 evolving nodes"""
    return us.UnstructuredPoloidalGrid.slab(
        nx,
        32,
        1.0,
        1.0,
        R0=0.0,
        jitter=0.2,
        jitter_dirs="rz",
        periodic_R=False,
        periodic_Z=True,
        seed=seed,
        r_on_walls=True,
    )


def test_dagp_unstructured_never_calls_arpack_on_small_planes(no_arpack):
    # dagp_unstructured (and _plane_dagp) check a plane with > 512 and
    # <= dense_limit evolving rows with the dense eigenvalues only
    pol = _wall_slab(39)
    grid = us.UnstructuredGrid(pol, np.array([0.0]), 1.0, dirichlet_walls=True)
    assert grid.evolving.sum() > 512
    cn = np.full(grid.shape, -1)
    cn[1:-1, 0, 0] = np.arange(pol.n_nodes)
    _, stats = us.dagp_unstructured(grid, cn, pol.n_nodes, order=4)
    assert stats["beta"] == 1.0


def _two_wall_slabs(seed):
    """Two planes with the same wall nodes that differ in one bit of one
    coordinate: planes with identical data are computed only once"""
    pols = [_wall_slab(seed), _wall_slab(seed)]
    k = pols[1].n_nodes // 2
    pols[1].Z[k] = np.nextafter(pols[1].Z[k], np.inf)
    pols[1]._invalidate()
    return pols


# ----------------------------------------------------------------------
# More than dense_limit rows: ARPACK only. dense_limit=0 sends the
# test matrices down that path.


def _large(L, **kwargs):
    return us_perp._max_real_eigenvalue(L, dense_limit=0, **kwargs)


@pytest.fixture
def eigs_spy(monkeypatch):
    """Records the keyword arguments of every ARPACK call; ``spy.replies``
    (if set) replaces the calls in turn: an exception is raised, an array
    returned, None calls ARPACK"""
    import scipy.sparse.linalg

    orig = scipy.sparse.linalg.eigs

    class Spy:
        calls: ClassVar[list] = []
        replies = None

        def __call__(self, *args, **kwargs):
            self.calls.append(kwargs)
            if self.replies is not None:
                r = self.replies[len(self.calls) - 1]
                if isinstance(r, Exception):
                    raise r
                if r is not None:
                    return r
            return orig(*args, **kwargs)

    spy = Spy()
    spy.calls = []
    monkeypatch.setattr(scipy.sparse.linalg, "eigs", spy)
    return spy


def _partial(values):
    from scipy.sparse.linalg import ArpackNoConvergence

    values = np.asarray(values, dtype=complex)
    return ArpackNoConvergence("partly converged", values, np.zeros((1, values.size)))


def test_large_converged_value_is_arpacks(real_operator, eigs_spy):
    # One fully converged run from a fixed start vector: the value is
    # ARPACK's (and the dense one to ARPACK accuracy), with the capped
    # number of restarts
    from scipy.sparse.linalg import eigs

    L = real_operator
    got = _large(L)
    assert len(eigs_spy.calls) == 1
    c = eigs_spy.calls[0]
    assert c["maxiter"] == us_perp._arpack_maxiter(L.shape[0]) and c["ncv"] is None
    ref = eigs(L, k=6, which="LR", v0=c["v0"], return_eigenvectors=False)
    assert got == ref.real.max() / _scale(L)
    assert abs(got - _dense(L)) <= 1e-9
    # fixed start vector: the same value again
    assert _large(L) == got


def test_large_partial_values_never_used(real_operator, eigs_spy):
    # ARPACK stops with plausible-looking, partly converged (stable) values
    # twice: they are never used. The failed run is retried once (other
    # start vector, more Lanczos vectors), then NaN with a warning
    s = _scale(real_operator)
    partial = _partial([-2e-3 * s, -3e-3 * s, -4e-3 * s])
    eigs_spy.replies = [partial, partial]
    with pytest.warns(UserWarning, match="not verified"):
        got = _large(real_operator)
    assert np.isnan(got)
    assert len(eigs_spy.calls) == 2
    assert eigs_spy.calls[1]["ncv"] == us_perp.ARPACK_RETRY_NCV > 20
    assert not np.array_equal(eigs_spy.calls[0]["v0"], eigs_spy.calls[1]["v0"])


def test_large_partial_run_retried(real_operator, eigs_spy, recwarn):
    # A run that does not converge is replaced by the retry; its partial
    # value (here larger than the true one) has no influence
    s = _scale(real_operator)
    eigs_spy.replies = [_partial([1e-3 * s]), None]
    got = _large(real_operator)
    assert not [w for w in recwarn if "not verified" in str(w.message)]
    assert len(eigs_spy.calls) == 2
    assert eigs_spy.calls[1]["ncv"] == us_perp.ARPACK_RETRY_NCV
    assert abs(got - _dense(real_operator)) <= 1e-9


def test_large_too_few_values_not_used(real_operator, eigs_spy):
    # fewer than 6 or non-finite values count as not converged
    s = _scale(real_operator)
    few = np.array([-1e-3 * s] * 5, dtype=complex)
    bad = np.array([-1e-3 * s] * 5 + [np.nan], dtype=complex)
    eigs_spy.replies = [few, bad]
    with pytest.warns(UserWarning, match="not verified"):
        assert np.isnan(_large(real_operator))
    eigs_spy.calls.clear()
    eigs_spy.replies = [bad, None]
    assert abs(_large(real_operator) - _dense(real_operator)) <= 1e-9


def test_large_not_converging_is_bounded(eigs_spy):
    # The crowded counterexample (n/2 - 1 pairs near the imaginary axis):
    # ARPACK does not converge within the restart cap. Two capped runs with
    # about the same number of products, then "not verified" (NaN): never a
    # stable value
    n = 600
    m = n // 2 - 1
    k = np.arange(1, m + 1)
    lams = list(-1e-5 - 1e-4 * (k / m) ** 2 + 0.5j * k / m) + [1e-4 + 0.2j]
    L = _block_diagonal(lams)
    with pytest.warns(UserWarning, match="not verified"):
        assert np.isnan(_large(L))
    assert len(eigs_spy.calls) == 2
    cap = us_perp._arpack_maxiter(n)
    assert cap == 500
    for c in eigs_spy.calls:
        assert 0 <= cap * 14 - c["maxiter"] * ((c["ncv"] or 20) - 6) < 40
    # one restart per 10 rows above 5000 rows
    assert us_perp._arpack_maxiter(18708) == 1870


def test_large_not_verified_stops_beta(monkeypatch):
    # NaN from the check keeps beta (no doubling) and warns once per
    # plane; the "still has growing modes" warning is not given
    pol = _wall_slab(3)
    grid = us.UnstructuredGrid(pol, np.array([0.0]), 1.0, dirichlet_walls=True)
    monkeypatch.setattr(us_perp, "_max_real_eigenvalue", lambda *a, **k: np.nan)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        b = us_perp._plane_dagp(pol, order=4, evolving=grid.evolving)
    assert b["beta"] == 1.0 and np.isnan(b["max_re"])
    assert not [w for w in rec if "growing modes" in str(w.message)]


@pytest.mark.parametrize("processes", [1, pytest.param(2, marks=needs_fork)])
def test_unverified_planes_reported_in_stats(monkeypatch, processes):
    # Every ARPACK run fails (dense_limit forced to 0): the returned stats
    # say so (also through worker processes), max_re is NaN, not -inf, and
    # the calling process warns once; the per-plane warnings name the plane
    import scipy.sparse.linalg
    from scipy.sparse.linalg import ArpackNoConvergence

    def fail(*args, **kwargs):
        raise ArpackNoConvergence("forced", np.array([]), np.zeros((0, 0)))

    monkeypatch.setattr(scipy.sparse.linalg, "eigs", fail)
    orig = us_perp._max_real_eigenvalue
    monkeypatch.setattr(
        us_perp, "_max_real_eigenvalue", lambda L, **kw: orig(L, dense_limit=0, **kw)
    )
    pols = _two_wall_slabs(5)
    grid = us.UnstructuredGrid(pols, np.array([0.0, 0.5]), 1.0, dirichlet_walls=True)
    cn = np.full(grid.shape, -1)
    for y, pol in enumerate(pols):
        cn[1:-1, y, 0] = y * pol.n_nodes + np.arange(pol.n_nodes)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _, stats = us.dagp_unstructured(
            grid, cn, 2 * pols[0].n_nodes, order=4, processes=processes
        )
    assert stats["not_verified"] == 2 and stats["checked"] == 2
    assert np.isnan(stats["max_re"])
    msgs = [str(w.message) for w in rec]
    assert msgs.count("stability not verified on 2 planes") == 1
    if processes == 1:
        assert any("(plane 0)" in m for m in msgs)
        assert any("(plane 1)" in m for m in msgs)


def test_verified_planes_not_flagged():
    pol = _wall_slab(5)
    grid = us.UnstructuredGrid(pol, np.array([0.0]), 1.0, dirichlet_walls=True)
    cn = np.full(grid.shape, -1)
    cn[1:-1, 0, 0] = np.arange(pol.n_nodes)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, stats = us.dagp_unstructured(grid, cn, pol.n_nodes, order=4)
    assert stats["not_verified"] == 0 and np.isfinite(stats["max_re"])


def _two_plane_grid(nx=9):
    """Grid of two distinct planes (_two_wall_slabs) with Dirichlet walls,
    and its cell numbers"""
    pols = [_wall_slab(5, nx=nx), _wall_slab(5, nx=nx)]
    k = pols[1].n_nodes // 2
    pols[1].Z[k] = np.nextafter(pols[1].Z[k], np.inf)
    pols[1]._invalidate()
    grid = us.UnstructuredGrid(pols, np.array([0.0, 0.5]), 1.0, dirichlet_walls=True)
    cn = np.full(grid.shape, -1)
    for y, pol in enumerate(pols):
        cn[1:-1, y, 0] = y * pol.n_nodes + np.arange(pol.n_nodes)
    return grid, cn, 2 * pols[0].n_nodes


@pytest.mark.parametrize("processes", [1, pytest.param(2, marks=needs_fork)])
def test_unstable_planes_reported_in_stats(monkeypatch, processes):
    # A plane that still has growing modes with the largest beta is counted
    # in the stats and named in one warning of the calling process, also
    # when the planes are computed in worker processes; no other "growing
    # modes" warning is given (none per plane, so none twice in serial runs)
    monkeypatch.setattr(us_perp, "_max_real_eigenvalue", lambda L, **kw: 1e-3)
    grid, cn, total = _two_plane_grid()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _, stats = us.dagp_unstructured(grid, cn, total, order=4, processes=processes)
    assert stats["unstable"] == 2 and stats["unstable_planes"] == [0, 1]
    assert stats["checked"] == 2 and stats["not_verified"] == 0
    assert stats["max_re"] == 1e-3 and stats["beta"] == 8.0
    grown = [w for w in rec if "growing modes" in str(w.message)]
    assert len(grown) == 1, [str(w.message) for w in grown]
    msg = str(grown[0].message)
    assert "on 2 planes" in msg and "planes 0, 1" in msg, msg
    assert grown[0].filename == __file__  # given in the calling process


def test_stable_planes_not_flagged_unstable():
    grid, cn, total = _two_plane_grid()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, stats = us.dagp_unstructured(grid, cn, total, order=4)
    assert stats["unstable"] == 0 and stats["unstable_planes"] == []
    assert stats["checked"] == stats["planes_computed"] == 2
    assert stats["max_re"] <= TOL


def test_no_check_is_not_reported_as_stable(monkeypatch):
    # stabilisation=0: no stability check runs, so the stats do not say
    # "max_re = 0, verified": max_re is None and no plane counts as checked
    grid, cn, total = _two_plane_grid()
    calls = []
    monkeypatch.setattr(
        us_perp, "_max_real_eigenvalue", lambda *a, **k: calls.append(a) or 0.0
    )
    _, stats = us.dagp_unstructured(grid, cn, total, order=4, stabilisation=0)
    assert not calls
    assert stats["max_re"] is None
    assert stats["checked"] == 0 and stats["planes_computed"] == 2
    assert stats["not_verified"] == 0 and stats["unstable"] == 0
    assert stats["beta"] == 0.0
