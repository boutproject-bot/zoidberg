"""Stability check of the perpendicular operator.

``stability_check="full"`` (default) uses the dense eigenvalues for up to
dense_limit rows and never calls ARPACK there. ``stability_check="fast"``
screens with ARPACK first; it must give the same stable/unstable decision as
the dense eigenvalues, also when the rightmost eigenvalue is just above or
just below the tolerance, or far off the real axis, and the values it
decides must be accurate (a loose ARPACK tolerance, a single run or runs
that disagree must not be accepted). It is a heuristic: the documented
failure class (an unstable eigenvalue right of eigenvalues with large
imaginary parts near the imaginary axis) is kept as an expected failure."""

import warnings
from typing import ClassVar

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
    # "fast" with krylov_min=0: the base operator would otherwise also be
    # screened (it has > 512 rows), but make sure every case may take the
    # ARPACK path
    return us._max_real_eigenvalue(
        L, threshold=TOL, stability_check="fast", krylov_min=0
    )


def _full(L):
    return us._max_real_eigenvalue(L, threshold=TOL)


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


# The documented failure class of "fast": both ARPACK runs converge to the
# stable pairs and miss the unstable eigenvalue just right of them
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
    monkeypatch.setattr(us, "_krylov_max_re", fail)


def test_full_never_calls_arpack(real_operator, no_arpack):
    # n <= dense_limit: the dense value, without ARPACK, as before the
    # "fast" option existed
    mats = dict(_cases(real_operator))
    mats.update({name: _crowded(*a) for name, a in CROWDED_MISSED.items()})
    for name, L in mats.items():
        assert _full(L) == _dense(L), name
        assert us._max_real_eigenvalue(L) == _dense(L), name
    # also through _plane_dagp (default) on a plane with > 512 evolving rows
    pol = us.UnstructuredPoloidalGrid.slab(
        24, 24, 1.0, 1.0, R0=0.0, jitter=0.2, jitter_dirs="rz", seed=3
    )
    assert pol.n_nodes > 512
    b = us._plane_dagp(pol, order=4)
    assert b["beta"] == 1.0 and np.isfinite(b["max_re"])


def test_full_and_fast_grid_data_identical(monkeypatch):
    # Grid of test_dirichlet_walls_layout_and_order (992 evolving nodes):
    # "fast" decides it with ARPACK, and every written array is bitwise the
    # same as with "full"
    from zoidberg import field as zbfield

    pol = us.UnstructuredPoloidalGrid.slab(
        33,
        32,
        1.0,
        1.0,
        R0=0.0,
        jitter=0.2,
        jitter_dirs="rz",
        periodic_R=False,
        periodic_Z=True,
        seed=39,
        r_on_walls=True,
    )
    grid = us.UnstructuredGrid(pol, np.array([0.0]), 1.0, dirichlet_walls=True)
    field = zbfield.Slab(Bz=0.0, Bzprime=0.0)
    screened = []
    orig = us._krylov_max_re

    def spy(*args, **kwargs):
        screened.append(orig(*args, **kwargs))
        return screened[-1]

    monkeypatch.setattr(us, "_krylov_max_re", spy)
    full, _ = us.build_grid_data(grid, field, k2=False)
    assert screened == []
    fast, _ = us.build_grid_data(grid, field, k2=False, stability_check="fast")
    assert len(screened) == 1 and screened[0] is not None
    assert abs(screened[0] - TOL) >= 1e-6  # decided by ARPACK
    assert full.keys() == fast.keys()
    for name in full:
        a, b = np.asarray(full[name]), np.asarray(fast[name])
        assert a.dtype == b.dtype and a.shape == b.shape, name
        assert a.tobytes() == b.tobytes(), name


@pytest.mark.parametrize("name", sorted(CROWDED_MISSED))
def test_full_detects_documented_class(name):
    # The documented example of _max_real_eigenvalue: "full" (the dense
    # eigenvalues) detects the unstable eigenvalue
    L = _crowded(*CROWDED_MISSED[name])
    assert _dense(L) > 1e-6
    assert _full(L) == _dense(L)


@pytest.mark.xfail(
    strict=False,
    reason='documented miss of stability_check="fast" (_max_real_eigenvalue): '
    "both ARPACK runs converge to the stable pairs. Depends on ARPACK/BLAS; "
    "if it passes, the method has improved (update the documentation)",
)
@pytest.mark.parametrize("name", sorted(CROWDED_MISSED))
def test_fast_documented_miss(name):
    L = _crowded(*CROWDED_MISSED[name])
    fast = us._max_real_eigenvalue(L, threshold=TOL, stability_check="fast")
    assert fast > TOL


# Few crowded pairs: ARPACK with its default (machine precision) tolerance
# finds the unstable eigenvalue; with tol=1e-3 both runs stop at the stable
# pairs and agree, i.e. a loose tolerance gives a wrong decision
CROWDED_FOUND = {
    "three_pairs": (600, 3, 1e-5, 1e-5),
    "four_pairs": (600, 4, 1e-4, 1e-4),
}


@pytest.mark.parametrize("name", sorted(CROWDED_FOUND))
def test_fast_needs_tight_tolerance(name):
    L = _crowded(*CROWDED_FOUND[name])
    ref = _dense(L)
    assert ref > 1e-6
    fast = us._max_real_eigenvalue(L, threshold=TOL, stability_check="fast")
    assert abs(fast - ref) <= 1e-9, (fast, ref)


def _defective(L0, d, c):
    """Real operator with a 3x3 Jordan block (eigenvalue -d, superdiagonal
    c, times the norm of L0) appended: a sensitive rightmost eigenvalue"""
    s0 = _scale(L0)
    J = np.array([[-d, c, 0.0], [0.0, -d, c], [0.0, 0.0, -d]]) * s0
    return _append_block(L0, J)


@pytest.mark.parametrize("d, c", [(1e-5, 1e-2), (1e-4, 0.3)])
def test_fast_disagreeing_runs_take_dense_value(real_operator, d, c):
    # The two ARPACK runs give values that differ by more than the
    # agreement tolerance (1e-3 * krylov_margin): neither is accepted (with
    # tol=1e-3 one of them is even unstable), the dense value decides
    L = _defective(real_operator, d, c)
    ref = _dense(L)
    assert ref < -1e-6
    fast = _new(L)
    assert abs(fast - ref) <= 1e-9, (fast, ref)


def test_fast_margin_resolved(real_operator, monkeypatch):
    # A rightmost eigenvalue 1e-7 times the norm from the tolerance (inside
    # krylov_margin = 1e-6, but far outside the ARPACK accuracy) is decided
    # by the dense eigenvalues
    calls = []
    orig = np.linalg.eigvals

    def spy(A):
        calls.append(A.shape)
        return orig(A)

    for side in (1.0, -1.0):
        block = lambda a: np.array([[a]])
        s = _scale(_append_block(real_operator, block(0.0)))
        L = _append_block(real_operator, block((TOL + side * 1e-7) * s))
        ref = _dense(L)
        assert 0.5e-7 < abs(ref - TOL) < 1e-6
        calls.clear()
        monkeypatch.setattr(np.linalg, "eigvals", spy)
        fast = _new(L)
        monkeypatch.setattr(np.linalg, "eigvals", orig)
        assert calls == [L.shape], side
        assert fast == ref, side


def test_fast_falls_back_within_iteration_cap(monkeypatch):
    # The review counterexample (n/2 - 1 crowded pairs): ARPACK does not
    # converge within KRYLOV_MAXITER restarts, so the dense eigenvalues
    # decide (and find the unstable pair); every ARPACK run is capped
    import scipy.sparse.linalg

    n = 600
    m = n // 2 - 1
    k = np.arange(1, m + 1)
    lams = list(-1e-5 - 1e-4 * (k / m) ** 2 + 0.5j * k / m) + [1e-4 + 0.2j]
    L = _block_diagonal(lams)
    calls = []
    orig = scipy.sparse.linalg.eigs

    def spy(*args, **kwargs):
        calls.append(kwargs["maxiter"])
        return orig(*args, **kwargs)

    monkeypatch.setattr(scipy.sparse.linalg, "eigs", spy)
    fast = us._max_real_eigenvalue(L, threshold=TOL, stability_check="fast")
    assert calls and all(it == us.KRYLOV_MAXITER for it in calls)
    assert us.KRYLOV_MAXITER <= 500
    assert fast == _dense(L) > 1e-6


def test_fast_near_tolerance_takes_dense_value(real_operator):
    # Within krylov_margin of the tolerance the dense eigenvalues decide:
    # the value is exactly the dense one
    near = 0
    for name, L in _cases(real_operator).items():
        if abs(_dense(L) - TOL) < 1e-6:
            near += 1
            assert _new(L) == _dense(L), name
    assert near == 6


def test_fast_decided_values_accurate(real_operator):
    # Values that ARPACK decides agree with the dense ones to 1e-10
    for name in ("base", "pair_unstable"):
        L = _cases(real_operator)[name]
        ref = _dense(L)
        assert abs(_new(L) - ref) <= 1e-10 * abs(ref), name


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


def test_dagp_unstructured_default_is_full(monkeypatch):
    # Called without stability_check, dagp_unstructured (and _plane_dagp)
    # use "full": no ARPACK screening of a plane with > 512 evolving rows
    import inspect

    for func in (us.dagp_unstructured, us._plane_dagp, us.build_grid_data):
        default = inspect.signature(func).parameters["stability_check"].default
        assert default == "full", func.__name__

    def fail(*args, **kwargs):
        raise AssertionError("ARPACK screening used")

    monkeypatch.setattr(us, "_krylov_max_re", fail)
    pol = _wall_slab(39)
    grid = us.UnstructuredGrid(pol, np.array([0.0]), 1.0, dirichlet_walls=True)
    assert grid.interior.sum() > 512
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


def test_fast_in_worker_processes(monkeypatch, tmp_path):
    # stability_check="fast" reaches _plane_dagp in the worker processes
    # (plane_kwargs): every plane is screened with ARPACK in a worker (the
    # spy, inherited through fork, records the process id in a file), and
    # the grid data are bitwise those of one process
    import os

    from zoidberg import field as zbfield

    log = tmp_path / "screened.txt"
    orig = us._krylov_max_re

    def spy(*args, **kwargs):
        val = orig(*args, **kwargs)
        with open(log, "a") as f:
            f.write(f"{os.getpid()} {None if val is None else float(val)!r}\n")
        return val

    monkeypatch.setattr(us, "_krylov_max_re", spy)
    # two planes that are computed separately (the wall nodes must agree)
    pols = _two_wall_slabs(39)
    grid = us.UnstructuredGrid(pols, np.array([0.0, 0.5]), 1.0, dirichlet_walls=True)
    field = zbfield.Slab(Bz=0.0, Bzprime=0.0)
    two, stats2 = us.build_grid_data(
        grid, field, k2=False, stability_check="fast", processes=2
    )
    lines = log.read_text().split()
    pids, vals = lines[::2], lines[1::2]
    assert len(pids) == 2 and str(os.getpid()) not in pids
    assert all(v != "None" and abs(float(v) - TOL) >= 1e-6 for v in vals)
    log.unlink()
    one, stats1 = us.build_grid_data(grid, field, k2=False, stability_check="fast")
    assert log.read_text().split()[::2] == [str(os.getpid())] * 2
    assert stats1["dagp"] == stats2["dagp"]
    assert one.keys() == two.keys()
    for name in one:
        a, b = np.asarray(one[name]), np.asarray(two[name])
        assert a.dtype == b.dtype and a.shape == b.shape, name
        assert a.tobytes() == b.tobytes(), name


@pytest.mark.parametrize("bad", ["Full", "exact", "", None, 1])
def test_invalid_stability_check(real_operator, bad):
    with pytest.raises(ValueError, match="stability_check"):
        us._max_real_eigenvalue(real_operator, stability_check=bad)
    pol = us.UnstructuredPoloidalGrid.slab(6, 6, 1.0, 1.0, R0=0.0)
    with pytest.raises(ValueError, match="stability_check"):
        us._plane_dagp(pol, stability_check=bad)
    grid = us.UnstructuredGrid(pol, np.array([0.0]), 1.0, dirichlet_walls=False)
    cn = np.arange(pol.n_nodes).reshape(-1, 1, 1)
    with pytest.raises(ValueError, match="stability_check"):
        us.dagp_unstructured(grid, cn, pol.n_nodes, stability_check=bad)
    from zoidberg import field as zbfield

    with pytest.raises(ValueError, match="stability_check"):
        us.build_grid_data(grid, zbfield.Slab(), stability_check=bad)


# ----------------------------------------------------------------------
# More than dense_limit rows: ARPACK only (P-323). dense_limit=0 sends the
# test matrices down that path.


def _large(L, stability_check="full", **kwargs):
    return us._max_real_eigenvalue(
        L, dense_limit=0, threshold=TOL, stability_check=stability_check, **kwargs
    )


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


@pytest.mark.parametrize("check", ["full", "fast"])
def test_large_converged_value_is_arpacks(real_operator, eigs_spy, check):
    # One fully converged run from a fixed start vector: the value is
    # ARPACK's (and the dense one to ARPACK accuracy), with the capped
    # number of restarts
    from scipy.sparse.linalg import eigs

    L = real_operator
    got = _large(L, check)
    assert len(eigs_spy.calls) == 1
    c = eigs_spy.calls[0]
    assert c["maxiter"] == us._arpack_maxiter(L.shape[0]) and c["ncv"] is None
    ref = eigs(L, k=6, which="LR", v0=c["v0"], return_eigenvectors=False)
    assert got == ref.real.max() / _scale(L)
    assert abs(got - _dense(L)) <= 1e-9
    # fixed start vector: the same value again
    assert _large(L, check) == got


@pytest.mark.parametrize("check", ["full", "fast"])
def test_large_partial_values_never_used(real_operator, eigs_spy, check):
    # ARPACK stops with plausible-looking, partly converged (stable) values
    # twice: they are never used. The failed run is retried once (other
    # start vector, more Lanczos vectors), then NaN with a warning
    s = _scale(real_operator)
    partial = _partial([-2e-3 * s, -3e-3 * s, -4e-3 * s])
    eigs_spy.replies = [partial, partial]
    with pytest.warns(UserWarning, match="not verified"):
        got = _large(real_operator, check)
    assert np.isnan(got)
    assert len(eigs_spy.calls) == 2
    assert eigs_spy.calls[1]["ncv"] == us.ARPACK_RETRY_NCV > 20
    assert not np.array_equal(eigs_spy.calls[0]["v0"], eigs_spy.calls[1]["v0"])


def test_large_partial_run_retried(real_operator, eigs_spy, recwarn):
    # A run that does not converge is replaced by the retry; its partial
    # value (here larger than the true one) has no influence
    s = _scale(real_operator)
    eigs_spy.replies = [_partial([1e-3 * s]), None]
    got = _large(real_operator)
    assert not [w for w in recwarn if "not verified" in str(w.message)]
    assert len(eigs_spy.calls) == 2
    assert eigs_spy.calls[1]["ncv"] == us.ARPACK_RETRY_NCV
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
    cap = us._arpack_maxiter(n)
    assert cap == 500
    for c in eigs_spy.calls:
        assert 0 <= cap * 14 - c["maxiter"] * ((c["ncv"] or 20) - 6) < 40
    # one restart per 10 rows above 5000 rows
    assert us._arpack_maxiter(18708) == 1870


def test_large_not_verified_stops_beta(monkeypatch):
    # NaN from the check keeps beta (no doubling) and warns once per
    # plane; the "still has growing modes" warning is not given
    pol = _wall_slab(3)
    grid = us.UnstructuredGrid(pol, np.array([0.0]), 1.0, dirichlet_walls=True)
    monkeypatch.setattr(us, "_max_real_eigenvalue", lambda *a, **k: np.nan)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        b = us._plane_dagp(pol, order=4, evolving=grid.interior)
    assert b["beta"] == 1.0 and np.isnan(b["max_re"])
    assert not [w for w in rec if "growing modes" in str(w.message)]


@pytest.mark.parametrize("processes", [1, 2])
def test_unverified_planes_reported_in_stats(monkeypatch, processes):
    # Every ARPACK run fails (dense_limit forced to 0): the returned stats
    # say so (also through worker processes), max_re is NaN, not -inf, and
    # the calling process warns once; the per-plane warnings name the plane
    import scipy.sparse.linalg
    from scipy.sparse.linalg import ArpackNoConvergence

    def fail(*args, **kwargs):
        raise ArpackNoConvergence("forced", np.array([]), np.zeros((0, 0)))

    monkeypatch.setattr(scipy.sparse.linalg, "eigs", fail)
    orig = us._max_real_eigenvalue
    monkeypatch.setattr(
        us, "_max_real_eigenvalue", lambda L, **kw: orig(L, dense_limit=0, **kw)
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
    assert stats["not_verified"] == 2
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
