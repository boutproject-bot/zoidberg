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
        block = lambda a: np.array([[a]])  # noqa: E731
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
    # two distinct plane objects (identical meshes: the wall nodes must agree)
    pols = [_wall_slab(39), _wall_slab(39)]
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
