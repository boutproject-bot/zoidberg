"""Tests of the perpendicular operator of unstructured grids (unstructured_perp)."""

import warnings

import numpy as np
import pytest

from .. import field as zbfield
from .. import unstructured as us
from .. import unstructured_perp as us_perp
from ._test_unstructured_helpers import (
    _csr_from,
    _curved_annulus,
    _layout_grid,
    _TiltedSlab,
    needs_fork,
    periodic_slab,
)


def test_dagp_laplacian_quadratic():
    # div(grad(R^2 + Z^2)) = 4, with a = 1, on a doubly periodic mesh using a
    # locally defined quadratic (minimum image from each node). Instead,
    # check a periodic function against its analytic Laplacian and require
    # second-order convergence.
    errs = []
    for n in (16, 32):
        pol = periodic_slab(n=n)
        grid = us.UnstructuredGrid(
            pol,
            np.array([0.0]),
            1.0,
            multiple_of=4,
            dirichlet_walls=False,
        )
        cell = np.arange(pol.n_nodes).reshape(1, -1, 1)
        cell_number = np.full(grid.shape, -1)
        cell_number[1:-1, 0, 0] = np.arange(pol.n_nodes)
        d, stats = us.dagp_unstructured(grid, cell_number, pol.n_nodes, strict=True)
        assert stats["fallback"] == 0
        from scipy.sparse import csr_matrix

        def mat(name, shape, d=d):
            return csr_matrix(
                (
                    d[f"dagp_us_{name}_weights"],
                    d[f"dagp_us_{name}_columns"],
                    d[f"dagp_us_{name}_rows"],
                ),
                shape=shape,
            )

        nfp = d["dagp_us_n_facepoints"]
        G = mat("gradp", (nfp, pol.n_nodes))
        Vv = mat("value", (nfp, pol.n_nodes))
        D = mat("div", (pol.n_nodes, nfp))
        R, Z = pol.R, pol.Z
        k = 2 * np.pi
        f = np.sin(k * R) * np.cos(k * Z)
        a = 1.0 + 0.3 * np.cos(k * R)
        res = D @ ((Vv @ a) * (G @ f))
        # div(a grad f) = a lap f + grad a . grad f
        lap = -2 * k**2 * f
        dadR = -0.3 * k * np.sin(k * R)
        dfdR = k * np.cos(k * R) * np.cos(k * Z)
        exact = a * lap + dadR * dfdR
        errs.append(np.sqrt(np.mean((res - exact) ** 2)))
        # Conservation: sum V * result = 0 on a closed domain
        V = pol.dual_volumes()
        assert abs(np.sum(V * res)) < 1e-10 * np.sum(V * np.abs(res))
        del cell
    order = np.log(errs[0] / errs[1]) / np.log(2)
    assert order > 1.8, (errs, order)


def test_dagp_stable():
    # The discrete perpendicular Laplacian must not have growing modes
    # (eigenvalues with positive real part), otherwise time stepping diverges
    from scipy.sparse import csr_matrix

    for n in (16, 24):
        pol = periodic_slab(n=n)
        grid = us.UnstructuredGrid(pol, np.array([0.0]), 1.0, dirichlet_walls=False)
        cell_number = np.full(grid.shape, -1)
        cell_number[1:-1, 0, 0] = np.arange(pol.n_nodes)
        d, _ = us.dagp_unstructured(grid, cell_number, pol.n_nodes)
        nfp = d["dagp_us_n_facepoints"]

        def mat(name, shape, d=d):
            return csr_matrix(
                (
                    d[f"dagp_us_{name}_weights"],
                    d[f"dagp_us_{name}_columns"],
                    d[f"dagp_us_{name}_rows"],
                ),
                shape=shape,
            )

        L = mat("div", (pol.n_nodes, nfp)) @ mat("gradp", (nfp, pol.n_nodes))
        ev = np.linalg.eigvals(L.toarray())
        assert ev.real.max() < 1e-8 * np.abs(ev.real).max()


def test_stability_check_without_converged_eigenvalues(monkeypatch):
    # ARPACK without any converged eigenvalue: warn, result not a number
    import scipy.sparse
    import scipy.sparse.linalg as sla

    def no_convergence(*args, **kwargs):
        raise sla.ArpackNoConvergence("none", np.array([]), np.array([]))

    monkeypatch.setattr(sla, "eigs", no_convergence)
    L = scipy.sparse.identity(8, format="csr")
    with pytest.warns(UserWarning, match="not verified"):
        assert np.isnan(us_perp._max_real_eigenvalue(L, dense_limit=0))


@pytest.mark.parametrize("perp_walls", [True, False])
def test_stability_check_uses_written_block(perp_walls):
    # With Dirichlet walls the operator that BOUT++ evolves is the block of
    # the written matrices between evolving cells (wall values are fixed,
    # wall rows are not written). The stability check must report the
    # rightmost eigenvalue of that block, relative to its infinity norm.
    # Reference: dense eigenvalues of the block assembled from the file arrays.
    # Only the dense path of _max_real_eigenvalue (<= 4096 rows) is tested;
    # the ARPACK path for larger planes is not (known limitation)
    from scipy.sparse import csr_matrix

    pol = us.UnstructuredPoloidalGrid.slab(
        17,
        16,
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
    field = zbfield.Slab(Bz=0.0, Bzprime=0.0)
    data, stats = us.build_grid_data(grid, field, perp_walls=perp_walls)
    nc, nfp = data["total_cells"], data["dagp_us_n_facepoints"]

    def mat(name, shape):
        return csr_matrix(
            (
                data[f"dagp_us_{name}_weights"],
                data[f"dagp_us_{name}_columns"],
                data[f"dagp_us_{name}_rows"],
            ),
            shape=shape,
        )

    ev = data["cell_number"][grid.node_x[grid.evolving], 0, 0]
    L = (mat("div", (nc, nfp)) @ mat("gradp", (nfp, nc)))[ev][:, ev].toarray()
    ref = np.linalg.eigvals(L).real.max() / np.abs(L).sum(axis=1).max()
    assert ref <= 1e-10  # no growing mode in what BOUT++ evolves
    assert abs(stats["dagp"]["max_re"] - ref) <= 1e-12, (stats["dagp"], ref)


def test_stability_check_without_evolving_nodes():
    # A plane without evolving nodes has nothing to check: warn, keep beta,
    # and give the same gradient weights as an unchanged beta
    pol = periodic_slab(n=12)
    ref = us_perp._plane_dagp(pol, order=4)
    assert ref["beta"] == 1.0
    with pytest.warns(UserWarning, match="evolving nodes; stability check skipped"):
        b = us_perp._plane_dagp(
            pol, order=4, evolving=np.zeros(pol.n_nodes, dtype=bool)
        )
    assert b["beta"] == 1.0 and b["max_re"] is None
    assert np.array_equal(b["w_grad"], ref["w_grad"])


def test_stability_check_without_kept_faces():
    # An isolated evolving node with insulating walls keeps no face: the
    # evolving block is zero, which is marginally stable (max_re = 0)
    from scipy.sparse import csr_matrix

    pol = periodic_slab(n=12)
    evolving = np.zeros(pol.n_nodes, dtype=bool)
    evolving[0] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert us_perp._max_real_eigenvalue(csr_matrix((3, 3))) == 0.0
        b = us_perp._plane_dagp(pol, order=4, evolving=evolving, perp_walls=False)
    assert b["beta"] == 1.0 and b["max_re"] == 0.0


def test_dagp_flows_and_conservation():
    # Flux conservation and the cell-averaged flux vector (exact for linear f)
    from scipy.sparse import csr_matrix

    pol = periodic_slab(n=12)
    grid = us.UnstructuredGrid(pol, np.array([0.0]), 1.0, dirichlet_walls=False)
    cell_number = np.full(grid.shape, -1)
    cell_number[1:-1, 0, 0] = np.arange(pol.n_nodes)
    d, _ = us.dagp_unstructured(grid, cell_number, pol.n_nodes)
    n, nfp = pol.n_nodes, d["dagp_us_n_facepoints"]

    def mat(name, shape):
        return csr_matrix(
            (
                d[f"dagp_us_{name}_weights"],
                d[f"dagp_us_{name}_columns"],
                d[f"dagp_us_{name}_rows"],
            ),
            shape=shape,
        )

    G, Vv, D = mat("gradp", (nfp, n)), mat("value", (nfp, n)), mat("div", (n, nfp))
    L, Rt = mat("left", (nfp, n)), mat("right", (nfp, n))
    FR, FZ = mat("flowR", (n, nfp)), mat("flowZ", (n, nfp))
    V = pol.dual_volumes()
    rng = np.random.default_rng(3)
    f, a = rng.normal(size=n), 1.0 + rng.uniform(size=n)
    flux = (Vv @ a) * (G @ f)
    # Conservation: every face-point flux leaves one cell and enters another
    assert abs(np.sum(V * (D @ flux))) < 1e-10 * np.sum(V * np.abs(D @ flux))
    # Left/right reconstructions are exact for constants and (locally) linear a
    assert np.allclose(L @ np.ones(n), 1) and np.allclose(Rt @ np.ones(n), 1)
    # Linear f with a = 1 (local, so use minimum-image offsets from node 0):
    # the flux vector -grad f = (-2, 3) is reproduced at every node
    off = pol.minimum_image(pol.points - pol.points[0])
    mask = np.all(np.abs(off) < 0.25, axis=1)  # away from the periodic seam
    flin = 2.0 * off[:, 0] - 3.0 * off[:, 1]
    flux = Vv @ np.ones(n) * (G @ flin)
    qR, qZ = FR @ flux, FZ @ flux
    inner = mask & np.all(np.abs(off) < 0.1, axis=1)
    assert np.allclose(qR[inner], -2.0, atol=1e-9)
    assert np.allclose(qZ[inner], 3.0, atol=1e-9)
    # Both reconstructions of a linear a at a face point are exact, so they
    # agree wherever their stencils avoid the periodic seam
    alin = 1.0 + 0.5 * off[:, 0] + 0.25 * off[:, 1]
    smooth = np.all(np.abs(off) < 0.45, axis=1)  # linear away from the seam
    outside = (~smooth).astype(float)
    rows = np.flatnonzero((abs(L) @ outside == 0) & (abs(Rt) @ outside == 0))
    assert len(rows) > 0
    assert np.allclose((L @ alin)[rows], (Rt @ alin)[rows], atol=1e-9)


def _plane_laplacian_error(pol):
    from scipy.sparse import csr_matrix

    blk = us_perp._plane_dagp(pol, order=4)
    n, nfp = pol.n_nodes, blk["n_fp"]
    rows = np.repeat(np.arange(nfp), blk["inds"].shape[1])
    G = csr_matrix((blk["w_grad"].ravel(), (rows, blk["inds"].ravel())), shape=(nfp, n))
    D = csr_matrix(
        (
            np.concatenate([1 / blk["vol"][blk["fi"]], -1 / blk["vol"][blk["fj"]]]),
            (np.concatenate([blk["fi"], blk["fj"]]), np.tile(np.arange(nfp), 2)),
        ),
        shape=(n, nfp),
    )
    R, Z = pol.dof[:, 0], pol.dof[:, 1]
    k = 2 * np.pi
    res = D @ (G @ (np.sin(k * R) * np.cos(k * Z)))
    ex = -2 * k * k * np.sin(k * R) * np.cos(k * Z)
    assert blk["max_re"] <= 1e-10
    return np.sqrt(np.mean((res - ex) ** 2))


def test_centroid_dofs_unrelaxed_order():
    # On an unrelaxed irregular mesh node unknowns give a first-order
    # truncation error; unknowns at the dual-cell centroids give second order
    def mesh(n, centroid):
        pol = us.UnstructuredPoloidalGrid.slab(
            n,
            n,
            1.0,
            1.0,
            jitter=0.2,
            jitter_dirs="rz",
            periodic_R=True,
            periodic_Z=True,
            seed=5 + n,
            relax=False,
        )
        return pol.use_centroid_dofs(centroid)

    ns = (24, 48)
    for centroid, lo, hi in ((True, 1.9, 3.0), (False, 0.5, 1.5)):
        errs = [_plane_laplacian_error(mesh(n, centroid)) for n in ns]
        order = np.log2(errs[0] / errs[1])
        assert lo < order < hi, (centroid, errs)
    pol = mesh(24, True)
    offsets = pol.dual_centroid_offsets()
    assert np.max(np.abs(offsets)) > 0.01 * pol.h[0]  # really unrelaxed
    assert np.allclose(pol.dof, pol.wrap(pol.points + offsets))


def test_upwind_reconstruction_order():
    # Upwinding with the polynomial reconstruction stays second order at
    # fine resolution (the linear reconstruction drops to ~1.5 at n = 128 on
    # this anisotropic strip) and matches the central value closely
    from scipy.sparse import csr_matrix

    k = 2 * np.pi
    errs = {"value": [], "upwind": []}
    for n in (64, 128):
        pol = us.UnstructuredPoloidalGrid.slab(
            8, n, 0.1, 1.0, R0=-0.05, jitter=0.2, jitter_dirs="z", seed=1234 + n
        )
        grid = us.UnstructuredGrid(pol, np.array([0.0]), 10.0, dirichlet_walls=False)
        cn = np.full(grid.shape, -1)
        cn[1:-1, 0, 0] = np.arange(pol.n_nodes)
        d, _ = us.dagp_unstructured(grid, cn, pol.n_nodes, strict=False, order=4)
        nfp, nn = d["dagp_us_n_facepoints"], pol.n_nodes

        def mat(name, shape, d=d):
            return csr_matrix(
                (
                    d[f"dagp_us_{name}_weights"],
                    d[f"dagp_us_{name}_columns"],
                    d[f"dagp_us_{name}_rows"],
                ),
                shape=shape,
            )

        G, V, D = (
            mat("gradp", (nfp, nn)),
            mat("value", (nfp, nn)),
            mat("div", (nn, nfp)),
        )
        left, right = mat("left", (nfp, nn)), mat("right", (nfp, nn))
        z = k * pol.Z
        f = np.sin(np.pi - 2 * z) + np.sin(np.pi - z)
        a = np.cos(np.pi - z) + 2.0
        fz = -2 * np.cos(np.pi - 2 * z) - np.cos(np.pi - z)
        fzz = -4 * np.sin(np.pi - 2 * z) - np.sin(np.pi - z)
        ex = k * k * (a * fzz + np.sin(np.pi - z) * fz)
        g = G @ f
        for name, af in (
            ("value", V @ a),
            ("upwind", np.where(g > 0, right @ a, left @ a)),
        ):
            errs[name].append(np.sqrt(np.mean((D @ (af * g) - ex) ** 2)))
    order = np.log2(errs["upwind"][0] / errs["upwind"][1])
    assert order > 1.9, errs
    assert np.allclose(errs["upwind"], errs["value"], rtol=0.05), errs


def test_value_fit_order_and_size():
    # The separate order-2 fit for the face values of a keeps second order
    # with a variable coefficient and needs far fewer nonzeros than the
    # order-4 gradient fit
    pytest.importorskip("gmsh")
    from scipy.sparse import csr_matrix

    outer, inner = _curved_annulus()
    k = 2 * np.pi
    errs = []
    for h in (1 / 16, 1 / 32):
        pol = us.UnstructuredPoloidalGrid.from_gmsh(outer, inner, mesh_size=h)
        grid = us.UnstructuredGrid(
            pol, np.array([0.0]), 1.0, dirichlet_walls=True, multiple_of=1
        )
        data, _ = us.build_grid_data(grid, zbfield.Slab(Bz=0.0, Bzprime=0.0))
        cn = data["cell_number"][:, 0, 0]
        nc, nfp = data["total_cells"], data["dagp_us_n_facepoints"]

        def mat(name, shape, data=data):
            return csr_matrix(
                (
                    data[f"dagp_us_{name}_weights"],
                    data[f"dagp_us_{name}_columns"],
                    data[f"dagp_us_{name}_rows"],
                ),
                shape=shape,
            )

        G, V, D = (
            mat("gradp", (nfp, nc)),
            mat("value", (nfp, nc)),
            mat("div", (nc, nfp)),
        )
        assert V.nnz < 0.4 * G.nnz
        node = cn[grid.node_x]
        R, Z = pol.dof[:, 0], pol.dof[:, 1]
        f, a = np.zeros(nc), np.zeros(nc)
        f[node] = np.sin(k * R) * np.cos(k * Z)
        a[node] = 1 + 0.5 * np.sin(k * R + 0.3) * np.cos(k * Z - 0.7)
        fR, fZ = k * np.cos(k * R) * np.cos(k * Z), -k * np.sin(k * R) * np.sin(k * Z)
        aR = 0.5 * k * np.cos(k * R + 0.3) * np.cos(k * Z - 0.7)
        aZ = -0.5 * k * np.sin(k * R + 0.3) * np.sin(k * Z - 0.7)
        ex = a[node] * (-2 * k * k * f[node]) + aR * fR + aZ * fZ
        res = (D @ ((V @ a) * (G @ f)))[node]
        errs.append(np.sqrt(np.mean((res - ex)[grid.evolving] ** 2)))
    assert np.log2(errs[0] / errs[1]) > 1.8, errs


def test_operator_order_four_resolutions():
    # Hidden O(h) terms (the earlier stabilisation bracket and upwind
    # reconstruction) only showed beyond n = 64, so check
    # every pair of four resolutions up to n = 96 on an unrelaxed mesh with
    # centroid unknowns
    def mesh(n):
        return us.UnstructuredPoloidalGrid.slab(
            n,
            n,
            1.0,
            1.0,
            jitter=0.2,
            jitter_dirs="rz",
            periodic_R=True,
            periodic_Z=True,
            seed=5 + n,
            relax=False,
        ).use_centroid_dofs()

    errs = np.array([_plane_laplacian_error(mesh(n)) for n in (12, 24, 48, 96)])
    orders = np.log2(errs[:-1] / errs[1:])
    assert np.all(orders > 1.9), orders


def test_dagp_row_blocks_identical(monkeypatch):
    # The per-plane matrices are assembled in blocks of rows (face points):
    # every block size gives the same arrays as the whole plane at once
    planes = [
        us.UnstructuredPoloidalGrid.slab(
            8, 8, 1.0, 1.0, jitter=0.2, jitter_dirs="z", seed=20 + j
        )
        for j in range(2)
    ]
    field = zbfield.Slab(Bz=0.05, Bzprime=0.1)
    results = []
    for block in (10**9, us_perp.DAGP_ROW_BLOCK, 7, 1):
        monkeypatch.setattr(us_perp, "DAGP_ROW_BLOCK", block)
        _, data, _ = us.make_unstructured_grid(
            None, planes, field, ny=2, Ly=1.0, k2=False, dirichlet_walls=False
        )
        results.append({k: v for k, v in data.items() if k.startswith("dagp_us_")})
    assert results[0]["dagp_us_n_facepoints"] > 4 * 7
    for other in results[1:]:
        assert other.keys() == results[0].keys()
        for key, ref in results[0].items():
            a, b = np.asarray(ref), np.asarray(other[key])
            assert a.dtype == b.dtype and np.array_equal(a, b), key


def test_same_plane_only_for_identical_data():
    import copy

    def slab(**kwargs):
        return us.UnstructuredPoloidalGrid.slab(
            6, 5, 1.0, 1.0, jitter=0.2, seed=3, periodic_R=False, **kwargs
        )

    a = slab()
    assert us_perp._same_plane(a, a)
    b = copy.deepcopy(a)
    b._faces = None  # (caches do not matter)
    assert a._faces is not None
    assert us_perp._same_plane(a, b) and us_perp._same_plane(b, a)
    # One bit in one coordinate, the sign of a zero, the order of the nodes
    # of a triangle, the scaling, the walls, the kind of unknowns, the class
    changes = {
        "R": lambda p: p.R.__setitem__(7, np.nextafter(p.R[7], 2.0)),
        "Z": lambda p: p.Z.__setitem__(0, np.nextafter(p.Z[0], -1.0)),
        "triangles": lambda p: p.triangles.__setitem__(0, p.triangles[0][[1, 2, 0]]),
        "h": lambda p: setattr(p, "h", p.h * (1 + 1e-15)),
        "period": lambda p: p.period.__setitem__(1, 2.0),
        "origin": lambda p: p.origin.__setitem__(0, -0.0),
        "walls": lambda p: setattr(p, "walls", (np.array([0]), np.array([5]))),
        "centroid_dofs": lambda p: p.use_centroid_dofs(),
        "extra": lambda p: setattr(p, "label", "other"),
    }
    for name, change in changes.items():
        c = copy.deepcopy(a)
        change(c)
        assert not us_perp._same_plane(a, c) and not us_perp._same_plane(c, a), name
    assert a.origin[0] == 0.0  # (only the sign of the zero was changed)
    walls = copy.deepcopy(a)
    walls.walls = (np.array([0]), np.array([5]))
    assert us_perp._same_plane(walls, copy.deepcopy(walls))
    other = copy.deepcopy(walls)
    other.walls = (np.array([0]), np.array([6]))
    assert not us_perp._same_plane(walls, other)
    other.walls = (np.array([0], dtype=np.int32), np.array([5], dtype=np.int32))
    assert not us_perp._same_plane(walls, other)

    class Sub(us.UnstructuredPoloidalGrid):
        pass

    sub = copy.deepcopy(a)
    sub.__class__ = Sub
    assert not us_perp._same_plane(a, sub)
    # Data of unknown kind never count as the same
    assert us_perp._same_data([1, (2.0, "a", None)], [1, (2.0, "a", None)])
    assert not us_perp._same_data(1, 1.0) and not us_perp._same_data(True, 1)
    assert not us_perp._same_data({"a": 1}, {"a": 1})
    nan = np.array([np.nan, 1.0])
    assert us_perp._same_data(nan, nan.copy())


@pytest.mark.parametrize("processes", [1, pytest.param(2, marks=needs_fork)])
def test_dagp_once_for_identical_planes(monkeypatch, processes):
    # Planes with identical data are computed once (also separate objects,
    # as from gmsh_planes), other planes separately, also if they differ by
    # one bit; the matrices are those of computing every object
    import copy

    def slab(seed):
        return us.UnstructuredPoloidalGrid.slab(
            8, 8, 1.0, 1.0, jitter=0.2, jitter_dirs="z", seed=seed
        )

    a, c = slab(20), slab(21)
    b, d = copy.deepcopy(a), copy.deepcopy(a)
    d.Z[5] = np.nextafter(d.Z[5], 1.0)
    d._invalidate()
    planes = [a, b, c, d, a, copy.deepcopy(c)]
    field = zbfield.Slab(Bz=0.05, Bzprime=0.1)
    options = {"ny": 6, "Ly": 1.0, "k2": False, "dirichlet_walls": False}
    computed = []
    plane_dagp = us_perp._plane_dagp

    def recording(pol, **kwargs):
        computed.append(pol)
        return plane_dagp(pol, **kwargs)

    if processes == 1:  # (the calls of worker processes are not seen here)
        monkeypatch.setattr(us_perp, "_plane_dagp", recording)
    _, data, stats = us.make_unstructured_grid(
        None, planes, field, processes=processes, **options
    )
    assert stats["dagp"]["planes_computed"] == 3
    if processes == 1:
        assert [id(p) for p in computed] == [id(a), id(c), id(d)]
    # Every object on its own (no sharing of planes with the same data)
    computed.clear()
    monkeypatch.setattr(us_perp, "_same_plane", lambda p, q: p is q)
    _, ref, ref_stats = us.make_unstructured_grid(
        None, planes, field, processes=processes, **options
    )
    assert ref_stats["dagp"]["planes_computed"] == 5
    if processes == 1:
        assert len(computed) == 5
    assert data.keys() == ref.keys()
    for key in ref:
        x, y = np.asarray(ref[key]), np.asarray(data[key])
        assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), key
    # The matrices of the plane that differs by one bit differ
    n = data["dagp_us_n_facepoints"] // 6
    w = data["dagp_us_gradp_weights"]
    rows = data["dagp_us_gradp_rows"]
    blocks = [w[rows[y * n] : rows[(y + 1) * n]] for y in range(6)]
    assert blocks[0].tobytes() == blocks[1].tobytes() == blocks[4].tobytes()
    assert blocks[2].tobytes() == blocks[5].tobytes()
    assert blocks[3].tobytes() != blocks[0].tobytes()


@pytest.mark.parametrize("value_order", [2, None])
def test_plane_dagp_block_is_compact(value_order):
    # The block of a plane (pickled to the calling process with
    # processes > 1): int32 stencils, and the value weights of the gradient
    # fit only without a separate value fit
    pol = us.UnstructuredPoloidalGrid.slab(8, 8, 1.0, 1.0, jitter=0.2, seed=3)
    b = us_perp._plane_dagp(pol, order=4, value_order=value_order)
    for key in ("inds", "left_inds", "right_inds"):
        assert b[key].dtype == np.int32, key
        assert b[key].min() >= 0 and b[key].max() < pol.n_nodes
    if value_order is None:
        assert b["v_inds"] is None and b["v_val"] is None
        assert b["w_val"].shape == b["inds"].shape
    else:
        assert b["w_val"] is None
        assert b["v_inds"].dtype == np.int32
        assert b["v_val"].shape == b["v_inds"].shape


def _plane_operator(block, n):
    """Dense div @ gradp of one plane from the blocks of _plane_dagp (all
    nodes evolving, a = 1)"""
    from scipy.sparse import csr_matrix

    nfp = block["n_fp"]
    rows = np.repeat(np.arange(nfp), block["inds"].shape[1])
    grad = csr_matrix(
        (block["w_grad"].ravel(), (rows, block["inds"].ravel())), shape=(nfp, n)
    )
    fi, fj, vol = block["fi"], block["fj"], block["vol"]
    div = csr_matrix(
        (
            np.concatenate([1.0 / vol[fi], -1.0 / vol[fj]]),
            (np.concatenate([fi, fj]), np.tile(np.arange(nfp), 2)),
        ),
        shape=(n, nfp),
    )
    return (div @ grad).toarray()


def _max_re_dense(block, n):
    """Largest real part of the eigenvalues of the plane operator relative
    to its infinity norm (numpy, independent of _max_real_eigenvalue)"""
    L = _plane_operator(block, n)
    return np.linalg.eigvals(L).real.max() / np.abs(L).sum(axis=1).max()


def _fixed_beta(pol, beta, **options):
    """_plane_dagp with the stabilisation beta and no doubling (the cap is
    beta itself); its warnings are ignored"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return us_perp._plane_dagp(
            pol, stabilisation=beta, max_stabilisation=beta, **options
        )


def test_stabilisation_beta_doubles_until_stable():
    # A case that needs beta > its starting value. Unrelaxed
    # jittered mesh with small stencils: the operator with a small beta has
    # growing modes. The reference is the stability of the operator of every
    # beta of the doubling sequence, each built without doubling and judged
    # by numpy's dense eigenvalues: the loop must return the first stable
    # beta of the sequence, and its operator
    pol = us.UnstructuredPoloidalGrid.slab(
        10,
        10,
        1.0,
        1.0,
        jitter=0.25,
        jitter_dirs="rz",
        periodic_R=True,
        periodic_Z=True,
        seed=3,
        relax=False,
    )
    n = pol.n_nodes
    options = {"order": 3, "extra": 4, "strict": False}
    tol = 1e-10  # stability_tol of _plane_dagp
    start = 1.0 / 32
    sequence = start * 2.0 ** np.arange(9)  # up to the default cap 8
    max_re = np.array(
        [_max_re_dense(_fixed_beta(pol, b, **options), n) for b in sequence]
    )
    stable = max_re <= tol
    first = int(np.argmax(stable))
    # The case needs at least two doublings, and is clear of the tolerance
    assert stable.any() and first >= 2, max_re
    assert np.all(max_re[:first] > 1e-3) and np.all(np.abs(max_re[first:]) < 1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # stable in the end: no warning
        block = us_perp._plane_dagp(pol, stabilisation=start, **options)
    assert block["beta"] == sequence[first]
    assert block["max_re"] <= tol
    assert _max_re_dense(block, n) <= tol
    reference = _fixed_beta(pol, sequence[first], **options)
    assert np.array_equal(block["w_grad"], reference["w_grad"])
    assert np.array_equal(block["inds"], reference["inds"])

    # Cap: beta stops at the last value of the sequence not above
    # max_stabilisation; if that operator still grows the plane is flagged
    # "unstable" (the warning is given by dagp_unstructured, not here)
    cap = 1.5 * sequence[first - 1]  # allows first - 1, not first
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        capped = us_perp._plane_dagp(
            pol, stabilisation=start, max_stabilisation=cap, **options
        )
    assert capped["unstable"] and not block["unstable"]
    assert capped["beta"] == sequence[first - 1]
    assert capped["max_re"] > 1e-3
    assert np.isclose(capped["max_re"], max_re[first - 1], rtol=1e-6)
    # A cap equal to the first stable beta still allows it (beta may reach
    # max_stabilisation itself)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        at_cap = us_perp._plane_dagp(
            pol, stabilisation=start, max_stabilisation=sequence[first], **options
        )
    assert at_cap["beta"] == sequence[first]

    # stability_tol is the bound on max Re / norm itself: with a tolerance
    # between the values of two unstable betas of the sequence the loop
    # stops at the first beta below it, with no warning
    loose = 0.1
    first_loose = int(np.argmax(max_re <= loose))
    assert 0 < first_loose < first, max_re
    assert max_re[first_loose - 1] > 1.2 * loose and max_re[first_loose] < 0.5 * loose
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tolerant = us_perp._plane_dagp(
            pol, stabilisation=start, stability_tol=loose, **options
        )
    assert tolerant["beta"] == sequence[first_loose] and not tolerant["unstable"]
    assert np.isclose(tolerant["max_re"], max_re[first_loose], rtol=1e-6)


@pytest.mark.parametrize("cylindrical", [True, False])
@pytest.mark.parametrize("centroid_dofs", [False, True])
def test_stabilisation_two_point_weights(cylindrical, centroid_dofs):
    # The stabilisation point of a face has the compact
    # flux beta c (f_j - f_i) with c = |S|^2 / (d . S), S the face normal
    # (length = face length) and d the vector between the two unknowns;
    # for cylindrical fields the flux is weighted by R at the midpoint of
    # the unknowns, like the Gauss points by R there. c and R come from the
    # face geometry here; the two-point weights are the last two columns of
    # the stabilisation rows (the last n_faces rows of a plane)
    pol = us.UnstructuredPoloidalGrid.slab(
        8,
        8,
        1.0,
        1.0,
        R0=1.0,
        jitter=0.2,
        jitter_dirs="rz",
        periodic_R=False,
        periodic_Z=True,
        seed=4,
        r_on_walls=True,
    )
    if centroid_dofs:
        pol.use_centroid_dofs()
    block = us_perp._plane_dagp(pol, order=4, cylindrical=cylindrical)
    faces = pol.faces()
    i, j = faces["i"], faces["j"]
    n_faces = len(i)
    d_face = faces["end"] - faces["start"]
    S = np.column_stack((d_face[:, 1], -d_face[:, 0]))
    d = pol.minimum_image(pol.dof[j] - pol.dof[i])
    c = np.sum(S**2, axis=1) / np.sum(d * S, axis=1)
    assert np.all(c > 0)
    R_mid = pol.wrap(pol.dof[i] + 0.5 * d)[:, 0]
    # R varies by a factor 2 over the plane: the weighting is visible
    assert R_mid.max() > 1.8 * R_mid.min()
    expected = block["beta"] * c * (R_mid if cylindrical else 1.0)
    assert block["beta"] >= 1.0
    inds, w = block["inds"][-n_faces:], block["w_grad"][-n_faces:]
    assert np.array_equal(inds[:, -2], i) and np.array_equal(inds[:, -1], j)
    np.testing.assert_allclose(w[:, -1], expected, rtol=1e-12)
    np.testing.assert_allclose(w[:, -2], -expected, rtol=1e-12)
    assert np.array_equal(block["fi"][-n_faces:], i)
    assert np.array_equal(block["fj"][-n_faces:], j)


@pytest.mark.parametrize(
    "dirichlet_walls, perp_walls", [(False, True), (True, True), (True, False)]
)
def test_facepoint_owner_is_a_cell_of_the_face(dirichlet_walls, perp_walls):
    # dagp_us_facepoint_owner is the stored cell number of
    # a cell of the face: of the evolving node at a wall face, of the
    # lower-numbered node between two evolving nodes. The cells of a face
    # point are read from its column of the divergence matrix (one entry
    # per evolving cell of the face)
    grid = _layout_grid(dirichlet_walls=dirichlet_walls)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data, _ = us.build_grid_data(
            grid, _TiltedSlab(), k2=False, perp_walls=perp_walls
        )
    nc, nfp = int(data["total_cells"]), int(data["dagp_us_n_facepoints"])
    owner = data["dagp_us_facepoint_owner"]
    assert owner.shape == (nfp,)
    div = _csr_from(data, "dagp_us_div", (nc, nfp)).tocsc()
    div.sort_indices()
    # Node index and plane of every stored cell number of a node
    cells = data["cell_number"][grid.node_x, :, 0]
    node_of = np.full(nc, -1)
    plane_of = np.full(nc, -1)
    node_of[cells] = np.arange(grid.n_nodes)[:, None]
    plane_of[cells] = np.arange(grid.ny)[None, :]
    count = np.diff(div.indptr)
    assert set(np.unique(count)) == ({1, 2} if perp_walls and dirichlet_walls else {2})
    first = div.indices[div.indptr[:-1]]
    last = div.indices[div.indptr[1:] - 1]
    assert np.all(grid.evolving[node_of[first]] & grid.evolving[node_of[last]])
    assert np.array_equal(plane_of[first], plane_of[last])
    expected = np.where(node_of[first] <= node_of[last], first, last)
    assert np.array_equal(owner, expected)
    # Faces between two evolving nodes: two different candidates
    two = count == 2
    assert two.sum() > 100 and np.all(first[two] != last[two])


@pytest.mark.parametrize("factor", [0.0, -0.1])
def test_stabilisation_rejects_unknowns_on_one_side(factor):
    # d . S <= 0 on a kept face (the unknown of node j moved to the side
    # of node i, or onto the unknown of i): the two-point coefficient
    # c = |S|^2 / (d . S) would be infinite or anti-diffusive, so the
    # stabilisation refuses the plane and names the face
    pol = us.UnstructuredPoloidalGrid.slab(
        8, 8, 1.0, 1.0, jitter=0.2, jitter_dirs="rz", seed=3
    ).use_centroid_dofs()
    f = pol.faces()
    k = len(f["i"]) // 2
    i, j = f["i"][k], f["j"][k]
    dof = pol.dof.copy()
    dof[j] = pol.wrap(dof[i] + factor * pol.minimum_image(dof[j] - dof[i]))
    pol._dof = dof
    with pytest.raises(ValueError, match=r"d \. S = .*<= 0 \(plane 7, face"):
        us_perp._plane_dagp(pol, order=2, strict=False, plane=7)
    # Without the stabilisation the two-point flux is not used
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        us_perp._plane_dagp(pol, order=2, strict=False, stabilisation=0)


def test_stabilisation_check_only_kept_faces():
    # A face between two Dirichlet wall nodes is dropped: its d . S does
    # not matter (perp_walls) unless one of its nodes evolves
    face = {"i": np.array([0, 1]), "j": np.array([1, 2])}
    d_dot_s = np.array([-1.0, 1.0])
    evolving = np.array([False, False, True])
    us_perp._check_two_point(d_dot_s, face, evolving, perp_walls=True)
    with pytest.raises(ValueError, match="face 0 between nodes 0 and 1"):
        us_perp._check_two_point(d_dot_s, face, np.ones(3, bool), perp_walls=True)
    with pytest.raises(ValueError, match="d . S is NaN"):
        us_perp._check_two_point(
            np.array([1.0, np.nan]), face, evolving, perp_walls=True
        )
    # perp_walls=False also drops the faces between a wall and an evolving node
    us_perp._check_two_point(np.array([1.0, np.nan]), face, evolving, perp_walls=False)
