import dataclasses
import inspect
import warnings
from pathlib import Path

import numpy as np
import pytest

from . import field as zbfield
from . import fieldtracer
from . import unstructured as us
from . import unstructured_parallel as us_par
from . import unstructured_perp as us_perp


def periodic_slab(n=12, jitter=0.2, seed=3):
    return us.UnstructuredPoloidalGrid.slab(
        n,
        n,
        1.0,
        1.0,
        R0=0.0,
        Z0=0.0,
        jitter=jitter,
        jitter_dirs="rz",
        periodic_R=True,
        periodic_Z=True,
        seed=seed,
    )


def strip(nR=8, nZ=16, seed=5):
    # Same shape as the BOUT-dev MMS grids: few fixed R layers, periodic Z
    return us.UnstructuredPoloidalGrid.slab(
        nR,
        nZ,
        0.1,
        1.0,
        R0=-0.05,
        Z0=0.0,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=seed,
    )


def poly(R, Z, deg):
    rng = np.random.default_rng(42)
    total = np.zeros_like(R)
    for d in range(deg + 1):
        for j in range(d + 1):
            total += rng.normal() * R ** (d - j) * Z**j
    return total


@pytest.mark.parametrize("make", [periodic_slab, strip])
def test_volumes_tile_domain(make):
    pol = make()
    vol = pol.dual_volumes()
    assert np.all(vol > 0)
    assert np.isclose(vol.sum(), pol.total_area(), rtol=1e-12)


def test_euler_characteristic():
    assert periodic_slab().euler_characteristic() == 0  # torus
    assert strip().euler_characteristic() == 0  # annulus / periodic strip
    disc = us.UnstructuredPoloidalGrid.slab(
        6, 8, 1.0, 1.0, periodic_Z=False, jitter=0.2, seed=1
    )
    assert disc.euler_characteristic() == 1


def test_face_orientation_closes_cells():
    # Sum of outward normals around every closed (interior) dual cell is 0
    pol = periodic_slab()
    f = pol.faces()
    d = f["end"] - f["start"]
    normal = np.column_stack((d[:, 1], -d[:, 0]))
    total = np.zeros((pol.n_nodes, 2))
    np.add.at(total, f["i"], normal)
    np.add.at(total, f["j"], -normal)
    assert np.max(np.abs(total)) < 1e-12


def test_lsq_cubic_exact_interior_and_seam():
    pol = periodic_slab(n=16)
    rng = np.random.default_rng(0)
    # Targets well inside, and near the periodic seams. Use a polynomial in
    # the minimum-image offset from each target so periodicity is irrelevant.
    targets = np.vstack(
        [rng.uniform(0.0, 1.0, (50, 2)), rng.uniform(-0.02, 0.02, (20, 2)) % 1.0]
    )
    fit = pol.lsq_weights(targets, order=3, snap_tol=None, strict=True)
    inds, w = fit.inds, fit.value
    assert fit.fallback == 0
    off = pol.minimum_image(pol.points[inds] - targets[:, None, :])
    for deg in range(4):
        vals = poly(off[..., 0], off[..., 1], deg)
        exact = poly(np.zeros(len(targets)), np.zeros(len(targets)), deg)
        assert np.max(np.abs(np.sum(w * vals, axis=1) - exact)) < 1e-10


def test_lsq_gradient_exact():
    pol = strip()
    rng = np.random.default_rng(1)
    targets = np.column_stack((rng.uniform(-0.04, 0.04, 30), rng.uniform(0, 1, 30)))
    fit = pol.lsq_weights(targets, order=3, gradient=True, snap_tol=None, strict=True)
    inds, wR, wZ = fit.inds, fit.dR, fit.dZ
    off = pol.minimum_image(pol.points[inds] - targets[:, None, :])
    f = 3 * off[..., 0] ** 3 - 2 * off[..., 0] * off[..., 1] ** 2 + off[..., 1] + 0.5
    # d/dR and d/dZ at offset 0: 0 and 1
    assert np.max(np.abs(np.sum(wR * f, axis=1))) < 1e-8
    assert np.max(np.abs(np.sum(wZ * f, axis=1) - 1.0)) < 1e-8


def test_injection_snap():
    pol = strip()
    targets = pol.points[[0, 5, 17]]
    fit = pol.lsq_weights(targets, order=3)
    inds, w = fit.inds, fit.value
    assert fit.snapped == 3
    assert np.all(inds[:, 0] == [0, 5, 17])
    assert np.all(w[:, 0] == 1.0) and np.all(w[:, 1:] == 0.0)


def test_injection_maps_in_grid_file(tmp_path):
    # Straight field: every field line ends on a node of the next plane, so
    # each interior map row written to the grid file must be an exact
    # injection (one entry, weight 1.0) onto the node at the traced end point
    pol = strip(nR=8, nZ=8)
    field = zbfield.Slab(By=1.0, Bz=0.0, Bzprime=0.0)
    _grid, d, _stats = us.make_unstructured_grid(
        str(tmp_path / "g.nc"), pol, field, ny=4, Ly=10.0,
        dirichlet_walls=False,
    )
    cell = np.asarray(d["cell_number"])[..., 0]
    R, Z = np.asarray(d["R"])[..., 0], np.asarray(d["Z"])[..., 0]
    node = {int(c): xy for xy, c in np.ndenumerate(cell) if c >= 0}
    ny = cell.shape[1]
    for name, step in (("forward", 1), ("backward", -1)):
        rows = np.asarray(d[f"{name}_rows"])
        cols = np.asarray(d[f"{name}_columns"])
        weights = np.asarray(d[f"{name}_weights"])
        legs = np.asarray(d[f"{name}_leg_interior_number"])[..., 0]
        tR, tZ = np.asarray(d[f"{name}_R"])[..., 0], np.asarray(d[f"{name}_Z"])[..., 0]
        assert np.all(np.diff(rows) == 1)
        assert np.all(weights == 1.0)
        n_legs = 0
        for (x, y), leg in np.ndenumerate(legs):
            if leg < 0:
                continue
            n_legs += 1
            xt, yt = node[int(cols[rows[leg]])]
            assert yt == (y + step) % ny
            assert R[xt, yt] == pytest.approx(tR[x, y], abs=1e-12)
            assert Z[xt, yt] == pytest.approx(tZ[x, y], abs=1e-12)
        assert n_legs == np.count_nonzero(cell >= 0)


def test_dagp_laplacian_quadratic():
    # div(grad(R^2 + Z^2)) = 4, with a = 1, on a doubly periodic mesh using a
    # locally defined quadratic (minimum image from each node). Instead,
    # check a periodic function against its analytic Laplacian and require
    # second-order convergence.
    errs = []
    for n in (16, 32):
        pol = periodic_slab(n=n)
        grid = us.UnstructuredGrid(
            pol, np.array([0.0]), 1.0, multiple_of=4,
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


def test_bout_mms_grids_no_fallback():
    # The anisotropic BOUT-dev MMS grids must not need lower-order stencils
    for n in (8, 16):
        with warnings.catch_warnings():
            warnings.simplefilter("error", us.StencilFallbackWarning)
            _grid, _data, stats = us.make_test_grid("bout_mms", n, filename=None)
        assert stats["som"]["fallback"] == 0
        assert stats["dagp"]["fallback"] == 0
        # No growing modes, even on the coarse, strongly anisotropic grids
        assert stats["dagp"]["max_re"] <= 1e-10
        assert stats["forward_hits"] == 0 and stats["backward_hits"] == 0


def test_bout_mms_iso_grids():
    # Isotropic family: nR = n/8 (at least 4), jitter in R and Z, nodes on the
    # R walls; no stencil fallbacks, no growing modes, no wall hits
    for n in (32, 48):
        with warnings.catch_warnings():
            warnings.simplefilter("error", us.StencilFallbackWarning)
            grid, _data, stats = us.make_test_grid("bout_mms_iso", n, filename=None)
        pol = grid.plane(0)
        R = np.unique(np.round(pol.R, 12))
        p = us.BOUT_MMS_ISO
        assert np.isclose(pol.R.min(), p["R0"]) and np.isclose(
            pol.R.max(), p["R0"] + p["Lx"]
        )
        # interior nodes are jittered in R (not on nR fixed lines)
        assert len(R) > max(4, n // 8)
        assert pol.n_nodes == max(4, n // 8) * n
        assert stats["som"]["fallback"] == 0 and stats["dagp"]["fallback"] == 0
        assert stats["dagp"]["max_re"] <= 1e-10
        assert stats["forward_hits"] == 0 and stats["backward_hits"] == 0


def test_contract_variables_finite(tmp_path):
    pol = strip(nR=8, nZ=8)
    field = zbfield.Slab(Bz=0.05, Bzprime=0.1)
    grid, data, _stats = us.make_unstructured_grid(
        str(tmp_path / "g.nc"), pol, field, ny=4, Ly=10.0,
        dirichlet_walls=False,
    )
    required = [
        "unstructured",
        "MXG",
        "MYG",
        "R",
        "Z",
        "forward_R",
        "backward_Z",
        "forward_xt_prime",
        "backward_zt_prime",
        "cell_number",
        "total_cells",
        "forward_cell_number",
        "forward_leg_interior_number",
        "forward_rows",
        "forward_columns",
        "forward_weights",
        "forward_leg_weights",
        "dagp_us_div_rows",
        "dagp_us_gradp_weights",
        "dagp_us_value_ncols",
        "dagp_us_facepoint_owner",
        "dagp_us_volume",
        "dx",
        "dy",
        "dz",
        "g_22",
        "Bxy",
        "forward_g_22",
        "backward_Bxy",
        "forward_dy",
        "By",
        "By_cell_ylow",
        "By_cell_yhigh",
        "g_22_cell_ylow",
        "g_22_cell_yhigh",
    ]
    for name in required:
        assert name in data, name
        v = np.asarray(data[name])
        assert np.all(np.isfinite(v)), name
    assert data["cell_number"].shape == grid.shape
    # BOUT++ inserts CSR entries with INSERT_VALUES: columns must be unique
    for name in (
        "forward",
        "backward",
        "dagp_us_div",
        "dagp_us_gradp",
        "dagp_us_value",
    ):
        rows, cols = data[f"{name}_rows"], data[f"{name}_columns"]
        for r in range(len(rows) - 1):
            c = cols[rows[r] : rows[r + 1]]
            assert len(np.unique(c)) == len(c), f"{name} row {r}"
    assert np.all(data["cell_number"][0] == -1) and np.all(
        data["cell_number"][-1] == -1
    )
    from boututils.datafile import DataFile

    with DataFile(str(tmp_path / "g.nc")) as f:
        assert int(f["nz"]) == 1
        assert int(f["nx"]) == pol.n_nodes + 2
        assert int(f["unstructured"]) == 1


def test_walls_y_marks_boundaries():
    pol = us.UnstructuredPoloidalGrid.slab(
        6, 8, 1.0, 1.0, R0=1.5, Z0=-0.5, jitter=0.2, periodic_Z=False, seed=2
    )
    field = zbfield.Slab(Bz=0.0, Bzprime=0.0)
    grid, data, stats = us.make_unstructured_grid(
        None, pol, field, ny=8, Ly=100.0, walls_y=True,
        dirichlet_walls=False,
    )
    assert stats["forward_hits"] == pol.n_nodes
    assert stats["backward_hits"] == pol.n_nodes
    assert np.all(data["forward_xt_prime"][1:-1, -1, 0] == grid.nx)
    assert stats["som"]["snapped"] == 2 * pol.n_nodes * 7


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


def test_nonuniform_planes_refused():
    # The maps trace one plane spacing, so the planes must be uniform in y
    pol = us.UnstructuredPoloidalGrid.slab(4, 4, 1.0, 1.0)
    us.UnstructuredGrid(pol, [0.0, 0.25, 0.5, 0.75], 1.0, dirichlet_walls=False)
    with pytest.raises(ValueError, match="uniformly spaced"):
        us.UnstructuredGrid(pol, [0.0, 0.2, 0.5, 0.75], 1.0, dirichlet_walls=False)


def test_dirichlet_walls_layout_and_order():
    # Wall nodes lie at the two ends of the x range with
    # wall_placement="ends" (MXG = 1; the default spread placement has the
    # same matrices per node, see test_wall_placement_*) and get no
    # divergence row; with exact wall values the operator is second order on the evolving nodes
    from scipy.sparse import csr_matrix

    errs = []
    for n in (16, 32):
        pol = us.UnstructuredPoloidalGrid.slab(
            n + 1,
            n,
            1.0,
            1.0,
            R0=0.0,
            jitter=0.2,
            jitter_dirs="rz",
            periodic_R=False,
            periodic_Z=True,
            seed=7 + n,
            r_on_walls=True,
        )
        grid = us.UnstructuredGrid(
            pol, np.array([0.0]), 1.0, dirichlet_walls=True, wall_placement="ends"
        )
        assert grid.MXG == 1 and grid.n_interior == (n - 1) * n
        assert grid.nx == pol.n_nodes + 2
        field = zbfield.Slab(Bz=0.0, Bzprime=0.0)
        data, stats = us.build_grid_data(grid, field)
        assert stats["dagp"]["max_re"] <= 1e-10
        cn = data["cell_number"][:, 0, 0]
        wn = data["wall_node"][:, 0, 0]
        assert data["MXG"] == 1 and data["wall_layout"] == 1
        assert cn[0] == cn[-1] == -1 and np.all(cn[1:-1] >= 0)
        # n inner-wall nodes first, n outer-wall nodes last
        assert np.all(wn[1 : 1 + n] == 1) and np.all(wn[-1 - n : -1] == 2)
        assert np.all(wn[1 + n : -1 - n] == 0)
        # Walls are numbered after the evolving cells
        assert np.all(cn[wn > 0] >= grid.n_interior)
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
        node_cells = cn[grid.node_x]
        k = 2 * np.pi
        f = np.zeros(nc)
        f[node_cells] = np.sin(k * pol.R) * np.cos(k * pol.Z)
        res = (D @ (V @ np.ones(nc) * (G @ f)))[node_cells]
        ex = -2 * k * k * np.sin(k * pol.R) * np.cos(k * pol.Z)
        assert np.all(res[~grid.evolving] == 0.0)  # walls are not evolved
        e = (res - ex)[grid.evolving]
        errs.append(np.sqrt(np.mean(e**2)))
    assert np.log2(errs[0] / errs[1]) > 1.8, errs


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


def test_cylindrical_operator_and_metric():
    # Pure toroidal field B = 1/R (field lines at constant R, Z): the metric
    # is g_22 = R^2 and the perpendicular operator is the cylindrical one,
    # (1/R) d/dR (R a df/dR) + a d2f/dZ2, second order on evolving nodes
    from scipy.sparse import csr_matrix

    field = zbfield.Screwpinch(xcentre=1.5, shear=0.0, Btor=1.0)
    errs = []
    for n in (12, 24):
        pol = us.UnstructuredPoloidalGrid.slab(
            n + 1,
            n,
            1.0,
            1.0,
            R0=1.0,
            jitter=0.2,
            jitter_dirs="rz",
            periodic_R=False,
            periodic_Z=True,
            seed=11 + n,
            r_on_walls=True,
        )
        grid = us.UnstructuredGrid(
            pol,
            np.linspace(0, 2 * np.pi, 4, endpoint=False),
            2 * np.pi,
            dirichlet_walls=True,
        )
        data, stats = us.build_grid_data(grid, field)
        assert stats["dagp"]["max_re"] <= 1e-10
        R3 = data["R"]
        assert np.allclose(data["g_22"], R3**2)
        assert np.allclose(data["forward_g_22"], data["forward_R"] ** 2)
        # Staggered metric (field lines at constant R): g_22 at the half-step
        # points equals g_22 = R^2, and By_cell is B_y = 1/R itself
        for post in ("_cell_yhigh", "_cell_ylow"):
            assert np.allclose(data[f"g_22{post}"], data["g_22"])
            assert np.allclose(data[f"By{post}"], 1.0 / R3)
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
        cells = data["cell_number"][grid.node_x, 0, 0]
        k = 2 * np.pi
        R, Z = pol.R, pol.Z
        fv = np.sin(k * R) * np.cos(k * Z)
        av = 1.0 + 0.3 * np.cos(k * R)
        f, a = np.zeros(nc), np.zeros(nc)
        f[cells], a[cells] = fv, av
        res = (D @ ((V @ a) * (G @ f)))[cells]
        fR = k * np.cos(k * R) * np.cos(k * Z)
        fRR = -k * k * fv
        aR = -0.3 * k * np.sin(k * R)
        ex = (a[cells] * fR) / R + aR * fR + av * fRR - av * k * k * fv
        e = (res - ex)[grid.evolving]
        errs.append(np.sqrt(np.mean(e**2)))
    assert np.log2(errs[0] / errs[1]) > 1.8, errs


def _curved_annulus(shift=0.0, n=200):
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    outer = np.column_stack(
        (2.0 + 0.45 * np.cos(th) + 0.04 * np.cos(3 * th), (0.38 + shift) * np.sin(th))
    )
    inner = np.column_stack(
        (2.05 + shift + 0.15 * np.cos(th), 0.02 + 0.12 * np.sin(th))
    )
    return outer, inner


def test_gmsh_curved_walls_order():
    # gmsh annulus with two curved walls: walls ordered inner first, outer
    # last, unmoved by relaxation, Dirichlet nodes at the two ends of the x
    # range with wall_placement="ends" (spread by default); the operator
    # is second order on the evolving nodes and has no growing modes
    pytest.importorskip("gmsh")
    from scipy.sparse import csr_matrix

    outer, inner = _curved_annulus()
    errs = []
    hs = (1 / 12, 1 / 24)
    for h in hs:
        pol = us.UnstructuredPoloidalGrid.from_gmsh(outer, inner, mesh_size=h)
        w_in, w_out = pol.walls
        assert np.array_equal(w_in, np.arange(len(w_in)))
        assert np.array_equal(w_out, pol.n_nodes - len(w_out) + np.arange(len(w_out)))
        # Inner-wall nodes on the inner (elliptic) wall curve
        r_in = np.hypot((pol.R[w_in] - 2.05) / 0.15, (pol.Z[w_in] - 0.02) / 0.12)
        assert np.allclose(r_in, 1.0, atol=1e-4)
        relaxed = us.UnstructuredPoloidalGrid.from_gmsh(
            outer, inner, mesh_size=h, relax=True
        )
        walls = np.concatenate(pol.walls)
        assert np.array_equal(pol.points[walls], relaxed.points[walls])
        # Unknowns at the dual-cell centroids, wall nodes on the wall
        assert pol.centroid_dofs
        assert np.array_equal(pol.dof[walls], pol.points[walls])
        ends = us.UnstructuredGrid(
            pol,
            np.array([0.0]),
            1.0,
            dirichlet_walls=True,
            multiple_of=1,
            wall_placement="ends",
        )
        assert ends.MXG == 1 and ends.nx == pol.n_nodes + 2
        assert np.array_equal(np.sort(ends.node_x[w_in]), 1 + np.arange(len(w_in)))
        assert np.array_equal(
            np.sort(ends.node_x[w_out]), ends.nx - 1 - len(w_out) + np.arange(len(w_out))
        )
        # The default spreads the walls over x
        grid = us.UnstructuredGrid(
            pol, np.array([0.0]), 1.0, dirichlet_walls=True, multiple_of=1
        )
        assert grid.MXG == 1 and grid.nx == pol.n_nodes + 2
        assert not np.array_equal(grid.node_x[walls], ends.node_x[walls])
        assert not np.any(grid.evolving[walls])
        data, stats = us.build_grid_data(grid, zbfield.Slab(Bz=0.0, Bzprime=0.0))
        assert stats["dagp"]["max_re"] <= 1e-10
        assert stats["dagp"]["fallback"] == 0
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
        node_cells = cn[grid.node_x]
        k = 2 * np.pi
        R, Z = pol.dof[:, 0], pol.dof[:, 1]
        assert np.array_equal(data["R"][grid.node_x, 0, 0], R)
        f = np.zeros(nc)
        f[node_cells] = np.sin(k * R) * np.cos(k * Z)
        res = (D @ (V @ np.ones(nc) * (G @ f)))[node_cells]
        ex = -2 * k * k * np.sin(k * R) * np.cos(k * Z)
        assert np.all(res[~grid.evolving] == 0.0)
        e = (res - ex)[grid.evolving]
        errs.append(np.sqrt(np.mean(e**2)))
    assert np.log(errs[0] / errs[1]) / np.log(hs[0] / hs[1]) > 1.8, errs


def test_gmsh_graded_mesh_order():
    # Mesh graded from h/3 at the outer wall to h at 0.1 from it: the
    # perpendicular operator is second order on the evolving nodes and has
    # no growing modes
    pytest.importorskip("gmsh")
    from scipy.sparse import csr_matrix

    outer, inner = _curved_annulus()
    errs = []
    hs = (1 / 12, 1 / 24)
    for h in hs:
        pol = us.UnstructuredPoloidalGrid.from_gmsh(
            outer, inner, mesh_size=h, wall_size=h / 3, wall_distance=0.1
        )
        w_out = pol.walls[1]
        assert np.isclose(len(w_out), us._curve_length(outer) / (h / 3), rtol=0.01)
        with pytest.raises(ValueError):
            us.UnstructuredPoloidalGrid.from_gmsh(
                outer, inner, mesh_size=h, wall_size=h
            )
        grid = us.UnstructuredGrid(
            pol, np.array([0.0]), 1.0, dirichlet_walls=True, multiple_of=1
        )
        data, stats = us.build_grid_data(grid, zbfield.Slab(Bz=0.0, Bzprime=0.0))
        assert stats["dagp"]["max_re"] <= 1e-10
        assert stats["dagp"]["fallback"] == 0
        cn = data["cell_number"][:, 0, 0]
        nc, nfp = data["total_cells"], data["dagp_us_n_facepoints"]
        G, V, D = (
            csr_matrix(
                (
                    data[f"dagp_us_{name}_weights"],
                    data[f"dagp_us_{name}_columns"],
                    data[f"dagp_us_{name}_rows"],
                ),
                shape=shape,
            )
            for name, shape in (
                ("gradp", (nfp, nc)),
                ("value", (nfp, nc)),
                ("div", (nc, nfp)),
            )
        )
        node_cells = cn[grid.node_x]
        k = 2 * np.pi
        R, Z = pol.dof[:, 0], pol.dof[:, 1]
        f = np.zeros(nc)
        f[node_cells] = np.sin(k * R) * np.cos(k * Z)
        res = (D @ (V @ np.ones(nc) * (G @ f)))[node_cells]
        ex = -2 * k * k * np.sin(k * R) * np.cos(k * Z)
        e = (res - ex)[grid.evolving]
        errs.append(np.sqrt(np.mean(e**2)))
    assert np.log(errs[0] / errs[1]) / np.log(hs[0] / hs[1]) > 1.8, errs


def test_gmsh_planes_equal_counts():
    # Independently meshed planes of different shape get the same node and
    # wall-node counts, as the nodes-along-x layout requires
    pytest.importorskip("gmsh")
    shapes = [_curved_annulus(shift) for shift in (0.0, 0.03, -0.02)]
    planes = us.gmsh_planes(
        [o for o, _ in shapes], [i for _, i in shapes], mesh_size=1 / 16
    )
    assert len({p.n_nodes for p in planes}) == 1
    assert len({tuple(len(w) for w in p.walls) for p in planes}) == 1
    assert not np.allclose(planes[0].points, planes[1].points)
    grid = us.UnstructuredGrid(planes, np.arange(3.0), 3.0, dirichlet_walls=True)
    # NXPE divides all nodes in the x range, wall nodes included
    assert grid.nx - 2 == grid.n_nodes and grid.n_nodes % 4 == 0
    for p in planes:
        assert np.all(p.dual_volumes() > 0)
        p._check_orientation()


def test_gmsh_planes_node_count_without_dirichlet_walls():
    # Without Dirichlet walls all nodes evolve: gmsh_planes rounds the total
    # (not only the non-wall nodes) to multiple_of
    pytest.importorskip("gmsh")
    shapes = [_curved_annulus(shift) for shift in (0.0, 0.03)]
    outers, inners = [o for o, _ in shapes], [i for _, i in shapes]
    planes = us.gmsh_planes(outers, inners, mesh_size=1 / 16, dirichlet_walls=False)
    grid = us.UnstructuredGrid(
            planes, np.arange(2.0), 2.0, multiple_of=1, dirichlet_walls=False
        )
    assert grid.n_interior == planes[0].n_nodes
    assert grid.n_interior % 4 == 0


def test_node_count_not_multiple_only_warns():
    # A node count that is not a multiple of multiple_of only restricts NXPE:
    # the grid is built, with a warning listing the valid NXPE
    pol = strip(nR=5, nZ=5)  # 25 nodes
    with pytest.warns(UserWarning, match="NXPE in \\[1, 5, 25\\]"):
        grid = us.UnstructuredGrid(
            pol, np.array([0.0]), 1.0, multiple_of=4,
            dirichlet_walls=False,
        )
    assert grid.n_interior == 25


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


def test_lsq_eval_offsets_exact():
    # Polynomial evaluation weights reproduce polynomials of the fit order
    pol = us.UnstructuredPoloidalGrid.slab(
        12, 12, 1.0, 1.0, jitter=0.2, jitter_dirs="rz", periodic_R=False, seed=3
    )
    rng = np.random.default_rng(1)
    targets = np.column_stack((rng.uniform(0.3, 0.7, 20), rng.uniform(0.3, 0.7, 20)))
    offsets = rng.uniform(-0.05, 0.05, (20, 2, 2))
    fit = pol.lsq_weights(targets, order=4, eval_offsets=offsets)
    inds, w_eval = fit.inds, fit.at_offsets

    def poly(R, Z):
        return 1 + R - 2 * Z + R**2 * Z - 3 * Z**4 + R**3 * Z

    vals = poly(pol.R, pol.Z)[inds]
    got = np.einsum("mqk,mk->mq", w_eval, vals)
    pts = targets[:, None, :] + offsets
    assert np.allclose(got, poly(pts[..., 0], pts[..., 1]), atol=1e-10)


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


def test_map_interpolation_amplification():
    # The parallel-map weights must not amplify much: large sum|w| spreads
    # grid-scale noise into stiff parallel conduction (more solver steps)
    from scipy.sparse import csr_matrix

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, data, _ = us.make_test_grid("bout_mms", 16)
    for name in ("forward", "backward"):
        nl = data[f"n_{name}_legs"]
        w = csr_matrix(
            (data[f"{name}_weights"], data[f"{name}_columns"], data[f"{name}_rows"]),
            shape=(nl, data["total_cells"]),
        )
        amp = np.asarray(abs(w).sum(axis=1)).ravel()
        interior = np.diff(w.indptr) > 1  # not boundary (single-entry) legs
        assert np.median(amp[interior]) < 1.7, np.median(amp[interior])
        assert amp.max() < 4.0, amp.max()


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


def test_grid_generation_memory():
    # Grid generation competes for memory with simulations; keep the peak
    # memory of a test-grid build bounded.
    # VmHWM of the child process (ru_maxrss would include the pytest
    # parent's high-water mark, which Linux keeps across exec)
    import subprocess
    import sys

    if not Path("/proc/self/status").exists():
        pytest.skip("needs /proc/self/status")
    code = (
        "import warnings\n"
        "warnings.simplefilter('ignore')\n"
        "from zoidberg import unstructured as us\n"
        "us.make_test_grid('bout_mms', 16, k2=True)\n"
        "line = [l for l in open('/proc/self/status') if l.startswith('VmHWM')][0]\n"
        "print(int(line.split()[1]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    peak_mb = int(out.stdout.split()[-1]) / 1024
    assert peak_mb < 1024, f"peak memory {peak_mb:.0f} MB"


def test_grid_generation_memory_scaling():
    # Peak memory of grid generation per cell, at two sizes, in fresh
    # processes (VmHWM minus the resident memory after the imports). The
    # perpendicular-operator assembly works plane by plane and the
    # least-squares fits in blocks, so the peak is about 34 kB per cell
    # (before: 77 kB per cell, 4.0 GB for the 3 mm Dommaschk grid) and
    # does not grow faster than the number of cells.
    import subprocess
    import sys

    if not Path("/proc/self/status").exists():
        pytest.skip("needs /proc/self/status")
    code = (
        "import sys, warnings\n"
        "warnings.simplefilter('ignore')\n"
        "from zoidberg import unstructured as us\n"
        "def st(key):\n"
        "    return [int(l.split()[1]) for l in open('/proc/self/status')\n"
        "            if l.startswith(key)][0]\n"
        "base = st('VmRSS')\n"
        "_, data, _ = us.make_test_grid('bout_mms_cyl_sheared', int(sys.argv[1]),\n"
        "                               k2=True)\n"
        "print(int(data['total_cells']), st('VmHWM') - base)\n"
    )
    per_cell = {}
    for n in (16, 24):
        out = subprocess.run(
            [sys.executable, "-c", code, str(n)],
            capture_output=True,
            text=True,
            check=True,
        )
        cells, kb = (int(v) for v in out.stdout.split()[-2:])
        per_cell[n] = kb / cells
    assert max(per_cell.values()) < 50.0, per_cell
    assert per_cell[24] < 1.2 * per_cell[16], per_cell


def test_lsq_blocks_and_repeated_targets_identical():
    # lsq_weights solves each target independently: processing the targets
    # in blocks and fitting repeated targets once give the same weights
    pol = us.UnstructuredPoloidalGrid.slab(
        12, 12, 1.0, 1.0, jitter=0.2, jitter_dirs="rz", seed=3
    )
    rng = np.random.default_rng(1)
    targets = pol.dof[rng.integers(0, pol.n_nodes, 300)]  # many repeats
    offsets = 0.05 * rng.standard_normal((300, 2, 2))
    kwargs = {"order": 3, "gradient": True, "eval_offsets": offsets}
    ref = pol.lsq_weights(targets, **kwargs)
    pol.lsq_block_size = 37
    blocked = pol.lsq_weights(targets, **kwargs)
    # One target at a time (no blocks, no repeats)
    single = [
        pol.lsq_weights(t[None], order=3, gradient=True, eval_offsets=o[None])
        for t, o in zip(targets, offsets)
    ]
    for i in range(5):
        assert np.array_equal(ref[i], blocked[i])
        assert np.array_equal(ref[i], np.concatenate([s[i] for s in single]))
    # fallback and snapped
    assert ref[5:] == blocked[5:]


def test_parallel_planes_identical():
    # dagp_unstructured and the K2 traces with worker processes give the same
    # arrays
    planes = [
        us.UnstructuredPoloidalGrid.slab(
            8, 8, 1.0, 1.0, jitter=0.2, jitter_dirs="z", seed=20 + j
        )
        for j in range(4)
    ]
    field = zbfield.Slab(Bz=0.05, Bzprime=0.1)
    results = []
    for processes in (1, 3):
        _, data, _ = us.make_unstructured_grid(
            None, planes, field, ny=4, Ly=1.0, processes=processes, k2=True,
            dirichlet_walls=False,
        )
        results.append(data)
    assert results[0].keys() == results[1].keys()
    for key in results[0]:
        assert np.array_equal(np.asarray(results[0][key]), np.asarray(results[1][key]))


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


@pytest.mark.parametrize("processes", [1, 2])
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
    # Every object on its own (as before planes with the same data were found)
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


# ----------------------------------------------------------------------
# K2: flux-reconstructed conservative parallel half-divergences


def _csr_from(data, name, shape):
    from scipy.sparse import csr_matrix

    return csr_matrix(
        (data[f"{name}_weights"], data[f"{name}_columns"], data[f"{name}_rows"]),
        shape=shape,
    )


def _support_half_divergences(data):
    """Div_minus and Div_plus of BOUT++'s PetscOperators::getParallel,
    rebuilt from the grid variables (unit leg weights)."""
    from scipy.sparse import csr_matrix, diags

    nc = int(data["total_cells"])
    cn = data["cell_number"][..., 0]
    dl_f = (data["dy"] * np.sqrt(data["g_22"]))[..., 0]
    dV_f = (data["dy"] * data["dagp_us_volume"])[..., 0]
    dl, dV = np.zeros(nc), np.zeros(nc)
    for numbers in (cn, data["forward_cell_number"][..., 0]):
        m = numbers >= 0
        dl[numbers[m]], dV[numbers[m]] = dl_f[m], dV_f[m]
    m = data["backward_cell_number"][..., 0] >= 0
    dl[data["backward_cell_number"][..., 0][m]] = dl_f[m]
    dV[data["backward_cell_number"][..., 0][m]] = dV_f[m]
    out = {}
    for name, sign in (("forward", 1), ("backward", -1)):
        nl = int(data[f"n_{name}_legs"])
        F = _csr_from(data, name, (nl, nc))
        rows, cols = [], []
        for kind in ("interior", "boundary"):
            legs = data[f"{name}_leg_{kind}_number"][..., 0]
            m = (legs >= 0) & (cn >= 0)
            rows.append(legs[m])
            cols.append(cn[m])
        inj = csr_matrix(
            (np.ones(nl), (np.concatenate(rows), np.concatenate(cols))), shape=(nl, nc)
        )
        interp = 0.5 * (F + inj)
        grad = diags(sign / (interp @ dl)) @ (F - inj)
        out[name] = (diags(-1 / dV) @ grad.T @ diags(interp @ dV)).tocsr()
    return out, dV


def test_k2_overlap_partition_and_moments():
    # The pieces of the dual cells with the pulled-back destination cells
    # (another mesh, sheared) tile both planes exactly, and the polygon
    # moments integrate quadratics exactly
    def plane(n, seed):
        return us.UnstructuredPoloidalGrid.slab(
            n,
            n + 2,
            1.0,
            1.0,
            jitter=0.2,
            jitter_dirs="rz",
            seed=seed,
            periodic_R=False,
            periodic_Z=True,
            r_on_walls=True,
        )

    src, dst = plane(10, 3), plane(11, 4)
    td, od = us_par._dual_triangles(dst)
    td = td.copy()
    td[..., 1] -= 0.13 + 0.3 * td[..., 0]  # affine, area-preserving shear
    o, k, mom, contains, pulled = us_par._k2_pieces(src, td, od)
    A_src = us_par._k2_cell_moments(src)[:, 0]
    assert np.allclose(np.bincount(o, mom[:, 0]), A_src, rtol=1e-12, atol=0)
    assert np.allclose(np.bincount(k, mom[:, 0]), dst.dual_volumes(), rtol=1e-12)
    assert np.allclose(pulled, dst.dual_volumes(), rtol=1e-12)
    # Every source dof lies in (at least) one of its pieces
    assert np.all(np.bincount(o, contains) >= 1)
    # Moments against a 3-point (degree-2 exact) rule on random triangles
    rng = np.random.default_rng(0)
    T = rng.standard_normal((50, 3, 2))
    T[us_par._tri_area_signed(T) < 0] = T[us_par._tri_area_signed(T) < 0][:, ::-1]
    P = np.concatenate([T, np.repeat(T[:, :1], 6, axis=1)], axis=1)
    m = us_par._poly_moments(P)
    A = us_par._tri_area_signed(T)
    q = 0.5 * (T + np.roll(T, -1, axis=1))  # edge midpoints
    x, y = q[..., 0], q[..., 1]
    for col, f in enumerate((x**0, x, y, x * x, x * y, y * y)):
        assert np.allclose(m[:, col], A * f.mean(axis=1), rtol=1e-12, atol=1e-14)


def test_k2_reconstruction_exact():
    # Quadratic (linear) flux reconstructions reproduce quadratic (linear)
    # densities; cells without an interior leg are excluded from every stencil
    pol = strip(nR=8, nZ=24)
    cand = np.ones(pol.n_nodes, dtype=bool)
    cand[pol.R < pol.R.min() + 1e-9] = False
    for order in (1, 2):
        nb, P, used = us_par._k2_reconstruction(pol, cand, order)
        assert np.all(used[cand] == order) and np.all(used[~cand] == -1)
        assert np.all(cand[nb[cand]])
        assert us_par._k2_check_reconstruction(pol, nb, P, used) < 1e-12


def test_k2_order0_equals_support_operator():
    # Convention check: with a straight field (injection maps, identity
    # pull-back) the constant reconstruction gives exactly BOUT++'s
    # Div_minus / Div_plus, including the boundary legs of a y-bounded grid
    pol = strip(nR=8, nZ=8)
    field = zbfield.Slab(By=1.0, Bz=0.0, Bzprime=0.0)
    _, data, stats = us.make_unstructured_grid(
        None, pol, field, ny=4, Ly=10.0, yperiodic=False, k2_order=0, k2=True,
        dirichlet_walls=False,
    )
    assert stats["k2"]["order"] == 0
    so, _ = _support_half_divergences(data)
    nc = int(data["total_cells"])
    for name in ("forward", "backward"):
        nl = int(data[f"n_{name}_legs"])
        assert np.any(data[f"{name}_leg_boundary_number"] >= 0)
        D = _csr_from(data, f"k2_{name}", (nc, nl))
        diff = abs(D - so[name]).max()
        assert diff <= 1e-13 * abs(so[name]).max(), name


def _k2_apply(
    data, ycoords, Q, end_face=False, boundary_legs=False, planar_area=None
):
    """Apply k2_forward / k2_backward to the leg flux q_l = Q(R, Z, y) at the
    source unknown of every leg; returns per direction (plane index, R, Z,
    dl, y of the plane, D q, |D| |q|) on the cells of the planes.
    ``end_face=True``: q_l = Q dl+-_l / dy instead, with the leg spacing
    dl+- = (dl_source + Interp(dl)) / 2 of BOUT++ (from the parallel-map
    stencils of the file), so that the flux density through the end faces
    of the tubes, q dy / dl+- (V_tube = dV = dy A), is Q itself.
    With ``planar_area`` (per row of the cell arrays; cylinders, where
    dV = dy dagp_us_volume is not dy A) q_l = Q dl+-_l A / dV instead.
    ``boundary_legs=False``: every cell must have an interior leg;
    otherwise boundary legs carry no flux (their rows are not exact).

    Limitation: dl+- is rebuilt from the file's parallel-map stencils and
    g_22 (and A, dV from the file / the plane geometry), the same inputs
    K2 uses, so an error in those inputs cancels here; they are checked by
    other tests (maps, metric, volumes), not by the K2 tests."""
    from scipy.sparse import csr_matrix

    nc = int(data["total_cells"])
    cn = data["cell_number"][..., 0]
    R, Z = data["R"][..., 0], data["Z"][..., 0]
    dy = data["dy"][..., 0]
    dl = (data["dy"] * np.sqrt(data["g_22"]))[..., 0]
    y = np.broadcast_to(np.asarray(ycoords)[None, :], cn.shape)
    plane = np.broadcast_to(np.arange(cn.shape[1])[None, :], cn.shape)
    m = cn >= 0
    dl_cell = np.zeros(nc)
    dl_cell[cn[m]] = dl[m]
    out = {}
    for name in ("forward", "backward"):
        nl = int(data[f"n_{name}_legs"])
        legs = data[f"{name}_leg_interior_number"][..., 0]
        if not boundary_legs:
            assert np.all((legs >= 0) == m)
        mi = m & (legs >= 0)
        q = Q(R[mi], Z[mi], y[mi])
        if end_face:
            F = _csr_from(data, name, (nl, nc))
            inj = csr_matrix((np.ones(mi.sum()), (legs[mi], cn[mi])), shape=(nl, nc))
            dl_leg = 0.5 * (F + inj) @ dl_cell
            q = q * dl_leg[legs[mi]] / dy[mi]
            if planar_area is not None:
                q = q * planar_area[mi] / data["dagp_us_volume"][..., 0][mi]
        q_leg = np.zeros(nl)
        q_leg[legs[mi]] = q
        D = _csr_from(data, f"k2_{name}", (nc, nl))
        Dq = (D @ q_leg)[cn[m]]
        scale = (abs(D) @ abs(q_leg))[cn[m]]
        out[name] = (plane[m], R[m], Z[m], dl[m], y[m], Dq, scale)
    return out


def _k2_check_invariant(data, yc, Ly, P, h, factor, Lz=1.0, keep=None, **kw):
    """Check D_f q = (h_j - h_{j-1}) factor and D_b q = (h_{j+1} - h_j)
    factor for the end-face density Q = P + h(y) (see _k2_apply), P a
    field-line invariant that is periodic in neither y nor z. P is
    evaluated with unwrapped coordinates for two y cuts (k = 0, ny/2:
    planes j < k get y + Ly) and three z cuts (c = 0, Lz/3, 2 Lz/3: z in
    [c, c + Lz)); per evaluation the rows fed across the y cut and those
    with (z - c) mod Lz outside (0.3, 0.7) Lz are skipped. Every row (of
    ``keep``) is checked at least once, including the rows fed across the
    periodic y and z seams. Tolerance: 1e-10 of max |D| |q|."""
    ny = len(yc)
    checked = {}
    for k in (0, ny // 2):
        yu = yc + Ly * (np.arange(ny) < k)
        for cz in (0.0, Lz / 3, 2 * Lz / 3):

            def Q(x, z, y, cz=cz):
                return P(x, cz + (z - cz) % Lz, y) + h(y)

            res = _k2_apply(data, yu, Q, end_face=True, **kw)
            for name in ("forward", "backward"):
                j, _R, Z, _dl, y, Dq, scale = res[name]
                if name == "forward":
                    expected = (h(y) - h(yc[(j - 1) % ny])) * factor
                    sel = j != k
                else:
                    expected = (h(yc[(j + 1) % ny]) - h(y)) * factor
                    sel = j != (k - 1) % ny
                zr = (Z - cz) % Lz
                sel &= (zr > 0.3 * Lz) & (zr < 0.7 * Lz)
                if keep is not None:
                    sel &= keep
                err = np.abs(Dq - expected)[sel]
                tol = 1e-10 * scale.max()
                assert err.max() <= tol, (name, k, cz, err.max(), tol)
                checked[name] = checked.get(name, 0) | sel
    for name, sel in checked.items():
        assert np.all(sel if keep is None else sel[keep]), name


def test_k2_exact_for_tube_invariant_fluxes():
    # Analytic K2 answer on the slab of the MMS tests (affine field-line
    # maps z -> z + (Bz + Bz' x) dy, x fixed, so the pulled-back cells are
    # exact and the quadratic reconstruction is exact for quadratic
    # densities). With the leg flux q = Q(x_o, y_j) dl+-/dy at the source
    # unknown o (end-face flux density Q, see _k2_apply) and dV = dy A,
    # (D_f q)_c = [int_c Q(y_j) - int_{pull-back of c} Q(y_{j-1})] / dV_c and
    # (D_b q)_c = [int_{push-forward of c} Q(y_{j+1}) - int_c Q(y_j)] / dV_c;
    # with Q = P + h(y), P quadratic and constant along the field lines,
    # P drops out exactly (area-preserving maps): D_f q = (h_j - h_{j-1}) / dy,
    # D_b q = (h_{j+1} - h_j) / dy. Tolerance fixed before the first run
    # (round-off of ~300-term rows, 2 orders of margin): 1e-10 of |D| |q|.
    By, Bz, Bzp, xc = 1.0, 0.05, 0.1, 0.0  # Slab field of the bout_mms family
    grid, data, stats = us.make_test_grid("bout_mms", 16, k2_refine=0, k2=True)
    assert stats["k2"]["order"] == 2 and stats["k2"]["tube_volume"] == "dV"
    ny, Ly = grid.ny, grid.Ly
    yc = np.asarray(grid.ycoords)
    dy = Ly / ny
    assert Ly == 10.0 and ny == 16

    def h(y):
        return np.sin(2 * np.pi * y / Ly + 0.4)

    def alpha(x, z, y):  # field-line label (z unwrapped, y not periodic)
        return z - (Bz + Bzp * (x - xc)) * y / By

    cases = {
        # quadratic in x only
        "x": lambda x, z, y: 1.0 + 6.0 * x - 300.0 * x**2,
        # quadratic in (x, alpha)
        "x-alpha": lambda x, z, y: (
            0.7 * (20 * x) ** 2
            - 0.5 * (20 * x) * alpha(x, z, y)
            + 0.9 * alpha(x, z, y) ** 2
            + 0.3 * (20 * x)
            + 0.2 * alpha(x, z, y)
        ),
    }
    for P in cases.values():
        _k2_check_invariant(data, yc, Ly, P, h, 1 / dy)


class _DriftShearSlabField(zbfield.MagneticField):
    """Slab field B = (c, 1, s x): field lines drift in x and are sheared
    in z, so the maps by one plane are affine and area preserving
    (x -> x + c dy, z -> z + s (x dy + c dy^2 / 2)) while |B| / B_y, and so
    dl = dy sqrt(g_22), changes along the field lines."""

    def __init__(self, c, s):
        self.c, self.s = c, s
        self.attributes = {}

    def Bxfunc(self, x, z, phi):
        return np.full(np.shape(x), self.c)

    def Byfunc(self, x, z, phi):
        return np.ones(np.shape(x))

    def Bzfunc(self, x, z, phi):
        return self.s * np.asarray(x, dtype=float)


def test_k2_exact_with_drifting_field_lines():
    # As test_k2_exact_for_tube_invariant_fluxes, on a field whose lines
    # move in x (dl changes along them, so the leg spacing dl+- of the K2
    # column scale is the BOUT++ interpolated one) and leave the mesh
    # through the x walls: Q = P + h(y), P quadratic in the field-line
    # labels x - c y and z - s x y + s c y^2 / 2, end-face density Q.
    # Checked on the rows whose tubes and stencils stay away from the
    # walls (all z and y, see _k2_check_invariant). Tolerance as there:
    # 1e-10 of |D| |q|.
    c, s = 0.02, 2.0
    pol = us.UnstructuredPoloidalGrid.slab(
        16, 16, 0.1, 1.0, R0=-0.05, Z0=0.0, jitter=0.2, jitter_dirs="z",
        periodic_R=False, periodic_Z=True, seed=7,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid, data, stats = us.make_unstructured_grid(
            None, pol, _DriftShearSlabField(c, s), ny=4, Ly=1.0,
            dirichlet_walls=False, k2=True,
        )
    st = stats["k2"]
    assert st["order"] == 2 and st["refine"] == 0 and st["tube_volume"] == "dV"
    assert st["n_deficit_dst"] > 0  # tubes leave the mesh at the walls
    ny, Ly = grid.ny, grid.Ly
    yc = np.asarray(grid.ycoords)
    dy = Ly / ny
    g22 = data["g_22"][..., 0][data["cell_number"][..., 0] >= 0]
    assert g22.max() - g22.min() > 5e-3  # dl varies by > 0.25 %

    def h(y):
        return np.sin(2 * np.pi * y / Ly + 0.4)

    def P(x, z, y):
        xi = 20 * (x - c * y)
        al = z - s * x * y + 0.5 * s * c * y**2
        return 0.7 * xi**2 - 0.5 * xi * al + 0.9 * al**2 + 0.3 * xi + 0.2 * al

    # walls at |x| = 0.05: drift c dy = 0.005, stencils ~3 cells of 0.00625
    m = data["cell_number"][..., 0] >= 0
    keep = np.abs(data["R"][..., 0][m]) < 0.026
    assert keep.sum() > 100
    _k2_check_invariant(data, yc, Ly, P, h, 1 / dy, keep=keep, boundary_legs=True)


class _AffineShearCylinderField(zbfield.MagneticField):
    """Cylindrical field B_R = 0, B_phi = 1/R, B_Z = (a + b R)/R^2: field
    lines keep R and move in Z by dZ/dphi = R B_Z/B_phi = a + b R, so the
    maps by one plane are affine, area-preserving shears, and the tube
    volume is dV (B_phi/R constant along the legs)."""

    def __init__(self, a, b):
        self.a, self.b = a, b
        self.attributes = {}

    def Bxfunc(self, x, z, phi):
        return np.zeros(np.shape(x))

    def Byfunc(self, x, z, phi):
        return 1.0 / np.asarray(x, dtype=float)

    def Bzfunc(self, x, z, phi):
        x = np.asarray(x, dtype=float)
        return (self.a + self.b * x) / x**2

    def Rfunc(self, x, z, phi):
        return np.asarray(x, dtype=float)


def test_k2_exact_cylinder():
    # The analytic answer of test_k2_exact_for_tube_invariant_fluxes on a
    # cylinder: the annulus planes of bout_mms_cyl_sheared (default
    # unknowns, nodes on the R walls) with a field whose maps are affine
    # shears in Z. With dV = dy dagp_us_volume (integral of R) and A the
    # planar dual area, q = Q dl+-/dy A/dV has end-face density Q, and
    # D_f q = (h_j - h_{j-1}) A_c / dV_c, D_b q = (h_{j+1} - h_j) A_c / dV_c
    # for Q = P + h(y), P quadratic in the field-line labels R and
    # Z - (a + b R) y. Tolerance fixed before the first run, the rule of
    # the slab tests: 1e-10 of |D| |q|.
    a, b = 0.05, 0.04
    pol, _, layout = us.family_spec("bout_mms_cyl_sheared", 16)
    field = _AffineShearCylinderField(a, b)
    grid, data, stats = us.make_unstructured_grid(None, pol, field, **layout, k2=True)
    st = stats["k2"]
    assert st["order"] == 2 and st["refine"] == 0 and st["tube_volume"] == "dV"
    ny, Ly = grid.ny, grid.Ly
    assert ny == 16 and grid.yperiodic
    yc = np.asarray(grid.ycoords)
    dy = Ly / ny
    cn = data["cell_number"][..., 0]
    area = np.zeros(cn.shape)
    for j in range(ny):
        area[grid.node_x, j] = grid.plane(j).dual_volumes()
    m = cn >= 0
    dV = (data["dy"] * data["dagp_us_volume"])[..., 0][m]
    A = area[m]
    assert np.all(A > 0) and np.ptp(dV / (dy * A)) > 0.5  # dV is not dy A

    def h(y):
        return np.sin(2 * np.pi * y / Ly + 0.4)

    def alpha(R, Z, y):
        return Z - (a + b * R) * y

    cases = {
        "R": lambda R, Z, y: 1.0 + 0.6 * (R - 1.5) - 2.0 * (R - 1.5) ** 2,
        "R-alpha": lambda R, Z, y: (
            0.7 * (R - 1.5) ** 2
            - 0.5 * (R - 1.5) * alpha(R, Z, y)
            + 0.9 * alpha(R, Z, y) ** 2
            + 0.3 * (R - 1.5)
            + 0.2 * alpha(R, Z, y)
        ),
    }
    for P in cases.values():
        _k2_check_invariant(data, yc, Ly, P, h, A / dV, planar_area=area)


@pytest.mark.parametrize(
    "family, n",
    [("bout_mms_iso", 32), ("bout_mms_cyl_sheared", 8)],
)
def test_k2_convergence_smooth_flux(family, n):
    # K2 against the exact field-line difference of a smooth periodic leg
    # flux Q: E_c = [Q(x_c, y_j) - Q(M_-(x_c), y_{j-1})] / dl (forward) and
    # [Q(M_+(x_c), y_{j+1}) - Q(x_c, y_j)] / dl (backward), M_-/+ the exact
    # (analytic) field-line maps by one plane, unknowns at the dual-cell
    # centroids. Exact in y, so the error is the perpendicular one,
    # expected O(h^2) (second moments O(dy h^2)/dl, reconstruction
    # O(h^3)/dl, dl ~ h). Fixed before the first run: observed max-norm
    # order on n and 2n >= 1.5.
    if family == "bout_mms_iso":
        Bz, Bzp = 0.05, 0.1  # Slab field (By = 1, xcentre = 0)
        Lz, Rmid, Rhalf = 1.0, 0.0, 0.05

        def shift(R, dy):
            return (Bz + Bzp * R) * dy

    else:
        p = us.BOUT_MMS_CYL_SHEARED
        Lz, Rmid, Rhalf = p["Lz"], p["R0"] + 0.5 * p["Lx"], 0.5 * p["Lx"]

        def shift(R, dy):  # dZ/dphi = R B_Z / B_phi = R^2 B_Z
            return R**2 * (p["Bz0"] + p["Bzprime"] * (R - p["Rc"])) * dy

    errors = {"forward": [], "backward": []}
    for nn in (n, 2 * n):
        grid, data, _ = us.make_test_grid(family, nn, centroid_dofs=True, k2=True)
        ny, Ly = grid.ny, grid.Ly
        yc = np.asarray(grid.ycoords)
        dy = Ly / ny

        def Q(R, Z, y, Ly=Ly):
            xi = (R - Rmid) / Rhalf
            return (
                np.sin(2 * np.pi * Z / Lz + 1.1 * xi) * (1 + 0.5 * np.cos(2 * np.pi * y / Ly))
                + 0.4 * np.cos(2 * np.pi * y / Ly + 0.5) * xi
                + 0.3 * xi**2
            )

        res = _k2_apply(data, yc, Q)
        for name in ("forward", "backward"):
            j, R, Z, dl, y, Dq, _ = res[name]
            if name == "forward":
                E = (Q(R, Z, y) - Q(R, Z - shift(R, dy), yc[(j - 1) % ny])) / dl
            else:
                E = (Q(R, Z + shift(R, dy), yc[(j + 1) % ny]) - Q(R, Z, y)) / dl
            errors[name].append(np.max(np.abs(Dq - E)) / np.max(np.abs(E)))
    for name, (e1, e2) in errors.items():
        order = np.log2(e1 / e2)
        assert order >= 1.5, (family, name, e1, e2, order)


def test_k2_gmsh_walls():
    # Independently meshed gmsh planes with curved Dirichlet walls and a
    # sheared field whose lines cross the walls (boundary legs, tubes that
    # partly leave the mesh, curved images): every column of dV D sums to
    # zero, boundary-leg columns are those of Div_minus / Div_plus, most
    # pair reconstructions are quadratic, and the matrices have one row per
    # cell
    pytest.importorskip("gmsh")
    shapes = [_curved_annulus(shift) for shift in (0.0, 0.03, -0.02)]
    planes = us.gmsh_planes(
        [o for o, _ in shapes], [i for _, i in shapes], mesh_size=1 / 12
    )
    field = us.ShearedCylinderField(0.2, 0.3, 2.0)
    _, data, stats = us.make_unstructured_grid(
        None, planes, field, ny=3, Ly=0.6, dirichlet_walls=True
    )
    st = stats["k2"]
    assert st["refine"] == 1 and st["unique_pairs"] == 6
    assert st["n_deficit_src"] > 0 and st["n_deficit_dst"] > 0
    assert st["order_counts"].get(2, 0) > 0.9 * sum(st["order_counts"].values())
    so, dV = _support_half_divergences(data)
    nc = int(data["total_cells"])
    for name in ("forward", "backward"):
        nl = int(data[f"n_{name}_legs"])
        D = _csr_from(data, f"k2_{name}", (nc, nl))
        colsum = dV @ D
        assert np.max(np.abs(colsum)) <= 1e-12 * np.max(abs(D).T @ dV)
        bnd = data[f"{name}_leg_boundary_number"][..., 0]
        bnd = bnd[bnd >= 0]
        assert len(bnd) > 10
        assert abs(D[:, bnd] - so[name][:, bnd]).max() <= 1e-14 * abs(D).max()
        # Rows only for cells (evolving, Dirichlet wall, boundary virtual)
        assert D.shape[0] == nc


def test_k2_variables_in_grid_file(tmp_path):
    pol = strip(nR=8, nZ=8)
    field = zbfield.Slab(Bz=0.05, Bzprime=0.1)
    us.make_unstructured_grid(
        str(tmp_path / "g.nc"), pol, field, ny=4, Ly=10.0, k2=True,
        dirichlet_walls=False,
    )
    us.make_unstructured_grid(
        str(tmp_path / "n.nc"), pol, field, ny=4, Ly=10.0, k2=False,
        dirichlet_walls=False,
    )
    # Default: K2 only with centroid unknowns (not on this strip)
    us.make_unstructured_grid(
        str(tmp_path / "a.nc"), pol, field, ny=4, Ly=10.0,
        dirichlet_walls=False,
    )
    from boututils.datafile import DataFile

    with DataFile(str(tmp_path / "g.nc")) as f:
        assert int(f["k2_order"]) == 2
        assert int(f["k2_version"]) == us_par.K2_VERSION
        nc, nl = int(f["total_cells"]), int(f["n_forward_legs"])
        for name in ("forward", "backward"):
            rows = f[f"k2_{name}_rows"]
            cols = f[f"k2_{name}_columns"]
            assert len(rows) == nc + 1 and rows[-1] == len(cols)
            assert len(f[f"k2_{name}_weights"]) == len(cols)
            assert cols.min() >= 0 and cols.max() < nl
            for r in range(nc):
                c = cols[rows[r] : rows[r + 1]]
                assert len(np.unique(c)) == len(c)
    for name in ("n.nc", "a.nc"):
        with DataFile(str(tmp_path / name)) as f:
            assert not any(k.startswith("k2_") for k in f.list())


def test_add_k2_to_file(tmp_path):
    # Existing grid files (without K2, or with another order) get the same
    # k2 variables as a fresh build; a grid that does not match is refused
    from boututils.datafile import DataFile

    path = str(tmp_path / "g.nc")
    _, data0, _ = us.make_test_grid("bout_mms", 8, filename=path, k2=False)
    grid, field = us.family_grid("bout_mms", 8)
    for order in (1, 2):
        us.add_k2_to_file(path, grid, field, order=order)
        _, ref, _ = us.make_test_grid("bout_mms", 8, k2_order=order, k2=True)
        with DataFile(path) as f:
            assert int(f["k2_order"]) == order
            for d in ("forward", "backward"):
                for part in ("rows", "columns", "weights"):
                    key = f"k2_{d}_{part}"
                    assert np.array_equal(f[key], ref[key]), key
            assert np.array_equal(f["forward_weights"], data0["forward_weights"])
    other, field = us.family_grid("bout_mms", 8, seed=99)
    with pytest.raises(ValueError):
        us.add_k2_to_file(path, other, field)


def test_k2_tiny_grids():
    # Regression (BOUT-dev test-petsc-operators-unstructured, 5 x 4 nodes,
    # periodic in Z): the nearest points include further periodic images of
    # one node; the stencils must use distinct nodes, and planes with too few
    # nodes for the quadratic fit fall back to smaller stencils or the
    # linear reconstruction
    field = zbfield.Slab(By=1.0, Bz=0.3, Bzprime=0.0)
    for (nR, nZ), order, kw in (
        ((5, 4), 2, {}),
        ((3, 4), 2, {"map_order": 1, "dagp_order": 1, "strict": False}),
        ((2, 4), 1, {"map_order": 1, "dagp_order": 1, "strict": False}),
    ):
        pol = us.UnstructuredPoloidalGrid.slab(
            nR, nZ, 1.0, 1.0, R0=1.5, jitter=0.2, jitter_dirs="z", seed=7
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, data, stats = us.make_unstructured_grid(
                None,
                pol,
                field,
                ny=16,
                Ly=10.0,
                walls_y=True,
                k2=True,
                dirichlet_walls=False,
                **kw,
            )
        st = stats["k2"]
        assert list(st["order_counts"]) == [order], (nR, nZ, st["order_counts"])
        assert st["reconstruction_error"] < 1e-12
        assert "k2_forward_weights" in data


def test_same_plane_twice_gives_the_same_grid():
    """Building the perpendicular operator scales the plane isotropically
    for a while; the plane's search trees must not keep that scaling, or a
    second grid built from the same plane classifies interior field-line end
    points as wall hits."""
    pol = us.UnstructuredPoloidalGrid.slab(
        8, 16, 0.1, 1.0, R0=-0.05, jitter=0.2, seed=1
    )
    field = zbfield.Slab(Bz=0.05, Bzprime=0.1)
    results = []
    for _ in range(2):
        _, data, stats = us.make_unstructured_grid(
            None, pol, field, ny=4, Ly=10.0, k2=False,
            dirichlet_walls=False,
        )
        results.append(
            (stats["forward_hits"], stats["backward_hits"], data["total_cells"])
        )
    assert results[0] == results[1]
    assert pol.in_domain(pol.points).all()


def test_wall_options_keep_wall_nodes_out_of_the_maps():
    # Field lines that cross the walls (constant B_R): map_walls=False keeps
    # the Dirichlet wall nodes out of the parallel-map stencils and the K2
    # deposits, perp_walls=False makes the walls insulating, and
    # near_wall_hits=True makes end points between the last plasma nodes and
    # the wall hits
    class Tilted(zbfield.Slab):
        def __init__(self):
            super().__init__(By=1.0, Bz=0.05, Bzprime=0.0)

        def Bxfunc(self, x, z, phi):
            return np.full(np.shape(x), 0.4)

    pol = us.UnstructuredPoloidalGrid.slab(
        9,
        8,
        1.0,
        1.0,
        R0=1.5,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=3,
        r_on_walls=True,
    )
    pol.walls = (
        np.flatnonzero(np.isclose(pol.R, 1.5)),
        np.flatnonzero(np.isclose(pol.R, 2.5)),
    )
    ny = 6
    grid = us.UnstructuredGrid(
        pol,
        np.linspace(0, 2 * np.pi, ny, endpoint=False),
        2 * np.pi,
        dirichlet_walls=True,
    )
    field = Tilted()
    maps = us.trace_maps(grid, field)
    near = us.trace_maps(grid, field, near_wall_hits=True)
    # Triangles without a wall node (Z periodic: unwrapped at vertex 0)
    on_wall = np.zeros(pol.n_nodes, dtype=bool)
    on_wall[np.concatenate(pol.walls)] = True
    tri = pol.points[pol.triangles]
    tri = tri[:, :1] + pol.minimum_image(tri - tri[:, :1])
    tri = tri[~on_wall[pol.triangles].any(axis=1)]
    for name in ("forward", "backward"):
        hit, hit_near = maps[f"{name}_hit"] != 0, near[f"{name}_hit"] != 0
        assert np.all(hit_near[hit]) and hit_near.sum() > hit.sum()
        # Interior end points lie in a triangle without a wall node, all
        # others are wall hits
        pos = np.column_stack((near[f"{name}_R"].ravel(), near[f"{name}_Z"].ravel()))
        v = pol.minimum_image(pos[:, None] - tri[None, :, 0])
        e1, e2 = tri[None, :, 1] - tri[None, :, 0], tri[None, :, 2] - tri[None, :, 0]
        det = e1[..., 0] * e2[..., 1] - e1[..., 1] * e2[..., 0]
        l1 = (v[..., 0] * e2[..., 1] - v[..., 1] * e2[..., 0]) / det
        l2 = (e1[..., 0] * v[..., 1] - e1[..., 1] * v[..., 0]) / det
        tol = 1e-8
        in_plasma = ((l1 >= -tol) & (l2 >= -tol) & (l1 + l2 <= 1 + tol)).any(axis=1)
        assert np.array_equal(~hit_near.ravel(), in_plasma)
    # Wall cells are numbered after the evolving cells
    n_evolving = int(np.sum(grid.evolving)) * ny
    n_wall = (pol.n_nodes - int(np.sum(grid.evolving))) * ny
    for map_walls in (True, False):
        som, _ = us.som_weights(grid, near, map_walls=map_walls)
        cols = np.concatenate([som["forward_columns"], som["backward_columns"]])
        in_wall = (cols >= n_evolving) & (cols < n_evolving + n_wall)
        assert in_wall.any() == map_walls
        # The K2 tubes deposit into the wall-node rows only with map_walls
        data, _ = us.build_grid_data(
            grid,
            field,
            map_walls=map_walls,
            near_wall_hits=True,
            perp_walls=map_walls,
            k2=True,
        )
        for name in ("k2_forward", "k2_backward"):
            rows = data[f"{name}_rows"]
            weights = data[f"{name}_weights"]
            in_wall = np.zeros(len(weights), dtype=bool)
            in_wall[rows[n_evolving] : rows[n_evolving + n_wall]] = True
            assert np.any(weights[in_wall] != 0) == map_walls
        # Perpendicular fluxes leave the evolving cells only with perp_walls
        dV = np.zeros(int(data["total_cells"]))
        dV[data["cell_number"].ravel()] = data["dagp_us_volume"].ravel()
        rows = np.repeat(
            np.arange(len(data["dagp_us_div_rows"]) - 1),
            np.diff(data["dagp_us_div_rows"]),
        )
        out = np.bincount(
            data["dagp_us_div_columns"],
            weights=data["dagp_us_div_weights"] * dV[rows],
        )
        assert (np.max(np.abs(out)) > 1e-10) == map_walls


def test_field_attributes_in_grid_data():
    # Attributes of the magnetic field (e.g. psi of a GEQDSK equilibrium) are
    # written at the unknowns, as for structured grids
    field = zbfield.Slab(By=1.0, Bz=0.1, Bzprime=0.0)
    field.attributes = {"psi": lambda R, Z, phi: R**2 + Z + phi}
    grid = us.UnstructuredGrid(
        strip(nR=8, nZ=8), np.linspace(0, 1, 4), 4 / 3,
        dirichlet_walls=False,
    )
    data, _ = us.build_grid_data(grid, field, k2=False)
    R, Z = data["R"][..., 0], data["Z"][..., 0]
    y = np.broadcast_to(grid.ycoords, R.shape)
    np.testing.assert_allclose(data["psi"][..., 0], R**2 + Z + y, rtol=1e-14)


def test_gmsh_polygon_walls():
    # Polygon walls (e.g. a vessel contour and a divertor plate from CAD
    # cuts): straight segments, every corner is a wall node, a point closer
    # than 5 % of the mesh size to its neighbour is merged
    pytest.importorskip("gmsh")
    outer = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0005, 1.0], [0.0, 1.0]])
    hole = np.array([[0.4, 0.4], [0.6, 0.45], [0.55, 0.6]])
    pol = us.UnstructuredPoloidalGrid.from_gmsh(
        outer, hole, mesh_size=0.05, polygon=True, centroid_dofs=False
    )
    w_in, w_out = pol.walls
    assert pol.euler_characteristic() == 0
    assert len(w_out) == int(np.ceil(4.001 / 0.05))
    for corners, wall in ((outer[[0, 1, 2, 4]], w_out), (hole, w_in)):
        d = np.linalg.norm(pol.points[wall][None] - corners[:, None], axis=2)
        d = d.min(axis=1)
        assert np.all(d < 1e-12)
    # No wall node next to the merged point
    near = np.hypot(*(pol.points[w_out] - [1.0005, 1.0]).T)
    assert np.sum(near < 0.01) == 1


def _wall_planes(dirichlet_walls):
    pytest.importorskip("gmsh")
    shapes = [_curved_annulus(shift) for shift in (0.0, 0.03)]
    return us.gmsh_planes(
        [o for o, _ in shapes],
        [i for _, i in shapes],
        mesh_size=1 / 16,
        dirichlet_walls=dirichlet_walls,
    )


@pytest.mark.parametrize("planes_walls", [True, False])
def test_dirichlet_walls_mismatch_warns(planes_walls):
    # a mismatch (either way) must not pass silently, and the warning points
    # at the caller
    planes = _wall_planes(planes_walls)
    with pytest.warns(UserWarning, match="dirichlet_walls") as rec:
        us.UnstructuredGrid(
            planes, np.arange(2.0), 2.0, multiple_of=1, dirichlet_walls=not planes_walls
        )
    msg = " ".join(str(w.message) for w in rec)
    assert f"gmsh_planes(dirichlet_walls={planes_walls})" in msg
    assert f"dirichlet_walls={not planes_walls}" in msg
    assert Path(rec[0].filename).name == Path(__file__).name


def test_dirichlet_walls_warning_via_make_unstructured_grid(monkeypatch):
    planes = _wall_planes(True)

    class Stop(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(us, "build_grid_data", stop)  # stop after the grid
    with (
        pytest.warns(UserWarning, match="gmsh_planes\\(dirichlet_walls=True\\)"),
        pytest.raises(Stop),
    ):
        us.make_unstructured_grid(
            None, planes, zbfield.Slab(Bz=0.05, Bzprime=0.1), 2, 2.0,
            dirichlet_walls=False,
        )


def test_planes_not_from_gmsh_planes_are_silent():
    # no marker (planes not made by gmsh_planes, or unpickled without it)
    planes = _wall_planes(True)
    for p in planes:
        p._planes_dirichlet_walls = None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for walls in (True, False):
            us.UnstructuredGrid(
                planes, np.arange(2.0), 2.0, multiple_of=1, dirichlet_walls=walls
            )


@pytest.mark.parametrize("walls", [True, False])
def test_dirichlet_walls_match_is_silent(walls):
    planes = _wall_planes(walls)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        us.UnstructuredGrid(planes, np.arange(2.0), 2.0, dirichlet_walls=walls)


class _TiltedSlab(zbfield.Slab):
    # Constant B_R: field lines cross the walls, also those of the wall nodes
    def __init__(self):
        super().__init__(By=1.0, Bz=0.05, Bzprime=0.0)

    def Bxfunc(self, x, z, phi):
        return np.full(np.shape(x), 0.4)


def _layout_grid(multiple_of=4, dirichlet_walls=True, **kwargs):
    # 9 x 8 nodes, Dirichlet walls at R = 1.5 (8 nodes) and R = 2.5 (8 nodes)
    pol = us.UnstructuredPoloidalGrid.slab(
        9,
        8,
        1.0,
        1.0,
        R0=1.5,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=3,
        r_on_walls=True,
    )
    pol.walls = (
        np.flatnonzero(np.isclose(pol.R, 1.5)),
        np.flatnonzero(np.isclose(pol.R, 2.5)),
    )
    return us.UnstructuredGrid(
        pol,
        np.linspace(0, 2 * np.pi, 4, endpoint=False),
        2 * np.pi,
        dirichlet_walls=dirichlet_walls,
        multiple_of=multiple_of,
        **kwargs,
    )


def test_grid_interior_is_deprecated_alias_of_evolving():
    grid = _layout_grid()
    assert not grid.evolving.all() and grid.n_interior == grid.evolving.sum()
    with pytest.warns(DeprecationWarning, match="use UnstructuredGrid.evolving"):
        assert grid.interior is grid.evolving


@pytest.mark.parametrize("placement", ["spread", "ends"])
def test_wall_layout_contract(placement):
    # wall_layout = 1, the only layout: all nodes inside the x range
    # (MXG = 1), walls spread over x (or at the two ends), wall_node and the
    # version key written, walls numbered after the evolving cells, never
    # parallel boundary points.
    field = _TiltedSlab()
    g1 = _layout_grid(wall_placement=placement)
    d1, _ = us.build_grid_data(g1, field, k2=True)
    pol = g1.plane(0)
    n_in, n_out = len(pol.walls[0]), len(pol.walls[1])
    assert n_in == n_out == 8
    assert g1.MXG == d1["MXG"] == 1
    assert g1.nx == pol.n_nodes + 2 and g1.n_interior == pol.n_nodes - 16
    assert d1["wall_layout"] == 1
    assert any(k.startswith("k2_") for k in d1)
    ny = g1.ny
    # wall_node: 0 evolving, 1 inner, 2 outer, -1 padding; consistent with
    # cell_number (walls are numbered after the evolving cells)
    wn, cn = d1["wall_node"], d1["cell_number"]
    assert wn.shape == g1.shape and np.issubdtype(wn.dtype, np.integer)
    assert np.all(wn[[0, -1]] == -1) and np.all(cn[[0, -1]] == -1)
    assert np.all(wn[1:-1] >= 0) and np.all(cn[1:-1] >= 0)
    assert np.all(wn[g1.node_x[pol.walls[0]]] == 1)
    assert np.all(wn[g1.node_x[pol.walls[1]]] == 2)
    assert np.all(wn[g1.node_x[g1.evolving]] == 0)
    n_evolving = g1.n_interior * ny
    assert np.array_equal(wn[1:-1] > 0, cn[1:-1] >= n_evolving)
    # Every cell exactly once
    assert np.array_equal(np.sort(cn[1:-1].ravel()), np.arange(pol.n_nodes * ny))
    if placement == "ends":
        # Walls at the two ends of the x order
        assert np.all(wn[1 : 1 + n_in] == 1) and np.all(wn[-1 - n_out : -1] == 2)
    else:
        # Walls between the evolving nodes, inner and outer mixed
        kinds = wn[1:-1, 0]
        assert kinds[0] == 0 and kinds[-1] == 0
        assert np.any(kinds[: len(kinds) // 2] == 2)
        assert np.any(kinds[len(kinds) // 2 :] == 1)

    # xt_prime sentinels: evolving nodes by their traced hits, wall nodes at
    # their own index although their field lines hit the walls too (never
    # parallel-boundary points)
    maps = us.trace_maps(g1, field)
    walls = ~g1.evolving
    for name in ("forward", "backward"):
        hit = maps[f"{name}_hit"]
        x1 = d1[f"{name}_xt_prime"][g1.node_x, :, 0]
        own1 = x1 == g1.node_x[:, None]
        assert np.array_equal(own1[~walls], hit[:, ~walls].T == 0)
        assert np.array_equal(x1[~walls] == -1, hit[:, ~walls].T < 0)
        assert np.array_equal(x1[~walls] == g1.nx, hit[:, ~walls].T > 0)
        assert np.any(~own1[~walls])  # evolving nodes hit the walls
        assert np.any(hit[:, walls] != 0)  # and so do wall nodes
        assert np.all(own1[walls])


def test_wall_layout_node_count_hints():
    # NXPE must divide all nodes in the x range, wall nodes included (72)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _layout_grid(multiple_of=3)
    with pytest.warns(UserWarning, match="72 nodes") as rec:
        _layout_grid(multiple_of=7)
    msg = str(rec[0].message)
    assert "[1, 2, 3, 4, 6, 8, 9, 12, 18, 24, 36, 72]" in msg
    assert "multiple_of=7" in msg


def test_removed_keywords_refused():
    # wall_layout, MXG and MYG are not arguments (there is one layout, with
    # one guard cell): passing them is an error at every entry point
    pol = strip(nR=8, nZ=8)
    field = zbfield.Slab(Bz=0.05, Bzprime=0.1)
    for name in ("wall_layout", "MXG", "MYG"):
        with pytest.raises(TypeError, match=name):
            us.UnstructuredGrid(pol, np.array([0.0]), 1.0, **{name: 1})
    # The options after walls_y are keyword-only: the former positions of
    # MXG and MYG are not taken as multiple_of and dirichlet_walls
    with pytest.raises(TypeError, match="positional"):
        us.UnstructuredGrid(pol, np.array([0.0]), 1.0, True, False, 1, 1)
    with pytest.raises(TypeError, match="wall_layout"):
        us.make_unstructured_grid(None, pol, field, 2, 2.0, wall_layout=1)
    with pytest.raises(TypeError, match="wall_layout"):
        us.gmsh_planes([None], mesh_size=0.1, wall_layout=1)  # before meshing
    match = "Unknown test-grid family parameters"
    with pytest.raises(ValueError, match=match):
        us.make_test_grid("bout_mms_cyl", 8, wall_layout=1, k2=False)
    with pytest.raises(ValueError, match=match):
        us.family_grid("bout_mms_cyl", 8, wall_layout=1)
    for f in (
        us.UnstructuredGrid,
        us.make_unstructured_grid,
        us.build_grid_data,
        us.gmsh_planes,
        us.make_test_grid,
        us.family_grid,
    ):
        assert not {"wall_layout", "MXG", "MYG"} & set(inspect.signature(f).parameters)
    fields = {f.name for f in dataclasses.fields(us.UnstructuredGrid)}
    assert not {"wall_layout", "MXG", "MYG"} & fields
    assert us.UnstructuredGrid.MXG == us.UnstructuredGrid.MYG == 1


@pytest.mark.parametrize("dirichlet_walls", [True, False])
def test_wall_layout_written_to_file(tmp_path, dirichlet_walls):
    # Every grid, also one without walls, gets wall_layout = 1, MXG = 1,
    # MYG = 1 and wall_node (all 0 in the x range without walls)
    from boututils.datafile import DataFile

    field = _TiltedSlab()
    grid = _layout_grid(dirichlet_walls=dirichlet_walls)
    data, _ = us.build_grid_data(grid, field, k2=False)
    us.write_unstructured(str(tmp_path / "g.nc"), grid, data)
    with DataFile(str(tmp_path / "g.nc")) as f:
        assert int(f["wall_layout"]) == 1
        assert int(f["MXG"]) == 1 and int(f["MYG"]) == 1
        assert int(f["nx"]) == grid.n_nodes + 2
        wn = np.asarray(f["wall_node"])
        assert np.array_equal(wn, data["wall_node"])
    assert np.all(wn[[0, -1]] == -1)
    if dirichlet_walls:
        assert np.count_nonzero(wn[1:-1] > 0) == 16 * grid.ny
    else:
        assert np.all(wn[1:-1] == 0) and grid.n_interior == grid.n_nodes


def test_gmsh_planes_node_count_wall_layout():
    # gmsh_planes rounds all nodes (the nodes in the x range, wall nodes
    # included) to multiple_of
    pytest.importorskip("gmsh")
    shapes = [_curved_annulus(shift) for shift in (0.0, 0.03)]
    planes = us.gmsh_planes(
        [o for o, _ in shapes],
        [i for _, i in shapes],
        mesh_size=1 / 16,
        multiple_of=8,
    )
    n = planes[0].n_nodes
    n_walls = sum(len(w) for w in planes[0].walls)
    assert n % 8 == 0 and n_walls % 8 != 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        us.UnstructuredGrid(
            planes,
            np.arange(2.0),
            2.0,
            multiple_of=8,
            dirichlet_walls=True,
        )


def test_test_grid_families_wall_layout():
    # make_test_grid and family_grid build layout 1; unknown family
    # parameters are refused instead of being ignored
    grid, data, _ = us.make_test_grid("bout_mms_cyl", 8, k2=False)
    assert data["wall_layout"] == 1 and data["MXG"] == 1 and grid.MXG == 1
    grid, _ = us.family_grid("bout_mms_cyl", 8)
    assert grid.MXG == 1
    with pytest.raises(ValueError, match="Unknown test-grid family parameters"):
        us.make_test_grid("bout_mms", 8, wall_layuot=1, k2=False)


def test_add_k2_to_file_wall_layout(tmp_path):
    # A file without the version key, or with another value, is refused; a
    # layout-1 file gets its k2 variables
    path = str(tmp_path / "g.nc")
    grid, data, _ = us.make_test_grid("bout_mms_cyl", 8, k2=False)
    old = {k: v for k, v in data.items() if k not in ("wall_layout", "wall_node")}
    path0 = str(tmp_path / "g0.nc")
    grid1, field = us.family_grid("bout_mms_cyl", 8)
    for layout, found in (
        (None, "wall_layout is missing"),
        (0, "found wall_layout = 0"),
        (2, "found wall_layout = 2"),
    ):
        us.write_unstructured(
            path0, grid, old if layout is None else old | {"wall_layout": layout}
        )
        match = rf"must have wall_layout = 1 \({found}\); regenerate the file"
        with pytest.raises(ValueError, match=match):
            us.add_k2_to_file(path0, grid1, field)
    us.write_unstructured(path, grid, data)
    us.add_k2_to_file(path, grid1, field)
    from boututils.datafile import DataFile

    with DataFile(path) as f:
        assert int(f["wall_layout"]) == 1 and "k2_forward_rows" in f.list()


# Wall placement: "spread" (default) puts the Dirichlet wall
# nodes at evenly spaced x slots, sorted by their anchor (nearest evolving
# node); "ends" keeps them at the two x ends. Only the x
# positions differ: per node everything is identical.


def _spread_reference(grid):
    """node_x of the "spread" placement, by brute force (independent of the
    KD-tree of the implementation), the anchors of the wall nodes in each
    plane, and the number of wall nodes whose nearest evolving node is tied
    (within the relative tolerance 1e-9)"""
    n = grid.n_nodes
    ev = np.flatnonzero(grid.evolving)
    w = np.flatnonzero(~grid.evolving)
    anchors, ties = [], 0
    for j in range(grid.ny):
        p = grid.plane(j).dof
        d = np.hypot(
            p[w, 0][:, None] - p[ev, 0][None, :], p[w, 1][:, None] - p[ev, 1][None, :]
        )
        near = d <= d.min(axis=1, keepdims=True) * (1 + 1e-9)
        ties += int(np.sum(near.sum(axis=1) > 1))
        anchors.append(np.argmax(near, axis=1))  # lowest evolving index
    anchor = np.sort(np.array(anchors), axis=0)[(grid.ny - 1) // 2]  # lower median
    order = w[np.lexsort((w, grid.wall_kind[w], anchor))]
    slots = np.floor((np.arange(len(w)) + 0.5) * n / len(w)).astype(int)
    node_x = np.empty(n, dtype=int)
    node_x[order] = grid.MXG + slots
    node_x[ev] = grid.MXG + np.setdiff1d(np.arange(n), slots)
    return node_x, np.array(anchors), ties


# Index arrays whose padding cells are -1 (not copies of a node)
_PADDING_MINUS_ONE = (
    "cell_number",
    "wall_node",
    "forward_cell_number",
    "backward_cell_number",
    "forward_leg_interior_number",
    "backward_leg_interior_number",
    "forward_leg_boundary_number",
    "backward_leg_boundary_number",
)


def _assert_padding(grid, data):
    # Padding cells (x = 0, nx - 1): index arrays -1, every other array a
    # copy of the neighbouring node (x = 1, nx - 2); all finite
    nx = grid.nx
    for name, a in data.items():
        a = np.asarray(a)
        if a.ndim != 3 or a.shape[0] != nx:
            continue
        for pad, node in ((0, 1), (nx - 1, nx - 2)):
            if name in _PADDING_MINUS_ONE:
                assert np.all(a[pad] == -1), name
            else:
                assert np.array_equal(a[pad], a[node]), name
                assert np.all(np.isfinite(a[pad])), name


def _assert_same_per_node(grid_a, A, grid_b, B):
    """A and B differ only by the x positions of the nodes: every array not
    indexed by x byte-identical, every x-indexed array identical per node
    (``*_xt_prime``: own x index, or the same sentinel), padding as
    specified. Returns the numbers of byte-identical and per-node arrays."""
    assert set(A) == set(B)
    nx = grid_a.nx
    assert grid_b.nx == nx
    # Per-node mapping, checked against the positions of the unknowns
    xa, xb = grid_a.node_x, grid_b.node_x
    for g, D in ((grid_a, A), (grid_b, B)):
        for j in range(g.ny):
            assert np.array_equal(D["R"][g.node_x, j, 0], g.plane(j).dof[:, 0])
            assert np.array_equal(D["Z"][g.node_x, j, 0], g.plane(j).dof[:, 1])
    exact = per_node = 0
    for name in sorted(A):
        if name == "wall_placement":
            continue
        a, b = np.asarray(A[name]), np.asarray(B[name])
        assert a.dtype == b.dtype and a.shape == b.shape, name
        if a.ndim == 3 and a.shape[0] == nx:
            if name.endswith("xt_prime"):
                own_a = a[xa] == xa[:, None, None]
                own_b = b[xb] == xb[:, None, None]
                assert np.array_equal(own_a, own_b), name
                assert np.array_equal(a[xa][~own_a], b[xb][~own_b]), name
            else:
                assert np.array_equal(a[xa], b[xb], equal_nan=True), name
            per_node += 1
        else:
            assert a.tobytes() == b.tobytes(), name
            exact += 1
    _assert_padding(grid_a, A)
    _assert_padding(grid_b, B)
    return exact, per_node


def _gmsh_wall_planes(mesh_size=1 / 12):
    # Three distinct planes (curved annulus, shifted walls)
    shapes = [_curved_annulus(shift) for shift in (0.0, 0.03, -0.02)]
    return us.gmsh_planes(
        [o for o, _ in shapes], [i for _, i in shapes], mesh_size=mesh_size
    )


def _assert_spread(grid):
    ref, _, _ = _spread_reference(grid)
    assert grid.walls_spread
    assert np.array_equal(grid.node_x, ref)
    wn = np.zeros(grid.nx, dtype=int)
    wn[grid.node_x] = grid.wall_kind
    n_walls = int(np.sum(~grid.evolving))
    if 2 * n_walls < grid.n_nodes:
        # Not at the two ends; the padding copies evolving nodes
        assert wn[1] == 0 and wn[-2] == 0


def test_wall_placement_slab_same_per_node():
    field = _TiltedSlab()
    g_e = _layout_grid(wall_placement="ends")
    g_s = _layout_grid()
    assert g_s.wall_placement == "spread" and g_e.wall_placement == "ends"
    assert not np.array_equal(g_e.node_x, g_s.node_x)
    _assert_spread(g_s)
    d_e, _ = us.build_grid_data(g_e, field, k2=True)
    d_s, _ = us.build_grid_data(g_s, field, k2=True)
    assert d_e["wall_placement"] == 0 and d_s["wall_placement"] == 1
    assert any(k.startswith("k2_") for k in d_s)
    exact, per_node = _assert_same_per_node(g_e, d_e, g_s, d_s)
    assert exact > 40 and per_node > 40


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"map_walls": False, "near_wall_hits": True},
        {"perp_walls": False},
    ],
)
def test_wall_placement_gmsh_same_per_node(options):
    # Three distinct planes (anchor = lower median over the planes), K2, the
    # wall options
    pytest.importorskip("gmsh")
    planes = _gmsh_wall_planes()
    field = us.ShearedCylinderField(0.2, 0.3, 2.0)
    out = {}
    for placement in ("ends", "spread"):
        grid, data, stats = us.make_unstructured_grid(
            None, planes, field, ny=3, Ly=0.6, wall_placement=placement, **options
        )
        assert stats["k2"] is not None
        out[placement] = grid, data
    _assert_spread(out["spread"][0])
    # The planes differ, so the anchors may differ between the planes
    exact, per_node = _assert_same_per_node(*out["ends"], *out["spread"])
    assert exact > 40 and per_node > 40


def test_wall_placement_without_dirichlet_walls():
    # Without Dirichlet walls the placement changes nothing: nothing is
    # spread, so also the integer is 0
    field = _TiltedSlab()
    g_e = _layout_grid(dirichlet_walls=False, wall_placement="ends")
    g_s = _layout_grid(dirichlet_walls=False)
    assert not g_e.walls_spread and not g_s.walls_spread
    d_e, _ = us.build_grid_data(g_e, field, k2=True)
    d_s, _ = us.build_grid_data(g_s, field, k2=True)
    assert d_e["wall_placement"] == 0 and d_s["wall_placement"] == 0
    assert set(d_e) == set(d_s)
    for k in d_e:
        a, b = np.asarray(d_e[k]), np.asarray(d_s[k])
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), k


def test_wall_placement_balance():
    # Every valid NXPE (divisor of n_nodes): the evolving nodes and the wall
    # nodes per x-chunk differ by at most 1, and no chunk holds only walls
    # (as long as there is at least one evolving node per chunk on average)
    pytest.importorskip("gmsh")
    planes = _gmsh_wall_planes(1 / 16)
    grids = {
        p: us.UnstructuredGrid(
            planes, np.arange(3.0) * 0.2, 0.6, wall_placement=p, multiple_of=1
        )
        for p in ("ends", "spread")
    }
    n = grids["spread"].n_nodes
    n_ev = grids["spread"].n_interior
    assert 0 < n - n_ev < n_ev
    checked = 0
    for placement, grid in grids.items():
        wn = np.zeros(n, dtype=int)
        wn[grid.node_x - grid.MXG] = grid.wall_kind
        for nxpe in [d for d in range(2, n + 1) if n % d == 0]:
            ev = np.sum(wn.reshape(nxpe, -1) == 0, axis=1)
            wall = np.sum(wn.reshape(nxpe, -1) > 0, axis=1)
            if placement == "ends":
                if nxpe == 4:
                    # The reference: today's placement is unbalanced
                    assert ev.max() - ev.min() > 1
                continue
            assert ev.max() - ev.min() <= 1, nxpe
            assert wall.max() - wall.min() <= 1, nxpe
            if n_ev >= nxpe:
                assert ev.min() >= 1, nxpe
            checked += 1
    assert checked >= 4


def test_wall_anchor_tie_break():
    # The anchor is the lowest evolving index among the evolving nodes
    # within d_min (1 + 1e-9), whatever the KD-tree returns first
    ev = np.array([[1.0 + 1e-12, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 3.0]])
    walls = np.array([[0.0, 0.0], [0.0, 0.5], [0.0, 2.0], [5.0, 0.0]])
    # (0, 2): equidistant to nodes 1 and 3
    assert list(us._wall_anchors(ev, walls)) == [0, 1, 1, 0]
    # Outside the tolerance the nearest node wins
    ev2 = np.array([[1.0 + 1e-6, 0.0], [0.0, 1.0]])
    assert list(us._wall_anchors(ev2, walls[:1])) == [1]


def test_wall_placement_ties_on_slab():
    # Wall nodes shifted by half a Z spacing are equidistant (to round-off)
    # from two evolving nodes: the placement follows the tie-break (with
    # scipy 1.18 a plain nearest-neighbour query picks other anchors for 7
    # of them); it is deterministic
    pol = us.UnstructuredPoloidalGrid.slab(
        8, 12, 1.0, 1.0, R0=1.5, jitter=0.0, relax=False, r_on_walls=True
    )
    on_wall = np.isclose(pol.R, 1.5) | np.isclose(pol.R, 2.5)
    pol.Z[on_wall] += 0.5 / 12
    pol._check_orientation()
    grid = us.UnstructuredGrid(pol, np.arange(2.0), 2.0)
    _, anchors, ties = _spread_reference(grid)
    assert ties > 0
    ev, w = pol.dof[grid.evolving], pol.dof[~grid.evolving]
    assert np.array_equal(us._wall_anchors(ev, w), anchors[0])
    _assert_spread(grid)
    again = us.UnstructuredGrid(pol, np.arange(2.0), 2.0)
    assert np.array_equal(grid.node_x, again.node_x)


def test_wall_placement_median_of_even_planes():
    # Four distinct planes: the anchor is the lower of the two middle anchors
    pytest.importorskip("gmsh")
    shapes = [_curved_annulus(shift) for shift in (0.0, 0.03, -0.02, 0.015)]
    planes = us.gmsh_planes(
        [o for o, _ in shapes], [i for _, i in shapes], mesh_size=1 / 12
    )
    grid = us.UnstructuredGrid(planes, np.arange(4.0) * 0.2, 0.8)
    _, anchors, _ = _spread_reference(grid)
    lower = np.sort(anchors, axis=0)[1]
    upper = np.sort(anchors, axis=0)[2]
    assert np.any(lower != upper)
    _assert_spread(grid)


def test_wall_placement_kind_before_node_index():
    # Three R columns: every wall node of a Z row has the same anchor (the
    # evolving node between them). The walls marked as inner (kind 1) are
    # the R = max line here, so some inner-wall nodes have a higher node
    # index than the outer-wall node of the same anchor: the sort key
    # (anchor, kind, node index) puts the inner one first
    pol = us.UnstructuredPoloidalGrid.slab(
        3, 8, 1.0, 1.0, R0=1.5, jitter=0.0, relax=False, r_on_walls=True
    )
    inner = np.flatnonzero(np.isclose(pol.R, 2.5))
    outer = np.flatnonzero(np.isclose(pol.R, 1.5))
    pol.walls = (inner, outer)
    grid = us.UnstructuredGrid(pol, np.arange(2.0), 2.0, multiple_of=1)
    _, anchors, _ = _spread_reference(grid)
    w = np.flatnonzero(~grid.evolving)
    anchor = dict(zip(w, anchors[0]))
    assert any(
        anchor[i] == anchor[o] and i > o for i in inner for o in outer
    )
    _assert_spread(grid)


def test_wall_placement_stale_dofs(tmp_path):
    # use_centroid_dofs after building the grid moves the unknowns that the
    # anchors were taken from: refused with a clear message
    def planes():
        return us.UnstructuredPoloidalGrid.slab(
            9, 8, 1.0, 1.0, R0=1.5, jitter=0.2, periodic_R=False, seed=3,
            r_on_walls=True,
        )

    field = _TiltedSlab()
    pol = planes()
    stale = us.UnstructuredGrid(pol, np.arange(2.0), 2.0)
    pol.use_centroid_dofs()
    with pytest.raises(ValueError, match="wall placement is stale"):
        us.build_grid_data(stale, field, k2=False)
    good = planes().use_centroid_dofs()
    grid, data, _ = us.make_unstructured_grid(None, good, field, 2, 2.0, k2=False)
    path = str(tmp_path / "g.nc")
    us.write_unstructured(path, grid, data)
    with pytest.raises(ValueError, match="wall placement is stale"):
        us.add_k2_to_file(path, stale, field)


def test_wall_placement_option(tmp_path):
    from boututils.datafile import DataFile

    for f in (us.make_unstructured_grid, us.family_grid):
        assert inspect.signature(f).parameters["wall_placement"].default == "spread"
    fields = {f.name: f for f in dataclasses.fields(us.UnstructuredGrid)}
    assert fields["wall_placement"].default == "spread"
    with pytest.raises(ValueError, match="wall_placement"):
        _layout_grid(wall_placement="middle")
    # Written to every grid file: 1 spread, 0 ends (and 0 without walls, see
    # test_wall_placement_without_dirichlet_walls)
    for placement, value in (("spread", 1), ("ends", 0)):
        path = str(tmp_path / f"{placement}.nc")
        grid, data, _ = us.make_test_grid(
            "bout_mms_cyl", 8, wall_placement=placement, k2=False
        )
        assert grid.wall_placement == placement
        assert grid.walls_spread == (value == 1)
        us.write_unstructured(path, grid, data)
        with DataFile(path) as f:
            assert int(f["wall_placement"]) == value
    grid, _ = us.family_grid("bout_mms_cyl", 8, wall_placement="ends")
    assert grid.wall_placement == "ends"


def test_add_k2_to_file_wall_placement(tmp_path):
    # add_k2_to_file builds the grid with the file's placement (absent:
    # walls at the ends), whatever the placement of the given grid
    import netCDF4

    grid, field = us.family_grid("bout_mms_cyl", 8)  # spread
    assert grid.wall_placement == "spread"
    for placement, keep in (("spread", True), ("ends", True), ("ends", False)):
        g, data, _ = us.make_test_grid(
            "bout_mms_cyl", 8, wall_placement=placement, k2=True
        )
        k2 = {k: v for k, v in data.items() if k.startswith("k2_")}
        assert k2
        old = {
            k: v
            for k, v in data.items()
            if not k.startswith("k2_") and (keep or k != "wall_placement")
        }
        path = str(tmp_path / f"{placement}{keep}.nc")
        us.write_unstructured(path, g, old)
        us.add_k2_to_file(path, grid, field)
        with netCDF4.Dataset(path) as f:
            assert ("wall_placement" in f.variables) == keep
            for k, v in k2.items():
                assert np.array_equal(np.asarray(f[k][...]), v), k
    assert grid.wall_placement == "spread"  # the caller's grid is unchanged
    # An unknown placement in the file is refused
    g, data, _ = us.make_test_grid("bout_mms_cyl", 8, k2=False)
    data["wall_placement"] = 2
    path = str(tmp_path / "bad.nc")
    us.write_unstructured(path, g, data)
    with pytest.raises(ValueError, match="wall_placement 2"):
        us.add_k2_to_file(path, grid, field)


def test_dirichlet_walls_defaults_are_true():
    # Q-IMPL-1b: all three entry points default to dirichlet_walls=True
    import inspect

    for f in (us.make_unstructured_grid, us.gmsh_planes):
        assert inspect.signature(f).parameters["dirichlet_walls"].default is True
    fields = {f.name: f for f in dataclasses.fields(us.UnstructuredGrid)}
    assert fields["dirichlet_walls"].default is True


def test_gmsh_planes_to_make_unstructured_grid_defaults_are_silent():
    pytest.importorskip("gmsh")
    shapes = [_curved_annulus(shift) for shift in (0.0, 0.03)]
    planes = us.gmsh_planes(
        [o for o, _ in shapes], [i for _, i in shapes], mesh_size=1 / 16
    )
    field = us.ShearedCylinderField(Bz0=0.1, Bzprime=0.1, Rc=1.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        us.make_unstructured_grid(None, planes, field, ny=2, Ly=2.0, k2=False)


def _write_meshio_square(path):
    import meshio

    R, Z = np.meshgrid(np.linspace(1.0, 2.0, 3), np.linspace(0.0, 1.0, 3))
    pts = np.column_stack([R.ravel(), Z.ravel(), np.zeros(9)])
    tri = []
    for j in range(2):
        for i in range(2):
            a = 3 * j + i
            tri += [[a, a + 1, a + 4], [a, a + 4, a + 3]]
    meshio.write(str(path), meshio.Mesh(pts, [("triangle", np.array(tri))]))


def test_from_meshio_warns_without_walls(tmp_path):
    # No walls= -> warn about the min/max R fallback
    path = tmp_path / "square.vtk"
    _write_meshio_square(path)
    with pytest.warns(UserWarning, match="no walls= given"):
        mesh = us.UnstructuredPoloidalGrid.from_meshio(path)
    assert mesh.walls is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mesh = us.UnstructuredPoloidalGrid.from_meshio(
            path, walls=([0, 3, 6], [2, 5, 8])
        )
    assert [list(w) for w in mesh.walls] == [[0, 3, 6], [2, 5, 8]]


def test_from_meshio_periodic_in_R_does_not_warn(tmp_path):
    # A mesh periodic in R has no walls, so no warning about them;
    # periodic in Z only, the min/max R walls still apply and it warns
    path = tmp_path / "square.vtk"
    _write_meshio_square(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mesh = us.UnstructuredPoloidalGrid.from_meshio(path, period_R=1.5)
    assert mesh.walls is None and mesh.period[0] == 1.5
    with pytest.warns(UserWarning, match="no walls= given"):
        us.UnstructuredPoloidalGrid.from_meshio(path, period_Z=1.5)


def test_in_domain_skinny_triangles():
    # A point in a long skinny triangle whose centroid is not among
    # the 12 nearest must still be inside. Reference: scipy's Delaunay.
    from scipy.spatial import Delaunay

    g = np.linspace(0.0, 1.0, 20)
    R, Z = np.meshgrid(g, g)
    pts = np.vstack([np.column_stack([R.ravel(), Z.ravel()]), [[5.0, 0.5]]])
    d = Delaunay(pts)
    mesh = us.UnstructuredPoloidalGrid(pts[:, 0], pts[:, 1], d.simplices)
    assert list(mesh.in_domain([[1.1, 0.5], [0.5, 0.5], [6.0, 0.5]])) == [
        True,
        True,
        False,
    ]
    q = np.random.default_rng(1).uniform([-0.5, -0.5], [5.5, 1.5], (2000, 2))
    assert np.array_equal(mesh.in_domain(q), d.find_simplex(q) >= 0)


def test_add_k2_to_file_grid_id_tmp_and_tolerance(tmp_path, monkeypatch):
    # New grid_id, unique temporary file removed on error, end-point
    # tolerance relative to the node spacing
    import os

    import netCDF4

    path = str(tmp_path / "g.nc")
    us.make_test_grid("bout_mms", 8, filename=path, k2=True)
    grid, field = us.family_grid("bout_mms", 8)

    def ids():
        with netCDF4.Dataset(path) as f:
            return {a: f.getncattr(a) for a in f.ncattrs() if a.endswith("id")}

    before = ids()
    mode = os.stat(path).st_mode
    # An unrelated file with the old fixed temporary name is not touched
    (tmp_path / "g.nc.k2tmp").write_text("keep")
    us.add_k2_to_file(path, grid, field, order=1)
    after = ids()
    assert after["grid_id"] != before["grid_id"]
    assert after["id"] == after["grid_id"]
    assert after["old_grid_id"] == before["grid_id"]
    assert after["old_id"] == before["id"]
    assert os.stat(path).st_mode == mode
    assert (tmp_path / "g.nc.k2tmp").read_text() == "keep"
    assert sorted(os.listdir(tmp_path)) == ["g.nc", "g.nc.k2tmp"]

    # Error while replacing: the temporary file is removed, the file kept
    def fail(*args):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="replace failed"):
        us.add_k2_to_file(path, grid, field, order=2)
    monkeypatch.undo()
    assert sorted(os.listdir(tmp_path)) == ["g.nc", "g.nc.k2tmp"]
    assert (tmp_path / "g.nc.k2tmp").read_text() == "keep"
    assert ids()["grid_id"] == after["grid_id"]

    # End points off by much less than 1e-10 m but more than 1e-10 * h
    h = min(np.min(grid.plane(j).h) for j in range(grid.ny))
    with netCDF4.Dataset(path, "a") as f:
        f["forward_R"][...] = f["forward_R"][...] + 10e-10 * h
    assert 10e-10 * h < 1e-10
    with pytest.raises(ValueError, match="forward_R"):
        us.add_k2_to_file(path, grid, field)


class _RadialDriftField(zbfield.MagneticField):
    """Cylindrical field with B_R = 0.01 (field lines move in R) and
    B_phi = 1 or B_phi = R."""

    def __init__(self, By_is_R):
        self.By_is_R = By_is_R
        self.attributes = {}

    def Bxfunc(self, x, z, phi):
        return np.full(np.shape(x), 0.01)

    def Byfunc(self, x, z, phi):
        x = np.asarray(x, dtype=float)
        return x.copy() if self.By_is_R else np.ones(np.shape(x))

    def Bzfunc(self, x, z, phi):
        return np.full(np.shape(x), 0.1)

    def Rfunc(self, x, z, phi):
        return np.asarray(x, dtype=float)


@pytest.mark.parametrize("By_is_R, expected", [(False, "B"), (True, "dV")])
def test_k2_auto_tube_volume_uses_By_over_R(By_is_R, expected):
    # integral(ds/|B|) = integral(dphi R/B_phi), so "auto" must test
    # B_phi/R, not B_phi: B_phi = 1 varies as B_phi/R along a field line that
    # moves in R ("B"); B_phi = R gives a constant B_phi/R ("dV")
    pol, _, layout = us.family_spec("bout_mms_cyl_sheared", 8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, stats = us.make_unstructured_grid(
            None, pol, _RadialDriftField(By_is_R), **layout, k2=True
        )
    assert stats["k2"]["tube_volume"] == expected


def test_in_domain_graded_mesh_and_far_node():
    # The exact fallback searches each triangle size class within its
    # own radius; graded meshes and a far node stay exact
    from scipy.spatial import Delaunay

    f = np.mgrid[0:0.1:1e-2, 0:1:1e-2].reshape(2, -1).T
    c = np.mgrid[0.1:1.0001:0.1, 0:1.0001:0.1].reshape(2, -1).T
    pts = np.vstack([f, c, [[3.0, 0.5]]])
    d = Delaunay(pts)
    mesh = us.UnstructuredPoloidalGrid(pts[:, 0], pts[:, 1], d.simplices)
    rng = np.random.default_rng(2)
    q = np.vstack(
        [
            rng.uniform([-0.3, -0.3], [3.3, 1.3], (3000, 2)),
            np.column_stack([rng.uniform(-0.02, 0.0, 500), rng.uniform(0, 1, 500)]),
        ]
    )
    assert np.array_equal(mesh.in_domain(q), d.find_simplex(q) >= 0)


def _wall_option_grid(dirichlet_walls, marked=False):
    pol = us.UnstructuredPoloidalGrid.slab(
        9,
        8,
        1.0,
        1.0,
        R0=1.5,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=3,
        r_on_walls=True,
    )
    if marked:
        tol = 1e-9
        pol.walls = (
            np.flatnonzero(pol.R <= pol.R.min() + tol),
            np.flatnonzero(pol.R >= pol.R.max() - tol),
        )
    grid = us.UnstructuredGrid(
        pol, np.array([0.0, 0.5]), 1.0, dirichlet_walls=dirichlet_walls
    )
    return grid, zbfield.Slab(Bz=0.05, Bzprime=0.0)


# (dirichlet_walls, marked walls on the planes)
_WALL_KINDS = {
    "dirichlet_unmarked": (True, False),
    "marked_not_dirichlet": (False, True),
    "dirichlet_marked": (True, True),
    "neither": (False, False),
}


def _wall_run(kind, **options):
    grid, field = _wall_option_grid(*_WALL_KINDS[kind])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        data, _ = us.build_grid_data(grid, field, k2=False, **options)
    return data, w


def _wall_warnings(kind, **options):
    _, w = _wall_run(kind, **options)
    mine = [x for x in w if "has no effect" in str(x.message)
            or "near_wall_hits=True" in str(x.message)]
    return mine


def _same_data(a, b):
    assert a.keys() == b.keys()
    return all(
        np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a
    )


# option -> kinds in which it changes the output
_WALL_EFFECT = {
    "map_walls": ("dirichlet_unmarked", "dirichlet_marked"),
    "near_wall_hits": ("marked_not_dirichlet", "dirichlet_marked"),
    "perp_walls": ("dirichlet_unmarked", "dirichlet_marked"),
}
_WALL_OFF = {"map_walls": False, "near_wall_hits": True, "perp_walls": False}


@pytest.mark.parametrize("kind", list(_WALL_KINDS))
@pytest.mark.parametrize("option", list(_WALL_OFF))
def test_wall_option_warns_exactly_when_without_effect(kind, option):
    # The warning "has no effect" appears if and only if the option leaves
    # the written data unchanged
    base, _ = _wall_run(kind)
    changed, w = _wall_run(kind, **{option: _WALL_OFF[option]})
    effect = not _same_data(base, changed)
    assert effect == (kind in _WALL_EFFECT[option])
    ineffective = [
        x for x in w if f"{option}={_WALL_OFF[option]} has no effect" in str(x.message)
    ]
    assert len(ineffective) == (0 if effect else 1)
    if ineffective:
        assert ineffective[0].filename == __file__  # points at the user's call


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"perp_walls": False},
        {"map_walls": False, "near_wall_hits": True, "perp_walls": False},
    ],
)
def test_wall_options_silent_when_effective(options):
    assert _wall_warnings("dirichlet_marked", **options) == []


def test_tcv_x21_wall_options_silent():
    # Hermes-3 TCV-X21: Dirichlet walls, planes with marked walls,
    # map_walls=False and near_wall_hits=True
    assert _wall_warnings("dirichlet_marked", map_walls=False, near_wall_hits=True) == []


@pytest.mark.parametrize("kind", list(_WALL_KINDS))
def test_wall_options_silent_with_defaults(kind):
    assert _wall_warnings(kind) == []


def test_map_walls_without_near_wall_hits_warns():
    mine = _wall_warnings("dirichlet_marked", map_walls=False)
    assert len(mine) == 1
    assert "near_wall_hits=True" in str(mine[0].message)
    assert mine[0].filename == __file__


@pytest.mark.parametrize("kind", ["marked_not_dirichlet", "neither"])
def test_map_walls_false_without_dirichlet_nodes_warns_once(kind):
    # no Dirichlet nodes: only "has no effect", not also the advice about
    # near_wall_hits
    mine = _wall_warnings(kind, map_walls=False)
    assert len(mine) == 1
    assert "map_walls=False has no effect" in str(mine[0].message)


def test_make_unstructured_grid_wall_warning_points_at_caller():
    grid, field = _wall_option_grid(True, marked=True)
    with pytest.warns(UserWarning, match="near_wall_hits=True") as rec:
        us.make_unstructured_grid(
            None, grid.poloidal if hasattr(grid, "poloidal") else grid.planes[0],
            field, 2, 1.0, k2=False, map_walls=False,
        )
    assert rec[0].filename == __file__


@pytest.mark.parametrize("order", [0, -1])
def test_lsq_weights_order_below_one_refused(order):
    # There is no order-0 fit (it would give all-zero weights)
    pol = periodic_slab()
    with pytest.raises(ValueError, match="order must be at least 1"):
        pol.lsq_weights(np.array([[0.31, 0.47]]), order=order)
    # ... also through the grid options that are passed to lsq_weights
    grid = us.UnstructuredGrid(
        pol, np.array([0.0, 0.5]), 1.0, dirichlet_walls=False
    )
    field = zbfield.Slab(Bz=0.05, Bzprime=0.0)
    for option in ("map_order", "dagp_order", "value_order"):
        with pytest.raises(ValueError, match="order must be at least 1"):
            us.build_grid_data(grid, field, k2=False, **{option: order})


def test_lsq_weights_order_one_still_works():
    # The lowest allowed order: exact for linear functions
    pol = periodic_slab()
    target = np.array([[0.31, 0.47]])
    fit = pol.lsq_weights(target, order=1)
    inds, w = fit.inds, fit.value
    offsets = pol.minimum_image(pol.dof[inds[0]] - target[0])
    assert np.isclose(w.sum(), 1.0)
    assert np.allclose(w[0] @ offsets, 0.0, atol=1e-13)


def test_near_wall_hits_needs_triangles_without_wall_nodes():
    # Three R layers with marked walls, so that every
    # triangle has a wall node and near_wall_hits leaves no plasma triangle
    # (a clear error, not "zero-size array to reduction operation maximum")
    pol = us.UnstructuredPoloidalGrid.slab(
        3,
        8,
        1.0,
        1.0,
        R0=1.5,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=3,
        r_on_walls=True,
    )
    pol.walls = (
        np.flatnonzero(np.isclose(pol.R, 1.5)),
        np.flatnonzero(np.isclose(pol.R, 2.5)),
    )
    grid = us.UnstructuredGrid(pol, np.array([0.0, 0.5]), 1.0, multiple_of=1)
    field = zbfield.Slab(Bz=0.05, Bzprime=0.0)
    with pytest.raises(ValueError, match="near_wall_hits=True.*every triangle"):
        us.trace_maps(grid, field, near_wall_hits=True)
    # Without the option the same grid is traced as before
    maps = us.trace_maps(grid, field)
    assert not maps["forward_hit"].any()


class _NaNOutsideField(_RadialDriftField):
    """:class:`_RadialDriftField` with B_phi = 1 (so that B_phi/R varies
    along the lines), not defined (NaN) outside ``R_min <= R <= R_max``."""

    def __init__(self, R_min, R_max):
        super().__init__(False)
        self.R_min, self.R_max = R_min, R_max

    def Byfunc(self, x, z, phi):
        x = np.asarray(x, dtype=float)
        return np.where((x < self.R_min) | (x > self.R_max), np.nan, 1.0)


def test_k2_auto_tube_volume_refuses_nan():
    # B_phi/R varies along every leg, so "auto" must give
    # "B" (test_k2_auto_tube_volume_uses_By_over_R). A field that is NaN
    # outside the range of the unknowns, where the legs that leave the mesh
    # have their half-step and end points, would mask the test (max of an
    # array with NaN) and give "dV" silently
    pol, _, layout = us.family_spec("bout_mms_cyl_sheared", 8)
    good = _RadialDriftField(False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid, data, _ = us.make_unstructured_grid(None, pol, good, **layout, k2=False)
        maps = us.trace_maps(grid, good)
    R = np.array([grid.plane(j).dof[:, 0] for j in range(grid.ny)])
    field = _NaNOutsideField(R.min(), R.max())
    # In every plane and direction some half-step and end points lie
    # outside, where the field is NaN
    for name in ("forward", "backward"):
        for key in (f"{name}_half_R", f"{name}_R"):
            outside = (maps[key] < R.min()) | (maps[key] > R.max())
            assert np.all(outside.any(axis=1)), key
    with pytest.raises(ValueError, match="tube_volume='auto'.*not finite"):
        us.k2_divergence(grid, field, maps, data)
    # An explicit choice is not affected, and "auto" still works where the
    # field is finite
    for tube_volume, fld in (("B", field), ("dV", field), ("auto", good)):
        _, stats = us.k2_divergence(grid, fld, maps, data, tube_volume=tube_volume)
        assert stats["tube_volume"] == ("B" if tube_volume == "auto" else tube_volume)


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
    beta itself); growing-mode warnings are expected"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return us_perp._plane_dagp(pol, stabilisation=beta, max_stabilisation=beta, **options)


def test_stabilisation_beta_doubles_until_stable():
    # A case that needs beta > its starting value. Unrelaxed
    # jittered mesh with small stencils: the operator with a small beta has
    # growing modes. The reference is the stability of the operator of every
    # beta of the doubling sequence, each built without doubling and judged
    # by numpy's dense eigenvalues: the loop must return the first stable
    # beta of the sequence, and its operator
    pol = us.UnstructuredPoloidalGrid.slab(
        10, 10, 1.0, 1.0, jitter=0.25, jitter_dirs="rz", periodic_R=True,
        periodic_Z=True, seed=3, relax=False,
    )
    n = pol.n_nodes
    options = {"order": 3, "extra": 4, "strict": False}
    tol = 1e-10  # stability_tol of _plane_dagp
    start = 1.0 / 32
    sequence = start * 2.0 ** np.arange(9)  # up to the default cap 8
    max_re = np.array([_max_re_dense(_fixed_beta(pol, b, **options), n) for b in sequence])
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
    # max_stabilisation, with a warning if that operator still grows
    cap = 1.5 * sequence[first - 1]  # allows first - 1, not first
    with pytest.warns(UserWarning, match="still has growing modes"):
        capped = us_perp._plane_dagp(
            pol, stabilisation=start, max_stabilisation=cap, **options
        )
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
    assert tolerant["beta"] == sequence[first_loose]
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
        8, 8, 1.0, 1.0, R0=1.0, jitter=0.2, jitter_dirs="rz", periodic_R=False,
        periodic_Z=True, seed=4, r_on_walls=True,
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


@pytest.mark.parametrize("dirichlet_walls", [True, False])
def test_leg_weights_are_a_partition_of_unity(dirichlet_walls):
    # Every evolving node of every plane has exactly one
    # leg per direction (interior, or boundary where the line leaves), each
    # leg belongs to one node, and the leg weights of a node sum to 1
    # (single-sample legs: every weight is 1); wall nodes have no legs
    grid = _layout_grid(dirichlet_walls=dirichlet_walls)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data, stats = us.build_grid_data(grid, _TiltedSlab(), k2=False)
    evolving = np.tile(grid.evolving[:, None], (1, grid.ny))
    n_evolving = int(evolving.sum())
    for name in ("forward", "backward"):
        n_legs = int(data[f"n_{name}_legs"])
        w = data[f"{name}_leg_weights"]
        assert w.shape == (n_legs,) and n_legs == n_evolving
        interior = data[f"{name}_leg_interior_number"][grid.node_x, :, 0]
        boundary = data[f"{name}_leg_boundary_number"][grid.node_x, :, 0]
        assert stats[f"{name}_hits"] > 0 and np.any(interior >= 0)
        assert np.array_equal((interior >= 0) ^ (boundary >= 0), evolving)
        assert not np.any((interior >= 0) & (boundary >= 0))
        leg = np.where(interior >= 0, interior, boundary)
        assert np.array_equal(np.sort(leg[evolving]), np.arange(n_legs))
        total = np.zeros(evolving.shape)
        total[evolving] = w[leg[evolving]]
        assert np.array_equal(total, evolving.astype(float))


class _CurvedShearSlabField(zbfield.MagneticField):
    """Slab field B = (0, 1, s x^2): field lines keep x and move in z by
    s x^2 per unit y, a shear that is area preserving but not affine, so
    straight-edged images of the cells are not exact. |B| and B_y are
    constant along the lines (tube volume dV)."""

    def __init__(self, s):
        self.s = s
        self.attributes = {}

    def Bxfunc(self, x, z, phi):
        return np.zeros(np.shape(x))

    def Byfunc(self, x, z, phi):
        return np.ones(np.shape(x))

    def Bzfunc(self, x, z, phi):
        return self.s * np.asarray(x, dtype=float) ** 2


@pytest.mark.parametrize("centroid_dofs", [False, True])
def test_k2_refine_accuracy_on_curved_maps(centroid_dofs):
    # The accuracy of K2 refine, not only its statistic. The
    # analytic answer of test_k2_exact_for_tube_invariant_fluxes, with the
    # end-face density Q = P(x) + h(y), P quadratic in the field-line label
    # x: D_f q = (h_j - h_{j-1}) / dy and D_b q = (h_{j+1} - h_j) / dy if
    # the pulled-back cells are exact. Here the map is a curved shear, so
    # the only error is the area that the straight-edged images of the
    # dual triangles misplace: second order in the edge length, a factor 4
    # per refinement level (measured 4.00). "auto" must refine (level 1)
    pol = us.UnstructuredPoloidalGrid.slab(
        8, 8, 1.0, 1.0, R0=-0.5, jitter=0.2, jitter_dirs="rz", periodic_R=False,
        periodic_Z=True, seed=7,
    )
    if centroid_dofs:
        pol.use_centroid_dofs()
    ny, Ly = 4, 1.0
    dy = Ly / ny

    def h(y):
        return np.sin(2 * np.pi * y / Ly + 0.4)

    def Q(x, z, y):
        return 1.0 + 0.6 * x - 3.0 * x**2 + h(y)

    errors = {}
    for refine in (0, 1, 2, "auto"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            grid, data, stats = us.make_unstructured_grid(
                None, pol, _CurvedShearSlabField(2.0), ny=ny, Ly=Ly,
                dirichlet_walls=False, k2=True, k2_refine=refine,
            )
        st = stats["k2"]
        assert st["order"] == 2 and st["tube_volume"] == "dV"
        assert st["refine"] == (1 if refine == "auto" else refine)
        yc = np.asarray(grid.ycoords)
        res = _k2_apply(data, yc, Q, end_face=True)
        err = []
        for name in ("forward", "backward"):
            j, _R, _Z, _dl, y, Dq, scale = res[name]
            if name == "forward":
                expected = (h(y) - h(yc[(j - 1) % ny])) / dy
            else:
                expected = (h(yc[(j + 1) % ny]) - h(y)) / dy
            err.append(np.max(np.abs(Dq - expected)) / scale.max())
        errors[refine] = np.array(err)
    # Far above round-off (1e-10 in the exact tests) without refinement
    assert np.all(errors[0] > 1e-4), errors
    for coarse, fine in ((0, 1), (1, 2)):
        ratio = errors[coarse] / errors[fine]
        assert np.all((ratio > 3.6) & (ratio < 4.4)), (coarse, fine, errors)
    # "auto" is as accurate as level 1, not as level 0
    assert np.allclose(errors["auto"], errors[1], rtol=1e-12, atol=0)


# ----------------------------------------------------------------------
# Custom field-line tracer (field_tracer)

_SPIRAL_NK, _SPIRAL_NZ, _SPIRAL_NY = 8, 6, 4
_SPIRAL_Q = 1.25  # ratio of the radii of neighbouring node columns
_SPIRAL_PITCH = np.log(_SPIRAL_Q) / (2 * np.pi / _SPIRAL_NY)  # B_R / B_phi


class _Spiral(zbfield.MagneticField):
    """B_phi = 1/R, B_R = PITCH/R: field lines R = R0 exp(PITCH (y - y0))"""

    def __init__(self):
        self.attributes = {}

    def Bxfunc(self, x, z, phi):
        return _SPIRAL_PITCH / np.asarray(x, dtype=float)

    def Byfunc(self, x, z, phi):
        return 1.0 / np.asarray(x, dtype=float)

    def Bzfunc(self, x, z, phi):
        return np.zeros(np.shape(x))

    def Rfunc(self, x, z, phi):
        return np.asarray(x, dtype=float)


class _SpiralTracer:
    """Exact field lines of _Spiral; records the y values of every call"""

    def __init__(self):
        self.calls = []

    def follow_field_lines(self, x_values, z_values, y_values, rtol=None):
        self.calls.append(list(y_values))
        x = np.asarray(x_values, dtype=float)
        z = np.asarray(z_values, dtype=float)
        y = np.asarray(y_values, dtype=float)
        growth = np.exp(_SPIRAL_PITCH * (y - y[0]))[:, None]
        return np.stack((x * growth, z + 0.0 * growth), axis=-1)


def _spiral_grid(centroid_dofs=False, **kwargs):
    """Node columns at R_k = Q^k, so that the field line from a node ends on
    a node of the next plane (the maps are injections) if traced exactly"""
    nk, nz = _SPIRAL_NK, _SPIRAL_NZ
    R, Z = np.meshgrid(
        _SPIRAL_Q ** np.arange(nk + 1), np.arange(nz) / nz, indexing="ij"
    )
    node = np.arange(R.size).reshape(R.shape)
    triangles = []
    for k in range(nk):
        for m in range(nz):
            a, b = node[k, m], node[k + 1, m]
            c, d = node[k + 1, (m + 1) % nz], node[k, (m + 1) % nz]
            triangles += [(a, b, c), (a, c, d)]
    pol = us.UnstructuredPoloidalGrid(
        R.ravel(),
        Z.ravel(),
        triangles,
        period_Z=1.0,
        origin=(1.0, 0.0),
        walls=(node[0], node[nk]),
    )
    if centroid_dofs:
        pol.use_centroid_dofs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return us.make_unstructured_grid(
            None,
            pol,
            _Spiral(),
            ny=_SPIRAL_NY,
            Ly=2 * np.pi,
            map_walls=False,
            near_wall_hits=True,
            multiple_of=1,
            **kwargs,
        )


def test_field_tracer_is_used():
    # Interior legs: from the evolving columns 1..NK-1 one column out (in),
    # except the last (first) evolving column, whose lines hit the wall
    n_legs = 2 * (_SPIRAL_NK - 2) * _SPIRAL_NZ * _SPIRAL_NY
    # zoidberg's ODE tracer misses the nodes by more than snap_tol
    _, default, stats = _spiral_grid()
    assert stats["som"]["snapped"] < n_legs
    tracer = _SpiralTracer()
    _, exact, stats = _spiral_grid(field_tracer=tracer)
    assert stats["som"]["snapped"] == n_legs
    # Hits: the outer (inner) wall nodes and the last (first) evolving column
    n_hits = 2 * _SPIRAL_NZ * _SPIRAL_NY
    assert stats["forward_hits"] == stats["backward_hits"] == n_hits
    # Every map call (two directions per plane) went to the custom tracer
    assert len(tracer.calls) == 2 * _SPIRAL_NY
    assert all(len(y) == 3 for y in tracer.calls)
    # Exact end points: forward_R of a node is the R of the next column
    R = exact["R"][:, :, 0]
    fR = exact["forward_R"][:, :, 0]
    interior = exact["forward_xt_prime"][:, :, 0]
    ok = (interior >= 0) & (interior < R.shape[0])
    assert np.any(ok)
    np.testing.assert_allclose(fR[ok], R[ok] * _SPIRAL_Q, rtol=1e-14, atol=0)
    assert not np.allclose(default["forward_R"], exact["forward_R"], rtol=1e-12, atol=0)
    # Worker processes inherit the tracer: identical grid
    _, forked, stats2 = _spiral_grid(field_tracer=_SpiralTracer(), processes=2)
    assert stats2["som"]["snapped"] == n_legs
    for key in exact:
        np.testing.assert_array_equal(np.asarray(forked[key]), np.asarray(exact[key]))


class _RecordingTracer:
    """zoidberg's FieldTracer, recording the y values of every call"""

    def __init__(self, field):
        from .fieldtracer import FieldTracer

        self.tracer = FieldTracer(field)
        self.calls = []

    def follow_field_lines(self, x_values, z_values, y_values, rtol=None):
        self.calls.append(list(y_values))
        return self.tracer.follow_field_lines(x_values, z_values, y_values, rtol=rtol)


def test_field_tracer_used_by_k2(tmp_path):
    # The maps (three y values) and the K2 traces (two y values) go to the
    # custom tracer; a pass-through tracer gives the default grid exactly
    from boututils.datafile import DataFile

    _, ref, _ = us.make_test_grid("bout_mms", 8, k2=True)
    grid, field = us.family_grid("bout_mms", 8)
    tracer = _RecordingTracer(field)
    _, data, _ = us.make_test_grid("bout_mms", 8, k2=True, field_tracer=tracer)
    assert {len(y) for y in tracer.calls} == {2, 3}
    assert sum(len(y) == 3 for y in tracer.calls) == 2 * grid.ny
    assert data.keys() == ref.keys()
    for key in ref:
        np.testing.assert_array_equal(np.asarray(data[key]), np.asarray(ref[key]))
    # add_k2_to_file
    path = str(tmp_path / "g.nc")
    us.make_test_grid("bout_mms", 8, filename=path, k2=False)
    tracer = _RecordingTracer(field)
    us.add_k2_to_file(path, grid, field, field_tracer=tracer)
    assert {len(y) for y in tracer.calls} == {2, 3}
    with DataFile(path) as f:
        for key in ("k2_forward_weights", "k2_backward_columns"):
            assert np.array_equal(f[key], ref[key]), key


# ----------------------------------------------------------------------
# Field-line tracing in worker processes (trace_processes)


class _Swirl(zbfield.MagneticField):
    def Bxfunc(self, x, z, phi):
        return 0.3 * np.sin(3 * z + phi)

    def Bzfunc(self, x, z, phi):
        return 0.2 * np.cos(2 * x - phi) + 0.1 * x


class _SubTracer(fieldtracer.FieldTracer):
    pass


@pytest.mark.parametrize("n", [1, 999, 1000, 1999, 2000, 2001, 2999, 3000, 4567])
def test_trace_spans_are_the_tracer_chunks(n, monkeypatch):
    # The spans are the chunks that FieldTracer.follow_field_lines
    # integrates with one odeint call each (pinned here by recording the
    # odeint calls), and a call with the points of one span is one odeint call
    tracer = fieldtracer.FieldTracer(_Swirl())
    spans = us_par._trace_spans(tracer, n)
    assert spans[0][0] == 0 and spans[-1][1] == n
    assert all(lo < hi for lo, hi in spans)
    assert [lo for lo, _ in spans[1:]] == [hi for _, hi in spans[:-1]]
    assert len(spans) == max(1, n // 1000)
    sizes = []

    def odeint(func, position, y_values, **kwargs):
        sizes.append(len(position) // 2)
        return np.tile(position, (len(y_values), 1))

    monkeypatch.setattr(fieldtracer, "odeint", odeint)
    x = np.linspace(1.0, 2.0, n)
    tracer.follow_field_lines(x, x, [0.0, 0.1])
    assert sizes == [hi - lo for lo, hi in spans]
    for lo, hi in spans:
        sizes.clear()
        tracer.follow_field_lines(x[lo:hi], x[lo:hi], [0.0, 0.1])
        assert sizes == [hi - lo]
    # Other tracers (also subclasses) are called once with all points
    for other in (_SubTracer(_Swirl()), _SpiralTracer()):
        assert us_par._trace_spans(other, n) == [(0, n)]


def test_trace_spans_same_bits():
    # Traced span by span: the bits of one call with all points
    tracer = fieldtracer.FieldTracer(_Swirl())
    rng = np.random.default_rng(7)
    points = rng.uniform(1.0, 2.0, (2345, 2))
    ys = [0.0, 0.2, 0.4]
    spans = us_par._trace_spans(tracer, len(points))
    assert len(spans) == 2
    whole = us_par._trace_task(points, ys, (tracer, 1e-10))
    parts = [us_par._trace_task(points[lo:hi], ys, (tracer, 1e-10)) for lo, hi in spans]
    assert np.concatenate(parts, axis=1).tobytes() == whole.tobytes()


@pytest.fixture
def pool_sizes(monkeypatch):
    """max_workers of every worker pool created, in order"""
    import concurrent.futures

    sizes = []

    class Recording(concurrent.futures.ProcessPoolExecutor):
        def __init__(self, max_workers=None, **kwargs):
            sizes.append(max_workers)
            super().__init__(max_workers=max_workers, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Recording)
    return sizes


def test_trace_maps_chunks_in_processes(pool_sizes, monkeypatch):
    # More than 2000 nodes per plane: the chunks of a plane are traced in
    # separate tasks, with the same bits as on one process
    pol = us.UnstructuredPoloidalGrid.slab(
        50, 44, 1.0, 1.0, R0=1.5, jitter=0.2, periodic_R=False, periodic_Z=True, seed=5
    )
    grid = us.UnstructuredGrid(pol, np.array([0.0]), 0.4)
    field = _Swirl()
    one = us.trace_maps(grid, field)
    assert pool_sizes == []
    n_tasks = []
    spans = us_par._trace_spans
    monkeypatch.setattr(
        us_par, "_trace_spans", lambda *a: n_tasks.append(len(spans(*a))) or spans(*a)
    )
    three = us.trace_maps(grid, field, processes=3)
    assert pool_sizes == [3] and n_tasks == [2, 2]
    assert sorted(one) == sorted(three)
    for key in one:
        assert one[key].dtype == three[key].dtype
        assert one[key].tobytes() == three[key].tobytes(), key


def _trace_processes_grid(**kwargs):
    planes = [
        us.UnstructuredPoloidalGrid.slab(
            14, 14, 1.0, 1.0, jitter=0.2, jitter_dirs="z", seed=20 + j
        )
        for j in range(3)
    ]
    field = zbfield.Slab(Bz=0.05, Bzprime=0.1)
    return us.make_unstructured_grid(
        None, planes, field, ny=3, Ly=1.0, k2=True, dirichlet_walls=False, **kwargs
    )[1]


def test_trace_processes(pool_sizes, monkeypatch):
    # trace_processes: the workers of the tracing (maps, K2), separate from
    # processes (dagp planes, K2 plane pairs); default: processes. The data
    # do not depend on either
    for func in (us.build_grid_data, us.k2_divergence):
        assert inspect.signature(func).parameters["trace_processes"].default is None
    ref = _trace_processes_grid()
    assert pool_sizes == []
    n_tasks = []
    spans = us_par._trace_spans
    monkeypatch.setattr(
        us_par, "_trace_spans", lambda *a: n_tasks.append(len(spans(*a))) or spans(*a)
    )
    for kwargs, expected in (
        ({"trace_processes": 3}, [3, 3]),  # maps, K2 traces
        ({"processes": 2, "trace_processes": 3}, [3, 2, 3, 2]),  # + dagp, K2 pairs
        ({"processes": 2}, [2, 2, 2, 2]),
        ({"processes": 2, "trace_processes": 1}, [2, 2]),
    ):
        pool_sizes.clear()
        n_tasks.clear()
        data = _trace_processes_grid(**kwargs)
        assert pool_sizes == expected, kwargs
        # 3 planes, 2 directions: the maps in one task each (fewer than 2000
        # nodes), the K2 traces in more than one task each
        if kwargs.get("trace_processes") != 1:
            assert n_tasks[:6] == [1] * 6 and len(n_tasks) == 12, kwargs
            assert min(n_tasks[6:]) > 1, kwargs
        assert data.keys() == ref.keys()
        for key in ref:
            a, b = np.asarray(ref[key]), np.asarray(data[key])
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), (kwargs, key)


def test_trace_processes_with_field_tracer(pool_sizes, monkeypatch):
    # A custom tracer is called once per plane and direction, also in the
    # trace workers (which inherit it): identical grids
    _, exact, _ = _spiral_grid(field_tracer=_SpiralTracer())
    _, ref, _ = us.make_test_grid("bout_mms", 8, k2=True)
    assert pool_sizes == []
    n_tasks = []
    spans = us_par._trace_spans
    monkeypatch.setattr(
        us_par, "_trace_spans", lambda *a: n_tasks.append(len(spans(*a))) or spans(*a)
    )
    _, forked, _ = _spiral_grid(field_tracer=_SpiralTracer(), trace_processes=2)
    assert pool_sizes == [2] and n_tasks == [1] * (2 * _SPIRAL_NY)
    for key in exact:
        np.testing.assert_array_equal(np.asarray(forked[key]), np.asarray(exact[key]))
    # Maps and K2
    pool_sizes.clear()
    n_tasks.clear()
    grid, field = us.family_grid("bout_mms", 8)
    _, data, _ = us.make_test_grid(
        "bout_mms", 8, k2=True, field_tracer=_RecordingTracer(field), trace_processes=2
    )
    assert pool_sizes == [2, 2] and n_tasks == [1] * (4 * grid.ny)
    assert data.keys() == ref.keys()
    for key in ref:
        np.testing.assert_array_equal(np.asarray(data[key]), np.asarray(ref[key]))


def test_trace_processes_many_chunks(monkeypatch):
    # K2 traces in 4 chunks per plane and direction, in 3 workers: the
    # chunks are put together in order
    planes = [
        us.UnstructuredPoloidalGrid.slab(
            20, 20, 1.0, 1.0, jitter=0.2, jitter_dirs="z", seed=20 + j
        )
        for j in range(2)
    ]
    field = zbfield.Slab(Bz=0.05, Bzprime=0.1)
    options = {"ny": 2, "Ly": 1.0, "k2": True, "dirichlet_walls": False}
    _, ref, _ = us.make_unstructured_grid(None, planes, field, **options)
    n_tasks = []
    spans = us_par._trace_spans
    monkeypatch.setattr(
        us_par, "_trace_spans", lambda *a: n_tasks.append(len(spans(*a))) or spans(*a)
    )
    _, data, _ = us.make_unstructured_grid(
        None, planes, field, trace_processes=3, **options
    )
    assert n_tasks == [1] * 4 + [4] * 4
    assert data.keys() == ref.keys()
    for key in ref:
        a, b = np.asarray(ref[key]), np.asarray(data[key])
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), key


def test_concatenated_results_releases_tasks():
    # The task results are dropped as they are concatenated
    import weakref
    from concurrent.futures import Future

    class Result(np.ndarray):  # (plain arrays cannot be weakly referenced)
        pass

    futures, alive = [], []
    for item in range(3):
        futures.append([])
        for chunk in range(2):
            a = np.full((2, 3 + chunk, 2), 10.0 * item + chunk).view(Result)
            alive.append(weakref.ref(a))
            f = Future()
            f.set_result(a)
            futures[-1].append(f)
    del a, f
    out = us_par._concatenated_results(futures, axis=1)
    assert futures == [] and all(r() is None for r in alive)
    assert [o.shape for o in out] == [(2, 7, 2)] * 3
    for item, o in enumerate(out):
        assert np.all(o[:, :3] == 10.0 * item) and np.all(o[:, 3:] == 10.0 * item + 1)


def test_k2_pullback_is_not_traced_in_workers(pool_sizes):
    # With a pullback the traces are not computed (also not in trace
    # workers): a pullback that calls the tracer gives the traced matrices
    grid, field = us.family_grid("bout_mms", 8)
    data, _ = us.build_grid_data(grid, field, k2=False)
    maps = us.trace_maps(grid, field)
    ref, _ = us.k2_divergence(grid, field, maps, data)
    tracer = fieldtracer.FieldTracer(field)
    dy = grid.dy()
    calls = []

    def pullback(R, Z, j, sign):
        calls.append((j, sign))
        y0 = grid.ycoords[j] + sign * dy[j]
        (end,) = us_par._trace_task(
            np.column_stack([R, Z]), [y0, grid.ycoords[j]], (tracer, 1e-10)
        )
        return end[:, 0], end[:, 1]

    k2, _ = us.k2_divergence(
        grid, field, maps, data, pullback=pullback, trace_processes=2
    )
    assert pool_sizes == []
    assert sorted(calls) == sorted((j, s) for j in range(grid.ny) for s in (1, -1))
    assert k2.keys() == ref.keys()
    for key in ref:
        np.testing.assert_array_equal(np.asarray(k2[key]), np.asarray(ref[key]))


def test_moved_names_are_not_reexported():
    # The operator code lives in unstructured_parallel and unstructured_perp.
    # Of the names defined there, zoidberg.unstructured has only the public
    # ones (the same objects), so that a test that patches a private name on
    # zoidberg.unstructured fails instead of patching a binding that the
    # operator code never reads
    import ast

    from . import unstructured_common as us_common

    def defined(mod):
        names = set()
        for node in ast.parse(inspect.getsource(mod)).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        return names

    for mod in (us_par, us_perp):
        names = defined(mod)
        assert names
        public = names & set(us.__all__)
        assert public
        for name in public:
            assert getattr(us, name) is getattr(mod, name)
        assert sorted(n for n in names - public if hasattr(us, n)) == []
    # The shared helpers are bound in every module that imports them, so a
    # patch of one binding reaches only the callers in that module (see
    # unstructured_common). These are the ones bound in zoidberg.unstructured
    shared = {
        n for n in defined(us_common) if getattr(us, n, None) is getattr(us_common, n)
    }
    assert shared == {
        "StencilFallbackWarning",
        "_drop_trees",
        "_pinv_from_svd",
        "is_cylindrical",
        "num_coefs",
    }
