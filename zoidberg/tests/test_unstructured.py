import dataclasses
import inspect
import warnings
from pathlib import Path

import numpy as np
import pytest

from .. import field as zbfield
from .. import unstructured as us
from .. import unstructured_parallel as us_par
from .. import unstructured_perp as us_perp
from ._test_unstructured_helpers import (
    _csr_from,
    _curved_annulus,
    _layout_grid,
    _TiltedSlab,
    assert_same_data,
    euler_characteristic,
    periodic_slab,
    strip,
    wall_slab,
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
    assert np.isclose(vol.sum(), pol._total_area(), rtol=1e-12)


def test_euler_characteristic():
    assert euler_characteristic(periodic_slab()) == 0  # torus
    assert euler_characteristic(strip()) == 0  # annulus / periodic strip
    disc = us.UnstructuredPoloidalGrid.slab(
        6, 8, 1.0, 1.0, periodic_Z=False, jitter=0.2, seed=1
    )
    assert euler_characteristic(disc) == 1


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
        str(tmp_path / "g.nc"),
        pol,
        field,
        ny=4,
        Ly=10.0,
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
        assert int(f["unstructured_version"]) == us.UNSTRUCTURED_VERSION == 2
        # Not part of the contract (no reader): not written
        keys = list(f.keys())
        assert "n_nodes" not in keys and "k2_order" not in keys


_UPWIND_FLOW_PREFIXES = (
    "dagp_us_left_",
    "dagp_us_right_",
    "dagp_us_flowR_",
    "dagp_us_flowZ_",
)


def test_upwinding_and_flows_written_on_request(tmp_path):
    # The upwind reconstructions and the flows are written only on request
    # (build_grid_data options, through make_test_grid); the other
    # variables do not depend on the options
    from boututils.datafile import DataFile

    path = str(tmp_path / "g.nc")
    _, base, _ = us.make_test_grid("bout_mms", 8, filename=path, k2=False)
    assert not [k for k in base if k.startswith(_UPWIND_FLOW_PREFIXES)]
    with DataFile(path) as f:
        assert not [k for k in list(f.keys()) if k.startswith(_UPWIND_FLOW_PREFIXES)]
    for options, prefixes in (
        ({"upwinding": True}, ("dagp_us_left_", "dagp_us_right_")),
        ({"flows": True}, ("dagp_us_flowR_", "dagp_us_flowZ_")),
    ):
        _, data, _ = us.make_test_grid("bout_mms", 8, k2=False, **options)
        extra = {k for k in data if k.startswith(_UPWIND_FLOW_PREFIXES)}
        assert extra == {f"{p}{s}" for p in prefixes for s in _CSR_SUFFIXES}
        assert data.keys() - extra == base.keys()
        for k in base:
            assert np.array_equal(data[k], base[k]), k


_CSR_SUFFIXES = ("rows", "columns", "weights", "ncols")


def test_walls_y_marks_boundaries():
    pol = us.UnstructuredPoloidalGrid.slab(
        6, 8, 1.0, 1.0, R0=1.5, Z0=-0.5, jitter=0.2, periodic_Z=False, seed=2
    )
    field = zbfield.Slab(Bz=0.0, Bzprime=0.0)
    grid, data, stats = us.make_unstructured_grid(
        None,
        pol,
        field,
        ny=8,
        Ly=100.0,
        walls_y=True,
        dirichlet_walls=False,
    )
    assert stats["forward_hits"] == pol.n_nodes
    assert stats["backward_hits"] == pol.n_nodes
    assert np.all(data["forward_xt_prime"][1:-1, -1, 0] == grid.nx)
    assert stats["som"]["snapped"] == 2 * pol.n_nodes * 7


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
            return _csr_from(data, f"dagp_us_{name}", shape)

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


def test_cylindrical_operator_and_metric():
    # Pure toroidal field B = 1/R (field lines at constant R, Z): the metric
    # is g_22 = R^2 and the perpendicular operator is the cylindrical one,
    # (1/R) d/dR (R a df/dR) + a d2f/dZ2, second order on evolving nodes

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
            return _csr_from(data, f"dagp_us_{name}", shape)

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


def test_gmsh_curved_walls_order():
    # gmsh annulus with two curved walls: walls ordered inner first, outer
    # last, unmoved by relaxation, Dirichlet nodes at the two ends of the x
    # range with wall_placement="ends" (spread by default); the operator
    # is second order on the evolving nodes and has no growing modes
    pytest.importorskip("gmsh")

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
            outer, inner, mesh_size=h, centroid_dofs=False
        )
        relaxed.centroidal_relax(omega=1.5)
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
            np.sort(ends.node_x[w_out]),
            ends.nx - 1 - len(w_out) + np.arange(len(w_out)),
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
            return _csr_from(data, f"dagp_us_{name}", shape)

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
            _csr_from(data, f"dagp_us_{name}", shape)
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
            pol,
            np.array([0.0]),
            1.0,
            multiple_of=4,
            dirichlet_walls=False,
        )
    assert grid.n_interior == 25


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


def test_grid_generation_memory_scaling():
    # Peak memory of grid generation per cell, at two sizes, in fresh
    # processes (VmHWM minus the resident memory after the imports). The
    # perpendicular-operator assembly works plane by plane and the
    # least-squares fits in blocks, so the peak is about 34 kB per cell and
    # does not grow faster than the number of cells. Grid generation
    # competes for memory with simulations: the whole peak (VmHWM of the
    # child; ru_maxrss would include the pytest parent's high-water mark,
    # which Linux keeps across exec) stays below 1 GB.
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
        "print(int(data['total_cells']), st('VmHWM') - base, st('VmHWM'))\n"
    )
    per_cell = {}
    for n in (16, 24):
        out = subprocess.run(
            [sys.executable, "-c", code, str(n)],
            capture_output=True,
            text=True,
            check=True,
        )
        cells, kb, peak = (int(v) for v in out.stdout.split()[-3:])
        per_cell[n] = kb / cells
        assert peak / 1024 < 1024, f"peak memory {peak / 1024:.0f} MB"
    assert max(per_cell.values()) < 50.0, per_cell
    assert per_cell[24] < 1.2 * per_cell[16], per_cell


@pytest.mark.parametrize("version", [None, 1])
def test_add_k2_to_file_refuses_other_versions(tmp_path, version):
    # A file of another grid-format version (without unstructured_version:
    # 1) is refused, so that no file mixes versions
    import netCDF4

    path = tmp_path / "g.nc"
    us.make_test_grid("bout_mms", 8, filename=str(path), k2=False)
    if version is None:
        with (
            netCDF4.Dataset(path) as src,
            netCDF4.Dataset(tmp_path / "old.nc", "w") as dst,
        ):
            for name, d in src.dimensions.items():
                dst.createDimension(name, len(d))
            for name, v in src.variables.items():
                if name != "unstructured_version":
                    dst.createVariable(name, v.dtype, v.dimensions)[...] = v[...]
        path = tmp_path / "old.nc"
    else:
        with netCDF4.Dataset(path, "a") as f:
            f["unstructured_version"][...] = version
    grid, field = us.family_grid("bout_mms", 8)
    with pytest.raises(ValueError, match="unstructured_version = 1.*regenerate"):
        us.add_k2_to_file(str(path), grid, field)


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
            assert "k2_order" not in list(f.keys())  # no longer written
            for d in ("forward", "backward"):
                for part in ("rows", "columns", "weights"):
                    key = f"k2_{d}_{part}"
                    assert np.array_equal(f[key], ref[key]), key
            assert np.array_equal(f["forward_weights"], data0["forward_weights"])
    other, field = us.family_grid("bout_mms", 8, seed=99)
    with pytest.raises(ValueError):
        us.add_k2_to_file(path, other, field)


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
            None,
            pol,
            field,
            ny=4,
            Ly=10.0,
            k2=False,
            dirichlet_walls=False,
        )
        results.append(
            (stats["forward_hits"], stats["backward_hits"], data["total_cells"])
        )
    assert results[0] == results[1]
    assert pol.in_domain(pol.points).all()


def test_field_attributes_in_grid_data():
    # Attributes of the magnetic field (e.g. psi of a GEQDSK equilibrium) are
    # written at the unknowns, as for structured grids
    field = zbfield.Slab(By=1.0, Bz=0.1, Bzprime=0.0)
    field.attributes = {"psi": lambda R, Z, phi: R**2 + Z + phi}
    grid = us.UnstructuredGrid(
        strip(nR=8, nZ=8),
        np.linspace(0, 1, 4),
        4 / 3,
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
    assert euler_characteristic(pol) == 0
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
            None,
            planes,
            zbfield.Slab(Bz=0.05, Bzprime=0.1),
            2,
            2.0,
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


def test_options_after_walls_y_are_keyword_only():
    # The positions of the removed MXG and MYG are not taken as multiple_of
    # and dirichlet_walls; there is one guard cell in x and y
    pol = strip(nR=8, nZ=8)
    with pytest.raises(TypeError, match="positional"):
        us.UnstructuredGrid(pol, np.array([0.0]), 1.0, True, False, 1, 1)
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


def test_triangulation_written_to_file(tmp_path):
    # The triangulation of every plane is stored as offsets plus x indices,
    # and the node (triangle vertex) positions as node_R, node_Z
    from boututils.datafile import DataFile

    field = _TiltedSlab()
    grid = _layout_grid()
    pol = grid.plane(0)
    data, _ = us.build_grid_data(grid, field, k2=False)
    path = str(tmp_path / "g.nc")
    us.write_unstructured(path, grid, data)
    with DataFile(path) as f:
        rows = np.asarray(f["triangle_rows"])
        tx = np.asarray(f["triangle_x"])
        node_R = np.asarray(f["node_R"])
        node_Z = np.asarray(f["node_Z"])
    assert rows.shape == (grid.ny + 1,)
    assert rows[0] == 0 and rows[-1] == tx.size
    for j in range(grid.ny):
        triangles = tx[rows[j] : rows[j + 1]].reshape(-1, 3)
        assert np.array_equal(triangles, grid.node_x[pol.triangles])
        assert np.array_equal(node_R[grid.node_x, j, 0], pol.R)
        assert np.array_equal(node_Z[grid.node_x, j, 0], pol.Z)


def test_triangulation_node_positions_with_centroid_dofs(tmp_path):
    # R, Z are the unknowns (the dual-cell centroids); the triangles refer
    # to the mesh nodes, whose positions are in node_R, node_Z
    from boututils.datafile import DataFile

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
    pol.use_centroid_dofs()
    grid = us.UnstructuredGrid(
        pol,
        np.linspace(0, 2 * np.pi, 4, endpoint=False),
        2 * np.pi,
        multiple_of=4,
        dirichlet_walls=False,
    )
    data, _ = us.build_grid_data(grid, _TiltedSlab(), k2=False)
    path = str(tmp_path / "g.nc")
    us.write_unstructured(path, grid, data)
    with DataFile(path) as f:
        node_R = np.asarray(f["node_R"])
        R = np.asarray(f["R"])
    assert np.array_equal(node_R[grid.node_x, 0, 0], pol.R)
    assert np.array_equal(R[grid.node_x, 0, 0], pol.dof[:, 0])
    assert np.max(np.abs(pol.dof[:, 0] - pol.R)) > 0


def test_triangulation_ragged_planes(tmp_path):
    # Planes with different triangle counts are stored with per-plane
    # offsets into the concatenated vertices
    pytest.importorskip("gmsh")
    from boututils.datafile import DataFile

    th = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)

    def circle(r):
        return np.column_stack((2.0 + r * np.cos(th), r * np.sin(th)))

    planes = us.gmsh_planes(
        [circle(0.45), circle(0.45)],
        [circle(0.15), None],
        mesh_size=1 / 16,
        multiple_of=8,
        dirichlet_walls=False,
    )
    counts = [len(p.triangles) for p in planes]
    assert counts[0] != counts[1]
    grid = us.UnstructuredGrid(
        planes, [0.0, 0.5], 1.0, multiple_of=8, dirichlet_walls=False
    )
    data, _ = us.build_grid_data(
        grid, zbfield.Slab(Bz=0.05, Bzprime=0.1), k2=False, progress=False
    )
    path = str(tmp_path / "g.nc")
    us.write_unstructured(path, grid, data)
    with DataFile(path) as f:
        rows = np.asarray(f["triangle_rows"])
        tx = np.asarray(f["triangle_x"])
    assert rows.shape == (grid.ny + 1,)
    assert rows[-1] == 3 * sum(counts) == tx.size
    for j in range(grid.ny):
        triangles = tx[rows[j] : rows[j + 1]].reshape(-1, 3)
        assert triangles.shape == (counts[j], 3)
        assert np.array_equal(triangles, grid.node_x[planes[j].triangles])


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


def test_test_grid_families_layout_1_and_unknown_parameters():
    # make_test_grid and family_grid build layout 1; unknown family
    # parameters are refused instead of being ignored
    grid, data, _ = us.make_test_grid("bout_mms_cyl", 8, k2=False)
    assert data["wall_layout"] == 1 and data["MXG"] == 1 and grid.MXG == 1
    grid, _ = us.family_grid("bout_mms_cyl", 8)
    assert grid.MXG == 1
    with pytest.raises(ValueError, match="Unknown test-grid family parameters"):
        us.make_test_grid("bout_mms", 8, wall_layuot=1, k2=False)
    with pytest.raises(ValueError, match="Unknown test-grid family parameters"):
        us.family_grid("bout_mms_cyl", 8, wall_layuot=1)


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
    # With the optional matrices, so that they are compared too
    opts = {"k2": True, "upwinding": True, "flows": True}
    d_e, _ = us.build_grid_data(g_e, field, **opts)
    d_s, _ = us.build_grid_data(g_s, field, **opts)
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
            None,
            planes,
            field,
            ny=3,
            Ly=0.6,
            wall_placement=placement,
            upwinding=True,  # the optional matrices are compared too
            flows=True,
            **options,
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
    assert_same_data(d_e, d_s)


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
    assert any(anchor[i] == anchor[o] and i > o for i in inner for o in outer)
    _assert_spread(grid)


def test_wall_placement_stale_dofs(tmp_path):
    # use_centroid_dofs after building the grid moves the unknowns that the
    # anchors were taken from: refused with a clear message
    field = _TiltedSlab()
    pol = wall_slab()
    stale = us.UnstructuredGrid(pol, np.arange(2.0), 2.0)
    pol.use_centroid_dofs()
    with pytest.raises(ValueError, match="wall placement is stale"):
        us.build_grid_data(stale, field, k2=False)
    good = wall_slab().use_centroid_dofs()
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
    # All three entry points default to dirichlet_walls=True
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
    pol = wall_slab()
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
    mine = [
        x
        for x in w
        if "has no effect" in str(x.message) or "near_wall_hits=True" in str(x.message)
    ]
    return mine


def _same_data(a, b):
    assert a.keys() == b.keys()
    return all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)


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


def test_wall_options_for_crossed_walls_silent():
    # Dirichlet walls, planes with marked walls, map_walls=False and
    # near_wall_hits=True (the options for walls that field lines cross)
    assert (
        _wall_warnings("dirichlet_marked", map_walls=False, near_wall_hits=True) == []
    )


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
            None,
            grid.poloidal if hasattr(grid, "poloidal") else grid.planes[0],
            field,
            2,
            1.0,
            k2=False,
            map_walls=False,
        )
    assert rec[0].filename == __file__


@pytest.mark.parametrize("order", [0, -1])
def test_lsq_weights_order_below_one_refused(order):
    # There is no order-0 fit (it would give all-zero weights)
    pol = periodic_slab()
    with pytest.raises(ValueError, match="order must be at least 1"):
        pol.lsq_weights(np.array([[0.31, 0.47]]), order=order)
    # ... also through the grid options that are passed to lsq_weights
    grid = us.UnstructuredGrid(pol, np.array([0.0, 0.5]), 1.0, dirichlet_walls=False)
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


def test_moved_names_are_not_reexported():
    # The operator code lives in unstructured_parallel and unstructured_perp.
    # Of the names defined there, zoidberg.unstructured has only the public
    # ones (the same objects), so that a test that patches a private name on
    # zoidberg.unstructured fails instead of patching a binding that the
    # operator code never reads
    import ast

    from .. import unstructured_common as us_common

    def defined(mod):
        names = set()
        for node in ast.parse(inspect.getsource(mod)).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                # Also annotated assignments and tuple or list targets
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                names |= {
                    n.id
                    for t in targets
                    for n in ast.walk(t)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                }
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
