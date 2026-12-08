"""Tests of the parallel operators of unstructured grids (unstructured_parallel):
field-line maps, support-operator weights and K2."""

import inspect
import warnings

import numpy as np
import pytest

from .. import field as zbfield
from .. import fieldtracer
from .. import unstructured as us
from .. import unstructured_common as us_common
from .. import unstructured_parallel as us_par
from ._test_unstructured_helpers import (
    _csr_from,
    _curved_annulus,
    _layout_grid,
    _TiltedSlab,
    needs_fork,
    strip,
)


def test_injection_maps_in_grid_file(tmp_path):
    # Straight field: every field line ends on a node of the next plane, so
    # each interior map row written to the grid file must be an exact
    # injection (one entry, weight 1.0) onto the node at the traced end point
    pol = strip(nR=8, nZ=8)
    field = zbfield.Slab(By=1.0, Bz=0.0, Bzprime=0.0)
    _grid, d, _stats = us.make_unstructured_grid(
        str(tmp_path / "g.nc"),
        pol,
        field,
        ny=4,
        Ly=10.0,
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


# ----------------------------------------------------------------------
# K2: flux-reconstructed conservative parallel half-divergences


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
        None,
        pol,
        field,
        ny=4,
        Ly=10.0,
        yperiodic=False,
        k2_order=0,
        k2=True,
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


def _k2_apply(data, ycoords, Q, end_face=False, boundary_legs=False, planar_area=None):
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
    # D_b q = (h_{j+1} - h_j) / dy. Tolerance (round-off of ~300-term rows,
    # 2 orders of margin): 1e-10 of |D| |q|.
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
        16,
        16,
        0.1,
        1.0,
        R0=-0.05,
        Z0=0.0,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=7,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid, data, stats = us.make_unstructured_grid(
            None,
            pol,
            _DriftShearSlabField(c, s),
            ny=4,
            Ly=1.0,
            dirichlet_walls=False,
            k2=True,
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
    # Z - (a + b R) y. Tolerance as in the slab tests: 1e-10 of |D| |q|.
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
    # O(h^3)/dl, dl ~ h). Required: observed max-norm order on n and 2n
    # >= 1.5.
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
                np.sin(2 * np.pi * Z / Lz + 1.1 * xi)
                * (1 + 0.5 * np.cos(2 * np.pi * y / Ly))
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
        str(tmp_path / "g.nc"),
        pol,
        field,
        ny=4,
        Ly=10.0,
        k2=True,
        dirichlet_walls=False,
    )
    us.make_unstructured_grid(
        str(tmp_path / "n.nc"),
        pol,
        field,
        ny=4,
        Ly=10.0,
        k2=False,
        dirichlet_walls=False,
    )
    # Default: K2 only with centroid unknowns (not on this strip)
    us.make_unstructured_grid(
        str(tmp_path / "a.nc"),
        pol,
        field,
        ny=4,
        Ly=10.0,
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
    # Without the option the same grid is traced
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
        8,
        8,
        1.0,
        1.0,
        R0=-0.5,
        jitter=0.2,
        jitter_dirs="rz",
        periodic_R=False,
        periodic_Z=True,
        seed=7,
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
                None,
                pol,
                _CurvedShearSlabField(2.0),
                ny=ny,
                Ly=Ly,
                dirichlet_walls=False,
                k2=True,
                k2_refine=refine,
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


@needs_fork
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
        from ..fieldtracer import FieldTracer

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


@pytest.mark.parametrize(
    "methods, platform",
    [(["spawn"], "linux"), (["fork", "spawn"], "darwin"), (["spawn"], "win32")],
)
def test_fork_pool_refuses_without_fork(monkeypatch, methods, platform):
    # processes > 1 needs the "fork" start method on Linux: a clear error
    # elsewhere, from the one place that creates worker pools
    import multiprocessing
    import sys

    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: methods)
    monkeypatch.setattr(sys, "platform", platform)
    with pytest.raises(
        RuntimeError, match=r"'fork' start method \(Linux\).*processes=1"
    ):
        us_common._fork_pool(2)


@pytest.mark.parametrize(
    "call, argument",
    [
        ("trace_maps", "processes"),
        ("dagp_unstructured", "processes"),
        ("k2_divergence", "processes"),
        ("k2_divergence", "trace_processes"),
        ("build_grid_data", "processes"),
        ("build_grid_data", "trace_processes"),
        ("add_k2_to_file", "processes"),
        ("add_k2_to_file", "trace_processes"),
        ("make_test_grid", "processes"),
        ("make_test_grid", "trace_processes"),
    ],
)
def test_entry_points_refuse_workers_without_fork_at_once(
    monkeypatch, tmp_path, call, argument
):
    # The error comes on entry, before any work (here: before a field-line
    # tracer is made), and names the argument
    import multiprocessing
    import sys

    from ..unstructured_test_grids import family_grid

    grid, field = family_grid("bout_mms", 8)

    def work_started(*args, **kwargs):
        raise AssertionError("work started before the fork check")

    monkeypatch.setattr(fieldtracer, "FieldTracer", work_started)
    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    monkeypatch.setattr(sys, "platform", "win32")
    kw = {argument: 2}
    calls = {
        "trace_maps": lambda: us.trace_maps(grid, field, **kw),
        "dagp_unstructured": lambda: us.dagp_unstructured(grid, None, None, **kw),
        "k2_divergence": lambda: us.k2_divergence(grid, field, None, None, **kw),
        "build_grid_data": lambda: us.build_grid_data(grid, field, **kw),
        "add_k2_to_file": lambda: us.add_k2_to_file(
            str(tmp_path / "g.nc"), grid, field, **kw
        ),
        "make_test_grid": lambda: us.make_test_grid("bout_mms", 8, k2=True, **kw),
    }
    with pytest.raises(RuntimeError, match=rf"{argument} > 1 needs the 'fork'"):
        calls[call]()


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


@needs_fork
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


@needs_fork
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


@needs_fork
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


@needs_fork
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


@needs_fork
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
