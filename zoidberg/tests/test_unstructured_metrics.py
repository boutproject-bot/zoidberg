"""Metric and wall-hit side of unstructured grids in fields whose magnitude
changes along the field lines.

The references are the analytic field lines of the fields defined here;
nothing is taken from the output of the code under test. The only
discretisation in the checked variables is the field-line integration
(``rtol = 1e-10`` per step of at most a quarter turn), so the written values
must agree with the analytic ones to ``RTOL = 1e-7`` (measured: about 1e-10).
"""

import warnings

import numpy as np
import pytest

from .. import unstructured as us
from ..field import MagneticField, Slab

RTOL = 1e-7


class _SpiralToroidalField(MagneticField):
    """Cylindrical, divergence-free: ``B_R = a/R``, ``B_phi = b/R``,
    ``B_Z = c (1 + eps cos(phi))``.

    Field lines: ``dR/dphi = R B_R/B_phi = kappa R`` with ``kappa = a/b`` and
    ``dZ/dphi = R B_Z/B_phi = (c/b) R^2 (1 + eps cos(phi))``, so from
    ``(R0, Z0, phi0)``::

        R(phi) = R0 exp(kappa (phi - phi0))
        Z(phi) = Z0 + (c R0^2/b) (G(phi) - G(phi0))
        G(phi) = exp(2 kappa (phi - phi0))
                 * (1/(2 kappa) + eps (2 kappa cos(phi) + sin(phi))/(1 + 4 kappa^2))

    ``|B|``, ``B_phi``, ``B_phi/R`` and R all change along the lines, and
    ``|B|`` also depends on phi at fixed (R, Z).
    """

    cylindrical = True

    def __init__(self, a=0.1, b=1.0, c=0.4, eps=0.5):
        self.a, self.b, self.c, self.eps = a, b, c, eps
        self.attributes = {}

    def Bxfunc(self, x, z, phi):
        return self.a / np.asarray(x, dtype=float)

    def Byfunc(self, x, z, phi):
        return self.b / np.asarray(x, dtype=float)

    def Bzfunc(self, x, z, phi):
        return self.c * (1.0 + self.eps * np.cos(phi)) + 0.0 * np.asarray(x)

    def Rfunc(self, x, z, phi):
        return np.asarray(x, dtype=float)

    def line(self, R0, Z0, phi0, phi1):
        kappa = self.a / self.b

        def G(phi):
            return np.exp(2 * kappa * (phi - phi0)) * (
                0.5 / kappa
                + self.eps
                * (2 * kappa * np.cos(phi) + np.sin(phi))
                / (1.0 + 4 * kappa**2)
            )

        R1 = R0 * np.exp(kappa * (phi1 - phi0))
        return R1, Z0 + self.c * R0**2 / self.b * (G(phi1) - G(phi0))

    def reference(self, R, Z, phi):
        """Analytic (|B|, written By, g_22) at a point"""
        Bmag = np.sqrt(
            (self.a**2 + self.b**2) / R**2
            + self.c**2 * (1.0 + self.eps * np.cos(phi)) ** 2
        )
        By = self.b / R
        # g_22 = (R |B| / B_phi)^2
        return Bmag, By, (R**2 * Bmag / self.b) ** 2


class _ExponentialSlabField(MagneticField):
    """Cartesian: ``B_x = a g``, ``B_y = g``, ``B_z = c`` with
    ``g = exp((x - xc)/L)``.

    Field lines: ``dx/dy = a`` and ``dz/dy = c/g``, so from
    ``(x0, z0, y0)``::

        x(y) = x0 + a (y - y0)
        z(y) = z0 + (c L/a) exp(-(x0 - xc)/L) (1 - exp(-a (y - y0)/L))

    ``|B|`` and ``B_y`` change along the lines.
    """

    cylindrical = False

    def __init__(self, a=0.3, c=1.0, L=0.8, xc=2.0):
        self.a, self.c, self.L, self.xc = a, c, L, xc
        self.attributes = {}

    def _g(self, x):
        return np.exp((np.asarray(x, dtype=float) - self.xc) / self.L)

    def Bxfunc(self, x, z, phi):
        return self.a * self._g(x)

    def Byfunc(self, x, z, phi):
        return self._g(x)

    def Bzfunc(self, x, z, phi):
        return np.full(np.shape(x), self.c)

    def line(self, x0, z0, y0, y1):
        s = y1 - y0
        z1 = z0 + self.c * self.L / self.a / self._g(x0) * (
            1.0 - np.exp(-self.a * s / self.L)
        )
        return x0 + self.a * s, z1

    def reference(self, x, z, y):
        """Analytic (|B|, written By, g_22) at a point"""
        g = self._g(x)
        Bmag = np.sqrt((1.0 + self.a**2) * g**2 + self.c**2)
        # g_22 = (|B| / B_y)^2
        return Bmag, g, (1.0 + self.a**2) + self.c**2 / g**2


R_MIN, R_MAX, LZ = 1.5, 2.5, 1.0


def _slab_plane(centroid_dofs=False):
    pol = us.UnstructuredPoloidalGrid.slab(
        9,
        8,
        R_MAX - R_MIN,
        LZ,
        R0=R_MIN,
        jitter=0.2,
        jitter_dirs="rz",
        periodic_R=False,
        periodic_Z=True,
        seed=7,
        r_on_walls=True,
    )
    if centroid_dofs:
        pol.use_centroid_dofs()
    return pol


def _grid_and_field(kind, centroid_dofs=False, dirichlet_walls=True):
    pol = _slab_plane(centroid_dofs)
    if kind == "cylindrical":
        field, ny, Ly = _SpiralToroidalField(), 8, 2 * np.pi
    else:
        field, ny, Ly = _ExponentialSlabField(), 5, 2.0
    grid = us.UnstructuredGrid(
        pol,
        np.linspace(0, Ly, ny, endpoint=False),
        Ly,
        dirichlet_walls=dirichlet_walls,
    )
    return pol, grid, field


def _per_node(grid, var):
    """Grid-file variable ``(nx, ny, 1)`` as ``(ny, n_nodes)``"""
    return np.asarray(var)[grid.node_x, :, 0].T


@pytest.mark.parametrize("kind", ["cylindrical", "cartesian"])
@pytest.mark.parametrize("centroid_dofs", [False, True])
def test_metric_varying_along_field_lines(kind, centroid_dofs):
    # Every written metric variable against the analytic field, at
    # the unknowns, at the traced half steps (*_cell_ylow/yhigh) and at the
    # traced end points (forward_*/backward_*)
    pol, grid, field = _grid_and_field(kind, centroid_dofs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data, _ = us.build_grid_data(grid, field, k2=False)
    ny, n = grid.ny, pol.n_nodes
    dy = grid.Ly / ny
    R0 = np.tile(pol.dof[:, 0], (ny, 1))
    Z0 = np.tile(pol.dof[:, 1], (ny, 1))
    y0 = np.repeat(grid.ycoords[:, None], n, axis=1)

    def check(name, expected):
        got = _per_node(grid, data[name])
        assert got.shape == expected.shape
        np.testing.assert_allclose(got, expected, rtol=RTOL, atol=0, err_msg=name)

    # At the unknowns (no tracing: round-off only)
    Bmag, By, g_22 = field.reference(R0, Z0, y0)
    # The test needs a field that varies: along the lines and between planes
    assert np.ptp(g_22) > 0.05 * np.min(g_22)
    check("g_22", g_22)
    check("g22", 1.0 / g_22)
    check("Bxy", Bmag)
    check("B", Bmag)
    check("By", By)
    check("dy", np.full((ny, n), dy))
    check("R", R0)
    check("Z", Z0)
    for name in ("g11", "g33", "g_11", "g_33", "dx", "dz"):
        check(name, np.ones((ny, n)))
    for name in ("g12", "g13", "g23", "g_12", "g_13", "g_23"):
        assert np.all(_per_node(grid, data[name]) == 0.0), name

    for name, post, sign in (
        ("forward", "_cell_yhigh", +1),
        ("backward", "_cell_ylow", -1),
    ):
        # Half step: the cell faces in y
        yh = y0 + 0.5 * sign * dy
        Rh, Zh = field.line(R0, Z0, y0, yh)
        _, By_h, g_22_h = field.reference(Rh, Zh, yh)
        check(f"g_22{post}", g_22_h)
        check(f"By{post}", By_h)
        # End points in the next plane (also of the lines that leave the mesh)
        y1 = y0 + sign * dy
        R1, Z1 = field.line(R0, Z0, y0, y1)
        Bmag_1, _, g_22_1 = field.reference(R1, Z1, y1)
        check(f"{name}_R", R1)
        dZ = _per_node(grid, data[f"{name}_Z"]) - Z1
        dZ -= LZ * np.round(dZ / LZ)  # Z is periodic
        assert np.max(np.abs(dZ)) < RTOL * LZ, name
        check(f"{name}_g_22", g_22_1)
        check(f"{name}_g22", 1.0 / g_22_1)
        check(f"{name}_Bxy", Bmag_1)
        check(f"{name}_dy", np.full((ny, n), dy))
        for comp in ("g_11", "g_33", "g11", "g33"):
            check(f"{name}_{comp}", np.ones((ny, n)))
        for comp in ("g_13", "g13"):
            assert np.all(_per_node(grid, data[f"{name}_{comp}"]) == 0.0)
        # The half-step, end-point and node values differ by much more than
        # the tolerance, and forward differs from backward
        assert np.min(np.abs(g_22_h / g_22 - 1.0)) > 100 * RTOL
        assert np.min(np.abs(g_22_1 / g_22_h - 1.0)) > 100 * RTOL
        assert np.min(np.abs(Bmag_1 / Bmag - 1.0)) > 100 * RTOL


def _expected_xt_prime(grid, hit, evolving):
    """Sentinels of the grid-file contract from the hit side: the node's own
    x index inside (and always for wall nodes), -1 for an inner and nx for
    an outer wall hit"""
    own = np.tile(grid.node_x.astype(float), (grid.ny, 1))
    xt = np.where(hit == 0, own, np.where(hit > 0, float(grid.nx), -1.0))
    xt[:, ~evolving] = own[:, ~evolving]
    return xt


@pytest.mark.parametrize("kind", ["cylindrical", "cartesian"])
@pytest.mark.parametrize("dirichlet_walls", [True, False])
def test_hit_side_unmarked_slab(kind, dirichlet_walls):
    # Walls at R_MIN and R_MAX (unmarked), Z periodic. In both fields
    # the lines move to larger R with y, so a line leaves the mesh exactly
    # if its analytic end point lies beyond a wall: forward through the
    # outer wall (hit +1, xt_prime = nx), backward through the inner wall
    # (hit -1, xt_prime = -1)
    pol, grid, field = _grid_and_field(kind, dirichlet_walls=dirichlet_walls)
    ny, n = grid.ny, pol.n_nodes
    dy = grid.Ly / ny
    R0 = np.tile(pol.dof[:, 0], (ny, 1))
    Z0 = np.tile(pol.dof[:, 1], (ny, 1))
    y0 = np.repeat(grid.ycoords[:, None], n, axis=1)
    on_wall = np.isclose(pol.R, R_MIN) | np.isclose(pol.R, R_MAX)
    evolving = ~on_wall if dirichlet_walls else np.ones(n, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data, stats = us.build_grid_data(grid, field, k2=False)
    maps = us.trace_maps(grid, field)
    for name, sign in (("forward", +1), ("backward", -1)):
        R1, _ = field.line(R0, Z0, y0, y0 + sign * dy)
        # No end point so close to a wall that round-off decides
        assert np.min(np.abs(R1 - R_MAX)) > 1e-6
        assert np.min(np.abs(R1 - R_MIN)) > 1e-6
        expected = np.where(R1 > R_MAX, 1, np.where(R1 < R_MIN, -1, 0))
        # Only one side per direction, some hits and some lines inside
        assert set(np.unique(expected)) == {0, sign}
        assert np.array_equal(maps[f"{name}_hit"], expected), name
        xt = _expected_xt_prime(grid, expected, evolving)
        assert np.array_equal(_per_node(grid, data[f"{name}_xt_prime"]), xt), name
        # Evolving nodes whose line leaves have a boundary leg and a
        # parallel-boundary virtual cell, all others do not
        leaves = (expected != 0) & evolving[None, :]
        for var in (f"{name}_leg_boundary_number", f"{name}_cell_number"):
            assert np.array_equal(_per_node(grid, data[var]) >= 0, leaves), var
        assert np.array_equal(
            _per_node(grid, data[f"{name}_leg_interior_number"]) >= 0,
            (expected == 0) & evolving[None, :],
        )
        assert stats[f"{name}_hits"] == np.sum(expected != 0)


class _RadialSlabField(MagneticField):
    """Cartesian: ``B_x = a (x - xc)``, ``B_y = 1``, ``B_z = a (z - zc)``.
    Field lines move radially away from ``(xc, zc)``: the distance rho from
    the centre grows as ``rho(y) = rho0 exp(a (y - y0))``, the poloidal
    angle stays."""

    def __init__(self, a, xc, zc):
        self.a, self.xc, self.zc = a, xc, zc
        self.attributes = {}

    def Bxfunc(self, x, z, phi):
        return self.a * (np.asarray(x, dtype=float) - self.xc)

    def Byfunc(self, x, z, phi):
        return np.ones(np.shape(x))

    def Bzfunc(self, x, z, phi):
        return self.a * (np.asarray(z, dtype=float) - self.zc)


@pytest.mark.parametrize("dirichlet_walls", [True, False])
@pytest.mark.parametrize("near_wall_hits", [False, True])
def test_hit_side_marked_annulus(dirichlet_walls, near_wall_hits):
    # A gmsh annulus between the circles rho = RHO_IN (inner wall) and
    # rho = RHO_OUT (outer wall) around (XC, ZC), radial field lines. A line
    # ends beyond the outer wall if rho0 exp(+a dy) > RHO_OUT (hit +1) and
    # in the hole if rho0 exp(-a dy) < RHO_IN (hit -1), at every poloidal
    # angle: also where R is below the mesh centre (outer wall) or above it
    # (inner wall), where the rule for unmarked walls would give the other
    # side
    pytest.importorskip("gmsh")
    XC, ZC, RHO_IN, RHO_OUT = 2.0, 0.1, 0.3, 1.0
    h = 0.1
    th = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    circle = np.column_stack((np.cos(th), np.sin(th)))
    centre = np.array([XC, ZC])
    pol = us.UnstructuredPoloidalGrid.from_gmsh(
        centre + RHO_OUT * circle, centre + RHO_IN * circle, mesh_size=h
    )
    ny, Ly = 4, 4.0
    dy = Ly / ny
    field = _RadialSlabField(np.log(1.25) / dy, XC, ZC)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = us.UnstructuredGrid(
            pol,
            np.linspace(0, Ly, ny, endpoint=False),
            Ly,
            dirichlet_walls=dirichlet_walls,
        )
        data, _ = us.build_grid_data(
            grid, field, k2=False, near_wall_hits=near_wall_hits
        )
    maps = us.trace_maps(grid, field, near_wall_hits=near_wall_hits)
    d0 = pol.dof - centre
    rho0 = np.hypot(d0[:, 0], d0[:, 1])
    # The wall nodes lie on the circles (marked walls: inner first)
    assert np.allclose(rho0[pol.walls[0]], RHO_IN, rtol=1e-6)
    assert np.allclose(rho0[pol.walls[1]], RHO_OUT, rtol=1e-6)
    evolving = np.ones(pol.n_nodes, dtype=bool)
    if dirichlet_walls:
        evolving[np.concatenate(pol.walls)] = False
    # The mesh edge is the polygon through the wall nodes: it deviates from
    # the circle by at most the sagitta h^2/(8 rho) of a chord of twice the
    # node spacing. End points in that band are not decided analytically
    band = (2 * h) ** 2 / (8 * RHO_IN)
    # near_wall_hits: lines ending in a triangle with a wall node (at most
    # one triangle, 2 h, from the wall) are hits as well
    layer = 2 * h if near_wall_hits else 0.0
    assert RHO_IN + layer + band < RHO_OUT - layer - band
    for name, sign in (("forward", +1), ("backward", -1)):
        rho1 = np.tile(rho0 * 1.25**sign, (ny, 1))
        # The end points are on the analytic lines
        np.testing.assert_allclose(
            np.hypot(maps[f"{name}_R"] - XC, maps[f"{name}_Z"] - ZC), rho1, rtol=RTOL
        )
        hit = maps[f"{name}_hit"]
        beyond_outer = rho1 > RHO_OUT + band
        in_hole = rho1 < RHO_IN - band
        inside = (rho1 > RHO_IN + layer + band) & (rho1 < RHO_OUT - layer - band)
        assert np.all(hit[beyond_outer] == 1), name
        assert np.all(hit[in_hole] == -1), name
        assert np.all(hit[inside] == 0), name
        # Every hit is on the nearer circle (also the hits in the band and
        # the near-wall hits)
        nearer_outer = rho1 > 0.5 * (RHO_IN + RHO_OUT)
        assert np.array_equal(hit[hit != 0], np.where(nearer_outer, 1, -1)[hit != 0])
        # The analytic classes decide most lines, and each occurs on both
        # sides of the mesh centre in R
        decided = beyond_outer | in_hole | inside
        assert decided.mean() > (0.5 if near_wall_hits else 0.9)
        left = np.tile(pol.dof[:, 0] < XC, (ny, 1))
        definite = beyond_outer if sign > 0 else in_hole
        assert np.sum(definite & left) > 10 and np.sum(definite & ~left) > 10
        assert inside.sum() > 10
        xt = _expected_xt_prime(grid, hit, evolving)
        assert np.array_equal(_per_node(grid, data[f"{name}_xt_prime"]), xt), name
        # ... and independently of the returned hit, where it is decided
        got = _per_node(grid, data[f"{name}_xt_prime"])
        ev = np.tile(evolving, (ny, 1))
        assert np.all(got[beyond_outer & ev] == grid.nx)
        assert np.all(got[in_hole & ev] == -1)
        own = np.tile(grid.node_x, (ny, 1))
        assert np.array_equal(got[inside | ~ev], own[inside | ~ev])


@pytest.mark.parametrize("ends", ["not_periodic", "walls_y"])
@pytest.mark.parametrize("dirichlet_walls", [True, False])
def test_hit_side_past_the_y_ends(ends, dirichlet_walls):
    # Lines that leave through the ends in y (domain not periodic in y, or
    # walls_y) are hits on the outer wall: hit +1 and xt_prime = nx forward
    # from the last plane and backward from the first one, whatever R. The
    # field has B_R = 0 and Z is periodic, so there are no other hits
    pol = _slab_plane()
    ny, Ly = 4, 2.0
    grid = us.UnstructuredGrid(
        pol,
        np.linspace(0, Ly, ny, endpoint=False),
        Ly,
        yperiodic=ends != "not_periodic",
        walls_y=ends == "walls_y",
        dirichlet_walls=dirichlet_walls,
    )
    field = Slab(Bz=0.05, Bzprime=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data, _ = us.build_grid_data(grid, field, k2=False)
    maps = us.trace_maps(grid, field)
    n = pol.n_nodes
    on_wall = np.isclose(pol.R, R_MIN) | np.isclose(pol.R, R_MAX)
    evolving = ~on_wall if dirichlet_walls else np.ones(n, dtype=bool)
    # Nodes on both sides of the mesh centre in R
    assert np.any(pol.R[evolving] < pol.R.mean())
    assert np.any(pol.R[evolving] > pol.R.mean())
    for name, last in (("forward", ny - 1), ("backward", 0)):
        expected = np.zeros((ny, n), dtype=int)
        expected[last] = 1
        assert np.array_equal(maps[f"{name}_hit"], expected), name
        xt = _expected_xt_prime(grid, expected, evolving)
        assert np.all(xt[last, evolving] == grid.nx)
        assert np.array_equal(_per_node(grid, data[f"{name}_xt_prime"]), xt), name


@pytest.mark.parametrize(
    ("Ly", "ny"),
    [(10.0, 8), (2 * np.pi, 16), (2 * np.pi, 64), (2 * np.pi / 5, 40), (1.0, 5)],
)
def test_dy_is_exactly_Ly_over_ny(Ly, ny):
    # dy is Ly/ny in every plane, bitwise (also where a centred difference
    # of the linspace planes differs in the last bits, e.g. Ly = 2 pi with
    # ny >= 16), and planes within the uniformity tolerance give the same
    pol = us.UnstructuredPoloidalGrid.slab(4, 4, 1.0, 1.0)
    ycoords = np.linspace(0.0, Ly, ny, endpoint=False)
    for y in (ycoords, ycoords * (1 + 1e-14)):
        grid = us.UnstructuredGrid(pol, y, Ly, dirichlet_walls=False)
        assert np.array_equal(grid.dy(), np.full(ny, Ly / ny))


def test_ycoords_uniformity_tolerance():
    # Planes must be uniform to 1e-12 relative (the maps trace Ly/ny)
    pol = us.UnstructuredPoloidalGrid.slab(4, 4, 1.0, 1.0)
    ycoords = np.linspace(0.0, 1.0, 4, endpoint=False)
    us.UnstructuredGrid(pol, ycoords + [0, 1e-14, 0, 0], 1.0, dirichlet_walls=False)
    with pytest.raises(ValueError, match="uniformly spaced"):
        us.UnstructuredGrid(pol, ycoords + [0, 1e-11, 0, 0], 1.0, dirichlet_walls=False)


@pytest.mark.parametrize("family", ["bout_mms", "bout_mms_cyl", "bout_mms_cyl_sheared"])
def test_By_is_Byfunc(family):
    # By and By_cell_* are the physical B_y (Byfunc) at the unknowns and at
    # the traced half points, bitwise, for Cartesian and cylindrical fields
    grid, data, _ = us.make_test_grid(family, 8, k2=False)
    _, field, _ = us.family_spec(family, 8)
    ny = grid.ny
    R = np.array([grid.plane(j).dof[:, 0] for j in range(ny)])
    Z = np.array([grid.plane(j).dof[:, 1] for j in range(ny)])
    expected = [field.Byfunc(R[j], Z[j], grid.ycoords[j]) for j in range(ny)]
    assert np.array_equal(_per_node(grid, data["By"]), np.array(expected))
    maps = us.trace_maps(grid, field, progress=False)
    dy = grid.Ly / ny
    for name, post, sign in (
        ("forward", "_cell_yhigh", +1),
        ("backward", "_cell_ylow", -1),
    ):
        Rh, Zh = maps[f"{name}_half_R"], maps[f"{name}_half_Z"]
        yh = grid.ycoords + 0.5 * sign * dy
        expected = [field.Byfunc(Rh[j], Zh[j], yh[j]) for j in range(ny)]
        got = _per_node(grid, data[f"By{post}"])
        assert np.array_equal(got, np.array(expected)), post


class _ScaledRadiusField(MagneticField):
    """Cylindrical field whose major radius is not R (as CurvedSlab)"""

    def __init__(self, scale):
        self.scale = scale

    def Bxfunc(self, x, z, phi):
        return np.zeros_like(x)

    def Byfunc(self, x, z, phi):
        return np.ones_like(x)

    def Bzfunc(self, x, z, phi):
        return np.full_like(x, 0.1)

    def Rfunc(self, x, z, phi):
        return self.scale * np.asarray(x, dtype=float)


def test_major_radius_other_than_R_refused():
    # Fields with Rfunc != R at the nodes (e.g. CurvedSlab) are refused
    # before the tracing; Rfunc = R up to 1e-12 relative is accepted
    from ..field import CurvedSlab

    pol = us.UnstructuredPoloidalGrid.slab(4, 4, 1.0, 1.0, R0=1.0)
    for field in (CurvedSlab(Bz=0.1, Bzprime=0.0, Rmaj=1.5), _ScaledRadiusField(1.01)):
        with pytest.raises(ValueError, match="Rfunc"):
            us.make_unstructured_grid(
                None, pol, field, ny=2, Ly=0.1, dirichlet_walls=False, k2=False
            )
    us.make_unstructured_grid(
        None,
        pol,
        _ScaledRadiusField(1 + 1e-14),
        ny=2,
        Ly=0.1,
        dirichlet_walls=False,
        k2=False,
        progress=False,
    )
