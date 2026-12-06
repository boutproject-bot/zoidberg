"""Metric and wall-hit side of unstructured grids in fields whose magnitude
changes along the field lines (CODE-1-ZB; review items N1, B3).

The references are the analytic field lines of the fields defined here;
nothing is taken from the output of the code under test. The only
discretisation in the checked variables is the field-line integration
(``rtol = 1e-10`` per step of at most a quarter turn), so the written values
must agree with the analytic ones to ``RTOL = 1e-7`` (measured: about 1e-10).
"""

import warnings

import numpy as np
import pytest

from . import unstructured as us
from .field import MagneticField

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
    # N1/B3: every written metric variable against the analytic field, at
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

