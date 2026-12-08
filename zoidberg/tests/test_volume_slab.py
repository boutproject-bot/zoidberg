"""Cell volumes ``J dx dy dz`` of a structured grid against the analytic
flux-tube volume, as ``refine_parallel_integral`` is refined.

Field (cylindrical, y = toroidal angle phi), divergence-free::

    B_phi = 1 / p(phi),   B_Z = -(Z / R) dB_phi/dphi,   B_R = 0,
    p(phi) = p0 + p1 sin(phi) + p2 sin(2 phi) + ...

so that ``div B = (1/R) dB_phi/dphi + dB_Z/dZ = 0``. The field lines keep R
and scale Z by ``B_phi(phi0) / B_phi(phi)``, so the flux tube through a
rectangular cell (``dR x dZ`` at major radius R, Z centre 0) between
``phi0 -/+ dy/2`` has the exact volume::

    R dR dZ int B_phi(phi0) / B_phi(phi) dphi
        = R dR dZ p(phi0)^-1 int p(phi) dphi

(``int R dR`` over the cell is exactly ``R dR``), which zoidberg's ``J``
approximates with the trapezoidal rule of ``refine_parallel_integral``
intervals per half cell: second order.
"""

import numpy as np
import xarray as xr

from .. import field as zbfield
from .. import grid as zbgrid
from .. import poloidal_grid, zoidberg


def polyfunc(y, p):
    result = p[0]
    for i in range(1, len(p)):
        result += p[i] * np.sin(i * y)
    return result


def polyfunc_derivative(y, p):
    result = 0.0
    for i in range(1, len(p)):
        result += i * p[i] * np.cos(i * y)
    return result


def polyfunc_integral(a, b, p):
    """Integral of polyfunc from a to b"""
    result = p[0] * (b - a)
    for i in range(1, len(p)):
        result -= p[i] / i * (np.cos(i * b) - np.cos(i * a))
    return result


class fld(zbfield.MagneticField):
    def __init__(self, polynomials=None):
        """
        Parameters
        ----------
        polynomials : List of floats
            Sine coefficients of the inverse toroidal field:
            1/B_phi = polynomials[0] + polynomials[1]*sin(phi)
            + polynomials[2]*sin(2.0 * phi) ...

        """
        if polynomials is None:
            polynomials = [1.0]
        self.polynomials = polynomials
        self.attributes = {}

    def Byfunc(self, x, z, phi):
        return 1.0 / polyfunc(phi, self.polynomials) + 0.0 * x

    def Bxfunc(self, x, z, phi):
        return np.zeros(np.shape(x))

    def Bzfunc(self, x, z, phi):
        # -(Z/R) dB_phi/dphi, with dB_phi/dphi = -p'/p^2: divergence-free
        p = self.polynomials
        return z / x * polyfunc_derivative(phi, p) / polyfunc(phi, p) ** 2

    def Rfunc(self, x, z, phi):
        # Cylindrical coordinates: y is the toroidal angle
        return x


def test_slab_volume(tmp_path):
    p = [1.0, 0.3, -0.5, 0.2]
    field = fld(p)
    nx = 20
    ny = 8
    nz = 20
    Lx = Lz = 0.05
    mxg = 2  # RectangularPoloidalGrid default
    pol_grids = [
        poloidal_grid.RectangularPoloidalGrid(
            nx=nx, nz=nz, Lx=Lx, Lz=Lz, Rcentre=5.0, MXG=mxg
        )
        for _ in range(ny)
    ]
    ycoord = np.linspace(0.0, 2.0 * np.pi, ny, endpoint=False)
    grid = zbgrid.Grid(pol_grids, ycoord, 2.0 * np.pi, yperiodic=True)
    reffactors = [1, 5, 10, 20, 50]

    maps = {}
    for ref in reffactors:
        maps[ref] = zoidberg.make_maps(
            grid, field, refine_parallel_integral=ref, quiet=True
        )

    filename = tmp_path / f"testslabgrid_{nx}_{ny}_{nz}.nc"
    zoidberg.write_maps(grid, field, maps[1], metric2d=False, gridfile=str(filename))
    with xr.open_dataset(filename) as gf:
        dxdydz = (gf["dx"] * gf["dy"] * gf["dz"]).values
        # The written J is that of refine_parallel_integral=1
        np.testing.assert_allclose(gf["J"].values, maps[1]["J"], rtol=1e-12)

    # Analytic flux-tube volume of every cell (independent of the grid file)
    dR = Lx / (nx - 2 * mxg)
    dZ = Lz / nz
    dy = 2.0 * np.pi / ny
    R = pol_grids[0].R[:, None, :]
    tube = polyfunc_integral(ycoord - dy / 2, ycoord + dy / 2, p) / polyfunc(ycoord, p)
    exact = R * dR * dZ * tube[None, :, None]

    errors = []
    for ref in reffactors:
        cellvolumes = maps[ref]["J"] * dxdydz
        errors.append(np.max(np.abs(cellvolumes / exact - 1)))

    a, _b = np.polyfit(np.log(reffactors), np.log(errors), 1)
    print("Errors:", errors)
    print("Convergence:", -a)

    # Second order in refine_parallel_integral
    assert -a >= 1.8, (errors, -a)
    # and the finest J is the flux-tube volume to 1.3e-4 (6.7e-5 measured)
    assert errors[-1] < 1.3e-4, errors
