"""Test grids for BOUT++ and Hermes-3 made with :mod:`zoidberg.unstructured`.

The families are small analytic cases (slab and cylinder, jittered lattice
meshes) for the tests of BOUT++'s unstructured FCI operators. The names of
this module are also available from :mod:`zoidberg.unstructured`.
"""

import inspect

import numpy as np

from . import unstructured as us
from .field import MagneticField, Screwpinch, Slab

# Parameters of the BOUT-dev MMS-spatial-fci-unstructured test grids. These
# match tests/MMS/spatial/fci (Slab(Bz=0.05, Bzprime=0.1), Lx = 0.1,
# Lz = 1, ylength = 10), with 8 fixed R layers and jitter in Z only.
BOUT_MMS = {
    "nR": 8,
    "Lx": 0.1,
    "Lz": 1.0,
    "R0": -0.05,
    "Z0": 0.0,
    "Ly": 10.0,
    "jitter": 0.2,
    "seed": 1234,
}


# Isotropic variant of BOUT_MMS (same geometry and field): nR grows with n
# (nR = n / nR_divisor), jitter in R and Z, so that the plane mesh is
# isotropic at every resolution (BOUT_MMS keeps nR = 8 fixed, so its plane
# mesh goes from anisotropic to isotropic within n = 8-64)
BOUT_MMS_ISO = dict(BOUT_MMS, nR_divisor=8, nR_min=4, seed=2345)


# Cylindrical test grids: pure toroidal field (Screwpinch without shear) on
# an annulus R in [1, 2] with Dirichlet walls, periodic in Z (Lz = 1).
BOUT_MMS_CYL = {"R0": 1.0, "Lx": 1.0, "Lz": 1.0, "ny": 4, "jitter": 0.2, "seed": 4321}

# Cylindrical grids with a sheared field for the parallel operators: the
# annulus of BOUT_MMS_CYL with B_phi = 1/R and a vertical field
# B_Z = Bz0 + Bzprime (R - Rc), so that field lines move in Z (periodic) and
# the parallel maps interpolate; n planes over the full torus. The walls are
# evolving nodes by default (field lines do not reach them), so that the
# support operators conserve exactly; with dirichlet_walls=True part of the
# parallel flux goes into the wall nodes through the interpolation stencils.
BOUT_MMS_CYL_SHEARED = dict(
    BOUT_MMS_CYL,
    ny=None,
    Bz0=0.1,
    Bzprime=0.1,
    Rc=1.5,
    seed=5678,
    dirichlet_walls=False,
)


class ShearedCylinderField(MagneticField):
    """Field of :data:`BOUT_MMS_CYL_SHEARED` (cylindrical, y = toroidal angle):
    ``B_R = 0``, ``B_phi = 1/R``, ``B_Z = Bz0 + Bzprime (R - Rc)``."""

    def __init__(self, Bz0=0.1, Bzprime=0.1, Rc=1.5):
        self.Bz0, self.Bzprime, self.Rc = float(Bz0), float(Bzprime), float(Rc)
        self.attributes = {}

    def Bxfunc(self, x, z, phi):
        return np.zeros(np.shape(x))

    def Byfunc(self, x, z, phi):
        return 1.0 / np.asarray(x, dtype=float)

    def Bzfunc(self, x, z, phi):
        return self.Bz0 + self.Bzprime * (np.asarray(x, dtype=float) - self.Rc)

    def Rfunc(self, x, z, phi):
        return np.asarray(x, dtype=float)


def _family_params(defaults, kwargs):
    unknown = set(kwargs) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown test-grid family parameters {sorted(unknown)}")
    return dict(defaults, **kwargs)


def family_spec(family, n, **kwargs):
    """Poloidal mesh, field and layout of a test-grid family.

    The planes have centroidally relaxed nodes as unknowns (``slab`` of
    :class:`zoidberg.unstructured.UnstructuredPoloidalGrid` with
    ``relax=True``; on the walls of ``bout_mms_iso`` and the cylinder
    families the wall nodes stay on the wall, half a cell from their
    dual-cell centroid).

    Parameters
    ----------
    family : str
        Name of the family, see :func:`make_test_grid`
    n : int
        Resolution: nodes in Z (and planes, where the family says so)
    centroid_dofs : bool, optional
        Put the unknowns at the dual-cell centroids (``use_centroid_dofs``),
        which the K2 divergence needs for second order next to walls
    **kwargs
        Override the family parameters (``seed``, ``jitter``, ...)

    Returns
    -------
    poloidal : UnstructuredPoloidalGrid
        The mesh of every plane
    field : MagneticField
        The magnetic field
    layout : dict
        The keyword arguments ``ny``, ``Ly``, ``yperiodic`` and
        ``dirichlet_walls`` of
        :func:`zoidberg.unstructured.make_unstructured_grid`
    """
    centroid_dofs = kwargs.pop("centroid_dofs", False)
    if family == "bout_mms_cyl_sheared":
        p = _family_params(BOUT_MMS_CYL_SHEARED, kwargs)
        pol = us.UnstructuredPoloidalGrid.slab(
            n + 1,
            n,
            p["Lx"],
            p["Lz"],
            R0=p["R0"],
            Z0=0.0,
            jitter=p["jitter"],
            jitter_dirs="rz",
            periodic_R=False,
            periodic_Z=True,
            seed=p["seed"] + n,
            r_on_walls=True,
        )
        field = ShearedCylinderField(p["Bz0"], p["Bzprime"], p["Rc"])
        layout = {
            "ny": p["ny"] or n,
            "Ly": 2.0 * np.pi,
            "yperiodic": True,
            "dirichlet_walls": p["dirichlet_walls"],
        }
    elif family == "bout_mms_cyl":
        p = _family_params(BOUT_MMS_CYL, kwargs)
        pol = us.UnstructuredPoloidalGrid.slab(
            n + 1,
            n,
            p["Lx"],
            p["Lz"],
            R0=p["R0"],
            Z0=0.0,
            jitter=p["jitter"],
            jitter_dirs="rz",
            periodic_R=False,
            periodic_Z=True,
            seed=p["seed"] + n,
            r_on_walls=True,
        )
        field = Screwpinch(xcentre=p["R0"] + 0.5 * p["Lx"], shear=0.0, Btor=1.0)
        layout = {
            "ny": p["ny"],
            "Ly": 2.0 * np.pi,
            "yperiodic": True,
            "dirichlet_walls": True,
        }
    elif family == "bout_mms_iso":
        p = _family_params(BOUT_MMS_ISO, kwargs)
        pol = us.UnstructuredPoloidalGrid.slab(
            max(p["nR_min"], n // p["nR_divisor"]),
            n,
            p["Lx"],
            p["Lz"],
            R0=p["R0"],
            Z0=p["Z0"],
            jitter=p["jitter"],
            jitter_dirs="rz",
            periodic_R=False,
            periodic_Z=True,
            seed=p["seed"] + n,
            r_on_walls=True,
        )
        field = Slab(Bz=0.05, Bzprime=0.1)
        layout = {"ny": n, "Ly": p["Ly"], "yperiodic": True, "dirichlet_walls": False}
    elif family == "bout_mms":
        p = _family_params(BOUT_MMS, kwargs)
        pol = us.UnstructuredPoloidalGrid.slab(
            p["nR"],
            n,
            p["Lx"],
            p["Lz"],
            R0=p["R0"],
            Z0=p["Z0"],
            jitter=p["jitter"],
            jitter_dirs="z",
            periodic_R=False,
            periodic_Z=True,
            seed=p["seed"] + n,
        )
        field = Slab(Bz=0.05, Bzprime=0.1)
        layout = {"ny": n, "Ly": p["Ly"], "yperiodic": True, "dirichlet_walls": False}
    else:
        raise ValueError(f"Unknown test-grid family '{family}'")
    if centroid_dofs:
        pol.use_centroid_dofs()
    return pol, field, layout


def make_test_grid(family, n, filename=None, **kwargs):
    """Make a test grid of one of the families used by the BOUT++ and
    Hermes-3 tests.

    Other grids are built by the callers with
    :func:`zoidberg.unstructured.make_unstructured_grid`.

    Parameters
    ----------
    family : str
        ``"bout_mms"`` (MMS-spatial-fci-unstructured, Slab field),
        ``"bout_mms_iso"`` (same geometry and field, nR = n/8 and jitter in
        R and Z, so the plane mesh is isotropic at every n),
        ``"bout_mms_cyl"`` (cylindrical case of that test, toroidal field)
        or ``"bout_mms_cyl_sheared"`` (cylindrical, sheared field, ``n``
        planes; for the parallel operators)
    n : int
        Resolution
    filename : str, optional
        Grid file to write (``None``: no file)
    **kwargs
        Options of :func:`zoidberg.unstructured.build_grid_data` (e.g.
        ``k2=False``, ``processes``) are passed to it, ``wall_layout``
        (must be 1) and ``wall_placement`` to the grid (see
        :class:`zoidberg.unstructured.UnstructuredGrid`); the others
        override the family parameters (``seed``, ``jitter``, ...; unknown
        ones are refused)

    Returns
    -------
    grid : UnstructuredGrid
    data : dict
        The grid variables
    stats : dict
        Statistics of :func:`zoidberg.unstructured.build_grid_data`
    """
    build_keys = set(inspect.signature(us.build_grid_data).parameters) - {
        "grid",
        "field",
    }
    build = {k: kwargs.pop(k) for k in list(kwargs) if k in build_keys}
    wall_layout = kwargs.pop("wall_layout", 1)
    wall_placement = kwargs.pop("wall_placement", "spread")
    pol, field, layout = family_spec(family, n, **kwargs)
    return us.make_unstructured_grid(
        filename,
        pol,
        field,
        **layout,
        wall_layout=wall_layout,
        wall_placement=wall_placement,
        **build,
    )


def family_grid(family, n, wall_layout=1, wall_placement="spread", **kwargs):
    """The grid and field of a test-grid family, without computing the grid
    data (e.g. for :func:`zoidberg.unstructured.add_k2_to_file`).

    Parameters
    ----------
    family, n, **kwargs
        As for :func:`family_spec`
    wall_layout, wall_placement
        See :class:`zoidberg.unstructured.UnstructuredGrid`

    Returns
    -------
    grid : UnstructuredGrid
    field : MagneticField
    """
    pol, field, layout = family_spec(family, n, **kwargs)
    ny = layout.pop("ny")
    grid = us.UnstructuredGrid(
        pol,
        np.linspace(0.0, layout["Ly"], ny, endpoint=False),
        layout["Ly"],
        yperiodic=layout["yperiodic"],
        dirichlet_walls=layout["dirichlet_walls"],
        wall_layout=wall_layout,
        wall_placement=wall_placement,
    )
    return grid, field


__all__ = [
    "BOUT_MMS",
    "BOUT_MMS_CYL",
    "BOUT_MMS_CYL_SHEARED",
    "BOUT_MMS_ISO",
    "ShearedCylinderField",
    "family_grid",
    "family_spec",
    "make_test_grid",
]
