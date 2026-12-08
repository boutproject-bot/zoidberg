"""Grid volumes against analytic volumes (VOL-MMS), structured and
unstructured grids.

Field: cylindrical (y = toroidal angle phi), divergence-free, with ``B_phi``
varying along the field lines::

    B_phi = B0 / g(phi),   B_Z = (Z / R) B0 eps m cos(m phi) / g(phi)^2,
    B_R = 0,               g(phi) = 1 + eps sin(m phi)

The field lines keep R and scale Z: ``Z(phi) = Z(phi0) g(phi) / g(phi0)``. So
an elliptic annulus centred on Z = 0 whose Z semi-axes grow like ``g(phi)``
is bounded by flux surfaces, and every volume is analytic: the poloidal
volume element ``int R dA`` of the plane at phi is
``pi (RO AO BO - RI AI BI) g(phi)`` (inner ellipse shifted in R, so that the
chord errors of the inner and outer walls do not cancel), and the volume
between phi1 and phi2 is ``pi (RO AO BO - RI AI BI) (G(phi2) - G(phi1))``,
G the antiderivative of g. A flux tube keeps its R and its cross-section
scales with ``g(phi) = B_phi(phi0) / B_phi(phi)``.

Checked (error and measured order, each with negative controls showing
that a wrong volume fails the same check):

* structured ``dagp_fv_volume`` (summed over the evolving x range)
* structured traced ``J`` (``J dx dy dz`` summed per plane)
* unstructured ``dagp_us_volume`` (summed over the nodes of a plane)
* unstructured K2 flux-tube volume ``tube_volume="B"`` (summed over the
  tubes leaving a plane)
"""

import warnings
from typing import ClassVar

import numpy as np
import pytest
import xarray as xr

from . import field as zbfield
from . import grid as zbgrid
from . import poloidal_grid, stencil_dagp_fv, zoidberg
from . import unstructured as us
from .unstructured_parallel import Pair, _k2_tube_volumes

RO, AO, BO = 1.5, 0.4, 0.6  # outer ellipse: centre R, semi-axes R, Z
RI, AI, BI = 1.62, 0.15, 0.25  # inner ellipse (shifted in R)
EPS, M, B0 = 0.3, 1, 1.0
LY = 2 * np.pi
VR = np.pi * (RO * AO * BO - RI * AI * BI)  # int R dA at g = 1


def g(phi):
    return 1.0 + EPS * np.sin(M * phi)


def G(phi):
    """Antiderivative of g"""
    return phi - EPS / M * np.cos(M * phi)


class BreathingField(zbfield.MagneticField):
    attributes: ClassVar[dict] = {}

    def Byfunc(self, x, z, phi):
        return B0 / g(phi) + 0.0 * x

    def Bxfunc(self, x, z, phi):
        return 0.0 * x

    def Bzfunc(self, x, z, phi):
        return z / x * B0 * EPS * M * np.cos(M * phi) / g(phi) ** 2

    def Rfunc(self, x, z, phi):
        return np.full(np.shape(x), x)


def _order(ns, errors):
    return -np.polyfit(np.log(ns), np.log(errors), 1)[0]


def _passes(ns, errors, bounds, min_order):
    """The check of every test: each error below its bound and the
    measured order at least ``min_order``"""
    errors = np.asarray(errors)
    return bool(np.all(errors < bounds)) and _order(ns, errors) >= min_order


# ---------------------------------------------------------------------------
# Structured grids


def _structured_plane(nx, nz, phi):
    """Elliptic-polar grid with the walls on the cell faces of the evolving
    range (MXG = 2): x index 1.5 on the inner, nx - 2.5 on the outer wall"""
    s = (np.arange(nx) - 1.5) / (nx - 4)
    th = 2 * np.pi * np.arange(nz) / nz
    Rc = RI + (RO - RI) * s
    a = AI + (AO - AI) * s
    b = (BI + (BO - BI) * s) * g(phi)
    R = Rc[:, None] + a[:, None] * np.cos(th)[None, :]
    Z = b[:, None] * np.sin(th)[None, :]
    return poloidal_grid.StructuredPoloidalGrid(R, Z)


# (nx, nz, ny); nz is fine enough that its (spectral) error does not limit
STRUCTURED = ((12, 64, 4), (20, 64, 8), (36, 64, 16))
STRUCTURED_N = np.array([c[2] for c in STRUCTURED])


@pytest.fixture(scope="module")
def structured_files(tmp_path_factory):
    out = []
    field = BreathingField()
    for nx, nz, ny in STRUCTURED:
        ys = np.linspace(0.0, LY, ny, endpoint=False)
        pols = [_structured_plane(nx, nz, y) for y in ys]
        grid = zbgrid.Grid(pols, ys, LY, yperiodic=True)
        # refine_parallel_integral=5 keeps the test fast; the y integral of
        # J is then second order like the poloidal one
        maps = zoidberg.make_maps(grid, field, quiet=True, refine_parallel_integral=5)
        fn = tmp_path_factory.mktemp("vol") / f"breathing_{nx}_{ny}_{nz}.fci.nc"
        zoidberg.write_maps(grid, field, maps, metric2d=False, gridfile=str(fn))
        with xr.open_dataset(fn) as ds:
            d = {k: ds[k].values for k in ("J", "dx", "dy", "dz")}
        d["ys"] = ys
        d["R"] = np.array([p.R for p in pols]).transpose(1, 0, 2)
        out.append(d)
    return out


def _structured_J_errors(files, modify=lambda d, vol: vol):
    errors = []
    for d in files:
        nx = d["J"].shape[0]
        dy = d["dy"].flat[0]
        vol = modify(d, d["J"] * d["dx"] * d["dy"] * d["dz"])
        V = vol[2 : nx - 2].sum(axis=(0, 2))  # evolving x range
        ys = d["ys"]
        ref = VR * (G(ys + dy / 2) - G(ys - dy / 2))
        errors.append(np.max(np.abs(V / ref - 1)))
    return np.array(errors)


FV_RES = ((12, 16), (20, 32), (36, 64), (68, 128))
FV_N = np.array([c[1] for c in FV_RES])
FV_PHI = 0.7


@pytest.fixture(scope="module")
def structured_fv():
    """dagp_fv_volume as zoidberg.MapWriter.add_dagp computes it (one
    plane, at phi = FV_PHI), and R, for each resolution. The error comes
    from z (the wall polylines and the spline of the plane), so nz is
    refined"""
    out = []
    for nx, nz in FV_RES:
        pol = _structured_plane(nx, nz, FV_PHI)
        vol = stencil_dagp_fv.doit([pol], isSlab=False)["dagp_fv_volume"][:, 0, :]
        out.append({"vol": vol, "R": pol.R})
    return out


def _structured_fv_errors(planes, modify=lambda d, vol: vol):
    errors = []
    for d in planes:
        nx = d["vol"].shape[0]
        A = modify(d, d["vol"])[2 : nx - 2].sum()  # evolving x range
        errors.append(abs(A / (VR * g(FV_PHI)) - 1))
    return np.array(errors)


# Bounds: about 2x the errors measured on 2026-12-08 (VOL-CHECK-1)
J_BOUNDS = np.array([2e-3, 5e-4, 1.3e-4])
FV_BOUNDS = np.array([6e-4, 1.2e-4, 3e-5, 7e-6])


def test_structured_J_flux_tube_volume(structured_files):
    # sum over a plane of J dx dy dz = volume between phi -/+ dy/2
    errors = _structured_J_errors(structured_files)
    assert _passes(STRUCTURED_N, errors, J_BOUNDS, 1.8), (
        errors,
        _order(STRUCTURED_N, errors),
    )
    # Negative controls: the same check rejects
    # - J without the major radius (Cartesian volume)
    no_R = _structured_J_errors(structured_files, lambda d, v: v / d["R"])
    assert not _passes(STRUCTURED_N, no_R, J_BOUNDS, 1.8), no_R

    # - J without the B_phi(phi0)/B_phi(phi) weighting along the cell
    #   (planar area times R dy at the plane: second order too, but about
    #   40x larger)
    def no_B(d, vol):
        ys = d["ys"]
        dy = d["dy"].flat[0]
        mean_g = (G(ys + dy / 2) - G(ys - dy / 2)) / (dy * g(ys))
        return vol / mean_g[None, :, None]

    errors_no_B = _structured_J_errors(structured_files, no_B)
    assert not _passes(STRUCTURED_N, errors_no_B, J_BOUNDS, 1.8), errors_no_B
    # - a volume 0.1 % too large
    big = _structured_J_errors(structured_files, lambda d, v: 1.001 * v)
    assert not _passes(STRUCTURED_N, big, J_BOUNDS, 1.8), big


def test_structured_dagp_fv_volume(structured_fv):
    # sum over the evolving cells of a plane of dagp_fv_volume = int R dA
    errors = _structured_fv_errors(structured_fv)
    assert _passes(FV_N, errors, FV_BOUNDS, 1.8), (errors, _order(FV_N, errors))
    # Negative controls: without R (planar area); also summing the boundary
    # rows x = 1 and nx - 2 (cells outside the walls); 0.01 % too large
    planar = _structured_fv_errors(structured_fv, lambda d, v: v / d["R"])
    assert not _passes(FV_N, planar, FV_BOUNDS, 1.8), planar

    def with_boundary_rows(d, v):
        w = v.copy()
        nx = w.shape[0]
        w[2] += w[1]
        w[nx - 3] += w[nx - 2]
        return w

    wide = _structured_fv_errors(structured_fv, with_boundary_rows)
    assert not _passes(FV_N, wide, FV_BOUNDS, 1.8), wide
    big = _structured_fv_errors(structured_fv, lambda d, v: 1.0001 * v)
    assert not _passes(FV_N, big, FV_BOUNDS, 1.8), big


# ---------------------------------------------------------------------------
# Unstructured grids


def _walls():
    th = np.linspace(0.0, 2 * np.pi, 400, endpoint=False)
    outer = np.column_stack((RO + AO * np.cos(th), BO * np.sin(th)))
    inner = np.column_stack((RI + AI * np.cos(th), BI * np.sin(th)))
    return outer, inner


def _unstructured_planes(mesh_size, ys):
    """One gmsh mesh, mapped to every plane by the exact field-line map
    (Z scaled by g), with centroid unknowns"""
    outer, inner = _walls()
    p0 = us.UnstructuredPoloidalGrid.from_gmsh(outer, inner, mesh_size=mesh_size)
    planes = []
    for y in ys:
        p = us.UnstructuredPoloidalGrid(p0.R, p0.Z * g(y), p0.triangles, walls=p0.walls)
        p.use_centroid_dofs()
        planes.append(p)
    return planes


def _signed_int_R(p0, p1, p2):
    """int R dA over the triangles (p0, p1, p2), arrays (n, 2), with the
    sign of their orientation"""
    area = 0.5 * (
        (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
        - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    )
    return area * (p0[:, 0] + p1[:, 0] + p2[:, 0]) / 3.0


def _dual_int_R(pol):
    """int R dA over the dual cell of every node, from the triangles alone
    (independent of the dual-cell code): the dual face of an interior edge
    joins the centroids of its two triangles, that of a wall edge joins the
    centroid to the edge midpoint; each face and each end node of its edge
    span a triangle"""
    pts = np.column_stack((pol.R, pol.Z))
    t = np.array(pol.triangles)
    P = pts[t]
    ccw = _signed_int_R(P[:, 0], P[:, 1], P[:, 2]) > 0
    t[~ccw] = t[~ccw][:, ::-1]
    C = pts[t].mean(axis=1)
    left = {}  # directed edge (a, b), counter-clockwise in its triangle
    for v in range(3):
        for k, (a, b) in enumerate(zip(t[:, v], t[:, (v + 1) % 3])):
            left[(a, b)] = k
    out = np.zeros(pol.n_nodes)
    for (a, b), k in left.items():
        if (b, a) in left:
            if a > b:
                continue  # each interior edge once
            # around a counter-clockwise: right triangle, then left one
            c_right, c_left = C[left[(b, a)]], C[k]
            out[a] += _signed_int_R(pts[[a]], c_right[None], c_left[None])[0]
            out[b] += _signed_int_R(pts[[b]], c_left[None], c_right[None])[0]
        else:
            m = 0.5 * (pts[a] + pts[b])
            out[a] += _signed_int_R(pts[[a]], m[None], C[[k]])[0]
            out[b] += _signed_int_R(pts[[b]], C[[k]], m[None])[0]
    return out


MESH_SIZES = np.array([0.1, 0.05, 0.025])
US_BOUNDS = np.array([6e-4, 2.2e-4, 4.5e-5])


@pytest.fixture(scope="module")
def unstructured_volumes(tmp_path_factory):
    """dagp_us_volume of the grid file (node rows), shape (ny, n_nodes), and
    the evolving mask, for each mesh size"""
    field = BreathingField()
    ny = 2
    ys = np.linspace(0.0, LY, ny, endpoint=False)
    out = []
    for h in MESH_SIZES:
        planes = _unstructured_planes(h, ys)
        fn = tmp_path_factory.mktemp("vol") / f"breathing_us_{h:g}.fci.nc"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            grid, _, _ = us.make_unstructured_grid(
                str(fn), planes, field, ny, LY, k2=False, multiple_of=1, progress=False
            )
        with xr.open_dataset(fn) as ds:
            vol = ds["dagp_us_volume"].values[grid.node_x, :, 0].T
        out.append((ys, vol, grid.evolving))
    return out


def _us_errors(volumes, select=lambda vol, ev: vol, factor=1.0):
    return np.array(
        [
            np.max(np.abs(factor * select(vol, ev).sum(axis=1) / (VR * g(ys)) - 1))
            for ys, vol, ev in volumes
        ]
    )


def test_unstructured_dagp_us_volume(unstructured_volumes):
    # sum over the nodes of a plane (wall nodes included: the dual cells
    # tile the triangulated domain) = int R dA; the error is the chord error
    # of the straight wall segments, O(h^2)
    errors = _us_errors(unstructured_volumes)
    ns = 1 / MESH_SIZES
    assert _passes(ns, errors, US_BOUNDS, 1.8), (errors, _order(ns, errors))
    # Negative controls: the evolving nodes only (wall half-cells missing,
    # O(h)); 0.1 % too large; planar areas (no R) are checked below
    ev_only = _us_errors(unstructured_volumes, lambda v, ev: v[:, ev])
    assert not _passes(ns, ev_only, US_BOUNDS, 1.8), ev_only
    big = _us_errors(unstructured_volumes, factor=1.001)
    assert not _passes(ns, big, US_BOUNDS, 1.8), big


def test_unstructured_dagp_us_volume_needs_R():
    # Negative control without a grid file: the planar dual areas (what
    # dagp_us_volume would be without the R weighting) fail the check
    ys = np.zeros(1)
    errors = []
    for h in MESH_SIZES:
        (p,) = _unstructured_planes(h, ys)
        errors.append(abs(p.dual_volumes().sum() / VR - 1))
    assert not _passes(1 / MESH_SIZES, errors, US_BOUNDS, 1.8), errors
    # ...while the R-weighted ones pass (as in the grid file)
    errors = [
        abs(
            _unstructured_planes(h, ys)[0].dual_volumes(cylindrical=True).sum() / VR - 1
        )
        for h in MESH_SIZES
    ]
    assert _passes(1 / MESH_SIZES, errors, US_BOUNDS, 1.8), errors


TUBE_NY = np.array([8, 16, 32])
TUBE_BOUNDS = np.array([1e-4, 7e-6, 4.5e-7])


def _tube_errors(tube_volume=None):
    """Largest relative error over the planes of the summed forward tube
    volumes of the evolving nodes of a plane (K2 gives the Dirichlet wall
    nodes no tubes), against the exact volume of these tubes: their dual
    cells are mapped exactly onto the next plane (Z scaled by g), so the
    volume is int R dA over the cells at phi = 0 times G(phi + dy) - G(phi)"""
    field = BreathingField()
    tube_volume = tube_volume or _k2_tube_volumes
    errors = []
    for ny in TUBE_NY:
        ys = np.linspace(0.0, LY, ny, endpoint=False)
        planes = _unstructured_planes(0.1, ys)
        grid = us.UnstructuredGrid(planes, ys, LY, dirichlet_walls=True, multiple_of=1)
        maps = us.trace_maps(grid, field, progress=False)
        dy = LY / ny
        ev = grid.evolving
        cells0 = _dual_int_R(planes[0])[ev].sum() / g(ys[0])
        err = 0.0
        for j in range(ny):
            pair = Pair("forward", 1, j, (j + 1) % ny, ev)
            V = tube_volume(grid, field, maps, pair, planes[j].dual_volumes())[ev]
            ref = cells0 * (G(ys[j] + dy) - G(ys[j]))
            err = max(err, abs(V.sum() / ref - 1))
        errors.append(err)
    return np.array(errors)


def test_unstructured_k2_tube_volume_B():
    # K2 tube_volume="B": V = A B_phi(phi0) int R/B_phi dphi (Simpson rule
    # with the traced half point), fourth order in dy
    errors = _tube_errors()
    assert _passes(TUBE_NY, errors, TUBE_BOUNDS, 3.5), (errors, _order(TUBE_NY, errors))

    # Negative controls: tube volume without the B weighting (V = A R dy,
    # what tube_volume="dV" assumes); without R
    def no_B(grid, field, maps, pair, A):
        return A * grid.plane(pair.j).dof[:, 0] * grid.dy()[pair.j]

    errors = _tube_errors(no_B)
    assert not _passes(TUBE_NY, errors, TUBE_BOUNDS, 3.5), errors

    def no_R(grid, field, maps, pair, A):
        return (
            _k2_tube_volumes(grid, field, maps, pair, A) / grid.plane(pair.j).dof[:, 0]
        )

    errors = _tube_errors(no_R)
    assert not _passes(TUBE_NY, errors, TUBE_BOUNDS, 3.5), errors
