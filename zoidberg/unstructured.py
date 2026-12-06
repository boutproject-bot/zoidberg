"""Unstructured poloidal grids for BOUT++ FCI.

This module generates BOUT++ grid files for flux-coordinate independent
(FCI) simulations in which every poloidal plane is an unstructured
triangle mesh instead of a logically rectangular ``(x, z)`` grid.

Grid-file contract
==================

The BOUT++ side (``FCIMap``, ``PrecomputedInterpolation``,
``FV::Div_a_Grad_perp_FCI_unstructured``, ``PetscOperators``) relies on
the following layout and variables.

Layout ("nodes along x", ``wall_layout = 1``)
    ``nx = n_nodes + 2``, ``ny`` poloidal planes, ``nz = 1``. Every node is
    stored at one x index in ``1..n_nodes`` (``MXG = 1``), the same in every
    plane, wall nodes included (without Dirichlet walls node ``k`` is at
    ``x = 1 + k``); ``MXG = 1`` and ``MYG = 1`` are written to the file. The
    guard cell on either side is padding.
    Its ``cell_number`` is ``-1``, so no unstructured operator ever
    references it. Its geometric fields are copies of the nearest
    node, so all values are finite. BOUT++ splits the nodes in
    ``xstart..xend`` (all nodes, wall nodes included) evenly between the
    ``NXPE`` processors in x, so ``NXPE`` must divide ``n_nodes``. With the
    default ``multiple_of`` = 4, NXPE in {1, 2, 4} is valid; other counts
    only give a warning with the valid ``NXPE`` values.
    Nodes are sorted in Morton (Z-order) to improve locality.
    The grid integer ``wall_layout = 1`` is the version key of this layout
    (BOUT++ refuses unstructured grids without it), and the 3D integer
    ``wall_node`` marks the nodes: 0 evolving node, 1 inner wall, 2 outer
    wall, -1 padding (all nodes are 0 without Dirichlet walls). Both are
    written for every grid, as is ``wall_placement`` (see Dirichlet walls).

Dirichlet walls (optional, ``dirichlet_walls=True``)
    The wall nodes lie inside ``xstart..xend`` like the evolving nodes, at
    any x. With ``wall_placement="spread"`` (the default of
    :class:`UnstructuredGrid`) they are spread evenly between the evolving
    nodes (see :meth:`UnstructuredGrid._layout`), so that every x-processor
    of every valid ``NXPE`` gets the same number of evolving nodes and of
    wall nodes (to 1). With ``wall_placement="ends"`` they are at the two x
    ends (inner-wall nodes, evolving nodes, outer-wall nodes), so that the
    evolving nodes are contiguous in x. The grid integer ``wall_placement``
    records it: 1 if the wall nodes were spread; 0 (or absent) for the wall
    nodes at the two x ends and for grids without wall nodes (or without
    evolving nodes), where nothing is spread. Both are the same layout:
    ``cell_number`` per node and all matrices are identical, only the x
    positions differ (a restart file of one placement does not fit a grid
    of the other). The padding cells copy the nearest node, an evolving
    node unless the walls are at least half the nodes. The anchors use
    plain distances in (R, Z) (periodicity ignored). The walls are the
    planes' marked
    ``walls`` (any shape; e.g. the flux surfaces or the boundary loops of a
    gmsh mesh, see :meth:`UnstructuredPoloidalGrid.from_gmsh`), or, for
    unmarked meshes not periodic in R, the lines of minimum and maximum R.
    Wall nodes have ``cell_number >= 0`` (the x-boundary cells of the cell
    space: evolving cells first, then the walls, by wall kind and node
    index, wherever they are in x), no divergence row and no
    parallel legs, and are never parallel-boundary points: their
    ``forward_xt_prime``/``backward_xt_prime`` are their own x index.
    BOUT++ does not evolve them; set them with the ``dirichlet_node``
    boundary condition, which evaluates the boundary value at each wall
    node (``wall_node > 0``). ``n_nodes`` counts all nodes.

Meshing
    :meth:`UnstructuredPoloidalGrid.from_gmsh` meshes a disc or annulus with
    gmsh; :func:`gmsh_planes` meshes every poloidal cross-section
    independently and equalises the node counts that the layout requires
    (same number of nodes and of wall nodes in every plane). gmsh is only
    imported there.

Flag
    ``unstructured = 1`` (int).

Cell and leg numbering (as :func:`zoidberg.weights.assign_cell_space_numbers`)
    ``n_nodes``: nodes per plane (with Dirichlet walls including the wall
    nodes).
    ``total_cells``: size of the cell space (rows of the divergence matrices).
    ``cell_number``: stored cell number of each node (``-1`` for padding).
    ``forward_cell_number`` / ``backward_cell_number``: parallel-boundary
    virtual cell of a node whose forward/backward field line leaves the
    domain (else ``-1``).
    ``n_forward_legs`` / ``n_backward_legs``: number of legs (one per
    evolving node and plane) in each direction.
    ``forward_leg_interior_number`` / ``backward_leg_interior_number``: leg
    number of a node whose field line stays inside the domain (else ``-1``).
    ``forward_leg_boundary_number`` / ``backward_leg_boundary_number``: leg
    number of a node whose field line leaves the domain (else ``-1``).

Geometry and maps
    ``R``, ``Z``, ``Rxy``; ``forward_R``, ``forward_Z``, ``backward_R``,
    ``backward_Z`` (traced field-line end points). ``forward_xt_prime`` /
    ``backward_xt_prime`` are classification sentinels only:
    the node's own x index if the field line stays inside the domain (and
    always for wall nodes), ``-1`` for an inner wall hit and ``nx`` for an
    outer wall hit of an evolving node. ``forward_zt_prime`` /
    ``backward_zt_prime`` are 0.
    BOUT++ puts the points with ``xt_prime`` below ``xstart`` into its inner
    parallel boundary regions (``par_fwd_xin``, ``par_bkwd_xin``) and the
    others into the outer ones (``par_fwd_xout``, ``par_bkwd_xout``). Code
    that takes its parallel boundaries from BOUT++'s ``YBoundary``
    (``Coordinates::getYBoundary``, e.g. the Hermes-3 sheath boundaries)
    selects them on FCI grids with the options ``mesh:outer_x`` (default
    true) and ``mesh:inner_x`` (default **false**), each for both
    directions along the field; ``mesh:lower_y`` and ``mesh:upper_y`` are
    only read on meshes that are not FCI. So the hits on the outer wall
    (``xt_prime = nx``) are in ``YBoundary`` by default, and the hits on
    the inner wall (``xt_prime = -1``) only with ``mesh:inner_x = true``
    (as in the Hermes-3 test ``wall-hits-fci-unstructured``). Which wall is
    inner and which outer: see :func:`trace_maps`.

Parallel operators (support operator method, read by ``PetscOperators``)
    These use the same names and numbering scheme as
    :func:`zoidberg.weights.calculate_parallel_map_operators`, with
    single-sample legs. Interior leg rows hold a value-interpolation stencil:
    a least-squares fit of order ``p = 4`` (default ``map_order``) over the
    ``num_coefs(p) + 16`` nearest target-plane unknowns (``map_extra``) in
    anisotropically scaled coordinates ``(R/h_R, Z/h_Z)``, weighted by
    ``(r0/max(r, r0))^3`` (``map_weight_power``; r the scaled distance, r0
    the larger of the nearest distance and one node spacing), using
    minimum-image offsets in periodic directions. The weighting keeps the
    interpolation amplification sum|w| small (on the Dommaschk example a
    median of 1.6 and a maximum of 2.6, instead of 2.1 and 6.6 for an
    unweighted fit over ``num_coefs(p) + 4`` nodes), which reduces the
    number of solver steps in stiff parallel-conduction problems.
    If an end point coincides with a node (within ``snap_tol*h``), the row is
    an injection.

Perpendicular diffusion (poloidal-plane form)
    ``dagp_us_div``, ``dagp_us_gradp`` and ``dagp_us_value``, each as
    ``_rows``, ``_columns``, ``_weights`` and ``_ncols`` (CSR). Each matrix
    is global over all planes and block-diagonal in y. Cell indices are
    stored cell numbers; face-point indices are global. Also written:
    ``dagp_us_n_facepoints``, ``dagp_us_facepoint_owner`` (stored cell
    number of the lower-numbered node of each face) and ``dagp_us_volume``
    (dual-cell area, a Field3D). Optional (written by this module, used for
    upwinding and flows): ``dagp_us_left``/``dagp_us_right`` (upwind
    reconstruction from the unknown on either side of each face point: its
    order-p least-squares fit evaluated at the face point) and ``dagp_us_flowR``/
    ``dagp_us_flowZ`` (cell average of the flux vector -a grad f,
    ``(1/V) sum_f (x_f - x_node) * outward flux``, exact for linear f).

    ``div @ ((value @ a) * (gradp @ f))`` approximates
    ``div_pol(a grad_pol f)`` with node-centred, centroid-dual finite
    volumes. Each face has quadrature points with least-squares gradients
    (order 4) plus one stabilisation point (compact two-point difference
    minus its high-order prediction) that removes growing grid-scale modes.
    The face values of a come from a separate order-2 fit (``value_order``),
    which is enough for second order. Interior dual faces connect the
    centroids of the two adjacent triangles; at a boundary edge the face
    runs from the centroid to the edge midpoint, and the wall itself is
    zero-flux. With Dirichlet walls the faces between a wall node and an
    evolving node carry a flux, unless ``perp_walls=False`` (see
    :func:`dagp_unstructured` for what that option does and does not do).

Metric
    ``dx = dz = 1`` (Coordinates requires uniform dx, dz for FCI; the
    dual-cell areas are in ``dagp_us_volume``), ``dy = Ly/ny``. ``g11 = g33 = 1``,
    ``g13 = g12 = g23 = 0`` and the matching covariant components.
    ``g_22 = (|B|/B_y)^2`` for Cartesian (Slab-type) fields and
    ``(R |B|/B_y)^2`` for cylindrical ones (y the toroidal angle), as in
    zoidberg's structured metric; ``g22 = 1/g_22``; ``Bxy = |B|``.
    ``d2x = d2y = d2z = 0``. Parallel slices ``forward_*``/``backward_*`` of
    ``g_11, g_22, g_33, g_13, g11, g22, g33, g13, dy, Bxy`` are evaluated at
    the traced end points. ``By``, ``By_cell_ylow/yhigh`` and
    ``g_22_cell_ylow/yhigh`` (half-step positions) as for structured grids.
    For cylindrical fields the perpendicular operator weights volumes and
    fluxes by R.

Parallel divergence ("K2", by default only with centroid unknowns, see build_grid_data)
    K2: the flux-reconstructed conservative parallel divergence used by
    BOUT++'s conduction method ``petscoperatork2``. ``k2_forward_rows``,
    ``k2_forward_columns``, ``k2_forward_weights`` and the same for
    ``k2_backward``: the forward and backward half-divergences as CSR
    matrices, rows in stored cell numbers (``total_cells`` rows), columns in
    stored forward/backward leg numbers. The weights contain ``1/dl`` with
    the lengths ``dl = dy*sqrt(g_22)`` of the grid file (metres); BOUT++
    rescales them to the lengths it uses. ``k2_order`` (reconstruction
    order: 2 quadratic, 1 linear, 0 constant) and ``k2_version`` (format
    version, checked by BOUT++). See :func:`k2_divergence` for the
    convention; ``build_grid_data(..., k2=False)`` omits them and
    :func:`add_k2_to_file` adds them to an existing file.

Index conventions
=================

The same names and array layouts are used throughout this module.

Indices
    ``j``: plane (y index), ``0..ny-1``. ``k``: node of a plane,
    ``0..n_nodes-1`` (every plane has ``n_nodes`` nodes; the unknown of
    node ``k`` is at ``pol.dof[k]``). ``node_x[k]``: x index of node ``k``
    in the file, in ``1..n_nodes``, the same in every plane
    (``grid.node_x``). ``evolving``: mask ``(n_nodes,)``, False for the
    Dirichlet wall nodes (``grid.interior``); ``n_ev`` evolving nodes per
    plane (``grid.n_interior``). Cell: stored cell number,
    ``0..total_cells-1``, global over the planes. Leg: leg number,
    ``0..n_legs-1`` for each direction, global over the planes. Face
    point: ``0..n_fp-1`` in a plane (see :func:`_plane_dagp`) and, in the
    file, numbered through the planes in the order of y.

Node arrays
    Per plane: shape ``(ny, n_nodes)``, ``a[j, k]`` (the maps of
    :func:`trace_maps`, volumes, |B|). In the file (Field3D): shape
    ``(nx, ny, 1)`` with ``nx = n_nodes + 2``, ``a[node_x[k], j, 0]``; the
    two guard cells ``x = 0`` and ``x = nx - 1`` are padding.
    :meth:`UnstructuredGrid.to3d` converts the first into the second,
    :meth:`UnstructuredGrid.per_plane` the second into the first.
    In cell order: shape ``(n_ev, ny)``, the evolving nodes sorted by
    their x index (the order of the cell and leg numbers, see
    :func:`som_weights`).

Stencil arrays
    Least-squares stencils (:meth:`UnstructuredPoloidalGrid.lsq_weights`)
    are pairs of arrays ``(m, kmax)``, one row per target point: the node
    indices of its ``kmax`` nearest nodes and their weights. ``kmax`` is
    ``num_coefs(order) + extra + 14`` (less on meshes with fewer nodes):
    a fit normally uses the first ``num_coefs(order) + extra`` nodes and
    the remaining weights of the row are zero; a fit that had to grow
    uses more of them. The zero weights are dropped when the matrices
    are assembled.

CSR matrices
    ``(ptr, cols, vals)``: row pointer ``(n_rows + 1,)`` with
    ``ptr[0] = 0``, column indices and values, all 0-based. They are
    written as ``<name>_rows`` (the row pointer), ``<name>_columns`` and
    ``<name>_weights``, the perpendicular matrices also with
    ``<name>_ncols``. The columns of a row are sorted and unique
    (:func:`_csr`), except in the parallel maps ``forward``/``backward``,
    where they are in stencil order.

Sentinels
    ``-1``: no cell or leg (``cell_number`` of padding, ``*_cell_number``
    and ``*_leg_*_number`` where there is none) and padding in
    ``wall_node``. Wall hits: ``*_hit`` of :func:`trace_maps` is 0 inside,
    -1 for the inner and +1 for the outer wall; the file has
    ``*_xt_prime`` = ``-1`` (inner) or ``nx`` (outer) for them, and the
    node's own x index otherwise.
"""

import copy
import itertools
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from dataclasses import field as dc_field
from dataclasses import replace as dc_replace
from typing import NamedTuple

import numpy as np
from scipy.spatial import KDTree

from . import fieldtracer
from .field import MagneticField, Slab

# Two-point Gauss-Legendre rule on [0, 1]: (positions, weights)
_GAUSS2 = (
    np.array([0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0)]),
    np.array([0.5, 0.5]),
)


class StencilFallbackWarning(UserWarning):
    """Raised when a least-squares stencil has to drop to a lower order."""


class Stencil(NamedTuple):
    """Least-squares stencils of ``m`` target points, see
    :meth:`UnstructuredPoloidalGrid.lsq_weights`."""

    inds: np.ndarray  # (m, kmax) node indices, the nearest first
    value: np.ndarray  # (m, kmax) weights of the value at the target
    dR: np.ndarray | None  # (m, kmax) weights of d/dR (with gradient)
    dZ: np.ndarray | None  # (m, kmax) weights of d/dZ (with gradient)
    at_offsets: np.ndarray | None  # (m, q, kmax) values at the eval_offsets
    fallback: int  # number of targets fitted with a lower order
    snapped: int  # number of targets that coincide with a node


def num_coefs(order):
    """Number of 2D monomials of total degree <= order."""
    return (order + 1) * (order + 2) // 2


def _monomials(u, v, order):
    """Vandermonde columns [1, u, v, u^2, uv, v^2, ...] for arrays u, v."""
    u, v = np.asarray(u), np.asarray(v)
    # Each power once, the products written straight into the result
    pu = [u**p for p in range(order + 1)]
    pv = [v**p for p in range(order + 1)]
    out = np.empty(
        np.broadcast_shapes(u.shape, v.shape) + (num_coefs(order),),
        dtype=np.result_type(u, v, 1.0),
    )
    col = 0
    for degree in range(order + 1):
        for j in range(degree + 1):
            np.multiply(pu[degree - j], pv[j], out=out[..., col])
            col += 1
    return out


def _pinv_from_svd(u, s, vt):
    """Pseudo-inverses of stacked matrices from their (reduced) SVD, exactly
    as :func:`numpy.linalg.pinv` computes them with its default tolerance
    (singular values below 1e-15 times the largest are dropped)."""
    cutoff = np.asarray(1e-15)[..., None] * np.amax(s, axis=-1, keepdims=True)
    large = s > cutoff
    s = np.divide(1, s, where=large, out=s.copy())
    s[~large] = 0
    return np.matmul(
        np.swapaxes(vt, -1, -2), np.multiply(s[..., None], np.swapaxes(u, -1, -2))
    )


def _morton_order(R, Z, bits=16):
    """Return the permutation sorting points along a Morton (Z-order) curve."""

    def quantise(a):
        span = np.ptp(a)
        if span == 0:
            return np.zeros(a.shape, dtype=np.uint64)
        return ((a - a.min()) / span * (2**bits - 1)).astype(np.uint64)

    qr, qz = quantise(R), quantise(Z)
    key = np.zeros(R.shape, dtype=np.uint64)
    for b in range(bits):
        key |= ((qr >> np.uint64(b)) & np.uint64(1)) << np.uint64(2 * b)
        key |= ((qz >> np.uint64(b)) & np.uint64(1)) << np.uint64(2 * b + 1)
    return np.argsort(key, kind="stable")


def _curve_length(c):
    """Length of the closed polygon through the points ``c[:, 2]``."""
    d = np.diff(np.vstack([c, c[:1]]), axis=0)
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def _merge_close_points(pts, tol):
    """The points of the closed polygon ``pts`` without those closer than
    ``tol`` to the previous kept point (or, for the last, to the first)."""
    keep = [0]
    for k in range(1, len(pts)):
        if np.hypot(*(pts[k] - pts[keep[-1]])) >= tol:
            keep.append(k)
    if len(keep) > 1 and np.hypot(*(pts[keep[-1]] - pts[0])) < tol:
        keep.pop()
    return pts[keep]


def _segment_counts(pts, n):
    """Nodes per segment of the closed polygon ``pts`` (proportional to the
    segment lengths, at least one each), ``n`` in total."""
    seg = np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T)
    if n < len(seg):
        raise ValueError(f"{n} wall nodes for a polygon with {len(seg)} segments")
    share = n * seg / seg.sum()
    k = np.maximum(1, np.floor(share).astype(int))
    while k.sum() < n:
        k[np.argmax(share - k)] += 1
    while k.sum() > n:
        k[np.argmax(np.where(k > 1, k - share, -np.inf))] -= 1
    return k


def _gmsh_mesh(
    loops,
    counts,
    mesh_size,
    embed=None,
    wall_size=None,
    wall_distance=None,
    polygon=False,
):
    """Triangulate the region bounded by closed curves with gmsh.

    ``loops[0]`` is the outer boundary, further loops are holes; each is a
    closed spline with ``counts[i]`` equally spaced nodes (transfinite), or
    with ``polygon`` a closed polygon of straight segments (corners kept)
    with ``counts[i]`` nodes distributed by segment length. With
    ``embed``, these interior points are fixed mesh nodes and no other
    interior nodes are inserted. With ``wall_size``, the triangle size grows
    linearly from ``wall_size`` at ``loops[0]`` to ``mesh_size`` at the
    distance ``wall_distance`` from it. Returns ``(points, triangles,
    wall_nodes)``, where ``wall_nodes[i]`` are the nodes on ``loops[i]``.
    """
    import gmsh

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("plane")
        geo = gmsh.model.geo
        curves, curve_loops = [], []
        for pts, n in zip(loops, counts):
            tags = [geo.addPoint(r, z, 0.0, mesh_size) for r, z in pts]
            if polygon:
                lines = []
                per_segment = _segment_counts(pts, n)
                for k, (a, b) in enumerate(zip(tags, tags[1:] + tags[:1])):
                    lines.append(geo.addLine(a, b))
                    geo.mesh.setTransfiniteCurve(lines[-1], per_segment[k] + 1)
            else:
                lines = [geo.addSpline(tags + [tags[0]])]
                geo.mesh.setTransfiniteCurve(lines[0], n + 1)
            curves.append(lines)
            curve_loops.append(geo.addCurveLoop(lines))
        surface = geo.addPlaneSurface(curve_loops)
        embedded = []
        if embed is not None:
            embedded = [geo.addPoint(r, z, 0.0, mesh_size) for r, z in embed]
        geo.synchronize()
        if wall_size is not None and not embedded:
            field = gmsh.model.mesh.field
            dist = field.add("Distance")
            field.setNumbers(dist, "CurvesList", curves[0])
            field.setNumber(dist, "Sampling", 4 * counts[0])
            grade = field.add("Threshold")
            field.setNumber(grade, "InField", dist)
            field.setNumber(grade, "SizeMin", wall_size)
            field.setNumber(grade, "SizeMax", mesh_size)
            field.setNumber(grade, "DistMin", 0.0)
            field.setNumber(grade, "DistMax", wall_distance)
            field.setAsBackgroundMesh(grade)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        if embedded:
            gmsh.model.mesh.embed(0, embedded, 2, surface)
            # Only the embedded points: no size-driven node insertion
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            big = 10.0 * max(np.ptp(np.vstack(loops), axis=0))
            gmsh.option.setNumber("Mesh.MeshSizeMin", big)
            gmsh.option.setNumber("Mesh.MeshSizeMax", big)
        gmsh.option.setNumber("Mesh.Algorithm", 5)  # Delaunay
        gmsh.model.mesh.generate(2)
        _, conn = gmsh.model.mesh.getElementsByType(2, surface)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        wall_tags = [
            np.unique(
                np.concatenate(
                    [
                        gmsh.model.mesh.getNodes(1, c, includeBoundary=True)[0]
                        for c in cs
                    ]
                )
            )
            for cs in curves
        ]
    finally:
        gmsh.finalize()
    conn = conn.reshape(-1, 3)
    # Keep the nodes used by triangles (spline control points are not)
    used = np.unique(conn)
    pos = dict(zip(tags, coords.reshape(-1, 3)[:, :2]))
    points = np.array([pos[t] for t in used])
    index = np.searchsorted(used, conn)
    walls = [
        np.unique(np.searchsorted(used, np.intersect1d(w, used))) for w in wall_tags
    ]
    for w, n in zip(walls, counts):
        if len(w) != n:
            raise RuntimeError(f"Wall has {len(w)} nodes, expected {n}")
    return points, index, walls


def _drop_trees(pol):
    """Drop the search trees of the plane ``pol`` (of its unknowns and of
    its triangle centroids), which depend on the positions of the unknowns,
    the triangles and the scaling ``pol.h``."""
    pol._kdtree = None
    for attr in ("_centroid_tree", "_centroids", "_centroid_buckets"):
        if hasattr(pol, attr):
            delattr(pol, attr)


class UnstructuredPoloidalGrid:
    """A triangulated poloidal plane.

    Parameters
    ----------
    R, Z : array_like
        Node coordinates, shape ``(n_nodes,)``
    triangles : array_like
        Node indices of each triangle, shape ``(n_tri, 3)``
    period_R, period_Z : float, optional
        Period of the domain in R / Z. ``None`` means non-periodic
    h_R, h_Z : float, optional
        Characteristic node spacing in R / Z, used to scale coordinates
        for neighbour selection and least-squares fits. Defaults to
        ``sqrt(area / n_nodes)`` in both directions
    origin : (float, float), optional
        Lower-left corner of the periodic box (only used for wrapping)
    walls : (array_like, array_like), optional
        Node indices on the inner and outer wall of a non-periodic domain
        (either may be empty). Used for Dirichlet wall nodes
        (``UnstructuredGrid(dirichlet_walls=True)``), to classify field lines
        that leave the domain, and to keep wall nodes fixed during
        :meth:`centroidal_relax`. ``None`` (default): for meshes from
        :meth:`slab`, the walls are the lines of minimum and maximum R.
        :meth:`from_gmsh` marks the walls of the meshes it makes.
    """

    #: Number of targets per block in :meth:`lsq_weights` (memory bound)
    lsq_block_size = 8192

    def __init__(
        self,
        R,
        Z,
        triangles,
        period_R=None,
        period_Z=None,
        h_R=None,
        h_Z=None,
        origin=(0.0, 0.0),
        walls=None,
    ):
        self.R = np.asarray(R, dtype=float)
        self.Z = np.asarray(Z, dtype=float)
        self.triangles = np.asarray(triangles, dtype=int)
        self.period = np.array(
            [
                np.inf if period_R is None else float(period_R),
                np.inf if period_Z is None else float(period_Z),
            ]
        )
        self.origin = np.asarray(origin, dtype=float)
        self.n_nodes = len(self.R)
        if h_R is None or h_Z is None:
            area = self._total_area()
            h = np.sqrt(area / self.n_nodes)
            h_R = h if h_R is None else h_R
            h_Z = h if h_Z is None else h_Z
        self.h = np.array([float(h_R), float(h_Z)])
        self.walls = None
        # dirichlet_walls given to gmsh_planes (None: not made by it); only
        # used to warn when the grid is built with another setting
        self._planes_dirichlet_walls = None
        self.centroid_dofs = False
        self._dof = None
        if walls is not None:
            self.walls = tuple(np.asarray(w, dtype=int).ravel() for w in walls)
        self._faces = None
        self._topology = None
        self._kdtree = None

    # ------------------------------------------------------------------
    # Constructors

    @classmethod
    def from_meshio(cls, path, **kwargs):
        """Read a (non-periodic) triangle mesh with meshio.

        Without ``walls=``, the walls are the lines of minimum and maximum
        R (as for any unmarked mesh); a UserWarning says so, unless the mesh
        is periodic in R (``period_R``), where there are no walls.
        """
        import meshio

        if kwargs.get("walls") is None and kwargs.get("period_R") is None:
            warnings.warn(
                f"from_meshio({path!r}): no walls= given; the walls are taken "
                "to be the lines of minimum and maximum R",
                UserWarning,
                stacklevel=2,
            )
        mesh = meshio.read(path)
        tri = mesh.cells_dict["triangle"]
        return cls(mesh.points[:, 0], mesh.points[:, 1], tri, **kwargs)

    @classmethod
    def from_gmsh(
        cls,
        outer,
        inner=None,
        mesh_size=None,
        n_outer=None,
        n_inner=None,
        n_nodes=None,
        relax=False,
        morton=True,
        centroid_dofs=True,
        wall_size=None,
        wall_distance=None,
        polygon=False,
    ):
        """Mesh a disc or annulus with gmsh (Delaunay triangulation).

        Parameters
        ----------
        outer, inner : array_like
            Closed wall curves, shape ``(n, 2)`` (R, Z) without repeating the
            first point. Each is meshed as a closed spline through these
            points. ``inner=None`` gives a disc.
        mesh_size : float
            Target triangle edge length
        n_outer, n_inner : int, optional
            Number of nodes on each wall (default: curve length/mesh_size).
            Fix these to give several planes the same wall-node counts.
        n_nodes : int, optional
            Required total number of nodes. If gmsh gives fewer, the missing
            nodes are added at the centroids of the largest triangles and the
            domain is re-triangulated by gmsh with all nodes fixed. More
            nodes than ``n_nodes`` is an error (use :func:`gmsh_planes`,
            which takes the largest count of all planes).
        relax : bool
            Apply :meth:`centroidal_relax` (wall nodes stay fixed). Not
            needed with ``centroid_dofs``
        morton : bool
            Sort the interior nodes in Morton order
        centroid_dofs : bool
            Place the unknowns at the dual-cell centroids
            (:meth:`use_centroid_dofs`), which gives second-order
            truncation error on the unrelaxed gmsh mesh
        wall_size, wall_distance : float, optional
            Graded mesh: node spacing ``wall_size`` on the outer wall, growing
            linearly to ``mesh_size`` at the distance ``wall_distance`` from it
            (e.g. to resolve the layer next to a material wall as finely as a
            flux-aligned structured grid)
        polygon : bool
            Mesh the walls as closed polygons of straight segments through the
            given points (corners kept, e.g. divertor plates and vessel
            contours from CAD cuts) instead of smooth splines. Points closer
            than 5 % of ``mesh_size`` (also with ``wall_size``) to the
            previous one are merged; every segment gets at least one wall
            node, so a contour needs at least as many wall nodes as segments

        The nodes are ordered inner wall, interior, outer wall, and
        ``walls`` is set accordingly. gmsh is imported only here.
        """
        outer = np.asarray(outer, dtype=float)
        loops = [outer] if inner is None else [outer, np.asarray(inner, dtype=float)]
        if mesh_size is None:
            raise ValueError("mesh_size is required")
        if (wall_size is None) != (wall_distance is None):
            raise ValueError("wall_size and wall_distance must be given together")
        counts = [n_outer, n_inner][: len(loops)]
        sizes = [mesh_size if wall_size is None else wall_size, mesh_size]
        counts = [
            int(np.ceil(_curve_length(c) / h)) if n is None else int(n)
            for c, n, h in zip(loops, counts, sizes)
        ]
        if polygon:
            # Points closer than 5 % of the mesh size to the previous one
            # (repeated points, tiny segments of CAD cuts) would give
            # slivers along the wall
            loops = [_merge_close_points(c, 0.05 * mesh_size) for c in loops]
        pts, tri, wall_nodes = _gmsh_mesh(
            loops,
            counts,
            mesh_size,
            wall_size=wall_size,
            wall_distance=wall_distance,
            polygon=polygon,
        )
        if n_nodes is not None and len(pts) != n_nodes:
            if len(pts) > n_nodes:
                raise ValueError(
                    f"gmsh produced {len(pts)} nodes, more than n_nodes = {n_nodes}"
                )
            on_wall = np.zeros(len(pts), dtype=bool)
            on_wall[np.concatenate(wall_nodes)] = True
            P = pts[tri]
            area = 0.5 * np.abs(
                (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
            )
            largest = np.argsort(area, kind="stable")[::-1][: n_nodes - len(pts)]
            embed = np.vstack([pts[~on_wall], P[largest].mean(axis=1)])
            pts, tri, wall_nodes = _gmsh_mesh(
                loops, counts, mesh_size, embed=embed, polygon=polygon
            )
            if len(pts) != n_nodes:
                raise RuntimeError(
                    f"gmsh re-triangulation gave {len(pts)} nodes, expected {n_nodes}"
                )
        # Order: inner wall, interior, outer wall
        outer_nodes = wall_nodes[0]
        inner_nodes = wall_nodes[1] if len(wall_nodes) > 1 else np.zeros(0, int)
        on_wall = np.zeros(len(pts), dtype=bool)
        on_wall[outer_nodes] = True
        on_wall[inner_nodes] = True
        interior = np.flatnonzero(~on_wall)
        if morton and len(interior):
            interior = interior[_morton_order(pts[interior, 0], pts[interior, 1])]
        perm = np.concatenate([inner_nodes, interior, outer_nodes])
        inverse = np.empty_like(perm)
        inverse[perm] = np.arange(len(perm))
        n_in, n_out = len(inner_nodes), len(outer_nodes)
        grid = cls(
            pts[perm, 0],
            pts[perm, 1],
            inverse[tri],
            walls=(np.arange(n_in), np.arange(len(perm) - n_out, len(perm))),
        )
        if relax:
            grid.centroidal_relax(omega=1.5)
        if centroid_dofs:
            grid.use_centroid_dofs()
        return grid

    @classmethod
    def slab(
        cls,
        nR,
        nZ,
        Lx,
        Lz,
        R0=0.0,
        Z0=0.0,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=0,
        morton=True,
        relax=True,
        r_on_walls=False,
    ):
        """Jittered lattice on ``[R0, R0+Lx] x [Z0, Z0+Lz)``.

        R positions are cell centred, ``R0 + (i + 1/2) Lx/nR``, as for BOUT++
        with ``symmetricglobalx``, or with ``r_on_walls`` evenly spaced from
        ``R0`` to ``R0 + Lx`` so that nodes lie on both walls. Z positions are ``Z0 + k Lz/nZ``, matching
        BOUT++ ``z = 2 pi k / nz``. Each lattice quadrilateral is split
        along a randomly chosen diagonal, which gives irregular connectivity.
        With ``jitter <= 0.25`` every quadrilateral stays convex, so the
        triangulation stays valid. Nodes on non-periodic R walls are never
        moved in R, so the walls stay straight.

        With ``relax=True`` (default), nodes are then moved to the centroids
        of their dual cells (:meth:`centroidal_relax`). This is needed for a
        second-order pointwise truncation error of the finite-volume
        perpendicular operator on irregular meshes. The irregular connectivity
        from the random diagonals remains.
        """
        if jitter > 0.25:
            raise ValueError("jitter must be <= 0.25 to keep a valid triangulation")
        rng = np.random.default_rng(seed)
        hR, hZ = Lx / nR, Lz / nZ
        i, k = np.meshgrid(np.arange(nR), np.arange(nZ), indexing="ij")
        if r_on_walls:
            if periodic_R:
                raise ValueError("r_on_walls needs a domain that is not periodic in R")
            # Nodes on both walls (R0 and R0 + Lx), e.g. for Dirichlet walls
            hR = Lx / (nR - 1)
            R = R0 + i * hR
        else:
            R = R0 + (i + 0.5) * hR
        Z = Z0 + k * hZ
        if "r" in jitter_dirs.lower():
            dR = rng.uniform(-jitter, jitter, R.shape) * hR
            if not periodic_R:
                dR[0, :] = 0.0
                dR[-1, :] = 0.0
            R = R + dR
        if "z" in jitter_dirs.lower():
            Z = Z + rng.uniform(-jitter, jitter, Z.shape) * hZ

        def node(ii, kk):
            return (ii % nR) * nZ + (kk % nZ)

        tris = []
        flips = rng.integers(0, 2, size=(nR, nZ))
        imax = nR if periodic_R else nR - 1
        kmax = nZ if periodic_Z else nZ - 1
        for ii in range(imax):
            for kk in range(kmax):
                a, b = node(ii, kk), node(ii + 1, kk)
                c, d = node(ii + 1, kk + 1), node(ii, kk + 1)
                if flips[ii, kk]:
                    tris += [(a, b, c), (a, c, d)]
                else:
                    tris += [(a, b, d), (b, c, d)]
        tris = np.array(tris)
        R, Z = R.ravel(), Z.ravel()

        if morton:
            perm = _morton_order(R, Z)
            inverse = np.empty_like(perm)
            inverse[perm] = np.arange(len(perm))
            R, Z, tris = R[perm], Z[perm], inverse[tris]

        grid = cls(
            R,
            Z,
            tris,
            period_R=Lx if periodic_R else None,
            period_Z=Lz if periodic_Z else None,
            h_R=hR,
            h_Z=hZ,
            origin=(R0, Z0),
        )
        if relax:
            grid.centroidal_relax(omega=1.5)
        return grid

    # ------------------------------------------------------------------
    # Geometry helpers

    @property
    def points(self):
        return np.column_stack((self.R, self.Z))

    @property
    def dof(self):
        """Positions of the unknowns, shape ``(n_nodes, 2)``: the mesh nodes,
        or with :meth:`use_centroid_dofs` the centroids of their dual cells
        (wall nodes stay on the wall)."""
        if not self.centroid_dofs:
            return self.points
        if self._dof is None:
            offset = self.dual_centroid_offsets()
            if self.walls is not None:
                offset[np.concatenate(self.walls)] = 0.0
            self._dof = self.wrap(self.points + offset)
        return self._dof

    def use_centroid_dofs(self, enable=True):
        """Place the unknowns at the centroids of their dual cells.

        Node-centred finite volumes give the average of the divergence over
        each dual cell, which is a second-order approximation at the cell
        centroid but only first order at the node when the node is offset
        from the centroid by O(h), as on any unrelaxed mesh (e.g. gmsh).
        With centroid unknowns the dual cells of the triangulation are kept
        unchanged (cell-centred finite volumes on the dual mesh, so the
        scheme stays conservative); the least-squares stencils, the
        two-point stabilisation, the field-line start points, the metric and
        the written ``R``, ``Z`` all use the centroids. This makes
        :meth:`centroidal_relax` unnecessary. Marked wall nodes (Dirichlet
        nodes) stay on the wall.
        """
        self.centroid_dofs = bool(enable)
        self._dof = None
        _drop_trees(self)
        return self

    def minimum_image(self, d):
        """Wrap displacement vectors ``d[..., 2]`` into the periodic box."""
        d = np.array(d, dtype=float, copy=True)
        for dim in range(2):
            p = self.period[dim]
            if np.isfinite(p):
                d[..., dim] -= p * np.round(d[..., dim] / p)
        return d

    def wrap(self, pos):
        """Wrap absolute positions ``pos[..., 2]`` into the periodic box."""
        pos = np.array(pos, dtype=float, copy=True)
        for dim in range(2):
            p = self.period[dim]
            if np.isfinite(p):
                pos[..., dim] = self.origin[dim] + np.mod(
                    pos[..., dim] - self.origin[dim], p
                )
        return pos

    def _unwrapped_triangles(self):
        """Triangle vertex positions, unwrapped relative to vertex 0."""
        pts = self.points[self.triangles]  # (n_tri, 3, 2)
        rel = self.minimum_image(pts - pts[:, :1, :])
        return pts[:, :1, :] + rel

    def _total_area(self):
        tri = self._unwrapped_triangles()
        a = tri[:, 1] - tri[:, 0]
        b = tri[:, 2] - tri[:, 0]
        return 0.5 * np.sum(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))

    def total_area(self):
        return self._total_area()

    def euler_characteristic(self):
        """V - E + F (2 on a sphere/disc+outside, 1 for a disc, 0 on a torus)."""
        edges = set()
        for t in self.triangles:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                edges.add((min(a, b), max(a, b)))
        return self.n_nodes - len(edges) + len(self.triangles)

    # ------------------------------------------------------------------
    # Dual mesh

    def _edge_topology(self):
        """Primal edges ``i < j`` with their first and second triangle. They
        depend only on the connectivity, so they are kept when the nodes move
        (e.g. in :meth:`centroidal_relax`)."""
        if self._topology is not None:
            return self._topology
        t = self.triangles
        pairs = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        tri_of = np.tile(np.arange(len(t)), 3)
        pairs = np.sort(pairs, axis=1)
        edges, inverse, counts = np.unique(
            pairs, axis=0, return_inverse=True, return_counts=True
        )
        inverse = inverse.ravel()
        if np.any(counts > 2):
            raise ValueError("An edge is shared by more than two triangles")
        order = np.argsort(inverse, kind="stable")
        first = np.zeros(len(edges), dtype=int)
        second = np.full(len(edges), -1)
        starts = np.searchsorted(inverse[order], np.arange(len(edges)))
        first = tri_of[order[starts]]
        has2 = counts == 2
        second[has2] = tri_of[order[starts[has2] + 1]]
        self._topology = (edges, first, second, has2)
        return self._topology

    def faces(self):
        """Dual faces of the centroid-dual mesh.

        Returns a dict with arrays (one entry per primal edge ``i < j``):

        - ``i``, ``j``: node indices
        - ``start``, ``end``: face end points, relative to node ``i``
          (unwrapped), oriented so that the normal ``(dZ, -dR)`` of
          ``end - start`` points from ``i`` to ``j``
        - ``boundary``: True if the edge lies on a domain wall
        """
        if self._faces is not None:
            return self._faces
        pts = self.points
        tri_pts = self._unwrapped_triangles()
        centroids = tri_pts.mean(axis=1)  # unwrapped near vertex 0

        edges, first, second, has2 = self._edge_topology()
        I, J = edges[:, 0], edges[:, 1]
        xi = pts[I]
        xj_rel = self.minimum_image(pts[J] - xi)
        s = self.minimum_image(centroids[first] - xi)
        e = np.where(
            has2[:, None],
            self.minimum_image(centroids[np.maximum(second, 0)] - xi),
            0.5 * xj_rel,
        )
        d = e - s
        flip = (d[:, 1] * xj_rel[:, 0] - d[:, 0] * xj_rel[:, 1]) < 0
        s2 = np.where(flip[:, None], e, s)
        e2 = np.where(flip[:, None], s, e)
        self._faces = {"i": I, "j": J, "start": s2, "end": e2, "boundary": ~has2}
        return self._faces

    def _invalidate(self):
        self._faces = None
        self._dof = None
        _drop_trees(self)

    def dual_centroid_offsets(self):
        """Offset of each node from the centroid of its dual cell."""
        f = self.faces()
        s, e = f["start"], f["end"]
        n = self.n_nodes
        mom = np.zeros((n, 2))
        vol = np.zeros(n)
        a_i = 0.5 * (s[:, 0] * e[:, 1] - s[:, 1] * e[:, 0])
        np.add.at(vol, f["i"], a_i)
        np.add.at(mom, f["i"], a_i[:, None] * (s + e) / 3.0)
        xj_rel = self.minimum_image(self.points[f["j"]] - self.points[f["i"]])
        sj, ej = s - xj_rel, e - xj_rel
        a_j = -0.5 * (sj[:, 0] * ej[:, 1] - sj[:, 1] * ej[:, 0])
        np.add.at(vol, f["j"], a_j)
        np.add.at(mom, f["j"], a_j[:, None] * (sj + ej) / 3.0)
        return mom / vol[:, None]

    def centroidal_relax(self, tol=1e-4, max_iter=5000, omega=1.0):
        """Move nodes to the centroids of their dual cells (Lloyd-type
        iteration with fixed connectivity).

        Node-centred finite volumes have an O(h) pointwise truncation error
        when nodes are offset from their control-volume centroids, which
        happens on any irregular mesh. After relaxation the offset is below
        ``tol*h`` in each direction, which restores second order. Nodes on
        straight non-periodic walls only move along the wall; nodes in
        ``walls`` do not move. Returns the number of iterations.
        """
        wall = np.zeros((self.n_nodes, 2), dtype=bool)
        for dim in range(2):
            if not np.isfinite(self.period[dim]):
                c = self.points[:, dim]
                span = np.ptp(c)
                on_wall = (np.abs(c - c.min()) < 1e-12 * span) | (
                    np.abs(c - c.max()) < 1e-12 * span
                )
                wall[on_wall, dim] = True
        if self.walls is not None:
            # Marked (possibly curved) walls: their nodes do not move
            wall[np.concatenate(self.walls)] = True
        for it in range(1, max_iter + 1):
            delta = self.dual_centroid_offsets()
            delta[wall] = 0.0
            if np.max(np.abs(delta) / self.h) < tol:
                break
            delta *= omega
            pos = self.wrap(self.points + delta)
            self.R, self.Z = pos[:, 0], pos[:, 1]
            self._invalidate()
        else:
            # Nodes on a wall can keep sliding slowly along it; an offset this
            # small is negligible next to the O(h^2) truncation error.
            final_delta = self.dual_centroid_offsets()
            final_delta[wall] = 0.0  # wall-normal offsets are inherent
            final = np.max(np.abs(final_delta) / self.h)
            if final > 10 * tol:
                warnings.warn(
                    f"centroidal_relax: offset {final:.2g}*h after {max_iter} iterations"
                )
        self._check_orientation()
        return it

    def _check_orientation(self):
        tri = self._unwrapped_triangles()
        a = tri[:, 1] - tri[:, 0]
        b = tri[:, 2] - tri[:, 0]
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        if not (np.all(cross > 0) or np.all(cross < 0)):
            raise ValueError("Triangulation became tangled")

    def dual_volumes(self, cylindrical=False):
        """Area of each node's centroid-dual cell (``cylindrical``: the
        integral of R over it, i.e. the volume per radian of toroidal angle).

        Each face contributes the signed area of the triangle (node, start,
        end). Wall segments pass through the node itself and contribute
        nothing.
        """
        f = self.faces()
        vol = np.zeros(self.n_nodes)
        s, e = f["start"], f["end"]
        # relative to node i
        area_i = 0.5 * (s[:, 0] * e[:, 1] - s[:, 1] * e[:, 0])
        if cylindrical:
            # Exact integral of R over the triangle (node, start, end)
            area_i = area_i * (self.R[f["i"]] + (s[:, 0] + e[:, 0]) / 3.0)
        np.add.at(vol, f["i"], area_i)
        # relative to node j: positions shifted by -xj_rel, traversal reversed
        xj_rel = self.minimum_image(self.points[f["j"]] - self.points[f["i"]])
        sj, ej = s - xj_rel, e - xj_rel
        area_j = -0.5 * (sj[:, 0] * ej[:, 1] - sj[:, 1] * ej[:, 0])
        if cylindrical:
            area_j = area_j * (self.R[f["j"]] + (sj[:, 0] + ej[:, 0]) / 3.0)
        np.add.at(vol, f["j"], area_j)
        if np.any(vol <= 0):
            raise ValueError("Non-positive dual volume; triangulation is not valid")
        return vol

    # ------------------------------------------------------------------
    # Least-squares stencils

    def _tree(self):
        """KD-tree on scaled coordinates (periodic where needed).

        Non-periodic coordinates are shifted so that they are positive and
        given a box much larger than their extent, which makes the
        periodic KD-tree behave as non-periodic in that direction.
        """
        if self._kdtree is None:
            scaled = (self.dof - self.origin) / self.h
            self._tree_shift = np.zeros(2)
            box = np.zeros(2)
            for dim in range(2):
                p = self.period[dim]
                if np.isfinite(p):
                    box[dim] = p / self.h[dim]
                else:
                    span = np.ptp(scaled[:, dim])
                    self._tree_shift[dim] = scaled[:, dim].min() - span - 1.0
                    box[dim] = 3.0 * span + 3.0
            self._tree_box = box
            self._kdtree = KDTree(self._scaled(self.dof), boxsize=box)
        return self._kdtree

    def _scaled(self, pos):
        q = (np.asarray(pos, dtype=float) - self.origin) / self.h
        for dim in range(2):
            if np.isfinite(self.period[dim]):
                q[..., dim] = np.mod(q[..., dim], self.period[dim] / self.h[dim])
            else:
                q[..., dim] -= self._tree_shift[dim]
        # Points far outside a non-periodic domain are wall hits and never
        # interpolated; clip them into the box to keep the KD-tree happy
        return np.clip(q, 0.0, np.nextafter(self._tree_box, 0.0))

    def lsq_weights(
        self,
        targets,
        order=3,
        extra=4,
        gradient=False,
        snap_tol=1e-10,
        max_cond=1e8,
        strict=False,
        weight_power=0.0,
        eval_offsets=None,
        nodes=None,
    ):
        """Least-squares value (and gradient) weights at target points.

        A polynomial of total degree ``order`` is fitted to the unknowns
        nearest to each target, in coordinates scaled by ``h``; the weights
        give its value (and derivatives) at the target. The value weights
        are exact for polynomials of total degree <= ``order``.

        Parameters
        ----------
        targets : array_like, shape (m, 2)
            Target points (R, Z)
        order : int
            Polynomial order of the fit, at least 1 (the fit always
            includes the gradient)
        extra : int
            A fit uses the ``k0 = num_coefs(order) + extra`` nearest nodes
        gradient : bool
            Also return the weights of the derivatives
        snap_tol : float or None
            A target within ``snap_tol`` (scaled distance) of a node gets
            the injection from that node as its value weights
        max_cond : float
            Largest condition number of an accepted fit. An
            ill-conditioned stencil (e.g. next to a wall, where the nearest
            nodes span too few layers) first grows to ``k0 + 6`` and
            ``k0 + 14`` nodes, then drops in order
        strict : bool
            ``ValueError`` instead of a fit of lower order
        weight_power : float
            Weight ``(r0 / max(r, r0))**weight_power`` of the nodes in the
            fit, with r the scaled distance and r0 the larger of the
            nearest distance and one node spacing; 0: unweighted
        eval_offsets : array_like, shape (m, q, 2), optional
            Physical offsets from each target at which the fitted
            polynomial is evaluated as well
        nodes : array of int, optional
            Restrict the stencils to these nodes (default: all nodes)

        Returns
        -------
        Stencil
            ``inds``, ``value`` (and ``dR``, ``dZ`` with ``gradient``) of
            shape ``(m, kmax)``, where ``kmax = k0 + 14`` (less if the mesh
            has fewer nodes): the ``kmax`` nearest nodes of each target and
            their weights, which are zero beyond the nodes that the fit of
            the target used (the first ``k0`` unless it had to grow).
            ``at_offsets``, shape ``(m, q, kmax)``, with ``eval_offsets``.
            ``fallback``: number of targets fitted with a lower order (one
            :class:`StencilFallbackWarning` for all); ``snapped``: number
            of injections.
        """
        if order < 1:
            raise ValueError(
                f"lsq_weights: order must be at least 1, got {order} (there is "
                "no order-0 fit; map_order, dagp_order and value_order of "
                "build_grid_data are passed here)"
            )
        targets = np.atleast_2d(np.asarray(targets, dtype=float))
        m = len(targets)
        k0 = num_coefs(order) + extra
        n_avail = self.n_nodes if nodes is None else len(nodes)
        if k0 > n_avail:
            raise ValueError(
                f"Need at least {k0} nodes for an order-{order} stencil, "
                f"mesh has {n_avail}"
            )
        if eval_offsets is not None:
            eval_offsets = np.asarray(eval_offsets, dtype=float)
        # The fits are independent per target: process the targets in blocks
        # so that the work arrays (Vandermonde matrices, SVDs, pseudo-
        # inverses: O(block * k * num_coefs)) stay small
        block = self.lsq_block_size
        parts = []
        for start in range(0, max(m, 1), block):
            sl = slice(start, start + block)
            part = self._lsq_block(
                targets[sl],
                None if eval_offsets is None else eval_offsets[sl],
                order,
                extra,
                snap_tol,
                max_cond,
                strict,
                weight_power,
                nodes,
            )
            if not gradient:
                part = part._replace(dR=None, dZ=None)
            parts.append(part)
        if len(parts) == 1:
            out = parts[0]
        else:
            out = Stencil(
                *(
                    None if a[0] is None else np.concatenate(a)
                    for a in list(zip(*parts))[:5]
                ),
                fallback=sum(part.fallback for part in parts),
                snapped=sum(part.snapped for part in parts),
            )
        if out.fallback:
            warnings.warn(
                f"{out.fallback} of {m} stencils dropped below order {order}",
                StencilFallbackWarning,
            )
        return out

    def _lsq_block(
        self,
        targets,
        eval_offsets,
        order,
        extra,
        snap_tol,
        max_cond,
        strict,
        weight_power,
        nodes,
    ):
        """:meth:`lsq_weights` for one block of targets (arguments as there,
        ``targets`` and ``eval_offsets`` as arrays), always with the
        gradient weights and without the warning."""
        m = len(targets)
        k0 = num_coefs(order) + extra
        n_avail = self.n_nodes if nodes is None else len(nodes)
        # Targets that occur several times (e.g. the reconstructions around
        # a node, evaluated at each of its face points) are fitted once
        inverse = None
        if eval_offsets is not None and m > 1:
            uniq, inverse = np.unique(targets, axis=0, return_inverse=True)
            inverse = np.ravel(inverse)
            if len(uniq) > 0.75 * m:
                inverse = None
            else:
                targets = uniq
        mu = len(targets)

        # Stencils grow before they drop in order: next to a wall, the k0
        # nearest nodes can span too few layers for a full-order fit.
        k_list = [kk for kk in (k0, k0 + 6, k0 + 14) if kk <= n_avail]
        kmax = k_list[-1]
        tree = self._tree()
        if nodes is not None:
            tree = KDTree(self._scaled(self.dof[nodes]), boxsize=self._tree_box)
        _, inds_all = tree.query(self._scaled(targets), k=kmax)
        inds_all = np.atleast_2d(inds_all)
        if nodes is not None:
            inds_all = np.asarray(nodes)[inds_all]
        offsets = self.minimum_image(self.dof[inds_all] - targets[:, None, :])
        u_all = offsets[..., 0] / self.h[0]
        v_all = offsets[..., 1] / self.h[1]

        inds = np.zeros((mu, kmax), dtype=int)
        w_val = np.zeros((mu, kmax))
        w_dR = np.zeros((mu, kmax))
        w_dZ = np.zeros((mu, kmax))
        groups = []  # (targets, order, stencil size, pseudo-inverses)
        done = np.zeros(mu, dtype=bool)
        fallback_targets = np.zeros(mu, dtype=bool)
        attempts = [(p, kk) for p in range(order, 0, -1) for kk in k_list]
        for attempt, (p, kk) in enumerate(attempts):
            todo = np.flatnonzero(~done)
            if len(todo) == 0:
                break
            u, v = u_all[todo, :kk], v_all[todo, :kk]
            V = _monomials(u, v, p)  # (mt, kk, nc)
            if weight_power:
                # Weighted least squares: w = (r0 / max(r, r0))^weight_power,
                # with r the scaled distance and r0 the larger of the closest
                # distance and one node spacing (so that a target next to a
                # node does not make the fit ill-conditioned)
                r = np.sqrt(u**2 + v**2)
                r0 = np.maximum(r.min(axis=1, keepdims=True), 1.0)
                sw = np.sqrt((r0 / np.maximum(r, r0)) ** weight_power)
                V = V * sw[..., None]
            # One SVD gives both the condition number and the pseudo-inverse
            # (computed as numpy.linalg.pinv does)
            su, sv, svt = np.linalg.svd(V, full_matrices=False)
            cond = sv[:, 0] / np.maximum(sv[:, -1], 1e-300)
            last = attempt == len(attempts) - 1
            good = (cond <= max_cond) | last
            if p < order and np.any(good) and strict:
                raise ValueError(
                    f"{np.sum(good)} stencils ill-conditioned at order {order} "
                    f"even with {k_list[-1]} neighbours; strict mode forbids "
                    "fallback"
                )
            idx = todo[good]
            P = _pinv_from_svd(su[good], sv[good], svt[good])
            if weight_power:
                P = P * sw[good][:, None, :]
            inds[idx] = inds_all[idx]
            w_val[idx, :kk] = P[:, 0, :]
            w_dR[idx, :kk] = P[:, 1, :] / self.h[0]
            w_dZ[idx, :kk] = P[:, 2, :] / self.h[1]
            if eval_offsets is not None:
                groups.append((idx, p, kk, P))
            done[idx] = True
            if p < order:
                fallback_targets[idx] = True
        u_all0 = u_all[:, 0]
        v_all0 = v_all[:, 0]

        snapped = np.zeros(mu, dtype=bool)
        if snap_tol is not None:
            nearest = np.sqrt(u_all0**2 + v_all0**2)
            snapped = nearest < snap_tol
            w_val[snapped] = 0.0
            w_val[snapped, 0] = 1.0
        if inverse is not None:
            inds, w_val, w_dR, w_dZ = (a[inverse] for a in (inds, w_val, w_dR, w_dZ))
            snapped, fallback_targets = snapped[inverse], fallback_targets[inverse]
        w_eval = None
        if eval_offsets is not None:
            w_eval = np.zeros((m, eval_offsets.shape[1], kmax))
            for idx, p, kk, P in groups:
                if inverse is None:
                    sel, Psel = idx, P
                else:
                    row = np.full(mu, -1)
                    row[idx] = np.arange(len(idx))
                    sel = np.flatnonzero(row[inverse] >= 0)
                    Psel = P[row[inverse[sel]]]
                off = eval_offsets[sel]
                mono = _monomials(off[..., 0] / self.h[0], off[..., 1] / self.h[1], p)
                w_eval[sel, :, :kk] = mono @ Psel
        return Stencil(
            inds,
            w_val,
            w_dR,
            w_dZ,
            w_eval,
            fallback=int(np.sum(fallback_targets)),
            snapped=int(np.sum(snapped)),
        )

    def in_domain(self, pos, tol=1e-9):
        """True where positions lie inside the meshed domain: a barycentric
        test, with tolerance ``10*tol``, against the (up to) 12 triangles whose
        centroids are nearest to each point (periodic-aware). Points that none
        of these contains are tested against every triangle that can contain
        them: triangles are grouped by their centroid-to-vertex distance
        (classes a factor 2 apart, one centroid tree per class), and each
        class is searched within its own largest distance (after a
        bounding-box test). The result is thus exact also for large or
        skinny triangles, while a few large triangles do not widen the
        search for the many small ones."""
        pos = np.atleast_2d(np.asarray(pos, dtype=float))
        if np.all(np.isfinite(self.period)):
            return np.ones(len(pos), dtype=bool)
        tri = self._unwrapped_triangles()
        if not hasattr(self, "_centroid_tree"):
            self._tree()  # sets the scaling used by _scaled
            cen = self.wrap(tri.mean(axis=1))
            self._centroids = cen
            self._centroid_tree = KDTree(self._scaled(cen), boxsize=self._tree_box)
        if not hasattr(self, "_centroid_buckets"):
            self._centroid_buckets = self._radius_classes(tri)
        k = min(12, len(self.triangles))
        q = self.wrap(pos)
        eps = tol * 10
        _, cand = self._centroid_tree.query(self._scaled(q), k=k)
        inside = np.zeros(len(pos), dtype=bool)
        for c in range(k):
            inside |= self._in_triangles(tri[cand[:, c]], q, eps)
        # Exact fallback for the rest. A point with all barycentric
        # coordinates >= -eps is within (1 + 3 eps) * (centroid-to-vertex
        # distance) of the centroid, so each radius class is searched within
        # its largest such distance. Chunks are bounded by the number of
        # (point, triangle) candidate pairs.
        miss = np.flatnonzero(~inside)
        if not len(miss):
            return inside
        qs = self._scaled(q[miss])
        max_pairs = 1 << 20
        qm = q[miss]
        classes, lo_t, hi_t = self._centroid_buckets
        for tree, tri_ids, rmax, lo, hi in classes:
            # Only points inside the bounding box of the class's triangles
            # (non-periodic directions; barycentric coordinates >= -eps
            # reach at most 3 eps * box size beyond it)
            size = np.where(np.isfinite(hi - lo), hi - lo, 0.0)
            pad = (3.0 * eps + 1e-9) * size + 1e-9 * self.h
            ok = ~inside[miss]
            ok &= np.all((qm >= lo - pad) & (qm <= hi + pad), axis=1)
            todo = np.flatnonzero(ok)
            if not len(todo):
                continue
            r = rmax * (1.0 + 3.0 * eps) * (1.0 + 1e-9)
            counts = tree.query_ball_point(qs[todo], r, return_length=True)
            sel = counts > 0
            todo, counts = todo[sel], counts[sel]
            ends = np.cumsum(counts)
            start = 0
            while start < len(todo):
                # Chunk with at most max_pairs pairs (at least one point)
                base = ends[start - 1] if start else 0
                stop = max(
                    start + 1,
                    int(np.searchsorted(ends, base + max_pairs, side="right")),
                )
                sub = todo[start:stop]
                near = tree.query_ball_point(qs[sub], r, return_sorted=False)
                point = np.repeat(miss[sub], counts[start:stop])
                n_pairs = int(counts[start:stop].sum())
                flat = np.fromiter(
                    itertools.chain.from_iterable(near), dtype=np.intp, count=n_pairs
                )
                t_ind = flat if tri_ids is None else tri_ids[flat]
                # Same bounding-box test per pair, then the barycentric one
                lo_p, hi_p = lo_t[t_ind], hi_t[t_ind]
                size = np.where(np.isfinite(hi_p - lo_p), hi_p - lo_p, 0.0)
                pad = (3.0 * eps + 1e-9) * size + 1e-9 * self.h
                qp = q[point]
                box = np.all((qp >= lo_p - pad) & (qp <= hi_p + pad), axis=1)
                point, t_ind, qp = point[box], t_ind[box], qp[box]
                hit = self._in_triangles(tri[t_ind], qp, eps)
                inside[point[hit]] = True
                start = stop
        return inside

    def _radius_classes(self, tri):
        """Centroid trees of the triangles ``tri`` grouped by their largest
        centroid-to-vertex distance (scaled coordinates) in classes a factor
        2 apart, smallest first: a list of ``(tree, triangle indices of its
        points (None: all triangles), largest distance, lower and upper
        corner of the bounding box)``; then the lower and upper corners of
        the bounding box of every triangle (infinite in periodic
        directions)."""
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        cen = (a + b + c) / 3.0
        rad2 = np.zeros(len(tri))
        for v in (a, b, c):
            d = (v - cen) / self.h
            rad2 = np.maximum(rad2, d[:, 0] ** 2 + d[:, 1] ** 2)
        rad = np.sqrt(rad2)
        per = np.isfinite(self.period)
        # Triangle bounding boxes; none in periodic directions
        lo_t = np.minimum(np.minimum(a, b), c)
        hi_t = np.maximum(np.maximum(a, b), c)
        lo_t[:, per], hi_t[:, per] = -np.inf, np.inf
        scaled = self._scaled(self._centroids)
        top = rad.max()
        cls = np.floor(np.log2(np.maximum(rad, top * 1e-12) / top))
        classes = []
        for k in np.unique(cls):
            ids = np.flatnonzero(cls == k)
            if not classes:
                # The smallest triangles: the tree of all centroids returns a
                # superset (the few larger triangles whose centroids are this
                # close) and saves a tree; its indices are triangle indices
                tree, tri_index = self._centroid_tree, None
            else:
                tree, tri_index = KDTree(scaled[ids], boxsize=self._tree_box), ids
            lo, hi = lo_t[ids].min(axis=0), hi_t[ids].max(axis=0)
            classes.append((tree, tri_index, float(rad[ids].max()), lo, hi))
        return classes, lo_t, hi_t

    def _in_triangles(self, t, q, eps):
        """Barycentric test of points ``q[m, 2]`` against triangles
        ``t[m, 3, 2]`` (unwrapped near vertex 0), tolerance ``eps``."""
        p = t[:, 0] + self.minimum_image(q - t[:, 0])
        a, b, cc = t[:, 0], t[:, 1], t[:, 2]
        v0, v1, v2 = b - a, cc - a, p - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        l0 = 1.0 - l1 - l2
        return (l0 >= -eps) & (l1 >= -eps) & (l2 >= -eps)


def _check_wall_layout(wall_layout):
    """Only ``wall_layout = 1`` (all nodes inside the x range) is supported."""
    if wall_layout == 0:
        raise ValueError(
            "wall_layout = 0 (Dirichlet wall nodes in the x guard cells) was "
            "removed: grids always use wall_layout = 1 (wall nodes inside the "
            "x range, MXG = 1); omit wall_layout or pass 1"
        )
    if wall_layout != 1:
        raise ValueError(f"Unknown wall_layout {wall_layout} (only 1 is supported)")


# Values of the grid integer ``wall_placement`` (absent in the file: 0) for
# the option ``wall_placement`` of UnstructuredGrid: Dirichlet wall nodes at
# the two x ends, or spread evenly between the evolving nodes along x
WALL_PLACEMENTS = {"ends": 0, "spread": 1}


def _check_wall_placement(wall_placement):
    if wall_placement not in WALL_PLACEMENTS:
        raise ValueError(
            f"Unknown wall_placement {wall_placement!r} (must be 'spread' or 'ends')"
        )


def _wall_anchors(evolving, walls):
    """Anchor of each wall node (positions ``walls[m, 2]``): the index into
    ``evolving[n, 2]`` of the nearest evolving node; among the evolving
    nodes within ``d_min (1 + 1e-9)`` the lowest index (exact ties are
    common on regular meshes, and which one a KD-tree returns first is
    implementation-dependent). Plain distances in (R, Z): a periodic
    direction is ignored (it only affects locality, not the balance)."""
    tree = KDTree(evolving)
    d, _ = tree.query(walls)
    near = tree.query_ball_point(walls, d * (1 + 1e-9))
    return np.array([min(c) for c in near], dtype=int)


@dataclass
class UnstructuredGrid:
    """A stack of poloidal planes along y.

    ``poloidal`` is either one :class:`UnstructuredPoloidalGrid` (used for
    every plane) or a list of ``ny`` grids with the same ``n_nodes`` (and,
    with ``dirichlet_walls``, the same wall nodes); their triangulations may
    differ (e.g. from :func:`gmsh_planes`). The planes ``ycoords`` must be
    uniformly spaced over the period ``Ly``. All nodes, Dirichlet wall nodes
    included, lie inside the x range (``MXG = 1``; see the module
    docstring). ``wall_layout`` must be 1, the only layout.
    ``wall_placement="spread"`` (the default) spreads the Dirichlet wall
    nodes evenly over the x range (see :meth:`_layout`), so that every
    x-processor gets the same share of them; ``wall_placement="ends"`` puts
    the inner-wall nodes at the low and the outer-wall nodes at the high end
    of the x range, with the evolving nodes contiguous in between. Only the
    x positions differ (a restart file of one placement does not fit a grid
    of the other).
    """

    poloidal: object
    ycoords: np.ndarray
    Ly: float
    yperiodic: bool = True
    walls_y: bool = False
    MXG: int = 1
    MYG: int = 1
    multiple_of: int = 4
    dirichlet_walls: bool = True
    wall_layout: int = 1
    wall_placement: str = "spread"
    _planes: list = dc_field(default_factory=list, init=False, repr=False)

    def __post_init__(self):
        _check_wall_layout(self.wall_layout)
        _check_wall_placement(self.wall_placement)
        if self.MXG != 1:
            raise ValueError("Unstructured grids need MXG = 1 (wall_layout = 1)")
        self.ycoords = np.asarray(self.ycoords, dtype=float)
        ny = len(self.ycoords)
        if ny > 1:
            # The maps trace one plane spacing (dy) to the next plane
            spacing = np.diff(np.append(self.ycoords, self.ycoords[0] + self.Ly))
            if not np.allclose(spacing, spacing[0], rtol=1e-9, atol=0.0):
                raise ValueError("The planes must be uniformly spaced in y")
        if isinstance(self.poloidal, UnstructuredPoloidalGrid):
            self._planes = [self.poloidal] * ny
        else:
            self._planes = list(self.poloidal)
            if len(self._planes) != ny:
                raise ValueError("Need one poloidal grid per y coordinate")
        n = {p.n_nodes for p in self._planes}
        if len(n) != 1:
            raise ValueError("All planes must have the same number of nodes")
        self.n_nodes = n.pop()
        for p in self._planes:
            made_with = getattr(p, "_planes_dirichlet_walls", None)
            if made_with is not None and made_with != self.dirichlet_walls:
                warnings.warn(
                    f"The planes were made with gmsh_planes(dirichlet_walls="
                    f"{made_with}) but the grid has dirichlet_walls="
                    f"{self.dirichlet_walls}: "
                    + (
                        "the planes' wall nodes become evolving nodes"
                        if made_with
                        else "the planes' wall nodes become Dirichlet walls"
                    )
                    + ". Pass the same dirichlet_walls to gmsh_planes and to "
                    "UnstructuredGrid / make_unstructured_grid",
                    stacklevel=3,  # the caller (past the dataclass __init__)
                )
                break
        self._layout()
        n_x = self.nx - 2 * self.MXG  # nodes in the x range (xstart..xend)
        if n_x % self.multiple_of != 0:
            # Only a restriction of the processor split: BOUT++ needs NXPE to
            # divide the number of nodes in the x range, wall nodes included
            # (and checks it at start-up)
            valid = [d for d in range(1, 129) if n_x % d == 0]
            warnings.warn(
                f"{n_x} nodes is not a multiple of "
                f"{self.multiple_of}: BOUT++ can only use NXPE in {valid} "
                "(NXPE must divide the number of nodes, wall nodes included). "
                f"To allow NXPE = {self.multiple_of}, mesh with "
                f"gmsh_planes(..., multiple_of={self.multiple_of})",
                stacklevel=2,
            )
        if self.MYG != 1:
            raise ValueError("Only MYG = 1 is supported for unstructured grids")

    @property
    def ny(self):
        return len(self.ycoords)

    def _layout(self):
        """x index of every node (``node_x``), which nodes evolve, and
        ``wall_kind`` (0 evolving, 1 inner wall, 2 outer wall).

        Without Dirichlet walls node k is at ``MXG + k``. With
        ``dirichlet_walls`` the wall nodes stay inside the x range
        (``MXG = 1``), spread evenly between the evolving nodes, so that every
        x-chunk of every valid ``NXPE`` holds the same number of evolving
        nodes and of wall nodes (to 1): the evolving nodes keep their order;
        the wall nodes, sorted by (anchor, wall kind, node index), take the
        slots ``floor((i + 1/2) n_nodes / n_walls)``. The anchor of a wall
        node is the lower median over the planes of the index among the
        evolving nodes of its nearest evolving node (positions of the
        unknowns, ``dof``, at construction: call
        :meth:`UnstructuredPoloidalGrid.use_centroid_dofs` before; plain
        distances, periodicity ignored; ties: the lowest index, see
        :func:`_wall_anchors`). The padding cells copy the first and last
        node, an evolving node unless the walls are at least half the nodes.
        ``walls_spread`` is True if the walls were spread (grid integer
        ``wall_placement = 1``); without wall nodes, or without evolving
        nodes, nothing is spread (``wall_placement = 0``).
        With ``wall_placement="ends"`` the order along x is inner walls,
        evolving nodes, outer walls.
        The walls are the planes' marked
        ``walls`` (any shape, e.g. from :meth:`UnstructuredPoloidalGrid.from_gmsh`)
        or, if unmarked, the lines of minimum and maximum R.
        BOUT++ does not evolve the wall nodes and sets them with the
        ``dirichlet_node`` boundary condition.
        """
        n = self.n_nodes
        self.wall_kind = np.zeros(n, dtype=int)
        self.walls_spread = False
        self._anchor_dofs = None
        if not self.dirichlet_walls:
            self.node_x = self.MXG + np.arange(n)
            self.interior = np.ones(n, dtype=bool)
        else:
            pol = self._planes[0]
            if pol.walls is not None:
                # Marked walls (e.g. from_gmsh): curved, any shape
                inner, outer = (np.sort(w) for w in pol.walls)
                for other in self._planes[1:]:
                    if other.walls is None or not (
                        np.array_equal(np.sort(other.walls[0]), inner)
                        and np.array_equal(np.sort(other.walls[1]), outer)
                    ):
                        raise ValueError("All planes must have the same wall nodes")
            else:
                if np.isfinite(pol.period[0]):
                    raise ValueError(
                        "dirichlet_walls needs a domain that is not periodic in R"
                    )
                tol = 1e-9 * np.ptp(pol.R)
                inner = np.flatnonzero(pol.R <= pol.R.min() + tol)
                outer = np.flatnonzero(pol.R >= pol.R.max() - tol)
                for other in self._planes[1:]:
                    if not (
                        np.array_equal(
                            np.flatnonzero(other.R <= pol.R.min() + tol), inner
                        )
                        and np.array_equal(
                            np.flatnonzero(other.R >= pol.R.max() - tol), outer
                        )
                    ):
                        raise ValueError("All planes must have the same wall nodes")
            self.wall_kind[inner] = 1
            self.wall_kind[outer] = 2
            self.interior = np.ones(n, dtype=bool)
            self.interior[inner] = False
            self.interior[outer] = False
            n_int = int(self.interior.sum())
            self.node_x = np.empty(n, dtype=int)
            if self.wall_placement == "spread" and 0 < n_int < n:
                ev = np.flatnonzero(self.interior)
                w = np.flatnonzero(~self.interior)
                planes = {id(p): p for p in self._planes}  # each plane once
                # Positions used for the anchors (checked by build_grid_data)
                self._anchor_dofs = {k: p.dof.copy() for k, p in planes.items()}
                anchors = {
                    k: _wall_anchors(p.dof[ev], p.dof[w]) for k, p in planes.items()
                }
                anchor = np.sort([anchors[id(p)] for p in self._planes], axis=0)[
                    (len(self._planes) - 1) // 2
                ]
                w = w[np.lexsort((w, self.wall_kind[w], anchor))]
                n_w = len(w)
                slot = (2 * np.arange(n_w) + 1) * n // (2 * n_w)
                free = np.ones(n, dtype=bool)
                free[slot] = False
                self.node_x[w] = self.MXG + slot
                self.node_x[ev] = self.MXG + np.flatnonzero(free)
                self.walls_spread = True
            else:
                self.node_x[inner] = self.MXG + np.arange(len(inner))
                start = self.MXG + len(inner)
                self.node_x[self.interior] = start + np.arange(n_int)
                self.node_x[outer] = start + n_int + np.arange(len(outer))
        self.n_interior = int(self.interior.sum())
        # For guard-cell padding: copy from the nearest occupied x index
        occupied = np.zeros(self.nx, dtype=bool)
        occupied[self.node_x] = True
        xs = np.flatnonzero(occupied)
        # Nearest occupied index, the lower one on ties (sorted search: a
        # dense nx x n distance array needs GBs for large planes)
        i = np.arange(self.nx)
        hi = np.minimum(np.searchsorted(xs, i), len(xs) - 1)
        lo = np.maximum(hi - 1, 0)
        nearest = np.where(i - xs[lo] <= np.abs(xs[hi] - i), xs[lo], xs[hi])
        node_at = np.full(self.nx, -1)
        node_at[self.node_x] = np.arange(n)
        self._fill_node = node_at[nearest]

    def _check_placement(self):
        """Raise if the planes' unknowns moved since the wall nodes were
        placed (e.g. ``use_centroid_dofs`` after building the grid)."""
        if self._anchor_dofs is None:
            return
        for p in self._planes:
            if not np.array_equal(p.dof, self._anchor_dofs[id(p)]):
                raise ValueError(
                    "The positions of the unknowns changed after the grid was "
                    "built (e.g. use_centroid_dofs): the wall placement is "
                    "stale. Call use_centroid_dofs on the planes before "
                    "building the UnstructuredGrid"
                )

    @property
    def nx(self):
        # The x range holds all nodes, wall nodes included
        return self.n_nodes + 2 * self.MXG

    @property
    def shape(self):
        return (self.nx, self.ny, 1)

    def plane(self, j):
        return self._planes[j]

    def dy(self):
        if self.ny == 1:
            return np.array([self.Ly])
        y = np.concatenate(
            (self.ycoords - self.Ly, self.ycoords, self.ycoords + self.Ly)
        )
        return np.gradient(y)[self.ny : 2 * self.ny]

    def per_plane(self, a3d):
        """The per-plane node array ``(ny, n_nodes)`` of an array in the
        file layout ``(nx, ny, 1)`` (the inverse of :meth:`to3d`)."""
        return np.asarray(a3d)[self.node_x, :, 0].T

    def to3d(self, per_plane):
        """Place per-plane node arrays ``(ny, n_nodes)`` into ``(nx, ny, 1)``
        with guard cells copied from the nearest node."""
        per_plane = np.asarray(per_plane)
        out = np.empty(self.shape, dtype=per_plane.dtype)
        out[:, :, 0] = per_plane[:, self._fill_node].T
        return out


# ----------------------------------------------------------------------
# Field-line maps


_TRACE_MAPS = None  # (tracer, rtol) inherited by the trace_maps workers


def _trace_spans(tracer, n):
    """Index ranges ``(lo, hi)`` of ``n`` start points that can be traced by
    separate calls of ``tracer.follow_field_lines`` with the same results as
    one call with all points: the chunks that
    :meth:`fieldtracer.FieldTracer.follow_field_lines` forms itself
    (``np.array_split`` into ``int(n / 1000)`` pieces, each integrated by
    one ``odeint`` call; a piece has 1000 to 1500 points, so a call with
    one piece does not split it again). Every ``odeint`` call is therefore
    unchanged. One range with all points for any other tracer (also
    subclasses, which may couple the points differently)."""
    if type(tracer) is not fieldtracer.FieldTracer or n < 2000:
        return [(0, n)]
    sizes = [len(c) for c in np.array_split(np.arange(n), int(n / 1000))]
    bounds = np.concatenate([[0], np.cumsum(sizes)]).tolist()
    return list(itertools.pairwise(bounds))


def _concatenated_results(futures, axis=0):
    """The results of each list of futures of ``futures``, concatenated
    along ``axis``. ``futures`` is emptied on the way, so that the results
    of the tasks do not stay alive beside the concatenated copies."""
    out = []
    while futures:
        chunks = [f.result() for f in futures.pop(0)]
        out.append(np.concatenate(chunks, axis=axis))
    return out


def _trace_maps_task(points, ys, trace=None):
    """Positions in the planes at ``ys`` of the points of the plane at
    ``ys[0]`` (``trace`` = (tracer, rtol), by default the inherited
    ``_TRACE_MAPS``)"""
    tracer, rtol = _TRACE_MAPS if trace is None else trace
    return np.array(
        tracer.follow_field_lines(points[:, 0], points[:, 1], ys, rtol=rtol)
    )


def trace_maps(
    grid,
    field,
    rtol=1e-10,
    field_tracer=None,
    domain_tol=1e-9,
    near_wall_hits=False,
    processes=1,
):
    """Trace field lines from every node to the neighbouring planes.

    Returns a dict with per-plane arrays of shape ``(ny, n_nodes)``:
    ``forward_R``, ``forward_Z``, ``forward_hit`` (0 inside, -1 inner wall,
    +1 outer wall), ``forward_half_R``/``forward_half_Z`` (positions half
    way to the next plane), and the same for ``backward``.

    End points outside the target plane's mesh are wall hits. On planes with
    marked ``walls`` the hit is on the wall with the nearest wall node,
    otherwise on the outer wall if R is above the mesh centre (the mean R
    of the nodes), and past the end of a domain that is not periodic in y
    (or with ``walls_y``) always on the outer wall. In the grid file the
    side is the sentinel ``xt_prime`` (-1 inner, ``nx`` outer); BOUT++'s
    ``YBoundary`` has the outer hits by default (``mesh:outer_x``) and the
    inner hits only with ``mesh:inner_x = true``
    (see the module docstring, "Geometry and maps"). End points
    within about ``domain_tol`` node spacings outside the mesh count as
    inside (their stencils extrapolate slightly), so that round-off at the
    mesh edge does not create wall hits. With ``near_wall_hits`` (planes with
    marked walls only), end points in a triangle with a wall node (between
    the last plasma nodes and the wall) are wall hits too, as end points
    beyond the last cell centre on structured grids, so that the sheath at
    the parallel boundary takes them instead of an extrapolation next to the
    wall.

    ``processes > 1`` traces in that many worker processes: with the
    default tracer one task per chunk of points that the tracer integrates
    together (see :func:`_trace_spans`; the integrator calls are the same as
    on one process), with a ``field_tracer`` one task per plane and
    direction (the same call as on one process). The results are identical
    to those on one process.

    ``field_tracer``: the field-line tracer; ``None`` (default) uses
    ``fieldtracer.FieldTracer(field)``. Any object with the method
    ``follow_field_lines(x, z, ycoords, rtol=rtol)`` can be passed (e.g. an
    exact analytic tracer for tests): ``x``, ``z`` are 1D arrays of the start
    points in the plane at ``ycoords[0]``, ``ycoords`` a list of 3 values of
    y, and it returns an array-like of shape ``(len(ycoords), len(x), 2)``
    with the (x, z) positions in the planes at ``ycoords`` (the first entry
    the start points), as :meth:`FieldTracer.follow_field_lines`. With
    ``processes > 1`` the workers are forked and inherit the tracer (it is
    not pickled), so it needs no special support for that.
    """
    tracer = fieldtracer.FieldTracer(field) if field_tracer is None else field_tracer
    ny, n = grid.ny, grid.n_nodes
    dy = grid.dy()

    # The traces of the planes and directions are independent: in parallel
    # if processes > 1 (fork, so that the tracer is inherited, not pickled)
    tasks = [
        (
            grid.plane(j).dof,
            [
                grid.ycoords[j],
                grid.ycoords[j] + 0.5 * sign * dy[j],
                grid.ycoords[j] + sign * dy[j],
            ],
        )
        for sign in (+1, -1)
        for j in range(ny)
    ]
    spans = [_trace_spans(tracer, len(points)) for points, _ in tasks]
    if processes > 1 and sum(len(s) for s in spans) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        global _TRACE_MAPS
        _TRACE_MAPS = (tracer, rtol)
        try:
            with ProcessPoolExecutor(
                max_workers=processes, mp_context=multiprocessing.get_context("fork")
            ) as ex:
                futures = [
                    [ex.submit(_trace_maps_task, points[lo:hi], ys) for lo, hi in s]
                    for (points, ys), s in zip(tasks, spans)
                ]
                traces = _concatenated_results(futures, axis=1)
        finally:
            _TRACE_MAPS = None
    else:
        traces = [_trace_maps_task(*task, trace=(tracer, rtol)) for task in tasks]

    out = {}
    plasma_meshes = {}  # planes without the triangles that touch a wall
    for name, sign in (("forward", +1), ("backward", -1)):
        Rp = np.zeros((ny, n))
        Zp = np.zeros((ny, n))
        Rh = np.zeros((ny, n))
        Zh = np.zeros((ny, n))
        hit = np.zeros((ny, n), dtype=int)
        for j in range(ny):
            traced = traces[(0 if sign > 0 else ny) + j]
            Rh[j], Zh[j] = traced[1, :, 0], traced[1, :, 1]
            end = traced[-1]
            jn = j + sign
            if not grid.yperiodic and (jn < 0 or jn >= ny):
                # Past the end of a non-periodic domain
                Rp[j], Zp[j] = end[:, 0], end[:, 1]
                hit[j] = +1
                continue
            target = grid.plane(jn % ny)
            pos = target.wrap(end)
            Rp[j], Zp[j] = pos[:, 0], pos[:, 1]
            inside = target.in_domain(pos, tol=domain_tol)
            if target.walls is not None and len(target.walls[1]):
                w_in, w_out = target.walls
                wall_nodes = np.concatenate([w_in, w_out])
                _, near = KDTree(target.points[wall_nodes]).query(pos)
                outer = near >= len(w_in)
                if near_wall_hits:
                    if id(target) not in plasma_meshes:
                        on_wall = np.zeros(target.n_nodes, dtype=bool)
                        on_wall[wall_nodes] = True
                        sub = copy.copy(target)
                        _drop_trees(sub)  # those of all triangles
                        sub.triangles = target.triangles[
                            ~on_wall[target.triangles].any(axis=1)
                        ]
                        if len(sub.triangles) == 0:
                            raise ValueError(
                                "near_wall_hits=True needs triangles without "
                                f"wall nodes, but every triangle of plane "
                                f"{jn % ny} has a wall node (the mesh has too "
                                "few node layers between the walls): refine "
                                "the mesh or use near_wall_hits=False"
                            )
                        plasma_meshes[id(target)] = sub
                    inside &= plasma_meshes[id(target)].in_domain(pos, tol=domain_tol)
            else:
                centre = target.points.mean(axis=0)
                outer = pos[:, 0] >= centre[0]
            hit[j] = np.where(inside, 0, np.where(outer, 1, -1))
        if grid.walls_y:
            last = ny - 1 if sign > 0 else 0
            hit[last] = +1
        out[f"{name}_R"] = Rp
        out[f"{name}_Z"] = Zp
        out[f"{name}_half_R"] = Rh
        out[f"{name}_half_Z"] = Zh
        out[f"{name}_hit"] = hit
    return out


# ----------------------------------------------------------------------
# Parallel (support operator method) weights


def som_weights(
    grid,
    maps,
    order=4,
    strict=True,
    snap_tol=1e-10,
    extra=16,
    weight_power=3.0,
    map_walls=True,
):
    """Cell numbering, leg metadata and CSR operators for ``PetscOperators``.

    Uses the numbering of :func:`zoidberg.weights.assign_cell_space_numbers`:
    interior cells first (loop order x, y), then the Dirichlet wall cells
    (X-boundary cells; by wall kind and node index, loop order y, wherever
    they are in x),
    then for each interior cell the backward and forward parallel boundary
    virtual cells. Legs are single-sample. With ``map_walls=False`` the
    interpolation stencils use only evolving nodes, so the values at
    Dirichlet wall nodes do not enter the parallel slices.
    """
    nx, ny, _ = grid.shape
    node_x = grid.node_x
    by_x = np.argsort(node_x)
    evolving = by_x[grid.interior[by_x]]
    # By (wall kind, node index): the same numbers for every wall placement
    walls = np.flatnonzero(~grid.interior)
    walls = walls[np.argsort(grid.wall_kind[walls], kind="stable")]
    n_ev, n_w = len(evolving), len(walls)
    x_ev = node_x[evolving]

    # Interior cells in loop order (evolving nodes by x, then y), then the
    # Dirichlet wall nodes (x boundary cells), inner then outer, each by
    # node index
    cell_number = np.full((nx, ny, 1), -1, dtype=int)
    cell_number[x_ev, :, 0] = np.arange(n_ev * ny).reshape(n_ev, ny)
    n_evolving = n_ev * ny
    cell_number[node_x[walls], :, 0] = n_evolving + np.arange(n_w * ny).reshape(n_w, ny)
    next_cell = n_evolving + n_w * ny

    # Parallel-boundary virtual cells: for each evolving node and y the
    # backward one, then the forward one
    fwd_bnd = np.full((nx, ny, 1), -1, dtype=int)
    bwd_bnd = np.full((nx, ny, 1), -1, dtype=int)
    has = np.stack(
        [
            maps["backward_hit"][:, evolving].T != 0,
            maps["forward_hit"][:, evolving].T != 0,
        ],
        axis=-1,
    )  # (n_ev, ny, 2)
    number = next_cell + np.cumsum(has.ravel()).reshape(has.shape) - 1
    for d, bnd in ((0, bwd_bnd), (1, fwd_bnd)):
        kk, yy = np.nonzero(has[..., d])
        bnd[x_ev[kk], yy, 0] = number[kk, yy, d]
    next_cell += int(np.sum(has))

    result = {
        "total_cells": next_cell,
        "cell_number": cell_number,
        "forward_cell_number": fwd_bnd,
        "backward_cell_number": bwd_bnd,
    }
    stats = {"n_evolving": n_evolving, "fallback": 0, "snapped": 0}

    for name, sign, bnd in (("forward", +1, fwd_bnd), ("backward", -1, bwd_bnd)):
        hit = maps[f"{name}_hit"]
        # One leg per evolving node and y, in the order of the cells
        legs = np.arange(n_ev * ny).reshape(n_ev, ny)
        inside = hit[:, evolving].T == 0
        interior_leg = np.full((nx, ny, 1), -1, dtype=int)
        boundary_leg = np.full((nx, ny, 1), -1, dtype=int)
        interior_leg[x_ev, :, 0] = np.where(inside, legs, -1)
        boundary_leg[x_ev, :, 0] = np.where(inside, -1, legs)
        n_legs = n_ev * ny

        # Small meshes (e.g. the 1D test grids) cannot provide the full
        # stencil; use as many nodes as there are
        n_min = min(grid.plane(j).n_nodes for j in range(ny))
        if num_coefs(order) + extra > n_min:
            warnings.warn(
                f"Parallel-map stencils reduced to {n_min} nodes "
                f"(mesh too small for num_coefs({order}) + {extra})"
            )
            extra = max(n_min - num_coefs(order), 0)
        # Entries (leg, column, weight), each row in stencil order;
        # stencils computed per target plane in one batch
        e_leg, e_col, e_val = [], [], []
        for y in range(ny):
            yt = (y + sign) % ny
            target = grid.plane(yt)
            src = np.flatnonzero((hit[y] == 0) & grid.interior)
            if len(src):
                pos = np.column_stack(
                    (maps[f"{name}_R"][y, src], maps[f"{name}_Z"][y, src])
                )
                fit = target.lsq_weights(
                    pos,
                    order=order,
                    extra=extra,
                    weight_power=weight_power,
                    strict=strict,
                    snap_tol=snap_tol,
                    nodes=None if map_walls else np.flatnonzero(grid.interior),
                )
                stats["fallback"] += fit.fallback
                stats["snapped"] += fit.snapped
                keep = np.abs(fit.value) > 1e-14
                leg = interior_leg[node_x[src], y, 0]
                e_leg.append(np.broadcast_to(leg[:, None], keep.shape)[keep])
                e_col.append(cell_number[node_x[fit.inds], yt, 0][keep])
                e_val.append(fit.value[keep])
            bsrc = np.flatnonzero((hit[y] != 0) & grid.interior)
            e_leg.append(boundary_leg[node_x[bsrc], y, 0])
            e_col.append(bnd[node_x[bsrc], y, 0])
            e_val.append(np.ones(len(bsrc)))
        # CSR: rows in leg order, each row's entries in stencil order
        e_leg = np.concatenate(e_leg)
        by_leg = np.argsort(e_leg, kind="stable")
        ptr = np.zeros(n_legs + 1, dtype=int)
        ptr[1:] = np.cumsum(np.bincount(e_leg, minlength=n_legs))
        cols = np.concatenate(e_col)[by_leg].astype(int)
        wts = np.concatenate(e_val)[by_leg]
        if np.any(cols < 0):
            raise ValueError(f"{name}: negative column index in stencil")
        result.update(
            {
                f"n_{name}_legs": n_legs,
                f"{name}_leg_interior_number": interior_leg,
                f"{name}_leg_boundary_number": boundary_leg,
                f"{name}_leg_weights": np.ones(n_legs),
            }
        )
        result.update(_csr_vars(name, ptr, cols, wts))
    return result, stats


# ----------------------------------------------------------------------
# Perpendicular diffusion operator (poloidal-plane form)


# Arnoldi restarts per ARPACK run for planes with more than dense_limit rows:
# one per ARPACK_ROWS_PER_RESTART rows, at least KRYLOV_MAXITER. The real
# planes above 4096 rows converge in at most 186 restarts with 6112 rows
# (Dommaschk 3 mm, 16 runs) and about 435 with 18708 rows (TCV-X21
# 4e-3:1e-3), so the cap leaves a factor of 3.3 or more
KRYLOV_MAXITER = 500
ARPACK_ROWS_PER_RESTART = 10
# Lanczos vectors of the retry after a run that did not converge (default
# 20); its restart cap is scaled down to the same number of products
ARPACK_RETRY_NCV = 40


def _max_real_eigenvalue(L, dense_limit=4096, plane=None):
    """Largest real part of the eigenvalues of the sparse matrix ``L``,
    relative to its infinity norm. Dense eigenvalues (exact) for
    ``n <= dense_limit`` rows, ARPACK otherwise (:func:`_arpack_max_re`: one
    fully converged run, retried once). NaN with a warning ("stability not
    verified") if neither run converges: the caller then stops raising beta.
    ``plane`` (index of the plane) is only a label for the warnings."""
    scale = abs(L).sum(axis=1).max()
    if scale == 0:
        return 0.0  # zero operator: marginally stable
    n = L.shape[0]
    where = "" if plane is None else f" (plane {plane})"
    if n <= dense_limit:
        ev = np.linalg.eigvals(L.toarray())
    else:
        max_re = _arpack_max_re(L, scale)
        if max_re is None:
            warnings.warn(
                f"ARPACK did not converge for {n} rows{where}: stability not verified",
                stacklevel=2,
            )
            return np.nan
        return max_re
    if ev.size == 0:
        warnings.warn(
            f"No eigenvalue converged{where}: stability not verified", stacklevel=2
        )
        return np.nan
    return float(np.max(ev.real)) / scale


def _arpack_maxiter(n):
    """Restart cap of an ARPACK run (default 20 Lanczos vectors) for ``n`` rows"""
    return max(KRYLOV_MAXITER, n // ARPACK_ROWS_PER_RESTART)


def _arpack_max_re(L, scale, maxiter=None, retry_ncv=None):
    """Largest real part of the 6 rightmost eigenvalues (ARPACK, "LR") of
    ``L`` relative to ``scale``, for planes with more than dense_limit rows
    (dense eigenvalues are too expensive there). One run from a fixed start
    vector, at most ``maxiter`` restarts (default :func:`_arpack_maxiter`).
    If it does not converge fully (or gives fewer than 6 finite values) it
    is retried once, from another fixed start vector with ``retry_ncv``
    Lanczos vectors (default :data:`ARPACK_RETRY_NCV`) and about as many
    matrix-vector products. Partly converged values are never used: they
    can miss the rightmost eigenvalue. None unless a run converges
    fully. Not a proof: a converged run can also miss the rightmost
    eigenvalue, when it lies to the right of eigenvalues with large
    imaginary parts close to the imaginary axis."""
    from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigs

    n = L.shape[0]
    if maxiter is None:
        maxiter = _arpack_maxiter(n)
    if retry_ncv is None:
        retry_ncv = ARPACK_RETRY_NCV
    retry_ncv = min(retry_ncv, n)
    # products per restart: ncv - k (14 with the default ncv = 20)
    retry_maxiter = max(1, maxiter * 14 // max(retry_ncv - 6, 14))
    rng = np.random.default_rng(20261201)
    for ncv, cap in ((None, maxiter), (retry_ncv, retry_maxiter)):
        v0 = rng.standard_normal(n)
        try:
            ev = eigs(
                L,
                k=6,
                which="LR",
                v0=v0,
                ncv=ncv,
                return_eigenvectors=False,
                maxiter=cap,
            )
        except (ArpackNoConvergence, ArpackError):
            continue
        if ev.size == 6 and np.all(np.isfinite(ev)):
            return float(np.max(ev.real)) / scale
    return None


def _kept_face_points(evolving, fi, fj, perp_walls):
    """Face points that :func:`dagp_unstructured` writes: those of a face
    with an evolving node, or, with ``perp_walls=False``, of a face between
    two evolving nodes."""
    if perp_walls:
        return evolving[fi] | evolving[fj]
    return evolving[fi] & evolving[fj]


def _stabilise(div, block, inds, w_gauss, w_stab, beta, max_beta, tol, plane=None):
    """Raise the stabilisation factor of a plane until its perpendicular
    operator is stable.

    ``inds`` (n_fp, k), ``w_gauss`` (2 F, k) and ``w_stab`` (F, k, for
    ``beta = 1``) are the flux stencils of :func:`_plane_dagp`, ``div`` the
    sparse divergence matrix (n_nodes, n_fp) for a = 1. ``block`` is
    ``None`` or the masks ``(evolving nodes, kept face points)`` of the
    block that BOUT++ evolves. Starting from ``beta``, beta is doubled (up
    to ``max_beta``) until ``div @ grad`` has no eigenvalue with real part
    above ``tol`` times its norm, or the check cannot be made
    (:func:`_max_real_eigenvalue` gives NaN; ``plane`` is the label of its
    warnings).

    Returns ``(w_grad, beta, max_re)``: the flux weights (n_fp, k) with the
    final beta, and the largest real part found with it (``None`` without
    evolving nodes).
    """
    from scipy.sparse import csr_matrix

    n, nfp = div.shape
    rows = np.repeat(np.arange(nfp), inds.shape[1])
    if block is not None:
        ev, kept = block
        div = div[ev][:, kept]
    max_re = None
    if not div.shape[0]:
        warnings.warn("No evolving nodes; stability check skipped")
        return np.vstack([w_gauss, beta * w_stab]), beta, max_re
    while True:
        w_grad = np.vstack([w_gauss, beta * w_stab])
        grad = csr_matrix((w_grad.ravel(), (rows, inds.ravel())), shape=(nfp, n))
        if block is not None:
            grad = grad[kept][:, ev]
        max_re = _max_real_eigenvalue(div @ grad, plane=plane)
        if (
            not np.isfinite(max_re)  # not verified (warned)
            or max_re <= tol
            or 2 * beta > max_beta
        ):
            break
        beta *= 2
    if np.isfinite(max_re) and max_re > tol:
        warnings.warn(
            f"Perpendicular operator still has growing modes "
            f"(max Re = {max_re:.2g} * norm) with beta = {beta}"
        )
    return w_grad, beta, max_re


def _upwind_stencils(pol, fi, fj, off_l, off_r, lsq):
    """Upwind reconstruction at the face points from either side: the fit
    of order p around the unknown on that side (``fi`` left, ``fj`` right;
    options ``lsq`` of :meth:`UnstructuredPoloidalGrid.lsq_weights`),
    evaluated at the face point, which is at the offset ``off_l`` /
    ``off_r`` (n_fp, 2) from the unknown. It is O(h^(p+1)); a linear
    reconstruction is only O(h^2) per face point, which on irregular meshes
    gives an O(h) truncation error once upwinding is on.

    Returns ``(left_inds, left_w, right_inds, right_w, fallback)``: stencil
    arrays (n_fp, kmax) and the number of fits of lower order.
    """
    # Both sides together, sorted by unknown: lsq_weights fits each distinct
    # target of a block once, so every unknown is fitted about once instead
    # of once per block that contains one of its faces. The blocks are
    # passed one at a time (the same blocks as lsq_weights would form) and
    # scattered straight into the left/right arrays, so that only one block
    # of fit results is alive at a time
    nfp = len(fi)
    side = np.concatenate([fi, fj])
    off_s = np.concatenate([off_l, off_r])
    by_node = np.argsort(side, kind="stable")
    left_inds = right_inds = left_w = right_w = None
    fallback = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", StencilFallbackWarning)
        for start in range(0, 2 * nfp, pol.lsq_block_size):
            sel = by_node[start : start + pol.lsq_block_size]
            fit = pol.lsq_weights(
                pol.dof[side[sel]], eval_offsets=off_s[sel, None, :], **lsq
            )
            r_inds, w_e = fit.inds, fit.at_offsets
            fallback += fit.fallback
            if left_inds is None:
                shape = (nfp, r_inds.shape[1])
                left_inds = np.empty(shape, dtype=r_inds.dtype)
                right_inds = np.empty(shape, dtype=r_inds.dtype)
                left_w = np.empty(shape, dtype=w_e.dtype)
                right_w = np.empty(shape, dtype=w_e.dtype)
            is_l = sel < nfp
            left_inds[sel[is_l]] = r_inds[is_l]
            left_w[sel[is_l]] = w_e[is_l, 0]
            is_r = ~is_l
            right_inds[sel[is_r] - nfp] = r_inds[is_r]
            right_w[sel[is_r] - nfp] = w_e[is_r, 0]
            del fit, r_inds, w_e
    if fallback:
        warnings.warn(
            f"{fallback} of {2 * nfp} stencils dropped below order {lsq['order']}",
            StencilFallbackWarning,
        )
    return left_inds, left_w, right_inds, right_w, fallback


def _plane_dagp(
    pol,
    order=3,
    strict=True,
    stabilisation=1.0,
    extra=16,
    max_stabilisation=8.0,
    stability_tol=1e-10,
    cylindrical=False,
    value_order=None,
    value_extra=4,
    evolving=None,
    perp_walls=True,
    plane=None,
):
    """Pieces of the perpendicular operator of one plane, in the plane's
    own node and face-point numbers.

    ``plane`` (index of the plane, for warnings) is only a label.

    Face points and stencils. With F dual faces (one per primal edge
    ``i < j``, :meth:`UnstructuredPoloidalGrid.faces`) the plane has
    ``n_fp = 3 F`` face points: rows ``2 f`` and ``2 f + 1`` are the two
    Gauss points of face ``f``, rows ``2 F + f`` its stabilisation point
    (``n_fp = 2 F`` with ``stabilisation = 0``). The flux stencils have
    one row per face point and ``k = kmax + 2`` columns: the ``kmax``
    nodes of the least-squares fit (see
    :meth:`UnstructuredPoloidalGrid.lsq_weights`), then the nodes ``i`` and
    ``j`` of the two-point difference, which only the stabilisation rows
    use. Unused entries have weight 0 (and node 0 where there is no fit
    node); :func:`dagp_unstructured` drops them.

    Returns a dict with

    - ``n_fp``; ``fi``, ``fj`` (n_fp,): the nodes ``i < j`` of the face of
      each face point; ``owner_node`` (n_fp,): the lower of the two
    - ``inds`` (n_fp, k) int32, ``w_grad`` (n_fp, k): the flux
      ``S . grad f`` through each face point (with beta)
    - ``w_val`` (n_fp, k): the value at each face point from the same fit
      (stencil ``inds``), or ``None`` with ``value_order``; then
      ``v_inds``, ``v_val`` (n_fp, kmax of the value fit) are used
      (``None`` otherwise)
    - ``left_inds``, ``left_w``, ``right_inds``, ``right_w`` (n_fp, kmax):
      upwind reconstruction from the unknown of node ``i`` / ``j``
    - ``pos_i`` (n_fp, 2): face point relative to node ``i``; ``edge``
      (n_fp, 2): ``x_j - x_i``
    - ``vol`` (n_nodes,): dual-cell areas (times R if ``cylindrical``)
    - ``fallback``: number of fits of lower order; ``beta``: final
      stabilisation factor; ``max_re``: largest real part of the
      eigenvalues relative to the norm (``None`` without a check);
      ``not_verified``: True if the final stability check did not
      converge (``max_re`` is then NaN).

    Each face contributes two Gauss points, where the flux is
    ``a (S . grad f)`` with least-squares gradients, plus one stabilisation
    point at the edge midpoint ``m`` with flux

        beta * c * [(f_j - f_i) - d . grad f(m)],   c = |S|^2 / (d . S)

    (S: face normal vector, d = x_j - x_i). The bracket is O(h^3) for smooth
    f, so accuracy is unchanged, but the compact difference damps
    grid-scale modes. Without it the operator has eigenvalues with positive
    real part on irregular meshes, so explicit or implicit time stepping
    diverges. Starting from ``beta = stabilisation``, beta is doubled (up to
    ``max_stabilisation``) until the operator with a = 1 has no eigenvalue
    with real part above ``stability_tol`` times its norm. That operator is
    the block that BOUT++ evolves: with Dirichlet walls (``evolving``: mask of
    the evolving nodes) only evolving rows and columns, without the face
    points that :func:`dagp_unstructured` drops (``perp_walls``). The
    largest real part comes from the dense eigenvalues (exact) for up to
    4096 evolving rows and from ARPACK above (see
    :func:`_max_real_eigenvalue`).

    The fits use ``num_coefs(order) + extra`` nodes (default ``extra = 16``;
    order 4 is the default from :func:`build_grid_data`).
    Compared with the minimal stencils of the parallel maps, the larger
    stencils cut the coarse-grid error on anisotropic meshes by more than 10x
    and remove the remaining growing modes. Larger ``beta`` alone does not
    achieve that, and it degrades accuracy on coarse grids, hence the cap.
    The fits are unweighted (distance weighting makes stability worse).

    With ``cylindrical=True`` (fields with a major radius) volumes and face
    fluxes are weighted by R, giving (1/R) d/dR (R a df/dR) + d/dZ (a df/dZ).

    The least-squares fits use physical distances. Scaling R and Z
    separately by the node spacings (as for the parallel maps) amplifies
    errors on strongly anisotropic meshes, where the gradient across thin
    layers is divided by the small spacing.
    """
    from scipy.sparse import csr_matrix

    # Small meshes (e.g. the 1D test grids) cannot provide the full stencil;
    # use as many nodes as there are
    max_extra = pol.n_nodes - num_coefs(order)
    if extra > max_extra:
        warnings.warn(
            f"Perpendicular-operator stencils reduced to {pol.n_nodes} nodes "
            f"(mesh too small for num_coefs({order}) + {extra})"
        )
        extra = max(max_extra, 0)

    f = pol.faces()
    # The least-squares fits use physical distances: they are made on a
    # copy of the plane with the same scaling in R and Z (and its own
    # search trees). The copy shares the cached faces and unknowns
    dof = pol.dof  # (cached before the copy)
    iso = copy.copy(pol)
    iso.h = np.full(2, np.sqrt(pol.h[0] * pol.h[1]))
    _drop_trees(iso)
    vol = pol.dual_volumes(cylindrical=cylindrical)
    tq, wq = _GAUSS2
    nq = len(tq)
    n_faces = len(f["i"])
    s, e = f["start"], f["end"]
    d = e - s  # (n_faces, 2)
    # normal (dZ, -dR) has length |d|; quadrature weight includes length
    normal = np.column_stack((d[:, 1], -d[:, 0]))
    xi = pol.points[f["i"]]
    fp = xi[:, None, :] + s[:, None, :] + tq[None, :, None] * d[:, None, :]
    fp = fp.reshape(-1, 2)
    lsq = {
        "order": order,
        "extra": extra,
        "gradient": True,
        "snap_tol": None,
        "strict": strict,
    }
    fit = iso.lsq_weights(pol.wrap(fp), **lsq)
    inds, w_val, fallback = fit.inds, fit.value, fit.fallback
    nvec = np.repeat(normal, nq, axis=0) * np.tile(wq, n_faces)[:, None]
    if cylindrical:
        nvec = nvec * pol.wrap(fp)[:, :1]  # R at each face point
    w_grad = nvec[:, :1] * fit.dR + nvec[:, 1:] * fit.dZ
    # Arrays that are not needed again are released as soon as possible
    # (here and below): the largest ones of a plane would otherwise all
    # be alive during the last fits. The value weights of the gradient
    # fits are only used without a separate value fit
    del fit
    if value_order is not None:
        w_val = None
    fi = np.repeat(f["i"], nq)
    fj = np.repeat(f["j"], nq)
    # Face-point positions relative to node i, and x_j - x_i (for flows)
    edge = pol.minimum_image(pol.points[f["j"]] - xi)
    pos_i = (s[:, None, :] + tq[None, :, None] * d[:, None, :]).reshape(-1, 2)
    edge_fp = np.repeat(edge, nq, axis=0)
    if pol.centroid_dofs:
        # Unknowns at the dual-cell centroids: the two-point
        # stabilisation connects the unknowns, and reconstructions start
        # from them. shift = node - unknown (relative positions)
        shift = pol.minimum_image(pol.points - dof)
        edge_s = pol.minimum_image(dof[f["j"]] - dof[f["i"]])
        mid_s = pol.wrap(dof[f["i"]] + 0.5 * edge_s)
    else:
        shift = None
        edge_s = edge
        mid_s = None
    beta = 0.0
    max_re = None

    if stabilisation:
        mid = pol.wrap(xi + 0.5 * edge) if mid_s is None else mid_s
        c = np.sum(normal**2, axis=1) / np.sum(edge_s * normal, axis=1)
        if cylindrical:
            c = c * mid[:, 0]
        # Prediction P(x_j) - P(x_i) of the order-p fit around the
        # midpoint: the bracket is O(h^(p+1))
        half = 0.5 * edge_s[:, None, :]
        fit = iso.lsq_weights(
            mid, eval_offsets=np.concatenate([-half, half], axis=1), **lsq
        )
        m_inds, m_val = fit.inds, fit.value
        m_grad = -c[:, None] * (fit.at_offsets[:, 1, :] - fit.at_offsets[:, 0, :])
        fallback += fit.fallback
        # Append the two-point difference as two extra columns
        k = max(inds.shape[1], m_inds.shape[1]) + 2

        def pad(a, width, fill):
            out = np.full((a.shape[0], width), fill, dtype=a.dtype)
            out[:, : a.shape[1]] = a
            return out

        s_inds = pad(m_inds, k, 0)
        s_inds[:, -2] = f["i"]
        s_inds[:, -1] = f["j"]
        s_grad = pad(m_grad, k, 0.0)  # for beta = 1
        s_grad[:, -2] -= c
        s_grad[:, -1] += c
        inds = np.vstack([pad(inds, k, 0), s_inds])
        w_grad_q = pad(w_grad, k, 0.0)
        if w_val is not None:
            w_val = np.vstack([pad(w_val, k, 0.0), pad(m_val, k, 0.0)])
        del fit, m_inds, m_val, m_grad, s_inds
        fi = np.concatenate([fi, f["i"]])
        fj = np.concatenate([fj, f["j"]])
        if shift is None:
            pos_i = np.vstack([pos_i, 0.5 * edge])
        else:
            pos_i = np.vstack([pos_i, 0.5 * edge_s - shift[f["i"]]])
        edge_fp = np.vstack([edge_fp, edge])

        n, nfp = pol.n_nodes, len(fi)
        div = csr_matrix(
            (
                np.concatenate([1.0 / vol[fi], -1.0 / vol[fj]]),
                (np.concatenate([fi, fj]), np.tile(np.arange(nfp), 2)),
            ),
            shape=(n, nfp),
        )
        # Evolving block: wall rows dropped, wall values fixed (their
        # columns only add a source), dropped face points removed
        ev = np.ones(n, dtype=bool) if evolving is None else evolving
        kept = _kept_face_points(ev, fi, fj, perp_walls)
        block = None if ev.all() and kept.all() else (ev, kept)
        w_grad, beta, max_re = _stabilise(
            div,
            block,
            inds,
            w_grad_q,
            s_grad,
            stabilisation,
            max_stabilisation,
            stability_tol,
            plane,
        )
        del div, s_grad, w_grad_q

    # Upwind reconstruction of a at each face point from either side.
    # Offsets of the face points from the unknowns (nodes or dual-cell
    # centroids) on the two sides
    off_l, off_r = pos_i, pos_i - edge_fp
    if shift is not None:
        off_l, off_r = off_l + shift[fi], off_r + shift[fj]
    left_inds, left_w, right_inds, right_w, r_fallback = _upwind_stencils(
        iso, fi, fj, off_l, off_r, dict(lsq, gradient=False)
    )
    del off_l, off_r
    fallback += r_fallback

    # Face values of the coefficient a. By default they come from the
    # gradient fit; a separate lower-order fit is enough for second order
    # (the flux error (delta a) S.grad f is O(h^(q+2)) per face for an
    # order-q value fit) and needs far fewer nodes
    v_inds = v_val = None
    if value_order is not None:
        pts = pol.wrap(fp)
        if stabilisation:
            pts = np.vstack([pts, mid])
        fit = iso.lsq_weights(
            pts,
            order=value_order,
            extra=min(value_extra, max(pol.n_nodes - num_coefs(value_order), 0)),
            snap_tol=None,
            strict=strict,
        )
        v_inds, v_val = fit.inds, fit.value
        fallback += fit.fallback
        del fit
    owner_node = np.minimum(fi, fj)
    # Smaller block (it is pickled to the calling process and alive during
    # the assembly): the stencils hold node numbers of this plane, which
    # fit in int32
    if pol.n_nodes <= np.iinfo(np.int32).max:
        inds, v_inds, left_inds, right_inds = (
            None if a is None else a.astype(np.int32)
            for a in (inds, v_inds, left_inds, right_inds)
        )

    return {
        "n_fp": len(fi),
        "inds": inds,
        "w_val": w_val,
        "w_grad": w_grad,
        "v_inds": v_inds,
        "v_val": v_val,
        "fi": fi,
        "fj": fj,
        "owner_node": owner_node,
        "pos_i": pos_i,
        "edge": edge_fp,
        "left_inds": left_inds,
        "left_w": left_w,
        "right_inds": right_inds,
        "right_w": right_w,
        "vol": vol,
        "fallback": fallback,
        "beta": beta,
        "max_re": max_re,
        "not_verified": max_re is not None and not np.isfinite(max_re),
    }


def _csr(n_rows, row_idx, col_idx, vals):
    """CSR arrays ``(ptr, cols, vals)`` of the entries ``vals`` at
    ``(row_idx, col_idx)``, with sorted, unique columns in each row.

    Duplicate (row, column) entries are summed, in the order given: BOUT++
    inserts the entries into PETSc with INSERT_VALUES, which would keep
    only one of them.
    """
    row_idx, col_idx = np.asarray(row_idx), np.asarray(col_idx)
    if len(row_idx):
        if row_idx.min() < 0 or col_idx.min() < 0:
            raise ValueError("_csr: negative row or column index")
        # One stable sort by (row, column): the duplicates stay in the order
        # given, which fixes the order of their sum
        n_cols = int(col_idx.max()) + 1
        key = row_idx.astype(np.int64) * n_cols + col_idx
        order = np.argsort(key, kind="stable")
        key = key[order]
        new = np.ones(len(key), dtype=bool)
        new[1:] = key[1:] != key[:-1]
        vals = np.bincount(np.cumsum(new) - 1, weights=vals[order])
        row_idx, col_idx = row_idx[order][new], col_idx[order][new]
    ptr = np.zeros(n_rows + 1, dtype=int)
    # (a row index >= n_rows gives an error)
    np.cumsum(np.bincount(row_idx, minlength=n_rows), out=ptr[1:])
    return ptr, col_idx.astype(int), vals


def _csr_vars(prefix, ptr, cols, vals, ncols=None):
    """The grid variables of a CSR matrix: ``<prefix>_rows`` (the row
    pointer), ``<prefix>_columns``, ``<prefix>_weights`` and, with
    ``ncols``, ``<prefix>_ncols``."""
    out = {f"{prefix}_rows": ptr, f"{prefix}_columns": cols, f"{prefix}_weights": vals}
    if ncols is not None:
        out[f"{prefix}_ncols"] = ncols
    return out


def _same_data(x, y):
    """True if ``x`` and ``y`` are the same object or hold the same data bit
    for bit: arrays of equal dtype, shape and bytes, numbers, strings and
    None of equal type and value, tuples and lists of such. False for
    anything else (so an unknown kind of data never counts as the same)."""
    if x is y:
        return True
    if type(x) is not type(y):
        return False
    if isinstance(x, tuple | list):
        return len(x) == len(y) and all(_same_data(a, b) for a, b in zip(x, y))
    if isinstance(x, np.ndarray):
        return x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    if isinstance(x, bool | int | float | str):
        return np.asarray(x).tobytes() == np.asarray(y).tobytes()
    return False


def _same_plane(a, b):
    """True if two poloidal grids are the same object or have exactly the
    same data: the same class and bitwise equal public attributes (nodes,
    triangles, periods, origin, scalings, walls, kind of unknowns; the
    private attributes are caches derived from these and the record of
    ``gmsh_planes``). Whatever is computed from one plane alone, as its
    perpendicular operator, is then the same for both.

    The caches are not compared, so both planes must be valid: a plane
    whose nodes or triangles were changed in place needs its caches
    dropped afterwards (``_invalidate()``; ``_topology = None`` after a
    change of the triangles), as for any other use of the plane. A plane
    with stale caches can compare equal to one with fresh caches and give
    another result."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    va = {k: v for k, v in vars(a).items() if not k.startswith("_")}
    vb = {k: v for k, v in vars(b).items() if not k.startswith("_")}
    return va.keys() == vb.keys() and all(_same_data(va[k], vb[k]) for k in va)


def _distinct_planes(grid):
    """``{id(plane): id of the first plane of the grid with the same data}``
    (see :func:`_same_plane`) for the planes of ``grid``"""
    first, key = [], {}
    for y in range(grid.ny):
        pol = grid.plane(y)
        if id(pol) not in key:
            same = next((p for p in first if _same_plane(p, pol)), None)
            if same is None:
                first.append(pol)
                same = pol
            key[id(pol)] = id(same)
    return key


# Rows (face points) per block in the assembly of the per-plane matrices of
# dagp_unstructured
DAGP_ROW_BLOCK = 16384


def dagp_unstructured(
    grid,
    cell_number,
    total_cells,
    order=3,
    strict=True,
    processes=1,
    perp_walls=True,
    **plane_options,
):
    """Global CSR matrices for ``FV::Div_a_Grad_perp_FCI_unstructured``.

    Only evolving nodes get a divergence row. Face points between two
    Dirichlet wall nodes are dropped; faces between a wall node and an
    evolving node use the wall value, which BOUT++ holds at the wall node.
    With ``perp_walls=False`` those faces are dropped too, so that no flux
    crosses them: the fluxes through the remaining faces (between two
    evolving nodes) sum to zero over the evolving cells. The walls are
    **not** fully insulating, however: the least-squares stencils of the
    remaining faces (``gradp``, ``value``, and the upwind ``left``/``right``)
    are still fitted over all nearby nodes, wall nodes included, so the
    Dirichlet wall values still enter the fluxes between evolving cells
    next to a wall (e.g. a uniform field with another wall value is not a
    steady state: the wall values redistribute the quantity between those
    cells, without changing its total). This is a known limitation; fitting
    those faces over evolving nodes only would remove it.

    ``processes > 1`` computes the planes in that many worker processes (at
    most ``processes`` planes ahead of the assembly, so that memory stays
    bounded); the result is the same as with one process.

    Planes with exactly the same data (the same object, or bitwise equal
    nodes, triangles, walls etc., see :func:`_same_plane`; e.g. the planes
    that :func:`gmsh_planes` makes from equal curves) are computed, and
    their stability checked, once: the operator of a plane depends on
    nothing else. The matrices are the same as without this. The planes
    must be valid (caches dropped after a change in place, see
    :func:`_same_plane`).
    ``stats["planes_computed"]`` is the number of planes computed;
    ``stats["fallback"]`` and ``stats["not_verified"]`` count those only.

    Returns ``(matrices, stats)``. ``stats["max_re"]`` and ``stats["beta"]``
    are the largest final values over the planes. ``stats["not_verified"]``
    is the number of planes whose final stability check did not converge
    (0 normally); if it is not 0, ``stats["max_re"]`` is NaN (not "stable")
    and one warning "stability not verified on N planes" is given in the
    calling process (the per-plane warnings of worker processes are not
    seen there).
    """
    interior = grid.interior
    # Planes are processed one at a time and their blocks released after use
    # (planes that share one UnstructuredPoloidalGrid, or have exactly the
    # same data, see _same_plane, are computed once and kept until their
    # last use; plane_key: the id of the first such plane). The face-point rows of the gradient, value
    # and reconstruction matrices are contiguous per plane, so their CSR
    # arrays are built per plane and concatenated; this gives the same arrays
    # as one global assembly, without holding the padded triplets of all
    # planes at once.
    plane_key = _distinct_planes(grid)
    remaining = Counter(plane_key[id(grid.plane(y))] for y in range(grid.ny))
    cache = {}
    plane_kwargs = dict(
        order=order,
        strict=strict,
        evolving=interior,
        perp_walls=perp_walls,
        **plane_options,
    )
    # First plane index of each distinct poloidal grid, in order of use
    first_use = sorted(
        {plane_key[id(grid.plane(y))]: y for y in reversed(range(grid.ny))}.values()
    )
    pending = {}
    executor = None
    if processes > 1 and len(first_use) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        executor = ProcessPoolExecutor(
            max_workers=processes, mp_context=multiprocessing.get_context("fork")
        )
    next_submit = 0

    def submit_ahead():
        nonlocal next_submit
        while next_submit < len(first_use) and len(pending) < processes:
            y_s = first_use[next_submit]
            pending[plane_key[id(grid.plane(y_s))]] = executor.submit(
                _plane_dagp, grid.plane(y_s), plane=y_s, **plane_kwargs
            )
            next_submit += 1

    stats = {"fallback": 0, "beta": -np.inf, "max_re": -np.inf, "not_verified": 0}
    stats["planes_computed"] = len(first_use)
    row_mats = {name: ([], [], []) for name in ("gradp", "value", "left", "right")}
    dr, dc, dv = [], [], []
    fr, fc, fR, fZ = [], [], [], []  # cell-averaged flux vector
    owners = []
    volume = np.zeros((grid.ny, grid.n_nodes))
    offset = 0

    def add_rows(name, inds, w, cells):
        """Per-plane CSR block of a matrix with one row per face point."""
        ptrs, cols, vals = row_mats[name]
        nfp, k = inds.shape
        # In blocks of rows (the rows are independent, so the CSR arrays
        # are the same): the temporaries stay small
        for r0 in range(0, max(nfp, 1), DAGP_ROW_BLOCK):
            r1 = min(nfp, r0 + DAGP_ROW_BLOCK)
            r = np.repeat(np.arange(r1 - r0), k)
            c = cells[inds[r0:r1]].ravel()
            v = w[r0:r1].ravel()
            keep = np.abs(v) > 1e-300
            ptr, col, val = _csr(r1 - r0, r[keep], c[keep], v[keep])
            ptrs.append(ptr[1:] + sum(len(a) for a in cols))
            cols.append(col)
            vals.append(val)

    try:
        for y in range(grid.ny):
            pol = grid.plane(y)
            key = plane_key[id(pol)]
            if key in cache:
                b = cache[key]
            else:
                if executor is not None:
                    submit_ahead()
                    b = pending.pop(key).result()
                    submit_ahead()
                else:
                    b = _plane_dagp(pol, plane=y, **plane_kwargs)
                stats["fallback"] += b["fallback"]
                stats["beta"] = max(stats["beta"], b["beta"])
                stats["not_verified"] += int(b["not_verified"])
                stats["max_re"] = max(stats["max_re"], b["max_re"] or 0.0)
            remaining[key] -= 1
            if remaining[key] > 0:
                cache[key] = b
            else:
                cache.pop(key, None)

            keep = _kept_face_points(interior, b["fi"], b["fj"], perp_walls)
            cells = cell_number[grid.node_x, y, 0]
            nfp = int(np.sum(keep))
            rows = offset + np.arange(nfp)
            fi, fj = b["fi"][keep], b["fj"][keep]
            add_rows("gradp", b["inds"][keep], b["w_grad"][keep], cells)
            if b["v_inds"] is None:
                add_rows("value", b["inds"][keep], b["w_val"][keep], cells)
            else:
                add_rows("value", b["v_inds"][keep], b["v_val"][keep], cells)
            add_rows("left", b["left_inds"][keep], b["left_w"][keep], cells)
            add_rows("right", b["right_inds"][keep], b["right_w"][keep], cells)
            mi, mj = interior[fi], interior[fj]
            dr.append(cells[fi][mi])
            dc.append(rows[mi])
            dv.append(1.0 / b["vol"][fi][mi])
            dr.append(cells[fj][mj])
            dc.append(rows[mj])
            dv.append(-1.0 / b["vol"][fj][mj])
            # The physical flux is -a grad f, so the outward flux of node i through
            # this face point is -F (F = a S.grad f) and that of node j is +F.
            # Cell average of the flux vector: sum (x_f - x_node) * outward / V
            pos_i, pos_j = b["pos_i"][keep], b["pos_i"][keep] - b["edge"][keep]
            vi, vj = b["vol"][fi], b["vol"][fj]
            fr += [cells[fi][mi], cells[fj][mj]]
            fc += [rows[mi], rows[mj]]
            fR += [-pos_i[mi, 0] / vi[mi], pos_j[mj, 0] / vj[mj]]
            fZ += [-pos_i[mi, 1] / vi[mi], pos_j[mj, 1] / vj[mj]]
            # Owned with an evolving node
            owner_node = np.where(mi & mj, np.minimum(fi, fj), np.where(mi, fi, fj))
            owners.append(cells[owner_node])
            volume[y] = b["vol"]
            offset += nfp
            del b
    finally:
        if executor is not None:
            executor.shutdown()
    n_fp_total = offset
    if stats["not_verified"]:
        stats["max_re"] = np.nan
        warnings.warn(
            f"stability not verified on {stats['not_verified']} planes", stacklevel=2
        )

    def build(r, c, v, n_rows):
        r, c, v = np.concatenate(r), np.concatenate(c), np.concatenate(v)
        keep = np.abs(v) > 1e-300
        return _csr(n_rows, r[keep], c[keep], v[keep])

    out = {
        "dagp_us_n_facepoints": n_fp_total,
        "dagp_us_facepoint_owner": np.concatenate(owners).astype(int),
    }
    for name in ("gradp", "value", "left", "right"):
        ptrs, cols, vals = row_mats.pop(name)
        out[f"dagp_us_{name}_rows"] = np.concatenate([np.zeros(1, dtype=int)] + ptrs)
        del ptrs
        out[f"dagp_us_{name}_columns"] = np.concatenate(cols)
        del cols
        out[f"dagp_us_{name}_weights"] = np.concatenate(vals)
        del vals
        out[f"dagp_us_{name}_ncols"] = total_cells
    for name, (r, c, v, nrow, ncol) in {
        "div": (dr, dc, dv, total_cells, n_fp_total),
        "flowR": (fr, fc, fR, total_cells, n_fp_total),
        "flowZ": (fr, fc, fZ, total_cells, n_fp_total),
    }.items():
        out.update(_csr_vars(f"dagp_us_{name}", *build(r, c, v, nrow), ncols=ncol))
    out["dagp_us_volume"] = grid.to3d(volume)
    return out, stats


# ----------------------------------------------------------------------
# Metric


def is_cylindrical(field):
    """True for fields in cylindrical coordinates (y is the toroidal angle)."""
    return field.Rfunc(np.ones(1), np.zeros(1), 0.0) is not None


def slab_metric(grid, field, maps):
    """Metric; see the module docstring.

    Cartesian fields (Slab type): ``g_22 = (|B|/B_y)^2``. Cylindrical fields
    (``Rfunc`` gives the major radius, y is the toroidal angle):
    ``g_22 = (R |B|/B_y)^2``, as in :func:`zoidberg.zoidberg.get_metric`.
    """
    ny, n = grid.ny, grid.n_nodes
    shape = grid.shape
    dy = grid.dy()

    cylindrical = is_cylindrical(field)

    def bfield(R, Z, y):
        """|B| and B_y, with B_y divided by the major radius if cylindrical,
        so that (|B|/B_y)^2 is g_22."""
        By = field.Byfunc(R, Z, y)
        if cylindrical:
            By = By / field.Rfunc(R, Z, y)
        return field.Bmag(R, Z, y), By

    Bmag = np.zeros((ny, n))
    By = np.zeros((ny, n))
    for j in range(ny):
        pol = grid.plane(j)
        Bmag[j], By[j] = bfield(pol.dof[:, 0], pol.dof[:, 1], grid.ycoords[j])

    ones = np.ones(shape)
    zeros = np.zeros(shape)
    g_22 = grid.to3d((Bmag / By) ** 2)
    metric = {
        "dy": grid.to3d(np.repeat(dy[:, None], n, axis=1)),
        "dz": ones.copy(),
        "g11": ones.copy(),
        "g22": 1.0 / g_22,
        "g33": ones.copy(),
        "g12": zeros.copy(),
        "g13": zeros.copy(),
        "g23": zeros.copy(),
        "g_11": ones.copy(),
        "g_22": g_22,
        "g_33": ones.copy(),
        "g_12": zeros.copy(),
        "g_13": zeros.copy(),
        "g_23": zeros.copy(),
        "Bxy": grid.to3d(Bmag),
        "B": grid.to3d(Bmag),
        "d2x": zeros.copy(),
        "d2y": zeros.copy(),
        "d2z": zeros.copy(),
    }
    # dx and dz must be uniform (Coordinates asserts this for FCI). The
    # parallel finite-volume operators only use ratios of cell areas and
    # volumes, in which dx*dz cancels; the dual-cell areas are in
    # dagp_us_volume.
    metric["dx"] = ones.copy()
    metric["By"] = grid.to3d(
        By
        * (
            np.array([grid.plane(j).dof[:, 0] for j in range(ny)])
            if cylindrical
            else 1.0
        )
    )

    # Staggered (half-step) quantities, as written by zoidberg.make_maps
    for name, post, sign in (
        ("forward", "_cell_yhigh", +1),
        ("backward", "_cell_ylow", -1),
    ):
        Bh = np.zeros((ny, n))
        Byh = np.zeros((ny, n))
        for j in range(ny):
            Bh[j], Byh[j] = bfield(
                maps[f"{name}_half_R"][j],
                maps[f"{name}_half_Z"][j],
                grid.ycoords[j] + 0.5 * sign * dy[j],
            )
        # g_22 from B_y / R (as g_22 at the nodes); By_cell_* is B_y itself
        metric[f"g_22{post}"] = grid.to3d((Bh / Byh) ** 2)
        if cylindrical:
            Byh = Byh * maps[f"{name}_half_R"]
        metric[f"By{post}"] = grid.to3d(Byh)

    for name, sign in (("forward", +1), ("backward", -1)):
        Bm = np.zeros((ny, n))
        Byp = np.zeros((ny, n))
        for j in range(ny):
            Bm[j], Byp[j] = bfield(
                maps[f"{name}_R"][j],
                maps[f"{name}_Z"][j],
                grid.ycoords[j] + sign * dy[j],
            )
        pg_22 = grid.to3d((Bm / Byp) ** 2)
        metric.update(
            {
                f"{name}_g_11": ones.copy(),
                f"{name}_g_22": pg_22,
                f"{name}_g_33": ones.copy(),
                f"{name}_g_13": zeros.copy(),
                f"{name}_g11": ones.copy(),
                f"{name}_g22": 1.0 / pg_22,
                f"{name}_g33": ones.copy(),
                f"{name}_g13": zeros.copy(),
                f"{name}_dy": metric["dy"].copy(),
                f"{name}_Bxy": grid.to3d(Bm),
            }
        )
    return metric


# ----------------------------------------------------------------------
# Flux-reconstructed conservative parallel half-divergences ("K2")

#: Version of the K2 matrices in the grid file (``k2_version``)
K2_VERSION = 1


def _tri_area_signed(t):
    """Signed areas of triangles ``t[..., 3, 2]``."""
    a = t[..., 1, :] - t[..., 0, :]
    b = t[..., 2, :] - t[..., 0, :]
    return 0.5 * (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])


def _dual_triangles(pol):
    """Two triangles per dual face: ``(node i, start, end)`` owned by ``i``
    and ``(node j, end, start)`` owned by ``j``, counter-clockwise, unwrapped
    near the owning node. Their union per node is its dual cell. Returns
    ``(tri (N, 3, 2), owner (N,))``."""
    fc = pol.faces()
    pts = pol.points
    s, e = fc["start"], fc["end"]
    i, j = fc["i"], fc["j"]
    xj = pol.minimum_image(pts[j] - pts[i])
    pi = pts[i]
    t1 = np.stack([pi, pi + s, pi + e], axis=1)
    pj = pi + xj
    t2 = np.stack([pj, pi + e, pi + s], axis=1)
    tri = np.concatenate([t1, t2])
    own = np.concatenate([i, j])
    a = _tri_area_signed(tri)
    flip = a < 0
    tri[flip] = tri[flip][:, ::-1]
    keep = np.abs(a) > 1e-300
    return tri[keep], own[keep]


def _refine_triangles(tri, own, levels):
    """Split every triangle into ``4**levels`` similar triangles."""
    for _ in range(levels):
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        tri = np.concatenate(
            [
                np.stack([a, ab, ca], 1),
                np.stack([ab, b, bc], 1),
                np.stack([ca, bc, c], 1),
                np.stack([ab, bc, ca], 1),
            ]
        )
        own = np.tile(own, 4)
    return tri, own


def _clip_tri_tri(S, D):
    """Intersection polygons of the counter-clockwise triangles ``S[m]`` and
    ``D[m]`` (vectorised Sutherland-Hodgman). Returns ``(P (M, 9, 2), cnt)``:
    the vertices, padded with the first one (so that the padding edges have
    zero length); empty intersections (``cnt = 0``) are all zeros."""
    M = len(S)
    maxv = 9
    idx = np.arange(maxv)
    # Rows whose polygon is still non-empty (an empty polygon stays empty).
    # The work arrays hold only these rows, and only as many vertex slots as
    # the largest polygon among them; slots >= cnt are never used. The
    # surviving vertices are moved to the front in order (cumsum scatter)
    alive = np.arange(M)
    Pa, ca = np.asarray(S, dtype=float), np.full(M, 3)
    for e in range(3):
        nv = int(ca.max(initial=0))
        if nv == 0:
            break
        Da = D[alive]
        a = Da[:, e]
        ed = Da[:, (e + 1) % 3] - a
        Q = Pa[:, :nv]
        valid = idx[None, :nv] < ca[:, None]
        # Signed distance, >= 0 inside the (counter-clockwise) clip triangle
        dist = ed[:, None, 0] * (Q[..., 1] - a[:, None, 1]) - ed[:, None, 1] * (
            Q[..., 0] - a[:, None, 0]
        )
        # Next vertex (cyclic within the first cnt slots). Zeros, not
        # empty: the slots >= cnt are masked out but still enter the
        # arithmetic, and uninitialised values could raise RuntimeWarnings
        Qn = np.zeros_like(Q)
        Qn[:, :-1] = Q[:, 1:]
        dn = np.zeros_like(dist)
        dn[:, :-1] = dist[:, 1:]
        rows = np.arange(len(ca))
        last = np.maximum(ca, 1) - 1
        Qn[rows, last] = Q[:, 0]
        dn[rows, last] = dist[:, 0]
        inside = dist >= 0
        cross = valid & (inside != (dn >= 0))
        t = np.where(cross, dist / np.where(cross, dist - dn, 1.0), 0.0)
        X = Q + t[..., None] * (Qn - Q)
        # Emit the current vertex if inside, then the crossing point
        keep = np.zeros((len(ca), 2 * nv), dtype=bool)
        keep[:, 0::2] = valid & inside
        keep[:, 1::2] = cross
        pos = np.cumsum(keep, axis=1) - 1
        new_cnt = np.minimum(keep.sum(axis=1), maxv)
        take = keep & (pos < maxv)
        nv2 = int(new_cnt.max(initial=0))
        Pn = np.zeros((len(ca), max(nv2, 1), 2))
        r, s = np.nonzero(take[:, 0::2])
        Pn[r, pos[:, 0::2][r, s]] = Q[r, s]
        r, s = np.nonzero(take[:, 1::2])
        Pn[r, pos[:, 1::2][r, s]] = X[r, s]
        live = new_cnt > 0
        alive, Pa, ca = alive[live], Pn[live], new_cnt[live]
    cnt = np.zeros(M, dtype=int)
    cnt[alive] = ca
    P = np.zeros((M, maxv, 2))
    P[alive, : Pa.shape[1]] = Pa
    pad = idx[None, :] >= cnt[:, None]
    P = np.where(pad[..., None], P[:, :1], P)
    return P, cnt


def _poly_moments(P):
    """Exact moments ``[A, Mx, My, Mxx, Mxy, Myy]`` of the polygons
    ``P (M, V, 2)`` (counter-clockwise, padded with the first vertex)."""
    x, y = P[..., 0], P[..., 1]
    xn, yn = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
    c = x * yn - xn * y
    return np.column_stack(
        [
            0.5 * c.sum(1),
            (c * (x + xn)).sum(1) / 6.0,
            (c * (y + yn)).sum(1) / 6.0,
            (c * (x * x + x * xn + xn * xn)).sum(1) / 12.0,
            (c * (x * yn + 2 * x * y + 2 * xn * yn + xn * y)).sum(1) / 24.0,
            (c * (y * y + y * yn + yn * yn)).sum(1) / 12.0,
        ]
    )


def _k2_cell_moments(pol):
    """Moments of every dual cell relative to its unknown (dof)."""
    t, o = _dual_triangles(pol)
    rel0 = pol.minimum_image(t[:, 0] - pol.dof[o])
    m = _poly_moments(t - t[:, :1] + rel0[:, None])
    out = np.zeros((pol.n_nodes, 6))
    np.add.at(out, o, m)
    return out


def _periodic_shifts(pol):
    """Translations by -1, 0, +1 periods in each periodic direction."""
    shifts = [np.zeros(2)]
    for dim in range(2):
        p = pol.period[dim]
        if np.isfinite(p):
            unit = np.zeros(2)
            unit[dim] = p
            shifts = [s + k * unit for s in shifts for k in (-1.0, 0.0, 1.0)]
    return np.array(shifts)


def _k2_pieces(src, td, od, chunk=50000):
    """Overlaps of the dual cells of ``src`` with the destination dual
    triangles ``td`` (owners ``od``), which are already pulled back into the
    source plane.

    Returns ``(o, k, mom, contains, pulled_area)``: source node, destination
    node, moments of each piece relative to the source dof, whether the
    piece contains the source dof, and the pulled-back area of every
    destination cell.
    """
    import shapely

    ts, os_ = _dual_triangles(src)
    td = np.array(td, dtype=float, copy=True)
    a = _tri_area_signed(td)
    pulled_area = np.bincount(od, weights=np.abs(a), minlength=int(od.max()) + 1)
    flip = a < 0
    td[flip] = td[flip][:, ::-1]
    # Wrap each pulled-back triangle into the periodic box by its first
    # vertex, then add the periodic copies
    wrapped0 = src.wrap(td[:, 0])
    td += (wrapped0 - td[:, 0])[:, None, :]
    shifts = _periodic_shifts(src)
    td = np.concatenate([td + s for s in shifts])
    od = np.tile(od, len(shifts))
    bs = shapely.box(
        ts[..., 0].min(1), ts[..., 1].min(1), ts[..., 0].max(1), ts[..., 1].max(1)
    )
    bd = shapely.box(
        td[..., 0].min(1), td[..., 1].min(1), td[..., 0].max(1), td[..., 1].max(1)
    )
    ii, kk = shapely.STRtree(bd).query(bs)
    del bs, bd
    X = src.dof
    outo, outk, outm, outc = [], [], [], []
    for c0 in range(0, len(ii), chunk):
        i_, k_ = ii[c0 : c0 + chunk], kk[c0 : c0 + chunk]
        o = os_[i_]
        # Coordinates relative to the source dof
        rel0 = src.minimum_image(ts[i_, 0] - X[o])
        S = ts[i_] - ts[i_, :1] + rel0[:, None]
        D = td[k_] - ts[i_, :1] + rel0[:, None]
        P, cnt = _clip_tri_tri(S, D)
        # Only polygons with at least three vertices can be pieces
        poly = np.flatnonzero(cnt >= 3)
        P = P[poly]
        m = _poly_moments(P)
        good = m[:, 0] > 1e-14 * np.abs(_tri_area_signed(S[poly]))
        # The pieces are convex: the dof (origin) is inside if it is on the
        # left of every edge
        Pn = np.roll(P, -1, axis=1)
        crs = P[..., 0] * Pn[..., 1] - P[..., 1] * Pn[..., 0]
        contains = np.all(crs >= 0, axis=1)
        sel = poly[good]
        outo.append(o[sel])
        outk.append(od[k_][sel])
        outm.append(m[good])
        outc.append(contains[good])
    if not outo:
        return (
            np.zeros(0, int),
            np.zeros(0, int),
            np.zeros((0, 6)),
            np.zeros(0, bool),
            pulled_area,
        )
    return (
        np.concatenate(outo),
        np.concatenate(outk),
        np.concatenate(outm),
        np.concatenate(outc),
        pulled_area,
    )


def _k2_reconstruction(pol, candidates, order, max_cond=1e6):
    """Weighted least-squares reconstruction of a density around each dof
    from the densities of the ``candidates`` (boolean mask: nodes whose leg
    in this direction is interior).

    For order 2 (quadratic flux reconstruction) the fit is quadratic, with
    the value fixed at the dof, over the 14 nearest candidates; order 1
    (linear reconstruction) is linear over 8 (on small planes with fewer
    candidates: all of them, if that is at least
    two more than the number of coefficients). The neighbours are distinct
    nodes, each at its nearest periodic image.
    Distances are Euclidean (minimum image), weights ``1/(d^2/<d^2> + 0.1)``.
    A stencil whose scaled least-squares matrix has a condition number
    above ``max_cond`` grows (k, k+6, k+14 neighbours), then drops to the
    next lower order, and finally to a constant (no correction).

    Returns ``(nb (n, kmax), P (n, 5, kmax), used_order (n,))``: neighbour
    node indices and the weights of the coefficients ``[d/dR, d/dZ,
    d2/dR2, d2/dRdZ, d2/dZ2]`` applied to ``rho_nb - rho_dof``. Only rows
    of candidate nodes are filled (others: order -1).
    """
    from scipy.spatial import cKDTree

    n = pol.n_nodes
    cand = np.flatnonzero(candidates)
    nc = len(cand)
    sizes = {2: 14, 1: 8}
    kmax = 0
    attempts = []
    for p in range(order, 0, -1):
        sizes_p = [kk for kk in (sizes[p], sizes[p] + 6, sizes[p] + 14) if kk < nc]
        if not sizes_p and nc - 1 >= num_coefs(p) + 1:
            # Small plane: as many neighbours as there are
            sizes_p = [nc - 1]
        for kk in sizes_p:
            attempts.append((p, kk))
            kmax = max(kmax, kk)
    nb = np.repeat(np.arange(n)[:, None], max(kmax, 1), axis=1)
    P = np.zeros((n, 5, max(kmax, 1)))
    used = np.full(n, -1)
    if nc == 0:
        return nb, P, used
    used[cand] = 0
    if kmax == 0:
        return nb, P, used
    X = pol.dof
    shifts = _periodic_shifts(pol)
    big = np.concatenate([X[cand] + s for s in shifts])
    tree = cKDTree(big)
    # Nearest distinct candidates other than the dof itself, each at its
    # nearest periodic image: on small periodic planes the nearest points
    # include further images of one node (or of the dof), which would make
    # the stencil inconsistent with a local polynomial
    kq = min(len(big), kmax + 1)
    while True:
        dist, idx = tree.query(X[cand], kq)
        dist, idx = np.atleast_2d(dist), np.atleast_2d(idx)
        node = idx % nc
        srt = np.sort(node, axis=1, kind="stable")
        dup = np.zeros(node.shape, dtype=bool)
        # a point is a duplicate if its node appeared earlier in the row
        # (rows are sorted by distance, so the first is the nearest image)
        by_node = np.argsort(node, axis=1, kind="stable")
        same = np.zeros(node.shape, dtype=bool)
        same[:, 1:] = srt[:, 1:] == srt[:, :-1]
        np.put_along_axis(dup, by_node, same, axis=1)
        dup |= node == np.arange(nc)[:, None]
        n_ok = np.sum(~dup, axis=1)
        if np.all(n_ok >= kmax) or kq == len(big):
            break
        kq = min(len(big), 2 * kq)
    if np.any(dist[:, 0] > 0) or np.any(node[:, 0] != np.arange(nc)):
        raise AssertionError("K2 reconstruction: the dof is not its own neighbour")
    if np.any(n_ok < kmax):
        raise AssertionError("K2 reconstruction: too few distinct neighbours")
    keep = np.argsort(dup, axis=1, kind="stable")[:, :kmax]
    idx = np.take_along_axis(idx, keep, axis=1)
    r = big[idx] - X[cand][:, None, :]
    nbr = cand[idx % nc]
    done = np.zeros(nc, dtype=bool)
    for p, kk in attempts:
        todo = np.flatnonzero(~done)
        if len(todo) == 0:
            break
        rr = r[todo, :kk]
        d2 = np.sum(rr**2, axis=-1)
        h2 = np.mean(d2, axis=1, keepdims=True)
        w = 1.0 / (d2 / h2 + 0.1)
        s = np.sqrt(h2)[..., None]
        u = rr / s
        cols = [u[..., 0], u[..., 1]]
        if p == 2:
            cols += [0.5 * u[..., 0] ** 2, u[..., 0] * u[..., 1], 0.5 * u[..., 1] ** 2]
        A = np.stack(cols, axis=-1) * w[..., None]
        su, sv, svt = np.linalg.svd(A, full_matrices=False)
        cond = sv[:, 0] / np.maximum(sv[:, -1], 1e-300)
        good = cond <= max_cond
        if not np.any(good):
            continue
        Pk = _pinv_from_svd(su[good], sv[good], svt[good]) * w[good][:, None, :]
        sg = np.sqrt(h2[good])  # (m, 1)
        Pk[:, :2] /= sg[..., None]
        if p == 2:
            Pk[:, 2:] /= (sg**2)[..., None]
        rows = cand[todo[good]]
        nb[rows, :kk] = nbr[todo[good], :kk]
        nb[rows, kk:] = rows[:, None]
        P[rows, :, :] = 0.0
        P[rows, : Pk.shape[1], :kk] = Pk
        used[rows] = p
        done[todo[good]] = True
    return nb, P, used


def _k2_basis_moments(m):
    """Integrals of the basis ``[dR, dZ, dR^2/2, dR dZ, dZ^2/2]`` over
    regions with moments ``m`` (relative to the dof)."""
    return np.column_stack([m[:, 1], m[:, 2], 0.5 * m[:, 3], m[:, 4], 0.5 * m[:, 5]])


def _k2_check_reconstruction(pol, nb, P, used, seed=0):
    """Self-check: the reconstruction is exact for a random quadratic
    (order-2 rows) or linear (order-1 rows) density. Returns the largest
    scaled error."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for p in (1, 2):
        rows = np.flatnonzero(used == p)
        if len(rows) == 0:
            continue
        r = pol.minimum_image(pol.dof[nb[rows]] - pol.dof[rows][:, None, :])
        h = np.sqrt(np.mean(np.sum(r**2, axis=-1), axis=1))
        g = rng.standard_normal((len(rows), 2)) / h[:, None]
        H = np.zeros((len(rows), 3))
        if p == 2:
            H = rng.standard_normal((len(rows), 3)) / (h**2)[:, None]
        drho = g[:, None, 0] * r[..., 0] + g[:, None, 1] * r[..., 1]
        drho += (
            0.5 * H[:, None, 0] * r[..., 0] ** 2
            + H[:, None, 1] * r[..., 0] * r[..., 1]
            + 0.5 * H[:, None, 2] * r[..., 1] ** 2
        )
        coef = np.einsum("pck,pk->pc", P[rows], drho)
        err = np.abs(coef[:, :2] - g) * h[:, None]
        worst = max(worst, float(err.max()))
        if p == 2:
            errq = np.abs(coef[:, 2:] - H) * (h**2)[:, None]
            worst = max(worst, float(errq.max()))
    return worst


def _k2_pair_task(task):
    """Pieces, reconstruction and local deposit/own-face matrices of one
    plane pair and direction (run in a worker process or inline).

    Returns local triplets: ``T`` (destination node, source node, value),
    the flux deposited into the destination cells from the source
    densities, and ``Own`` (source node, source node, value), the integral
    of each tube's reconstruction over its own source cell; and statistics.
    """
    src, dst = task["src"], task["dst"]
    interior = task["interior"]  # source nodes with an interior leg
    order = task["order"]
    t0 = time.time()
    o, k, mom, contains, pulled_area = _k2_pieces(src, task["td"], task["od"])
    n_src, n_dst = src.n_nodes, dst.n_nodes
    cellmom = _k2_cell_moments(src)
    # --- Self-check: partition of the areas (no overlaps; full coverage
    # wherever the tubes do not leave the mesh)
    a_src = np.bincount(o, weights=mom[:, 0], minlength=n_src)
    a_dst = np.bincount(k, weights=mom[:, 0], minlength=n_dst)
    pulled_area = np.concatenate(
        [pulled_area, np.zeros(max(0, n_dst - len(pulled_area)))]
    )
    def_src = (cellmom[:, 0] - a_src) / cellmom[:, 0]
    def_dst = (pulled_area - a_dst) / np.maximum(pulled_area, 1e-300)
    tol = 1e-12
    if def_src.min() < -tol or def_dst.min() < -tol:
        raise AssertionError(
            "K2 overlaps: pieces overlap (area sums exceed the cell areas by "
            f"{-def_src.min():.2e} (source) / {-def_dst.min():.2e} (destination))"
        )
    # --- Reconstruction (interior-leg cells only)
    if order >= 1:
        nb, P, used = _k2_reconstruction(
            src, interior, order, max_cond=task["max_cond"]
        )
        check = _k2_check_reconstruction(src, nb, P, used, seed=task["seed"])
        if check > 1e-8:
            raise AssertionError(f"K2 reconstruction not exact: error {check:.2e}")
    else:
        nb = np.repeat(np.arange(n_src)[:, None], 1, axis=1)
        P = np.zeros((n_src, 5, 1))
        used = np.where(interior, 0, -1)
        check = 0.0
    # --- Pieces of interior-leg tubes; the part of a tube outside the
    # destination mesh (the cell moments minus the pieces) goes to the
    # destination cell that contains the landing point of the field line
    sel = interior[o]
    walls = task["walls"]
    if walls is not None:
        # Wall nodes take no part in the parallel coupling: their parts of
        # the tubes go to the landing cell, like the parts outside the mesh
        sel &= ~walls[k]
    o, k, mom, contains = o[sel], k[sel], mom[sel], contains[sel]
    res = (
        cellmom
        - np.array(
            [np.bincount(o, weights=mom[:, c], minlength=n_src) for c in range(6)]
        ).T
    )
    land = np.full(n_src, -1)
    if len(o):
        # Piece containing the dof (largest if several), else the largest
        score = mom[:, 0] + np.where(contains, 1e300, 0.0)
        best = np.lexsort((-score, o))
        first = np.ones(len(best), dtype=bool)
        first[1:] = o[best][1:] != o[best][:-1]
        land[o[best][first]] = k[best][first]
    missing = np.flatnonzero(interior & (land < 0))
    if len(missing):
        # The tube misses the destination mesh entirely: nearest node to
        # the landing point
        lp = task["landing"][missing]
        cand = np.arange(n_dst) if walls is None else np.flatnonzero(~walls)
        d = dst.minimum_image(dst.dof[None, cand, :] - lp[:, None, :])
        land[missing] = cand[np.argmin(np.sum(d**2, axis=-1), axis=1)]
    rsrc = np.flatnonzero(interior)
    o = np.concatenate([o, rsrc])
    k = np.concatenate([k, land[rsrc]])
    mom = np.concatenate([mom, res[rsrc]])
    # --- Deposit and own face (in chunks of pieces, merging duplicate
    # entries per chunk, to bound the memory of the padded stencils)
    kk = nb.shape[1]

    def merged(r, c, v, n_rows):
        keep = v != 0.0
        ptr, cols, vals = _csr(n_rows, r[keep], c[keep], v[keep])
        return np.repeat(np.arange(n_rows), np.diff(ptr)), cols, vals

    def deposit(rows, src_nodes, m, n_rows, chunk=20000):
        parts = []
        for c0 in range(0, len(rows), chunk):
            r_, o_, m_ = (a[c0 : c0 + chunk] for a in (rows, src_nodes, m))
            coef = np.einsum("pc,pck->pk", _k2_basis_moments(m_), P[o_])
            parts.append(
                merged(
                    np.concatenate([r_, np.repeat(r_, kk)]),
                    np.concatenate([o_, nb[o_].ravel()]),
                    np.concatenate([m_[:, 0] - coef.sum(1), coef.ravel()]),
                    n_rows,
                )
            )
        if not parts:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        return merged(*(np.concatenate(x) for x in zip(*parts)), n_rows)

    T = deposit(k, o, mom, n_dst)
    Own = deposit(rsrc, rsrc, cellmom[rsrc], n_src)

    stats = {
        "pieces": int(len(o) - len(rsrc)),
        "max_deficit_src": float(def_src[interior].max()) if interior.any() else 0.0,
        "n_deficit_src": int(np.sum(def_src[interior] > tol)),
        "max_deficit_dst": float(def_dst.max()) if n_dst else 0.0,
        "n_deficit_dst": int(np.sum(def_dst > tol)),
        "order_counts": {
            int(p): int(np.sum(used == p)) for p in np.unique(used[interior])
        },
        "reconstruction_error": check,
        "time": time.time() - t0,
    }
    return T, Own, stats


def _k2_vertices(pol, tri):
    """Unique (wrapped) vertices of the triangles ``tri`` and, for every
    vertex of ``tri``, its index in that list. Copies of one vertex (shared
    by several triangles or periodic images) get the same index, so they
    are traced once and map identically."""
    pts = tri.reshape(-1, 2)
    w = pol.wrap(pts)
    key = np.round((w - pol.origin) / (1e-9 * pol.h)).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return w[first], inverse.ravel()


_K2_TRACE = None  # (tracer, rtol) inherited by the trace workers of k2_divergence


def _k2_trace_task(points, y0, y1, trace=None):
    """Positions in the plane at y1 of the points of the plane at y0
    (``trace`` = (tracer, rtol), by default the inherited ``_K2_TRACE``)"""
    tracer, rtol = _K2_TRACE if trace is None else trace
    traced = np.array(
        tracer.follow_field_lines(points[:, 0], points[:, 1], [y0, y1], rtol=rtol)
    )
    return traced[-1]


class Pair(NamedTuple):
    """The flux tubes of :func:`k2_divergence` from one plane in one
    direction."""

    name: str  # "forward" or "backward"
    sign: int  # +1 or -1
    j: int  # source plane
    jd: int  # destination plane, (j + sign) % ny
    has_leg: np.ndarray  # (n_nodes,) bool: evolving, field line stays inside


def _k2_cell_metric(data):
    """Parallel length ``dl = dy sqrt(g_22)`` and volume
    ``dV = dy dagp_us_volume`` of every cell, shape ``(total_cells,)``, from
    the grid variables ``data``. The parallel-boundary virtual cells have
    the values of their parent cell (as BOUT++'s parallel_neumann_o1)."""
    total_cells = int(data["total_cells"])
    dl_cell = np.zeros(total_cells)
    dV_cell = np.zeros(total_cells)
    dlf = (data["dy"] * np.sqrt(data["g_22"]))[:, :, 0]
    dVf = (data["dy"] * data["dagp_us_volume"])[:, :, 0]
    cn = data["cell_number"][:, :, 0]
    m = cn >= 0
    dl_cell[cn[m]] = dlf[m]
    dV_cell[cn[m]] = dVf[m]
    for name in ("forward", "backward"):
        b = data[f"{name}_cell_number"][:, :, 0]
        mb = b >= 0
        dl_cell[b[mb]] = dlf[mb]
        dV_cell[b[mb]] = dVf[mb]
    return dl_cell, dV_cell


def _k2_bfield(field, R, Z, y):
    """``(B_y, b)`` with ``b = B_y / R`` for cylindrical fields and ``B_y``
    otherwise: the quantity in ``integral(ds/|B|)`` along a leg."""
    By = field.Byfunc(R, Z, y)
    return By, (By / field.Rfunc(R, Z, y) if is_cylindrical(field) else By)


def _k2_tube_volume_auto(grid, field, maps):
    """``tube_volume="auto"`` of :func:`k2_divergence`: ``"dV"`` if b
    (:func:`_k2_bfield`) is constant along every leg to 1e-10, else
    ``"B"``."""
    dy = grid.dy()
    const = True
    n_nan = 0
    for name, sign in (("forward", 1), ("backward", -1)):
        for j in range(grid.ny):
            pol = grid.plane(j)
            _, b0 = _k2_bfield(field, pol.dof[:, 0], pol.dof[:, 1], grid.ycoords[j])
            for R, Z, y in (
                (
                    maps[f"{name}_half_R"][j],
                    maps[f"{name}_half_Z"][j],
                    grid.ycoords[j] + 0.5 * sign * dy[j],
                ),
                (
                    maps[f"{name}_R"][j],
                    maps[f"{name}_Z"][j],
                    grid.ycoords[j] + sign * dy[j],
                ),
            ):
                _, b1 = _k2_bfield(field, R, Z, y)
                change = np.abs(b1 - b0) / np.abs(b0)
                if np.max(change) > 1e-10:
                    const = False
                n_nan += int(np.sum(np.isnan(change)))
    if const and n_nan:
        # A NaN makes the maximum of its group (plane, direction, half
        # step or end point) NaN and the comparison above False, also
        # if other legs of that group vary: no change was seen, but
        # not every leg was compared
        raise ValueError(
            "k2_divergence: tube_volume='auto' cannot be decided, because "
            f"B_y (B_y/R if cylindrical) is not finite at {n_nan} node, "
            "half-step or end points of the legs (e.g. a field that is not "
            "defined outside the mesh, where the legs with a wall hit "
            "end). Pass tube_volume='dV' (B_y, or B_y/R, constant along "
            "the field lines) or 'B' (k2_tube_volume of build_grid_data)"
        )
    return "dV" if const else "B"


def _k2_pairs(grid, maps):
    """The plane pairs with at least one interior leg: all forward pairs in
    the order of y, then the backward ones."""
    pairs = []
    for name, sign in (("forward", 1), ("backward", -1)):
        for j in range(grid.ny):
            jd = j + sign
            if not grid.yperiodic and (jd < 0 or jd >= grid.ny):
                continue
            has_leg = (maps[f"{name}_hit"][j] == 0) & grid.interior
            if has_leg.any():
                pairs.append(Pair(name, sign, j, jd % grid.ny, has_leg))
    return pairs


def _k2_dest_triangles(pol, levels, cache):
    """``(td, od, verts, inv)``: the dual triangles of the plane ``pol``
    refined ``levels`` times and their owners (:func:`_refine_triangles`),
    and their distinct vertices (:func:`_k2_vertices`); kept in ``cache``."""
    key = (id(pol), levels)
    if key not in cache:
        td, od = _refine_triangles(*_dual_triangles(pol), levels)
        verts, inv = _k2_vertices(pol, td)
        cache[key] = (td, od, verts, inv)
    return cache[key]


def _parent_triangles(tri):
    """The triangles ``(N, 3, 2)`` whose first refinement
    (:func:`_refine_triangles`) is ``tri (4 N, 3, 2)``: the parent t has the
    children t (a, ab, ca), N + t (ab, b, bc), 2N + t (ca, bc, c) and
    3N + t (ab, bc, ca)."""
    N = len(tri) // 4
    return np.stack([tri[:N, 0], tri[N : 2 * N, 1], tri[2 * N : 3 * N, 2]], 1)


def _k2_pull_back(grid, pairs, trace, pullback, refine, refine_tol, processes):
    """Pull the destination dual triangles of every pair back to its source
    plane.

    ``trace`` = (tracer, rtol) traces the vertices, in ``processes`` worker
    processes, unless ``pullback`` maps them. ``refine``, ``refine_tol``:
    see :func:`k2_divergence`.

    Returns ``(pulled, levels, max_dev)``: for each pair the triangles
    ``(N, 3, 2)`` in the source plane and their owners ``(N,)``
    (destination nodes), the refinement level used, and with
    ``refine="auto"`` the largest deviation from an affine map (in node
    spacings).
    """
    dy = grid.dy()
    cache = {}
    levels = 1 if refine == "auto" else int(refine)
    pulled = []
    max_dev = 0.0
    # The traces of the pairs, and of the chunks of points that the default
    # tracer integrates together, are independent: in parallel if
    # processes > 1 (fork, so that the tracer is inherited rather than
    # pickled)
    traced = [None] * len(pairs)
    spans = []
    if processes > 1 and pullback is None:
        spans = [
            _trace_spans(
                trace[0], len(_k2_dest_triangles(grid.plane(p.jd), levels, cache)[2])
            )
            for p in pairs
        ]
    if sum(len(s) for s in spans) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        global _K2_TRACE
        _K2_TRACE = trace
        try:
            with ProcessPoolExecutor(
                max_workers=processes,
                mp_context=multiprocessing.get_context("fork"),
            ) as ex:
                futures = [
                    [
                        ex.submit(
                            _k2_trace_task,
                            _k2_dest_triangles(grid.plane(p.jd), levels, cache)[2][
                                lo:hi
                            ],
                            grid.ycoords[p.j] + p.sign * dy[p.j],
                            grid.ycoords[p.j],
                        )
                        for lo, hi in s
                    ]
                    for p, s in zip(pairs, spans)
                ]
                traced = _concatenated_results(futures)
        finally:
            _K2_TRACE = None
    for it, p in enumerate(pairs):
        dst = grid.plane(p.jd)
        td, od, verts, inv = _k2_dest_triangles(dst, levels, cache)
        end = traced[it]
        traced[it] = None  # (not needed again: not kept for the pair stage)
        if end is None and pullback is not None:
            end = np.column_stack(pullback(verts[:, 0], verts[:, 1], p.j, p.sign))
        elif end is None:
            y0 = grid.ycoords[p.j] + p.sign * dy[p.j]
            end = _k2_trace_task(verts, y0, grid.ycoords[p.j], trace)
        disp = end - verts
        tdp = td + disp[inv].reshape(td.shape)
        if refine == "auto":
            # Affine test: traced midpoints of the first refinement against
            # the midpoints of the traced vertices
            a, b, c = np.moveaxis(_parent_triangles(tdp), 1, 0)
            mid = tdp[3 * (len(td) // 4) :]
            lin = np.stack([0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)], 1)
            dev = np.max(np.abs(mid - lin) / dst.h)
            max_dev = max(max_dev, float(dev))
        pulled.append((tdp, od))
    if refine == "auto":
        levels = 0 if max_dev < refine_tol else 1
        if levels == 0:
            pulled = [
                (_parent_triangles(tdp), od[: len(tdp) // 4]) for tdp, od in pulled
            ]
    return pulled, levels, max_dev


def _k2_identical_pairs(grid, pairs, pulled):
    """For each pair the index of the first pair with the same planes,
    direction, legs and pulled-back triangles (to 1e-12 node spacings):
    its matrices are the same."""
    unique = []
    which = []
    for it, p in enumerate(pairs):
        found = -1
        for u in unique:
            q = pairs[u]
            if (
                q.sign == p.sign
                and grid.plane(q.j) is grid.plane(p.j)
                and grid.plane(q.jd) is grid.plane(p.jd)
                and np.array_equal(q.has_leg, p.has_leg)
                and pulled[u][0].shape == pulled[it][0].shape
                and np.max(np.abs(pulled[u][0] - pulled[it][0]))
                <= 1e-12 * np.min(grid.plane(p.j).h)
            ):
                found = u
                break
        if found < 0:
            unique.append(it)
            found = it
        which.append(found)
    return which


def _k2_pair_results(tasks, processes):
    """``{key: _k2_pair_task(task)}`` for the dict ``tasks``, in
    ``processes`` worker processes with at most that many tasks submitted
    at a time."""
    results = {}
    if processes > 1 and len(tasks) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(
            max_workers=processes, mp_context=multiprocessing.get_context("fork")
        ) as ex:
            futures = {}
            queue = list(tasks)
            while queue or futures:
                while queue and len(futures) < processes:
                    u = queue.pop(0)
                    futures[u] = ex.submit(_k2_pair_task, tasks[u])
                u0 = next(iter(futures))
                results[u0] = futures.pop(u0).result()
    else:
        for u, task in tasks.items():
            results[u] = _k2_pair_task(task)
    return results


def _k2_leg_spacing(data, name, dl_cell):
    """``sum_c F_lc dl_c`` for every leg of the direction ``name``, with F
    the parallel map of the grid variables ``data`` (0 for a leg without
    entries): the far part of BOUT++'s ``Interp_plus(dl)``."""
    F = (data[f"{name}_weights"], data[f"{name}_columns"], data[f"{name}_rows"])
    Fdl = (
        np.add.reduceat(np.concatenate([F[0] * dl_cell[F[1]], [0.0]]), F[2][:-1])
        if len(F[0])
        else np.zeros(int(data[f"n_{name}_legs"]))
    )
    return np.where(np.diff(F[2]) > 0, Fdl, 0.0)


def _k2_tube_volumes(grid, field, maps, pair, A):
    """``A B_n integral(ds/|B|)`` along the legs of ``pair`` (Simpson rule
    with the traced half point), shape ``(n_nodes,)``; ``A``: the planar
    dual-cell areas of the source plane."""
    j, sign, name = pair.j, pair.sign, pair.name
    src = grid.plane(j)
    dy = grid.dy()
    y0 = grid.ycoords[j]
    Bn, b0 = _k2_bfield(field, src.dof[:, 0], src.dof[:, 1], y0)
    _, bh = _k2_bfield(
        field,
        maps[f"{name}_half_R"][j],
        maps[f"{name}_half_Z"][j],
        y0 + 0.5 * sign * dy[j],
    )
    _, b1 = _k2_bfield(
        field, maps[f"{name}_R"][j], maps[f"{name}_Z"][j], y0 + sign * dy[j]
    )
    return A * Bn * dy[j] * (1 / b0 + 4 / bh + 1 / b1) / 6.0


def _k2_check_conservation(name, csr, triplets, dV_cell, n_legs):
    """Self-check of a half-divergence ``csr = (ptr, cols, vals)``: every
    column sums to zero with the weights ``dV_cell`` (1e-12 relative to the
    sum of the absolute values of the entries ``triplets = (r, c, v)``
    before duplicates were merged: own-face and deposit entries in the same
    cell cancel when a plane maps onto itself). Returns the largest
    relative column sum; ``AssertionError`` if a column is not
    conservative."""
    ptr, cols, vals = csr
    r, c, v = triplets
    rows = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
    colsum = np.bincount(cols, weights=dV_cell[rows] * vals, minlength=n_legs)
    colabs = np.bincount(c, weights=np.abs(dV_cell[r] * v), minlength=n_legs)
    bad = np.abs(colsum) > 1e-12 * np.maximum(colabs, 1e-300)
    if np.any(bad):
        raise AssertionError(
            f"K2 {name}: {int(bad.sum())} columns not conservative "
            f"(max relative {np.max(np.abs(colsum) / np.maximum(colabs, 1e-300)):.2e})"
        )
    return float(np.max(np.abs(colsum) / np.maximum(colabs, 1e-300), initial=0.0))


def k2_divergence(
    grid,
    field,
    maps,
    data,
    order=2,
    refine="auto",
    tube_volume="auto",
    rtol=1e-10,
    max_cond=1e6,
    refine_tol=1e-3,
    processes=1,
    pullback=None,
    map_walls=True,
    field_tracer=None,
    trace_processes=None,
):
    """Flux-reconstructed conservative parallel half-divergences ("K2").

    Computes the grid variables ``k2_forward_rows/columns/weights`` and
    ``k2_backward_rows/columns/weights`` (CSR, ``total_cells`` rows in
    stored cell numbers, columns in stored forward/backward **leg**
    numbers) and the scalars ``k2_order`` and ``k2_version``.

    ``data`` must hold the variables of :func:`som_weights` (cell and leg
    numbering, ``forward_rows/columns/weights``), the metric (``dy``,
    ``g_22``) and ``dagp_us_volume``; ``maps`` is the output of
    :func:`trace_maps`.

    Convention (drop-in replacement of BOUT++'s ``Div_minus``/``Div_plus``
    of ``PetscOperators::getParallel``). With ``dV = dy*dagp_us_volume``,
    ``dl = dy*sqrt(g_22)``, the leg spacing ``dl+ = Interp_plus(dl)`` (as in
    BOUT++: ``(dl_i + sum_c F_lc dl_c)/2`` for an interior leg, ``dl_i`` for
    a boundary leg) and a leg flux ``q`` (``K_plus*Grad_plus f``),
    ``(D_f q)_c`` approximates the forward half of ``div(q b)`` in cell
    ``c``, exactly where ``Div_minus`` does::

        D_f = dV^-1 (Own_f - T_f) diag(V_tube / (dl+ A))
        D_b = dV^-1 (T_b - Own_b) diag(V_tube / (dl- A))

    ``q V_tube/(dl A)`` is the flux density on the source plane (``A`` the
    planar dual-cell area); ``T`` integrates its reconstruction around each
    source dof over the overlaps of the source cell with the destination
    cells (pulled back to the source plane), ``Own`` over the source cell.
    So the column of an interior leg sums to zero with weights ``dV``
    (exact conservation), and a leg flux that is constant across the tubes
    gives ``+q/dl`` in the source cell like ``Div_minus``.

    **Boundary legs** (field line leaves the mesh) have the same column as
    in ``Div_minus``/``Div_plus``: ``+1/dl+`` (``D_f``) or ``-1/dl-``
    (``D_b``) in the row of the source cell and the opposite value in the
    row of its parallel-boundary virtual cell. Their tubes are not deposited
    and their densities do not enter any reconstruction, so the factor-2
    boundary weight and the ``Interior_plus`` mask of
    ``Div_par_K_Grad_par`` apply unchanged. A tube with an interior leg
    that partly leaves the destination mesh deposits the outside part into
    the destination cell containing its landing point (conservative).
    Dirichlet wall nodes (no legs) carry no tube; deposits into them stay
    in their rows, as with the support operators. With ``map_walls=False``
    (as for :func:`som_weights`) the parts of the tubes over wall-node
    cells go to the landing cell instead, so that the flux stays in the
    evolving cells.

    ``order``: 2 = quadratic flux reconstruction (default), 1 = linear
    reconstruction, 0 = constant. ``refine``: the destination dual
    triangles are split into ``4**refine`` triangles before their vertices
    are traced back (piecewise-linear image of the curved cells);
    ``"auto"`` uses 0 if the
    maps are nearly affine (the traced midpoints of the triangle edges lie
    within ``refine_tol`` node spacings of the midpoints of the traced
    vertices, so that the straight-edged image misplaces at most about that
    fraction of a cell; exactly affine maps give round-off) and 1 otherwise. ``tube_volume``:
    ``"dV"`` (``V_tube = dV`` of the source cell, exact for area-preserving
    maps), ``"B"`` (``A B_n integral(ds/|B|)`` along the leg, Simpson rule
    with the traced half point, for fields whose ``B_y`` changes along the
    field lines) or ``"auto"`` (``"dV"`` if ``b = B_y/R`` (cylindrical
    fields; ``B_y`` in slabs), the quantity in ``integral(ds/|B|)``, is
    constant along every leg to 1e-10, else ``"B"``; the legs with a wall
    hit are tested too. The legs are compared in groups (plane, direction,
    half-step or end point), and a group with a NaN of ``b`` shows no
    change whatever its other legs do: if ``b`` is NaN somewhere and no
    group without NaN shows a change, ``ValueError``: choose ``"dV"`` or
    ``"B"``).
    ``pullback(R, Z, j, sign)``: optional exact map of points of plane
    ``j + sign`` to plane ``j`` (tests), instead of tracing with ``rtol``.
    ``field_tracer``: the tracer used without ``pullback`` (``None``:
    ``fieldtracer.FieldTracer(field)``; the interface as for
    :func:`trace_maps`, here with ``ycoords = [y0, y1]``).
    ``processes``: worker processes, one plane pair at a time. Identical plane pairs (same meshes, legs and
    pulled-back vertices to 1e-12 node spacings) are computed once.
    ``trace_processes``: worker processes of the field-line tracing
    (``None``, the default: ``processes``), which need little memory: with
    the default tracer one task per chunk of points that the tracer
    integrates together, with a ``field_tracer`` one task per plane and
    direction (as :func:`trace_maps`). The result does not depend on
    ``processes`` and ``trace_processes``.

    Always-on self-checks (``AssertionError``): the pieces do not overlap
    (area sums at most the source and destination cell areas, 1e-12
    relative; equal where the tubes stay inside the mesh); every
    reconstruction is exact for a random quadratic (linear) density; every
    interior-leg column of ``dV D`` sums to zero (1e-12 relative); boundary
    columns as above.

    Returns ``(variables, stats)``.
    """
    t_start = time.time()
    if order not in (0, 1, 2):
        raise ValueError("k2 order must be 0, 1 or 2")
    total_cells = int(data["total_cells"])
    trace = None
    if pullback is None:
        tracer = (
            fieldtracer.FieldTracer(field) if field_tracer is None else field_tracer
        )
        trace = (tracer, rtol)
    if trace_processes is None:
        trace_processes = processes
    dl_cell, dV_cell = _k2_cell_metric(data)
    if tube_volume == "auto":
        tube_volume = _k2_tube_volume_auto(grid, field, maps)
    if tube_volume not in ("dV", "B"):
        raise ValueError("tube_volume must be 'auto', 'dV' or 'B'")

    # --- Pull back the destination dual triangles of every plane pair
    pairs = _k2_pairs(grid, maps)
    t_trace = time.time()
    pulled, levels, max_dev = _k2_pull_back(
        grid, pairs, trace, pullback, refine, refine_tol, trace_processes
    )
    t_trace = time.time() - t_trace

    # --- Pieces and local matrices of the pairs, identical pairs once
    which = _k2_identical_pairs(grid, pairs, pulled)
    tasks = {
        it: {
            "src": grid.plane(p.j),
            "dst": grid.plane(p.jd),
            "td": pulled[it][0],
            "od": pulled[it][1],
            "interior": p.has_leg,
            "order": order,
            "max_cond": max_cond,
            "seed": it,
            "landing": np.column_stack(
                (maps[f"{p.name}_R"][p.j], maps[f"{p.name}_Z"][p.j])
            ),
            "walls": None if map_walls else ~grid.interior,
        }
        for it, p in enumerate(pairs)
        if which[it] == it
    }
    t_pairs = time.time()
    results = _k2_pair_results(tasks, processes)
    t_pairs = time.time() - t_pairs

    # --- Assemble in stored indices
    out = {}
    stats = {
        "order": order,
        "refine": levels,
        "max_affine_deviation": max_dev,
        "tube_volume": tube_volume,
        "pairs": len(pairs),
        "unique_pairs": len(tasks),
        "pieces": 0,
        "order_counts": {},
        "max_deficit_src": 0.0,
        "max_deficit_dst": 0.0,
        "n_deficit_src": 0,
        "n_deficit_dst": 0,
        "reconstruction_error": 0.0,
    }
    for u in tasks:
        st = results[u][2]
        for key in ("pieces", "n_deficit_src", "n_deficit_dst"):
            stats[key] += st[key]
        for key in ("max_deficit_src", "max_deficit_dst", "reconstruction_error"):
            stats[key] = max(stats[key], st[key])
        for p, c in st["order_counts"].items():
            stats["order_counts"][p] = stats["order_counts"].get(p, 0) + c
    cells = grid.per_plane(data["cell_number"])  # (ny, n_nodes)
    for name, sign in (("forward", 1), ("backward", -1)):
        leg_int = grid.per_plane(data[f"{name}_leg_interior_number"])
        leg_bnd = grid.per_plane(data[f"{name}_leg_boundary_number"])
        bnd_cell = grid.per_plane(data[f"{name}_cell_number"])
        n_legs = int(data[f"n_{name}_legs"])
        # Leg spacing as BOUT++: Interp_plus(dl)
        Fdl = _k2_leg_spacing(data, name, dl_cell)
        rows_all, cols_all, vals_all = [], [], []
        for it, pair in enumerate(pairs):
            if pair.name != name:
                continue
            (Tr, Tc, Tv), (Orr, Oc, Ov), _ = results[which[it]]
            cells_j, cells_d = cells[pair.j], cells[pair.jd]
            legs_j = leg_int[pair.j]
            if np.any(legs_j[pair.has_leg] < 0):
                raise AssertionError("K2: leg numbering disagrees with the hits")
            # Column scale V_tube / (dl A) per source node (interior legs)
            A = grid.plane(pair.j).dual_volumes()
            dlp = 0.5 * (
                dl_cell[cells_j]
                + np.where(pair.has_leg, Fdl[np.maximum(legs_j, 0)], 0.0)
            )
            if tube_volume == "dV":
                V = dV_cell[cells_j]
            else:
                V = _k2_tube_volumes(grid, field, maps, pair, A)
            scale = V / (dlp * A)
            # D = sign * dV^-1 (Own - T) scale
            rows_all += [cells_j[Orr], cells_d[Tr]]
            cols_all += [legs_j[Oc], legs_j[Tc]]
            vals_all += [
                sign * Ov * scale[Oc] / dV_cell[cells_j[Orr]],
                -sign * Tv * scale[Tc] / dV_cell[cells_d[Tr]],
            ]
        # Boundary legs: the column of Div_minus / Div_plus
        for j in range(grid.ny):
            sel = grid.interior & (leg_bnd[j] >= 0)
            if not sel.any():
                continue
            c = cells[j][sel]
            dlb = dl_cell[c]
            rows_all += [c, bnd_cell[j][sel]]
            cols_all += [leg_bnd[j][sel], leg_bnd[j][sel]]
            vals_all += [sign / dlb, -sign / dlb]
        r = np.concatenate(rows_all) if rows_all else np.zeros(0, int)
        c = np.concatenate(cols_all) if cols_all else np.zeros(0, int)
        v = np.concatenate(vals_all) if vals_all else np.zeros(0)
        if np.any(r < 0) or np.any(c < 0) or np.any(c >= n_legs):
            raise AssertionError(f"K2 {name}: invalid row or column index")
        ptr, cols, vals = _csr(total_cells, r, c, v)
        # Self-check: column conservation sum_rows dV D = 0 for every leg
        stats[f"max_column_sum_{name}"] = _k2_check_conservation(
            name, (ptr, cols, vals), (r, c, v), dV_cell, n_legs
        )
        out.update(_csr_vars(f"k2_{name}", ptr, cols, vals))
        stats[f"nnz_{name}"] = len(vals)
    out["k2_order"] = int(order)
    out["k2_version"] = K2_VERSION
    stats["time_trace"] = t_trace
    stats["time_pairs"] = t_pairs
    stats["time"] = time.time() - t_start
    return out, stats


# ----------------------------------------------------------------------
# Top level


def _warn_wall_options(grid, map_walls, near_wall_hits, perp_walls, stacklevel):
    """Warn about wall options without effect or with the discouraged
    combination ``map_walls=False`` without ``near_wall_hits=True``.
    ``map_walls`` and ``perp_walls`` act on the Dirichlet wall nodes
    (``grid.interior``), ``near_wall_hits`` on planes with marked walls
    (see :func:`trace_maps`), whatever ``dirichlet_walls``.
    ``stacklevel`` counts from the caller of this function."""
    no_dirichlet = bool(np.all(grid.interior))
    marked = any(p.walls is not None and len(p.walls[1]) for p in grid._planes)
    no_nodes = (
        "the grid has no Dirichlet wall nodes (dirichlet_walls=False or no walls)"
    )
    ignored = []
    if no_dirichlet and not map_walls:
        ignored.append(("map_walls=False", no_nodes))
    if no_dirichlet and not perp_walls:
        ignored.append(("perp_walls=False", no_nodes))
    if near_wall_hits and not marked:
        ignored.append(("near_wall_hits=True", "the planes have no marked walls"))
    for name, reason in ignored:
        warnings.warn(
            f"{name} has no effect: {reason}", UserWarning, stacklevel=stacklevel
        )
    if not map_walls and not near_wall_hits and not no_dirichlet:
        warnings.warn(
            "map_walls=False without near_wall_hits=True: the stencils of end "
            "points next to a wall extrapolate one-sidedly, because the wall "
            "nodes are left out of the maps but end points between the last "
            "plasma nodes and the wall are not treated as wall hits. Use "
            "map_walls=False together with near_wall_hits=True (walls crossed "
            "by field lines), or keep the defaults (walls that are flux "
            "surfaces)",
            UserWarning,
            stacklevel=stacklevel,
        )


def build_grid_data(
    grid,
    field,
    map_order=4,
    dagp_order=4,
    strict=True,
    rtol=1e-10,
    domain_tol=1e-9,
    map_extra=16,
    map_weight_power=3.0,
    map_walls=True,
    near_wall_hits=False,
    perp_walls=True,
    dagp_extra=16,
    value_order=2,
    processes=1,
    k2="auto",
    k2_order=2,
    k2_refine="auto",
    k2_tube_volume="auto",
    field_tracer=None,
    trace_processes=None,
    _stacklevel=2,
):
    """Compute every variable of the grid-file contract. Returns
    ``(data, stats)``.

    ``map_order`` is the polynomial order of the parallel-map interpolation.
    Cubic exactness (order 3) is the minimum for second-order parallel second
    derivatives; on irregular meshes its O(h^4) error is still
    pre-asymptotic at typical resolutions, so order 4 is the default.
    ``dagp_order`` is the order of the face gradient/value fits of the
    perpendicular operator (order 4 with the larger stencils of
    :func:`_plane_dagp` gives robust second order and no growing modes on
    the test grids). ``domain_tol``: see :func:`trace_maps`. ``map_extra``
    and ``map_weight_power`` set the stencil size (``num_coefs(map_order) +
    map_extra`` nodes) and the distance weighting of the parallel-map fits
    (see :meth:`UnstructuredPoloidalGrid.lsq_weights`); ``map_walls=False``
    keeps the Dirichlet wall nodes out of the parallel-map stencils (see
    :func:`som_weights`) and out of the K2 deposits (see
    :func:`k2_divergence`); ``near_wall_hits``: see :func:`trace_maps`.
    Without ``near_wall_hits`` the stencils of end points next to a wall
    extrapolate one-sidedly, so use ``map_walls=False`` only together with
    ``near_wall_hits=True``. ``perp_walls=False`` drops the faces between
    wall nodes and evolving nodes from the perpendicular operator, so that
    no perpendicular flux leaves the evolving cells; the wall values still
    enter the fluxes between evolving cells next to a wall, through the
    stencils of the remaining faces (see :func:`dagp_unstructured`).
    Which wall options to use: walls that field lines cross between planes
    (divertor plates, limiters): ``map_walls=False`` with
    ``near_wall_hits=True`` (as the Hermes-3 TCV-X21 example); walls that
    are flux surfaces: keep the defaults (``map_walls=True``,
    ``near_wall_hits=False``), since ``near_wall_hits`` would create
    artificial wall hits (parallel boundaries) and costs about 3x. With
    ``map_walls=True`` K2 deposits only about half of the side-wall
    parallel flux into the wall nodes.
    ``dagp_extra`` is the number of extra nodes of
    the face-gradient fits (16 by default, needed
    on coarse anisotropic meshes; 4 is enough on near-isotropic gmsh meshes)
    and ``value_order`` the order of the separate fit for the face values of
    the coefficient a (2 by default: second order with about a third of the
    nonzeros of the gradient fit; ``None`` reuses the gradient fit).
    ``processes`` is the number of worker processes for the field-line
    tracing of the maps (see :func:`trace_maps`) and the perpendicular
    operator of the planes (see :func:`dagp_unstructured`; each worker holds
    one plane, about 0.3 GB for a 7000-node gmsh plane).
    ``trace_processes`` is the number of worker processes of the field-line
    tracing alone (the maps and K2; ``None``, the default: ``processes``).
    The tracing needs little memory per worker and, with the default
    tracer, uses any number of workers (see :func:`trace_maps`), so
    ``trace_processes`` can be the number of cores while ``processes``
    (planes of the perpendicular operator and K2 plane pairs in memory at a
    time) stays small. The grid data do not depend on either number.
    ``k2=True`` also computes the flux-reconstructed conservative
    parallel half-divergences ``k2_*`` (see :func:`k2_divergence`) with
    reconstruction order ``k2_order`` (2 = quadratic, 1 = linear),
    ``k2_refine`` and ``k2_tube_volume``; ``k2=False`` skips them (faster, for tests that
    do not need them). The default ``"auto"`` computes them only if every
    plane has its unknowns at the dual-cell centroids
    (:meth:`UnstructuredPoloidalGrid.use_centroid_dofs`): next to walls
    K2 is second order only with centroid unknowns, and Hermes-3 uses K2 by
    default when the grid file has the matrices.
    The stability check of the perpendicular operator (see
    :func:`_plane_dagp`) takes the largest real part from the dense
    eigenvalues for planes with up to 4096 evolving nodes (exact) and from
    ARPACK above.
    ``field_tracer``: the field-line tracer of the maps and of K2 (``None``,
    the default: ``fieldtracer.FieldTracer(field)``; e.g. an exact
    analytic tracer for tests); the interface is described in
    :func:`trace_maps`. ``field`` is still needed for the metric and the
    magnetic field.
    """
    grid._check_placement()
    _warn_wall_options(grid, map_walls, near_wall_hits, perp_walls, _stacklevel + 1)
    maps = trace_maps(
        grid,
        field,
        rtol=rtol,
        domain_tol=domain_tol,
        near_wall_hits=near_wall_hits,
        processes=processes if trace_processes is None else trace_processes,
        field_tracer=field_tracer,
    )
    som, som_stats = som_weights(
        grid,
        maps,
        order=map_order,
        strict=strict,
        extra=map_extra,
        weight_power=map_weight_power,
        map_walls=map_walls,
    )
    dagp, dagp_stats = dagp_unstructured(
        grid,
        som["cell_number"],
        som["total_cells"],
        order=dagp_order,
        strict=strict,
        cylindrical=is_cylindrical(field),
        extra=dagp_extra,
        value_order=value_order,
        processes=processes,
        perp_walls=perp_walls,
    )
    data = {}
    data.update(slab_metric(grid, field, maps))
    data.update(som)
    data.update(dagp)

    # Positions of the unknowns (the nodes, or the dual-cell centroids)
    R = np.array([grid.plane(j).dof[:, 0] for j in range(grid.ny)])
    Z = np.array([grid.plane(j).dof[:, 1] for j in range(grid.ny)])
    data["R"] = grid.to3d(R)
    data["Z"] = grid.to3d(Z)
    data["Rxy"] = data["R"]
    # Attributes of the magnetic field (e.g. psi), as for structured grids
    for name, func in getattr(field, "attributes", {}).items():
        data[name] = grid.to3d(
            np.array([func(R[j], Z[j], grid.ycoords[j]) for j in range(grid.ny)])
        )
    for name in ("forward", "backward"):
        data[f"{name}_R"] = grid.to3d(maps[f"{name}_R"])
        data[f"{name}_Z"] = grid.to3d(maps[f"{name}_Z"])
        hit = maps[f"{name}_hit"]
        node_index = grid.node_x[None, :] + 0.0 * hit
        xt = np.where(hit == 0, node_index, np.where(hit > 0, grid.nx, -1.0))
        # Wall nodes are not evolved: never parallel-boundary points
        xt[:, ~grid.interior] = node_index[:, ~grid.interior]
        data[f"{name}_xt_prime"] = grid.to3d(xt)
        data[f"{name}_zt_prime"] = np.zeros(grid.shape)
        # The leg classification must agree with the sentinels
        evolving = grid.interior
        legs = grid.per_plane(data[f"{name}_leg_interior_number"])[:, evolving]
        if not np.array_equal(legs >= 0, hit[:, evolving] == 0):
            raise AssertionError(f"{name}: leg classification disagrees with xt_prime")
    k2_stats = None
    if k2 == "auto":
        k2 = all(grid.plane(j).centroid_dofs for j in range(grid.ny))
    if k2:
        k2_data, k2_stats = k2_divergence(
            grid,
            field,
            maps,
            data,
            order=k2_order,
            refine=k2_refine,
            tube_volume=k2_tube_volume,
            rtol=rtol,
            processes=processes,
            map_walls=map_walls,
            field_tracer=field_tracer,
            trace_processes=trace_processes,
        )
        data.update(k2_data)
    data["unstructured"] = 1
    # The layout's version key (BOUT++ refuses unstructured grids without it)
    data["wall_layout"] = 1
    # Where the wall nodes are along x (0 ends, 1 spread; absent = 0)
    data["wall_placement"] = int(grid.walls_spread)
    wall_node = np.full(grid.shape, -1, dtype=int)
    wall_node[grid.node_x, :, 0] = grid.wall_kind[:, None]
    data["wall_node"] = wall_node
    data["MXG"] = grid.MXG
    data["MYG"] = grid.MYG
    data["n_nodes"] = grid.n_nodes
    stats = {
        "n_nodes": grid.n_nodes,
        "ny": grid.ny,
        "som": som_stats,
        "dagp": dagp_stats,
        "k2": k2_stats,
        "forward_hits": int(np.sum(maps["forward_hit"] != 0)),
        "backward_hits": int(np.sum(maps["backward_hit"] != 0)),
    }
    return data, stats


def write_unstructured(filename, grid, data):
    """Write ``data`` (from :func:`build_grid_data`) to a BOUT++ grid file."""
    from .zoidberg import MapWriter

    with MapWriter(filename, quiet=True) as mw:
        mw.nxyz = grid.shape
        mw.write_dict(data)
        mw._final()


def make_unstructured_grid(
    filename,
    poloidal,
    field,
    ny,
    Ly,
    yperiodic=True,
    walls_y=False,
    map_order=4,
    dagp_order=4,
    strict=True,
    multiple_of=4,
    dirichlet_walls=True,
    domain_tol=1e-9,
    wall_layout=1,
    wall_placement="spread",
    **grid_options,
):
    """Convenience wrapper: build the 3D grid, compute and write all data.

    ``poloidal`` is one :class:`UnstructuredPoloidalGrid` for every plane or
    a list of ``ny`` of them (e.g. from :func:`gmsh_planes`). ``wall_layout``:
    must be 1; ``wall_placement``: see :class:`UnstructuredGrid`. Further keyword
    arguments (``map_extra``, ``dagp_extra``, ``value_order``,
    ``field_tracer``, ...) are passed to :func:`build_grid_data`;
    ``field_tracer`` replaces zoidberg's field-line tracer (see
    :func:`trace_maps`), e.g. ``field_tracer=MyExactTracer()``.
    """
    ycoords = np.linspace(0.0, Ly, ny, endpoint=False)
    grid = UnstructuredGrid(
        poloidal,
        ycoords,
        Ly,
        yperiodic=yperiodic,
        walls_y=walls_y,
        multiple_of=multiple_of,
        dirichlet_walls=dirichlet_walls,
        wall_layout=wall_layout,
        wall_placement=wall_placement,
    )
    data, stats = build_grid_data(
        grid,
        field,
        map_order=map_order,
        dagp_order=dagp_order,
        strict=strict,
        domain_tol=domain_tol,
        _stacklevel=3,
        **grid_options,
    )
    if filename is not None:
        write_unstructured(filename, grid, data)
    return grid, data, stats


def gmsh_planes(
    outers,
    inners=None,
    mesh_size=None,
    relax=False,
    multiple_of=4,
    centroid_dofs=True,
    dirichlet_walls=True,
    wall_size=None,
    wall_distance=None,
    polygon=False,
    wall_layout=1,
):
    """Mesh every poloidal cross-section independently with gmsh.

    ``outers[j]`` (and ``inners[j]``, or ``None`` for discs) are the closed
    wall curves of plane ``j`` (see :meth:`UnstructuredPoloidalGrid.from_gmsh`).
    The grid format stores nodes along x, so all planes need the same number
    of nodes and of wall nodes. The wall-node counts are fixed from the
    longest curve of all planes; the planes are meshed, and those with fewer
    nodes than the largest are re-meshed with the missing nodes added in
    their largest triangles. The total is rounded up to a multiple of
    ``multiple_of``: all nodes, wall nodes included, lie in the x range, and
    ``NXPE`` must divide their number. ``dirichlet_walls`` does not change the
    meshing: it is recorded on the planes, and ``UnstructuredGrid`` warns if
    it is built with another ``dirichlet_walls`` (the wall nodes would turn
    into evolving nodes, or the reverse). ``wall_layout`` must be 1.
    ``relax``, ``centroid_dofs``, ``wall_size``, ``wall_distance`` and ``polygon``: see
    :meth:`UnstructuredPoloidalGrid.from_gmsh`.
    """
    _check_wall_layout(wall_layout)
    ny = len(outers)
    if inners is None:
        inners = [None] * ny
    outer_size = mesh_size if wall_size is None else wall_size
    n_outer = int(np.ceil(max(_curve_length(c) for c in outers) / outer_size))
    n_inner = None
    if inners[0] is not None:
        n_inner = int(np.ceil(max(_curve_length(c) for c in inners) / mesh_size))
    kw = {"mesh_size": mesh_size, "n_outer": n_outer, "n_inner": n_inner}
    kw.update(wall_size=wall_size, wall_distance=wall_distance, polygon=polygon)
    kw["centroid_dofs"] = False  # set after relaxing
    planes = [
        UnstructuredPoloidalGrid.from_gmsh(o, i, relax=False, **kw)
        for o, i in zip(outers, inners)
    ]
    target = max(p.n_nodes for p in planes)
    target += -target % multiple_of
    planes = [
        p
        if p.n_nodes == target
        else UnstructuredPoloidalGrid.from_gmsh(o, i, n_nodes=target, relax=False, **kw)
        for p, o, i in zip(planes, outers, inners)
    ]
    for p in planes:
        p._planes_dirichlet_walls = bool(dirichlet_walls)
        if relax:
            p.centroidal_relax(omega=1.5)
        if centroid_dofs:
            p.use_centroid_dofs()
    return planes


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
    """Poloidal mesh, field and layout of a test-grid family (see
    :func:`make_test_grid`). Returns ``(poloidal, field, layout)`` with
    ``layout`` the keyword arguments ``ny``, ``Ly``, ``yperiodic`` and
    ``dirichlet_walls`` of :func:`make_unstructured_grid`. ``kwargs``
    override the family parameters. The planes have centroidally relaxed
    nodes as unknowns (:meth:`UnstructuredPoloidalGrid.slab`, ``relax=True``;
    on the walls of ``bout_mms_iso`` and the cylinder families the wall
    nodes stay on the wall, half a cell from their dual-cell centroid);
    ``centroid_dofs=True`` puts the unknowns at the dual-cell centroids
    instead (:meth:`UnstructuredPoloidalGrid.use_centroid_dofs`), which the
    K2 divergence needs for second order next to walls."""
    centroid_dofs = kwargs.pop("centroid_dofs", False)
    if family == "bout_mms_cyl_sheared":
        p = _family_params(BOUT_MMS_CYL_SHEARED, kwargs)
        pol = UnstructuredPoloidalGrid.slab(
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
        from .field import Screwpinch

        p = _family_params(BOUT_MMS_CYL, kwargs)
        pol = UnstructuredPoloidalGrid.slab(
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
        pol = UnstructuredPoloidalGrid.slab(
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
        pol = UnstructuredPoloidalGrid.slab(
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
    """Shared entry point for test grids (used by BOUT-dev and Hermes-3).

    Families: ``"bout_mms"`` (MMS-spatial-fci-unstructured, Slab field),
    ``"bout_mms_iso"`` (same geometry and field, nR = n/8 and jitter in R and
    Z, so the plane mesh is isotropic at every n),
    ``"bout_mms_cyl"`` (cylindrical case of that test, toroidal field) and
    ``"bout_mms_cyl_sheared"`` (cylindrical, sheared field, ``n`` planes; for
    the parallel operators). Other families are built by the callers with
    :func:`make_unstructured_grid`.

    Keyword arguments that are options of :func:`build_grid_data` (e.g.
    ``k2=False``, ``processes``) are passed to it, ``wall_layout`` (must be 1)
    and ``wall_placement`` to the grid (see :class:`UnstructuredGrid`); the others override the family
    parameters (``seed``, ``jitter``, ...; unknown ones are refused).
    """
    import inspect

    build_keys = set(inspect.signature(build_grid_data).parameters) - {
        "grid",
        "field",
    }
    build = {k: kwargs.pop(k) for k in list(kwargs) if k in build_keys}
    wall_layout = kwargs.pop("wall_layout", 1)
    wall_placement = kwargs.pop("wall_placement", "spread")
    pol, field, layout = family_spec(family, n, **kwargs)
    return make_unstructured_grid(
        filename,
        pol,
        field,
        **layout,
        wall_layout=wall_layout,
        wall_placement=wall_placement,
        **build,
    )


def family_grid(family, n, wall_layout=1, wall_placement="spread", **kwargs):
    """The :class:`UnstructuredGrid` and field of a test-grid family, without
    computing the grid data (e.g. for :func:`add_k2_to_file`)."""
    pol, field, layout = family_spec(family, n, **kwargs)
    ny = layout.pop("ny")
    grid = UnstructuredGrid(
        pol,
        np.linspace(0.0, layout["Ly"], ny, endpoint=False),
        layout["Ly"],
        yperiodic=layout["yperiodic"],
        dirichlet_walls=layout["dirichlet_walls"],
        wall_layout=wall_layout,
        wall_placement=wall_placement,
    )
    return grid, field


def add_k2_to_file(
    filename,
    grid,
    field,
    rtol=1e-10,
    domain_tol=1e-9,
    near_wall_hits=False,
    field_tracer=None,
    **k2_options,
):
    """Add (or overwrite) the ``k2_*`` variables of an existing unstructured
    grid file, without regenerating its other variables.

    The file stores neither the triangulations nor the field, so ``grid``
    (:class:`UnstructuredGrid`) and ``field`` must be the ones the file was
    made with (e.g. from :func:`family_grid`); the grid is rebuilt with the
    file's ``wall_placement`` (absent: walls at the x ends), so the
    placement of ``grid`` does not matter.
    They are checked against the file: it must have ``wall_layout = 1``
    (other files must be regenerated), and the unknowns'
    positions, the traced end points and the leg classification must agree
    to 1e-10 (relative to the node spacing).
    The numbering, the leg stencils, ``dy``, ``g_22`` and ``dagp_us_volume``
    are read from the file, so the matrices match its other variables.
    ``rtol``, ``domain_tol``, ``near_wall_hits`` and ``field_tracer`` as for
    :func:`build_grid_data`; further options go to :func:`k2_divergence`
    (pass the same ``map_walls`` as for the file). The file gets a new
    ``grid_id`` (and ``id``); the previous ones are kept as ``old_grid_id``
    (``old_id``), as when MapWriter updates a file. Returns the statistics.
    """
    import os
    import shutil
    import tempfile
    import uuid

    import netCDF4

    names = [
        "cell_number",
        "total_cells",
        "forward_cell_number",
        "backward_cell_number",
        "dy",
        "g_22",
        "dagp_us_volume",
        "R",
        "Z",
    ]
    for d in ("forward", "backward"):
        names += [
            f"{d}_leg_interior_number",
            f"{d}_leg_boundary_number",
            f"n_{d}_legs",
            f"{d}_rows",
            f"{d}_columns",
            f"{d}_weights",
            f"{d}_R",
            f"{d}_Z",
            f"{d}_xt_prime",
        ]
    with netCDF4.Dataset(filename) as f:
        if int(np.asarray(f["unstructured"][...])) != 1:
            raise ValueError(f"{filename} is not an unstructured grid file")
        data = {}
        for k in names:
            v = np.asarray(f[k][...])
            data[k] = v if v.ndim else v.item()
        existing = [k for k in f.variables if k.startswith("k2_")]
        file_layout = 0  # absent: not this layout
        if "wall_layout" in f.variables:
            file_layout = int(np.asarray(f["wall_layout"][...]))
        file_placement = 0  # absent: walls at the x ends
        if "wall_placement" in f.variables:
            file_placement = int(np.asarray(f["wall_placement"][...]))
    if file_layout != 1:
        raise ValueError(
            f"{filename} has wall_layout {file_layout}: only wall_layout 1 is "
            "supported (layout 0 was removed; regenerate the file)"
        )
    placement = {v: k for k, v in WALL_PLACEMENTS.items()}.get(file_placement)
    if placement is None:
        raise ValueError(f"{filename} has an unknown wall_placement {file_placement}")
    if int(grid.walls_spread) != file_placement:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # warned when the grid was built
            grid = dc_replace(grid, wall_placement=placement)
    grid._check_placement()
    if tuple(data["cell_number"].shape) != grid.shape:
        raise ValueError(
            f"Grid shape {grid.shape} does not match the file {data['cell_number'].shape}"
        )
    h = min(np.min(grid.plane(j).h) for j in range(grid.ny))
    dof = np.array([grid.plane(j).dof for j in range(grid.ny)])
    for c, key in enumerate(("R", "Z")):
        if np.max(np.abs(grid.to3d(dof[..., c]) - data[key])) > 1e-10 * h:
            raise ValueError(f"{key} of the grid does not match the file")
    maps = trace_maps(
        grid,
        field,
        rtol=rtol,
        domain_tol=domain_tol,
        near_wall_hits=near_wall_hits,
        field_tracer=field_tracer,
    )
    ev = grid.interior
    for d in ("forward", "backward"):
        for c in ("R", "Z"):
            diff = grid.to3d(maps[f"{d}_{c}"]) - data[f"{d}_{c}"]
            if np.max(np.abs(diff[grid.node_x[ev]])) > 1e-10 * h:
                raise ValueError(f"{d}_{c}: traced end points differ from the file")
        legs = grid.per_plane(data[f"{d}_leg_interior_number"])[:, ev]
        if not np.array_equal(legs >= 0, maps[f"{d}_hit"][:, ev] == 0):
            raise ValueError(f"{d}: leg classification differs from the file")
    k2_data, stats = k2_divergence(
        grid, field, maps, data, rtol=rtol, field_tracer=field_tracer, **k2_options
    )
    if existing:
        # netCDF cannot resize dimensions: copy the file without the old
        # k2 variables
        # Unique temporary file next to the target (same file system for
        # os.replace), removed on error
        fd, tmp = tempfile.mkstemp(
            suffix=".k2tmp",
            prefix=os.path.basename(str(filename)) + ".",
            dir=os.path.dirname(os.path.abspath(str(filename))),
        )
        os.close(fd)
        try:
            shutil.copymode(filename, tmp)
            with (
                netCDF4.Dataset(filename) as src,
                netCDF4.Dataset(tmp, "w", format=src.data_model) as dst,
            ):
                dst.setncatts({a: src.getncattr(a) for a in src.ncattrs()})
                used = {
                    d
                    for k, v in src.variables.items()
                    if k not in existing
                    for d in v.dimensions
                }
                for name, dim in src.dimensions.items():
                    if name in used:
                        dst.createDimension(
                            name, None if dim.isunlimited() else len(dim)
                        )
                for name, var in src.variables.items():
                    if name in existing:
                        continue
                    out = dst.createVariable(name, var.datatype, var.dimensions)
                    out.setncatts({a: var.getncattr(a) for a in var.ncattrs()})
                    out[...] = var[...]
            os.replace(tmp, filename)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
    from .zoidberg import MapWriter

    with MapWriter(str(filename), quiet=True, create=False) as mw:
        mw.write_dict(k2_data)
    # New content: new id, the old ones kept as old_* (as MapWriter._final)
    with netCDF4.Dataset(filename, "a") as f:
        grid_id = str(uuid.uuid1())
        attrs = f.ncattrs()
        for k in ("id", "grid_id"):
            if k in attrs:
                old, j = f"old_{k}", 0
                while old in attrs:
                    old, j = f"old{j}_{k}", j + 1
                f.setncattr(old, f.getncattr(k))
            f.setncattr(k, grid_id)
    return stats


__all__ = [
    "BOUT_MMS",
    "BOUT_MMS_CYL",
    "BOUT_MMS_CYL_SHEARED",
    "BOUT_MMS_ISO",
    "ShearedCylinderField",
    "StencilFallbackWarning",
    "UnstructuredGrid",
    "UnstructuredPoloidalGrid",
    "add_k2_to_file",
    "build_grid_data",
    "dagp_unstructured",
    "family_grid",
    "family_spec",
    "gmsh_planes",
    "is_cylindrical",
    "k2_divergence",
    "make_test_grid",
    "make_unstructured_grid",
    "num_coefs",
    "slab_metric",
    "som_weights",
    "trace_maps",
    "write_unstructured",
]
