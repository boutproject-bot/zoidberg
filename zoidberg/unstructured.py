"""Unstructured poloidal grids for BOUT++ FCI.

This module generates BOUT++ grid files for flux-coordinate independent
(FCI) simulations in which every poloidal plane is an unstructured
triangle mesh instead of a logically rectangular ``(x, z)`` grid.

The operators are in :mod:`zoidberg.unstructured_perp` (perpendicular)
and :mod:`zoidberg.unstructured_parallel` (field-line maps, parallel
weights, K2), the helpers they share with this module in
:mod:`zoidberg.unstructured_common`. Their public names are also
available from this module.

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

Flag and format version
    ``unstructured = 1`` (int, a flag). ``unstructured_version``
    (int, :data:`UNSTRUCTURED_VERSION`): version of this contract, written
    in every file. Version 2: ``dagp_us_left/right`` and
    ``dagp_us_flowR/flowZ`` only on request, no ``k2_order`` and
    ``n_nodes``, ``By = Byfunc``, ``dy = Ly/ny`` exactly. Files without it
    are version 1 and should be regenerated.

Cell and leg numbering (as :func:`zoidberg.weights.assign_cell_space_numbers`)
    ``n_nodes`` (not written): nodes per plane (with Dirichlet walls
    including the wall nodes).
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

Triangulation
    ``triangle_rows`` (``ny + 1`` values) and ``triangle_x``: the triangles
    of the poloidal planes, concatenated in y. The triangles of plane ``j``
    are ``triangle_x[triangle_rows[j]:triangle_rows[j + 1]]`` reshaped to
    ``(n_tri, 3)``; every entry is an x index in ``1..n_nodes`` (the index
    in ``R`` and ``Z``). ``node_R`` and ``node_Z`` are the positions of the
    mesh nodes, i.e. the triangle vertices: ``R`` and ``Z`` hold the
    unknowns, which are the dual-cell centroids when the grid uses centroid
    DOFs. The triangulation is written for every grid, so mesh-quality
    checks and plots can use the file without the poloidal grid objects.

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
    number of the owner node of each face: the lower-numbered node, or the
    evolving node if the other one is a wall node) and ``dagp_us_volume``
    (dual-cell area, a Field3D). Written only on request
    (``build_grid_data(..., upwinding=True)`` / ``flows=True``) and read by
    BOUT++ only when a call uses them: ``dagp_us_left``/``dagp_us_right``
    (upwinding: reconstruction from the unknown on either side of each face
    point, its order-p least-squares fit evaluated at the face point) and
    ``dagp_us_flowR``/``dagp_us_flowZ`` (flows: cell average of the flux
    vector -a grad f, ``(1/V) sum_f (x_f - x_node) * outward flux``, exact
    for linear f).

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
    dual-cell areas are in ``dagp_us_volume``), ``dy = Ly/ny`` exactly, the
    same in every plane (the maps are traced over exactly this spacing).
    ``g11 = g33 = 1``, ``g13 = g12 = g23 = 0`` and the matching covariant
    components. ``g_22 = (h |B|/B_y)^2`` at the node, with ``B_y`` the
    physical y component (``Byfunc``), ``h = 1`` for Cartesian (Slab-type)
    fields and ``h = R`` for cylindrical ones (y the toroidal angle); this
    is the local form of zoidberg's structured metric (which writes the
    traced arc length for non-Slab fields). ``g22 = 1/g_22``;
    ``Bxy = |B|``. ``d2x = d2y = d2z = 0``. Parallel slices
    ``forward_*``/``backward_*`` of
    ``g_11, g_22, g_33, g_13, g11, g22, g33, g13, dy, Bxy`` are evaluated at
    the traced end points. ``By``, ``By_cell_ylow/yhigh``: ``B_y``
    (``Byfunc``, as in structured zoidberg) at the node and at the traced
    half-step positions; BOUT++ uses only their ratios. ``g_22_cell_ylow/yhigh``:
    the ``g_22`` formula at the half-step positions. For cylindrical fields
    the perpendicular operator weights volumes and fluxes by R, so the
    field's major radius must be R: fields with ``Rfunc(R, Z, y) != R``
    at the nodes (e.g. ``CurvedSlab``) are refused.

Parallel divergence ("K2", by default only with centroid unknowns, see build_grid_data)
    K2: the flux-reconstructed conservative parallel divergence used by
    BOUT++'s conduction method ``petscoperatork2``. ``k2_forward_rows``,
    ``k2_forward_columns``, ``k2_forward_weights`` and the same for
    ``k2_backward``: the forward and backward half-divergences as CSR
    matrices, rows in stored cell numbers (``total_cells`` rows), columns in
    stored forward/backward leg numbers. The weights contain ``1/dl`` with
    the lengths ``dl = dy*sqrt(g_22)`` of the grid file (metres); BOUT++
    rescales them to the lengths it uses. ``k2_version`` (format version,
    checked by BOUT++). See :func:`k2_divergence` for the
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
    Dirichlet wall nodes (``grid.evolving``); ``n_ev`` evolving nodes per
    plane (``grid.n_interior``). Cell: stored cell number,
    ``0..total_cells-1``, global over the planes. Leg: leg number,
    ``0..n_legs-1`` for each direction, global over the planes. Face
    point: ``0..n_fp-1`` in a plane (see
    :func:`zoidberg.unstructured_perp._plane_dagp`) and, in the file,
    numbered through the planes in the order of y.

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
    (:func:`zoidberg.unstructured_common._csr`), except in the parallel
    maps ``forward``/``backward``, where they are in stencil order.

Sentinels
    ``-1``: no cell or leg (``cell_number`` of padding, ``*_cell_number``
    and ``*_leg_*_number`` where there is none) and padding in
    ``wall_node``. Wall hits: ``*_hit`` of :func:`trace_maps` is 0 inside,
    -1 for the inner and +1 for the outer wall; the file has
    ``*_xt_prime`` = ``-1`` (inner) or ``nx`` (outer) for them, and the
    node's own x index otherwise.
"""

import itertools
import operator
import warnings
from concurrent.futures import as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import KW_ONLY, dataclass
from dataclasses import field as dc_field
from dataclasses import replace as dc_replace
from typing import ClassVar, NamedTuple

import numpy as np
from scipy.spatial import KDTree

from . import unstructured_common as _common  # (_progress: not bound here)
from .unstructured_common import (
    StencilFallbackWarning,
    _drop_trees,
    _pinv_from_svd,
    is_cylindrical,
    num_coefs,
)
from .unstructured_parallel import k2_divergence, som_weights, trace_maps
from .unstructured_perp import dagp_unstructured

#: Version of the grid-file contract, written as ``unstructured_version``
#: (files without it are version 1)
UNSTRUCTURED_VERSION = 2

# Largest condition number of an accepted least-squares fit
# (UnstructuredPoloidalGrid.lsq_weights). An ill-conditioned stencil (e.g.
# next to a wall, where the nearest nodes span too few layers) first grows
# to k0 + 6 and k0 + 14 nodes, then drops in order
_LSQ_MAX_COND = 1e8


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


def _segment_lengths(c):
    """Segment lengths of the closed polygon through the points ``c[:, 2]``."""
    return np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T)


def _split_largest_triangles(pts, tri, n_add):
    """Add ``n_add`` interior nodes by splitting the largest triangles.

    Each node is placed at the centroid of the current largest triangle,
    which is replaced by three. This is an exact, purely local fallback for
    the re-triangulation that adds the missing nodes of
    :func:`gmsh_planes`' common node count: gmsh can return one Steiner
    point more than the embedded points on some large meshes. Node indices
    below ``len(pts)`` are unchanged, so wall indices stay valid.
    """
    pts = np.asarray(pts, dtype=float)
    tri = np.asarray(tri, dtype=int).copy()
    for _ in range(int(n_add)):
        P = pts[tri]
        area = 0.5 * np.abs(
            (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
            - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
        )
        i = int(np.argmax(area))
        a, b, c = tri[i]
        n = len(pts)
        pts = np.vstack((pts, pts[[a, b, c]].mean(axis=0)[None, :]))
        tri[i] = (a, b, n)
        tri = np.vstack((tri, [[b, c, n], [c, a, n]]))
    return pts, tri


def _curve_length(c):
    """Length of the closed polygon through the points ``c[:, 2]``."""
    return float(np.sum(_segment_lengths(c)))


def _wall_count(curves, h):
    """Number of wall nodes of spacing ``h`` on the longest of ``curves``."""
    return int(np.ceil(max(_curve_length(c) for c in curves) / h))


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


def _is_coord(x):
    """True for a single (R, Z) coordinate pair."""
    arr = np.asarray(x)
    return arr.ndim == 0 or (arr.ndim == 1 and arr.shape[0] == 2)


def _loop_curves(inner):
    """``inner`` as a list of closed (R, Z) curves, or ``None``.

    Accepts ``None`` (no holes), a single curve of shape ``(n, 2)``, or a
    list of curves. All nodes are returned in double precision.
    """
    if inner is None:
        return None
    if isinstance(inner, np.ndarray):
        if inner.ndim == 2:
            return [np.asarray(inner, dtype=float)]
        return [np.asarray(c, dtype=float) for c in inner]
    if _is_coord(inner[0]):
        return [np.asarray(inner, dtype=float)]
    return [np.asarray(c, dtype=float) for c in inner]


def _segment_counts(pts, n):
    """Nodes per segment of the closed polygon ``pts`` (proportional to the
    segment lengths, at least one each), ``n`` in total."""
    seg = _segment_lengths(pts)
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
    algorithm=5,
    size_view=None,
):
    """Triangulate the region bounded by closed curves with gmsh.

    ``loops[0]`` is the outer boundary, further loops are holes; each is a
    closed spline with ``counts[i]`` equally spaced nodes (transfinite), or
    with ``polygon`` a closed polygon of straight segments (corners kept)
    with ``counts[i]`` nodes distributed by segment length. With
    ``embed``, these interior points are fixed mesh nodes and no other
    interior nodes are inserted. With ``wall_size``, the triangle size grows
    linearly from ``wall_size`` at ``loops[0]`` to ``mesh_size`` at the
    distance ``wall_distance`` from it. With ``size_view``, an ``(n, 3)``
    array of ``(R, Z, size)`` points is used as a gmsh ``PostView``
    background size field (e.g. a field graded by flux surface). Returns
    ``(points, triangles, wall_nodes)``, where ``wall_nodes[i]`` are the
    nodes on ``loops[i]``.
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
        if size_view is not None and not embedded:
            view = np.asarray(size_view, dtype=float)
            if view.ndim != 2 or view.shape[1] != 3:
                raise ValueError("size_view must have shape (n, 3): R, Z, size")
            tag = gmsh.view.add("size")
            data = np.column_stack(
                (view[:, 0], view[:, 1], np.zeros(len(view)), view[:, 2])
            )
            gmsh.view.addListData(tag, "SP", len(data), data.ravel().tolist())
            field = gmsh.model.mesh.field.add("PostView")
            gmsh.model.mesh.field.setNumber(field, "ViewTag", tag)
            gmsh.model.mesh.field.setAsBackgroundMesh(field)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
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
        # 5: Delaunay; 3: initial mesh only (boundary and embedded nodes, no
        # refinement)
        gmsh.option.setNumber("Mesh.Algorithm", algorithm)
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
    def from_gmsh(
        cls,
        outer,
        inner=None,
        mesh_size=None,
        n_outer=None,
        n_inner=None,
        n_nodes=None,
        *,
        centroid_dofs=True,
        wall_size=None,
        wall_distance=None,
        polygon=False,
        size_view=None,
    ):
        """Mesh a disc or annulus with gmsh (Delaunay triangulation).

        Parameters
        ----------
        outer, inner : array_like
            Closed wall curves, shape ``(n, 2)`` (R, Z) without repeating the
            first point. Each is meshed as a closed spline through these
            points. ``inner=None`` gives a disc; ``inner`` may be one closed
            curve or a list of them (holes of the domain, e.g. divertor
            plates inside a vessel).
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
        size_view : array_like, optional
            ``(n, 3)`` array of ``(R, Z, size)`` points defining the interior
            triangle size as a gmsh ``PostView`` background field, e.g. a mesh
            graded by flux surface. Mutually exclusive with ``wall_size``.
            Only the first (free) triangulation uses it; the re-meshing for a
            given ``n_nodes`` fixes the nodes, so no size field applies.

        The nodes are ordered inner wall, interior (in Morton order), outer
        wall, and ``walls`` is set accordingly. gmsh is imported only here.
        """
        return cls._from_gmsh(
            outer,
            inner,
            mesh_size,
            n_outer,
            n_inner,
            n_nodes,
            centroid_dofs,
            wall_size,
            wall_distance,
            polygon,
            size_view=size_view,
        )[0]

    @classmethod
    def _from_gmsh(
        cls,
        outer,
        inner,
        mesh_size,
        n_outer,
        n_inner,
        n_nodes,
        centroid_dofs,
        wall_size,
        wall_distance,
        polygon,
        first=None,
        size_view=None,
    ):
        """:meth:`from_gmsh`; returns ``(grid, first)`` with the raw result
        ``(points, triangles, wall_nodes)`` of the first gmsh meshing, which
        ``first`` gives instead of repeating that meshing (it is
        deterministic: :func:`gmsh_planes` meshes a plane first without
        ``n_nodes`` and then again with it)."""
        outer = np.asarray(outer, dtype=float)
        inn = _loop_curves(inner)
        loops = [outer] if inn is None else [outer] + inn
        if mesh_size is None:
            raise ValueError("mesh_size is required")
        if (wall_size is None) != (wall_distance is None):
            raise ValueError("wall_size and wall_distance must be given together")
        if size_view is not None and wall_size is not None:
            raise ValueError("size_view and wall_size are mutually exclusive")
        n_inn = len(loops) - 1
        counts = [n_outer] + [n_inner] * n_inn
        h_outer = mesh_size if wall_size is None else wall_size
        sizes = [h_outer] + [mesh_size] * n_inn
        counts = [
            _wall_count([c], h) if n is None else int(n)
            for c, n, h in zip(loops, counts, sizes)
        ]
        if polygon:
            # Points closer than 5 % of the mesh size to the previous one
            # (repeated points, tiny segments of CAD cuts) would give
            # slivers along the wall
            loops = [_merge_close_points(c, 0.05 * mesh_size) for c in loops]
        if first is None:
            first = _gmsh_mesh(
                loops,
                counts,
                mesh_size,
                wall_size=wall_size,
                wall_distance=wall_distance,
                polygon=polygon,
                size_view=size_view,
            )
        pts, tri, wall_nodes = first
        if n_nodes is not None and len(pts) != n_nodes:
            if len(pts) > n_nodes:
                raise ValueError(
                    f"gmsh produced {len(pts)} nodes, more than n_nodes = {n_nodes}"
                )
            on_wall = np.zeros(len(pts), dtype=bool)
            on_wall[np.concatenate(wall_nodes)] = True
            P = pts[tri]
            area = np.abs(_common._tri_area_signed(P))
            largest = np.argsort(area, kind="stable")[::-1][: n_nodes - len(pts)]
            embed = np.vstack([pts[~on_wall], P[largest].mean(axis=1)])
            pts0, tri0, walls0 = pts, tri, wall_nodes
            pts, tri, wall_nodes = _gmsh_mesh(
                loops, counts, mesh_size, embed=embed, polygon=polygon
            )
            if len(pts) != n_nodes:
                # The Delaunay algorithm still refines triangles with three
                # wall nodes (narrow parts of the domain), so it can insert
                # nodes. The initial mesh (boundary recovery and embedded
                # nodes only) has exactly the given nodes.
                pts, tri, wall_nodes = _gmsh_mesh(
                    loops,
                    counts,
                    mesh_size,
                    embed=embed,
                    polygon=polygon,
                    algorithm=3,
                )
            if len(pts) != n_nodes:
                # gmsh can still add a Steiner point when the embedded points
                # are fixed (seen at ~29k nodes). Splitting the largest
                # triangles of the first-pass mesh is exact, keeps every
                # first-pass node (and the grading), and puts the new nodes
                # in the coarse core.
                pts, tri, wall_nodes = pts0, tri0, walls0
                pts, tri = _split_largest_triangles(
                    pts, tri, n_nodes - len(pts)
                )
        # Order: inner wall, interior, outer wall
        outer_nodes = wall_nodes[0]
        inner_nodes = (
            np.unique(np.concatenate(wall_nodes[1:]))
            if len(wall_nodes) > 1
            else np.zeros(0, int)
        )
        on_wall = np.zeros(len(pts), dtype=bool)
        on_wall[outer_nodes] = True
        on_wall[inner_nodes] = True
        inside = np.flatnonzero(~on_wall)
        if len(inside):
            inside = inside[_morton_order(pts[inside, 0], pts[inside, 1])]
        perm = np.concatenate([inner_nodes, inside, outer_nodes])
        inverse = np.empty_like(perm)
        inverse[perm] = np.arange(len(perm))
        n_in, n_out = len(inner_nodes), len(outer_nodes)
        grid = cls(
            pts[perm, 0],
            pts[perm, 1],
            inverse[tri],
            walls=(np.arange(n_in), np.arange(len(perm) - n_out, len(perm))),
        )
        if centroid_dofs:
            grid.use_centroid_dofs()
        return grid, first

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
        *,
        relax=True,
        r_on_walls=False,
    ):
        """Jittered lattice on ``[R0, R0+Lx] x [Z0, Z0+Lz)``.

        Each lattice quadrilateral is split along a randomly chosen diagonal,
        which gives irregular connectivity. The nodes are sorted in Morton
        order.

        Parameters
        ----------
        nR, nZ : int
            Number of nodes in R and Z
        Lx, Lz : float
            Size of the domain in R and Z
        R0, Z0 : float
            Lower corner. R positions are cell centred,
            ``R0 + (i + 1/2) Lx/nR``, as for BOUT++ with ``symmetricglobalx``;
            Z positions are ``Z0 + k Lz/nZ``, matching BOUT++
            ``z = 2 pi k / nz``
        jitter : float
            Random displacement of the nodes, as a fraction of the lattice
            spacing. With ``jitter <= 0.25`` every quadrilateral stays convex,
            so the triangulation stays valid (larger values are refused)
        jitter_dirs : str
            Directions of the jitter: ``"r"``, ``"z"`` or ``"rz"``. Nodes on
            non-periodic R walls are never moved in R, so the walls stay
            straight
        periodic_R, periodic_Z : bool
            Periodic directions
        seed : int
            Seed of the random numbers
        relax : bool
            Move the nodes to the centroids of their dual cells afterwards
            (:meth:`centroidal_relax`). This is needed for a second-order
            pointwise truncation error of the finite-volume perpendicular
            operator on irregular meshes. The irregular connectivity from the
            random diagonals remains
        r_on_walls : bool
            R positions evenly spaced from ``R0`` to ``R0 + Lx``, so that
            nodes lie on both walls

        Returns
        -------
        UnstructuredPoloidalGrid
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
        return np.sum(np.abs(_common._tri_area_signed(self._unwrapped_triangles())))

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
        self._faces = {"i": I, "j": J, "start": s2, "end": e2}
        return self._faces

    def _invalidate(self):
        self._faces = None
        self._dof = None
        _drop_trees(self)

    def _face_areas(self):
        """The faces, and for each face the signed areas ``a_i``, ``a_j`` of
        the triangles (node, start, end) of its nodes ``i`` and ``j``, with
        its end points relative to node ``i`` (``s``, ``e``) and to node
        ``j`` (``sj``, ``ej``; traversal reversed). Wall segments pass
        through the node itself and have zero area."""
        f = self.faces()
        s, e = f["start"], f["end"]
        a_i = 0.5 * (s[:, 0] * e[:, 1] - s[:, 1] * e[:, 0])
        xj_rel = self.minimum_image(self.points[f["j"]] - self.points[f["i"]])
        sj, ej = s - xj_rel, e - xj_rel
        a_j = -0.5 * (sj[:, 0] * ej[:, 1] - sj[:, 1] * ej[:, 0])
        return f, s, e, a_i, sj, ej, a_j

    def dual_centroid_offsets(self):
        """Offset of each node from the centroid of its dual cell."""
        f, s, e, a_i, sj, ej, a_j = self._face_areas()
        n = self.n_nodes
        mom = np.zeros((n, 2))
        vol = np.zeros(n)
        np.add.at(vol, f["i"], a_i)
        np.add.at(mom, f["i"], a_i[:, None] * (s + e) / 3.0)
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
        area = _common._tri_area_signed(self._unwrapped_triangles())
        if not (np.all(area > 0) or np.all(area < 0)):
            raise ValueError("Triangulation became tangled")

    def dual_volumes(self, cylindrical=False):
        """Area of each node's centroid-dual cell (``cylindrical``: the
        integral of R over it, i.e. the volume per radian of toroidal angle).

        Each face contributes the signed area of the triangle (node, start,
        end). Wall segments pass through the node itself and contribute
        nothing.
        """
        f, s, e, area_i, sj, ej, area_j = self._face_areas()
        vol = np.zeros(self.n_nodes)
        if cylindrical:
            # Exact integral of R over the triangle (node, start, end)
            area_i = area_i * (self.R[f["i"]] + (s[:, 0] + e[:, 0]) / 3.0)
            area_j = area_j * (self.R[f["j"]] + (sj[:, 0] + ej[:, 0]) / 3.0)
        np.add.at(vol, f["i"], area_i)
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
        strict : bool
            ``ValueError`` instead of a fit of lower order (an
            ill-conditioned fit, condition number above
            :data:`_LSQ_MAX_COND`, first grows to ``k0 + 6`` and ``k0 + 14``
            nodes, then drops in order)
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
                eval_offsets=None if eval_offsets is None else eval_offsets[sl],
                order=order,
                extra=extra,
                snap_tol=snap_tol,
                strict=strict,
                weight_power=weight_power,
                nodes=nodes,
            )
            if not gradient:
                part = part._replace(dR=None, dZ=None)
            parts.append(part)
        if len(parts) == 1:
            out = parts[0]
        else:
            arrays = {
                name: [getattr(part, name) for part in parts]
                for name in ("inds", "value", "dR", "dZ", "at_offsets")
            }
            out = Stencil(
                **{
                    name: None if a[0] is None else np.concatenate(a)
                    for name, a in arrays.items()
                },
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
            good = (cond <= _LSQ_MAX_COND) | last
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


# Values of the grid integer ``wall_placement`` (absent in the file: 0) for
# the option ``wall_placement`` of UnstructuredGrid: Dirichlet wall nodes at
# the two x ends, or spread evenly between the evolving nodes along x
WALL_PLACEMENTS = {"ends": 0, "spread": 1}


def _check_wall_placement(wall_placement):
    if wall_placement not in WALL_PLACEMENTS:
        raise ValueError(
            f"Unknown wall_placement {wall_placement!r} (must be 'spread' or 'ends')"
        )


def _wall_anchors(ev_pos, wall_pos):
    """Anchor of each wall node (positions ``wall_pos[m, 2]``): the index into
    ``ev_pos[n, 2]`` of the nearest evolving node; among the evolving
    nodes within ``d_min (1 + 1e-9)`` the lowest index (exact ties are
    common on regular meshes, and which one a KD-tree returns first is
    implementation-dependent). Plain distances in (R, Z): a periodic
    direction is ignored (it only affects locality, not the balance)."""
    tree = KDTree(ev_pos)
    d, _ = tree.query(wall_pos)
    near = tree.query_ball_point(wall_pos, d * (1 + 1e-9))
    return np.array([min(c) for c in near], dtype=int)


@dataclass
class UnstructuredGrid:
    """A stack of poloidal planes along y.

    All nodes, Dirichlet wall nodes included, lie inside the x range
    (``MXG = 1``; see the module docstring).

    Parameters
    ----------
    poloidal : UnstructuredPoloidalGrid or list of UnstructuredPoloidalGrid
        One plane, used for every y, or ``ny`` planes with the same
        ``n_nodes`` (and, with ``dirichlet_walls``, the same wall nodes);
        their triangulations may differ (e.g. from :func:`gmsh_planes`)
    ycoords : array_like, shape (ny,)
        y of the planes, uniformly spaced over the period ``Ly`` (relative
        1e-12: the maps and ``dy`` use exactly ``Ly/ny``), e.g.
        ``np.linspace(0, Ly, ny, endpoint=False)``
    Ly : float
        Period (length) of the domain in y
    yperiodic : bool
        The last plane maps onto the first
    walls_y : bool
        All field lines from the last plane (forward) and from the first
        (backward) hit the outer wall
    multiple_of : int, keyword-only
        Warn if the number of nodes is not a multiple of this (``NXPE`` must
        divide the number of nodes)
    dirichlet_walls : bool, keyword-only
        The wall nodes of the planes are Dirichlet nodes (not evolved)
    wall_placement : str, keyword-only
        ``"spread"`` (default) spreads the Dirichlet wall nodes evenly over
        the x range (see :meth:`_layout`), so that every x-processor gets
        the same share of them; ``"ends"`` puts the inner-wall nodes at the
        low and the outer-wall nodes at the high end of the x range, with
        the evolving nodes contiguous in between. Only the x positions
        differ (a restart file of one placement does not fit a grid of the
        other)

    Attributes
    ----------
    MXG, MYG : int
        Guard cells in x and y, always 1; written to the file
    n_nodes : int
        Nodes per plane
    node_x : ndarray of int, shape (n_nodes,)
        x index of every node
    evolving : ndarray of bool, shape (n_nodes,)
        False for the Dirichlet wall nodes; ``n_interior`` is the number of
        evolving nodes
    wall_kind : ndarray of int, shape (n_nodes,)
        0 evolving node, 1 inner wall, 2 outer wall
    walls_spread : bool
        The wall nodes were spread along x
    """

    poloidal: object
    ycoords: np.ndarray
    Ly: float
    yperiodic: bool = True
    walls_y: bool = False
    _: KW_ONLY
    multiple_of: int = 4
    dirichlet_walls: bool = True
    wall_placement: str = "spread"
    _planes: list = dc_field(default_factory=list, init=False, repr=False)
    MXG: ClassVar[int] = 1
    MYG: ClassVar[int] = 1

    def __post_init__(self):
        _check_wall_placement(self.wall_placement)
        self.ycoords = np.asarray(self.ycoords, dtype=float)
        ny = len(self.ycoords)
        if ny > 1:
            # The maps trace one plane spacing (dy) to the next plane
            spacing = np.diff(np.append(self.ycoords, self.ycoords[0] + self.Ly))
            if not np.allclose(spacing, spacing[0], rtol=1e-12, atol=0.0):
                raise ValueError(
                    "The planes must be uniformly spaced in y (relative "
                    "tolerance 1e-12; the maps trace exactly Ly/ny)"
                )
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

    @property
    def ny(self):
        return len(self.ycoords)

    @property
    def interior(self):
        """Deprecated name of ``evolving``."""
        warnings.warn(
            "UnstructuredGrid.interior is deprecated, use UnstructuredGrid.evolving",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.evolving

    def _layout(self):
        """x index of every node (``node_x``), which nodes evolve (the mask
        ``evolving``; ``n_interior`` is their number), and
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
            self.evolving = np.ones(n, dtype=bool)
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
            self.evolving = np.ones(n, dtype=bool)
            self.evolving[inner] = False
            self.evolving[outer] = False
            n_ev = int(self.evolving.sum())
            self.node_x = np.empty(n, dtype=int)
            if self.wall_placement == "spread" and 0 < n_ev < n:
                ev_nodes = np.flatnonzero(self.evolving)
                wall_nodes = np.flatnonzero(~self.evolving)
                planes = {id(p): p for p in self._planes}  # each plane once
                # Positions used for the anchors (checked by build_grid_data)
                self._anchor_dofs = {k: p.dof.copy() for k, p in planes.items()}
                anchors = {
                    k: _wall_anchors(p.dof[ev_nodes], p.dof[wall_nodes])
                    for k, p in planes.items()
                }
                anchor = np.sort([anchors[id(p)] for p in self._planes], axis=0)[
                    (len(self._planes) - 1) // 2
                ]
                wall_nodes = wall_nodes[
                    np.lexsort((wall_nodes, self.wall_kind[wall_nodes], anchor))
                ]
                n_w = len(wall_nodes)
                slot = (2 * np.arange(n_w) + 1) * n // (2 * n_w)
                free = np.ones(n, dtype=bool)
                free[slot] = False
                self.node_x[wall_nodes] = self.MXG + slot
                self.node_x[ev_nodes] = self.MXG + np.flatnonzero(free)
                self.walls_spread = True
            else:
                self.node_x[inner] = self.MXG + np.arange(len(inner))
                start = self.MXG + len(inner)
                self.node_x[self.evolving] = start + np.arange(n_ev)
                self.node_x[outer] = start + n_ev + np.arange(len(outer))
        self.n_interior = int(self.evolving.sum())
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
        """Plane spacing ``Ly/ny``, the same for every plane (the planes are
        uniform, see the class)"""
        return np.full(self.ny, self.Ly / self.ny)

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
# Metric


def _check_major_radius(grid, field):
    """Refuse cylindrical fields whose major radius ``Rfunc`` is not R at
    the unknowns (relative 1e-12)"""
    if not is_cylindrical(field):
        return
    for j in range(grid.ny):
        R, Z = grid.plane(j).dof[:, 0], grid.plane(j).dof[:, 1]
        Rf = np.asarray(field.Rfunc(R, Z, grid.ycoords[j]), dtype=float)
        if not np.allclose(Rf, R, rtol=1e-12, atol=0.0):
            raise ValueError(
                f"{type(field).__name__}: Rfunc(R, Z, y) differs from R on plane "
                f"{j} (largest |Rfunc/R - 1| = {np.max(np.abs(Rf / R - 1)):.3g}). "
                "Unstructured grids need cylindrical fields with the major "
                "radius Rfunc = R at the nodes (the perpendicular operator and "
                "dagp_us_volume weight by R); fields such as CurvedSlab are "
                "not supported"
            )


def slab_metric(grid, field, maps):
    """Metric; see the module docstring.

    ``B_y = Byfunc`` (physical). Cartesian fields (Slab type):
    ``g_22 = (|B|/B_y)^2``. Cylindrical fields (``Rfunc`` gives the major
    radius, which must be R, y is the toroidal angle):
    ``g_22 = (R |B|/B_y)^2``, the local form of
    :func:`zoidberg.zoidberg.get_metric`. ``By``, ``By_cell_*`` = ``B_y``.

    Parameters
    ----------
    grid : UnstructuredGrid
    field : MagneticField
    maps : dict
        The result of :func:`trace_maps`

    Returns
    -------
    dict
        The metric variables of the grid file, each of shape ``(nx, ny, 1)``
    """
    _check_major_radius(grid, field)
    ny, n = grid.ny, grid.n_nodes
    shape = grid.shape
    dy = grid.dy()

    cylindrical = is_cylindrical(field)

    def bfield(R, Z, y):
        """|B|, B_y and b = B_y divided by the major radius if cylindrical
        (B_y otherwise), so that (|B|/b)^2 is g_22."""
        B_y = field.Byfunc(R, Z, y)
        b = B_y / field.Rfunc(R, Z, y) if cylindrical else B_y
        return field.Bmag(R, Z, y), B_y, b

    def bfield_planes(R, Z, y):
        """:func:`bfield` on every plane ``j`` at ``R[j], Z[j], y[j]``"""
        Bm, B_y, b = np.zeros((ny, n)), np.zeros((ny, n)), np.zeros((ny, n))
        for j in range(ny):
            Bm[j], B_y[j], b[j] = bfield(R[j], Z[j], y[j])
        return Bm, B_y, b

    R_dof = [grid.plane(j).dof[:, 0] for j in range(ny)]
    Z_dof = [grid.plane(j).dof[:, 1] for j in range(ny)]
    Bmag, B_y, b = bfield_planes(R_dof, Z_dof, grid.ycoords)

    ones = np.ones(shape)
    zeros = np.zeros(shape)
    g_22 = grid.to3d((Bmag / b) ** 2)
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
    metric["By"] = grid.to3d(B_y)

    # Staggered (half-step) quantities, as written by zoidberg.make_maps
    for name, post, sign in (
        ("forward", "_cell_yhigh", +1),
        ("backward", "_cell_ylow", -1),
    ):
        Bh, B_yh, bh = bfield_planes(
            maps[f"{name}_half_R"],
            maps[f"{name}_half_Z"],
            grid.ycoords + 0.5 * sign * dy,
        )
        # g_22 as at the nodes; By_cell_* is B_y itself
        metric[f"g_22{post}"] = grid.to3d((Bh / bh) ** 2)
        metric[f"By{post}"] = grid.to3d(B_yh)

    for name, sign in (("forward", +1), ("backward", -1)):
        Bm, _, bp = bfield_planes(
            maps[f"{name}_R"], maps[f"{name}_Z"], grid.ycoords + sign * dy
        )
        pg_22 = grid.to3d((Bm / bp) ** 2)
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
# Top level


def _warn_wall_options(grid, map_walls, near_wall_hits, perp_walls, stacklevel):
    """Warn about wall options without effect or with the discouraged
    combination ``map_walls=False`` without ``near_wall_hits=True``.
    ``map_walls`` and ``perp_walls`` act on the Dirichlet wall nodes
    (``grid.evolving``), ``near_wall_hits`` on planes with marked walls
    (see :func:`trace_maps`), whatever ``dirichlet_walls``.
    ``stacklevel`` counts from the caller of this function."""
    no_dirichlet = bool(np.all(grid.evolving))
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
    k2_max_cond=1e6,
    k2_refine="auto",
    k2_tube_volume="auto",
    field_tracer=None,
    trace_processes=None,
    _stacklevel=2,
    *,
    progress=True,
    upwinding=False,
    flows=False,
):
    """Compute every variable of the grid-file contract.

    Which wall options to use: walls that field lines cross between planes
    (divertor plates, limiters): ``map_walls=False`` with
    ``near_wall_hits=True`` (as for a divertor tokamak mesh); walls that
    are flux surfaces: keep the defaults (``map_walls=True``,
    ``near_wall_hits=False``), since ``near_wall_hits`` would create
    artificial wall hits (parallel boundaries) and costs about 3x. With
    ``map_walls=True`` K2 deposits only about half of the side-wall
    parallel flux into the wall nodes.

    The stability check of the perpendicular operator (see
    :func:`zoidberg.unstructured_perp._plane_dagp`) takes the largest real
    part from the dense eigenvalues for planes with up to 4096 evolving
    nodes (exact) and from ARPACK above.

    Parameters
    ----------
    grid : UnstructuredGrid
    field : MagneticField
        The magnetic field (also needed, with a ``field_tracer``, for the
        metric)
    map_order : int
        Polynomial order of the parallel-map interpolation. Cubic exactness
        (order 3) is the minimum for second-order parallel second
        derivatives; on irregular meshes its O(h^4) error is still
        pre-asymptotic at typical resolutions, so order 4 is the default
    dagp_order : int
        Order of the face gradient/value fits of the perpendicular operator
        (order 4 with the larger stencils of
        :func:`zoidberg.unstructured_perp._plane_dagp` gives robust second
        order and no growing modes on the test grids)
    strict : bool
        ``ValueError`` instead of a least-squares stencil of lower order
    rtol : float
        Relative tolerance of the field-line integration
    domain_tol : float
        See :func:`trace_maps`
    map_extra, map_weight_power : int, float
        Stencil size (``num_coefs(map_order) + map_extra`` nodes) and
        distance weighting of the parallel-map fits (see
        :meth:`UnstructuredPoloidalGrid.lsq_weights`)
    map_walls : bool
        False keeps the Dirichlet wall nodes out of the parallel-map
        stencils (see :func:`som_weights`) and out of the K2 deposits (see
        :func:`k2_divergence`). Without ``near_wall_hits`` the stencils of
        end points next to a wall extrapolate one-sidedly, so use
        ``map_walls=False`` only together with ``near_wall_hits=True``
    near_wall_hits : bool
        See :func:`trace_maps`
    perp_walls : bool
        False drops the faces between wall nodes and evolving nodes from
        the perpendicular operator, so that no perpendicular flux leaves
        the evolving cells; the wall values still enter the fluxes between
        evolving cells next to a wall, through the stencils of the
        remaining faces (see :func:`dagp_unstructured`)
    dagp_extra : int
        Number of extra nodes of the face-gradient fits (16 by default,
        needed on coarse anisotropic meshes; 4 is enough on near-isotropic
        gmsh meshes)
    value_order : int or None
        Order of the separate fit for the face values of the coefficient a
        (2 by default: second order with about a third of the nonzeros of
        the gradient fit; ``None`` reuses the gradient fit)
    processes : int
        Number of worker processes for the field-line tracing of the maps
        (see :func:`trace_maps`) and the perpendicular operator of the
        planes (see :func:`dagp_unstructured`; each worker holds one plane,
        about 0.3 GB for a 7000-node gmsh plane). ``processes > 1``: Linux
        (fork) only
    k2 : bool or "auto"
        True also computes the flux-reconstructed conservative parallel
        half-divergences ``k2_*`` (see :func:`k2_divergence`); False skips
        them (faster, for tests that do not need them). The default
        ``"auto"`` computes them only if every plane has its unknowns at
        the dual-cell centroids
        (:meth:`UnstructuredPoloidalGrid.use_centroid_dofs`): next to walls
        K2 is second order only with centroid unknowns, and Hermes-3 uses
        K2 by default when the grid file has the matrices
    k2_order, k2_refine, k2_tube_volume
        ``order`` (2 = quadratic, 1 = linear), ``refine`` and
        ``tube_volume`` of :func:`k2_divergence`
    k2_max_cond : float
        Largest condition number of a K2 reconstruction stencil (see
        :func:`k2_divergence`); stencils above it grow, then drop to the
        next lower order
    field_tracer : object, optional
        The field-line tracer of the maps and of K2 (``None``, the default:
        ``fieldtracer.FieldTracer(field)``; e.g. an exact analytic tracer
        for tests); the interface is described in :func:`trace_maps`
    trace_processes : int, optional
        Number of worker processes of the field-line tracing alone (the
        maps and K2; ``None``, the default: ``processes``). The tracing
        needs little memory per worker and, with the default tracer, uses
        any number of workers (see :func:`trace_maps`), so
        ``trace_processes`` can be the number of cores while ``processes``
        (planes of the perpendicular operator and K2 plane pairs in memory
        at a time) stays small. The grid data do not depend on either
        number. ``trace_processes > 1``: Linux (fork) only
    progress : bool
        Show progress bars (``tqdm``, if installed) on stderr for the
        tracing of the maps, the perpendicular operator and K2; they do not
        change the results (``progress=False``: no bars)
    upwinding : bool
        Also write ``dagp_us_left``/``dagp_us_right``, the upwind
        reconstructions of the perpendicular operator (about half of its
        data), which BOUT++ needs only for calls of
        ``Div_a_Grad_perp_FCI_unstructured`` with upwinding (Hermes-3 does
        not use them). Default False: not computed, not written
    flows : bool
        Also write ``dagp_us_flowR``/``dagp_us_flowZ``, which BOUT++ needs
        only for calls of ``Div_a_Grad_perp_FCI_unstructured`` that return
        the flows (Hermes-3 does not use them). Default False: not
        computed, not written

    Returns
    -------
    data : dict
        The grid variables
    stats : dict
        ``n_nodes``, ``ny``, the statistics ``som``, ``dagp`` and ``k2`` of
        :func:`som_weights`, :func:`dagp_unstructured` and
        :func:`k2_divergence` (``None`` without K2), and the numbers of
        wall hits ``forward_hits`` and ``backward_hits``. The stability of
        the perpendicular operator is in ``dagp``: ``checked``,
        ``not_verified`` and ``unstable`` count planes (``unstable_planes``
        lists the unstable ones), ``max_re`` is ``None`` if no plane was
        checked; planes that are not verified or still unstable are also
        warned about once
    """
    _common._require_fork(processes=processes, trace_processes=trace_processes)
    grid._check_placement()
    _check_major_radius(grid, field)
    _warn_wall_options(grid, map_walls, near_wall_hits, perp_walls, _stacklevel + 1)
    maps = trace_maps(
        grid,
        field,
        rtol=rtol,
        domain_tol=domain_tol,
        near_wall_hits=near_wall_hits,
        processes=processes if trace_processes is None else trace_processes,
        field_tracer=field_tracer,
        progress=progress,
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
        progress=progress,
        upwinding=upwinding,
        flows=flows,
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
        xt[:, ~grid.evolving] = node_index[:, ~grid.evolving]
        data[f"{name}_xt_prime"] = grid.to3d(xt)
        data[f"{name}_zt_prime"] = np.zeros(grid.shape)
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
            max_cond=k2_max_cond,
            refine=k2_refine,
            tube_volume=k2_tube_volume,
            rtol=rtol,
            processes=processes,
            map_walls=map_walls,
            field_tracer=field_tracer,
            trace_processes=trace_processes,
            progress=progress,
        )
        data.update(k2_data)
    data["unstructured"] = 1
    data["unstructured_version"] = UNSTRUCTURED_VERSION
    # The layout's version key (BOUT++ refuses unstructured grids without it)
    data["wall_layout"] = 1
    # Where the wall nodes are along x (0 ends, 1 spread; absent = 0)
    data["wall_placement"] = int(grid.walls_spread)
    wall_node = np.full(grid.shape, -1, dtype=int)
    wall_node[grid.node_x, :, 0] = grid.wall_kind[:, None]
    data["wall_node"] = wall_node
    data["MXG"] = grid.MXG
    data["MYG"] = grid.MYG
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


def _triangulation(grid):
    """The per-plane triangulation in the file layout (see the module
    docstring): ``triangle_rows``, ``triangle_x``, ``node_R`` and
    ``node_Z``."""
    planes = [grid.plane(j) for j in range(grid.ny)]
    counts = np.array([p.triangles.size for p in planes], dtype=np.int64)
    rows = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    if rows[-1]:
        x = np.concatenate([grid.node_x[p.triangles.ravel()] for p in planes])
        x = x.astype(np.int32)
    else:
        x = np.zeros(0, dtype=np.int32)
    return {
        "triangle_rows": rows,
        "triangle_x": x,
        "node_R": grid.to3d(np.array([p.R for p in planes])),
        "node_Z": grid.to3d(np.array([p.Z for p in planes])),
    }


def write_unstructured(filename, grid, data):
    """Write the grid variables to a BOUT++ grid file.

    The triangulation of every plane is written as well (``triangle_rows``,
    ``triangle_x``, ``node_R`` and ``node_Z``, see the module docstring).

    Parameters
    ----------
    filename : str
    grid : UnstructuredGrid
    data : dict
        The variables, from :func:`build_grid_data`
    """
    from .zoidberg import MapWriter

    tri = _triangulation(grid)
    with MapWriter(filename, quiet=True) as mw:
        mw.nxyz = grid.shape
        mw.write_dict(data)
        # Ragged per-plane lists: offsets, then the concatenated vertices
        for name in ("triangle_rows", "triangle_x"):
            mw.f.write(name, tri[name], dims=(name,))
        mw.write_dict({k: tri[k] for k in ("node_R", "node_Z")})
        mw._final()


def _uniform_grid(poloidal, ny, Ly, **kwargs):
    """:class:`UnstructuredGrid` of ``ny`` planes uniformly spaced in y from 0
    (``kwargs``: its options)"""
    ycoords = np.linspace(0.0, Ly, ny, endpoint=False)
    return UnstructuredGrid(poloidal, ycoords, Ly, **kwargs)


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
    wall_placement="spread",
    *,
    progress=True,
    **grid_options,
):
    """Convenience wrapper: build the 3D grid, compute and write all data.

    Parameters
    ----------
    filename : str or None
        Grid file to write (``None``: no file)
    poloidal : UnstructuredPoloidalGrid or list of UnstructuredPoloidalGrid
        One plane for every y or a list of ``ny`` planes (e.g. from
        :func:`gmsh_planes`)
    field : MagneticField
    ny : int
        Number of planes, uniformly spaced in y from 0
    Ly : float
        Length of the domain in y
    yperiodic, walls_y, multiple_of, dirichlet_walls, wall_placement
        See :class:`UnstructuredGrid`
    map_order, dagp_order, strict, domain_tol, progress
        See :func:`build_grid_data`
    **grid_options
        Further options of :func:`build_grid_data` (``map_extra``,
        ``dagp_extra``, ``value_order``, ``field_tracer``, ``upwinding``,
        ``flows``, ...);
        ``field_tracer`` replaces zoidberg's field-line tracer (see
        :func:`trace_maps`), e.g. ``field_tracer=MyExactTracer()``

    Returns
    -------
    grid : UnstructuredGrid
    data : dict
        The grid variables
    stats : dict
        Statistics of :func:`build_grid_data`
    """
    grid = _uniform_grid(
        poloidal,
        ny,
        Ly,
        yperiodic=yperiodic,
        walls_y=walls_y,
        multiple_of=multiple_of,
        dirichlet_walls=dirichlet_walls,
        wall_placement=wall_placement,
    )
    data, stats = build_grid_data(
        grid,
        field,
        map_order=map_order,
        dagp_order=dagp_order,
        strict=strict,
        domain_tol=domain_tol,
        progress=progress,
        _stacklevel=3,
        **grid_options,
    )
    if filename is not None:
        write_unstructured(filename, grid, data)
    return grid, data, stats


def _mesh_plane(outer, inner, n_nodes, first, size_view, kw):
    """One plane of :func:`gmsh_planes` (also the task of a worker): the
    plane and the raw result of its first gmsh meshing (``first``, if the
    plane was meshed before)"""
    return UnstructuredPoloidalGrid._from_gmsh(
        outer,
        inner,
        kw["mesh_size"],
        kw["n_outer"],
        kw["n_inner"],
        n_nodes,
        False,
        kw["wall_size"],
        kw["wall_distance"],
        kw["polygon"],
        first,
        size_view,
    )


def _mesh_planes(jobs, kw, processes, progress, desc):
    """``{j: _mesh_plane(*jobs[j], kw)}`` for the dict ``jobs`` of
    ``(outer, inner, n_nodes, first, size_view)``, in ``processes`` forked
    worker processes (one plane per task). The parent counts the finished
    planes in the progress bar. An error of one plane names it; if a worker
    dies, the error names the planes that were not finished (which one died
    is not known)."""
    planes = {}
    j = None
    with _common._progress(len(jobs), desc, progress) as bar:
        try:
            if processes > 1 and len(jobs) > 1:
                with _common._fork_pool(min(processes, len(jobs))) as ex:
                    futures = {
                        ex.submit(_mesh_plane, *job, kw): j for j, job in jobs.items()
                    }
                    try:
                        for f in as_completed(futures):
                            j = futures[f]
                            planes[j] = f.result()
                            bar.update()
                    except BaseException:
                        for f in futures:
                            f.cancel()
                        raise
            else:
                for j, job in jobs.items():
                    planes[j] = _mesh_plane(*job, kw)
                    bar.update()
        except BrokenProcessPool as e:
            unfinished = sorted(set(jobs) - set(planes))
            raise BrokenProcessPool(
                f"gmsh_planes ({desc}): a worker process died (killed or "
                f"crashed) while planes {unfinished} were unfinished"
            ) from e
        except Exception as e:
            e.add_note(f"gmsh_planes ({desc}): plane {j} failed")
            raise
    return planes


def gmsh_planes(
    outers,
    inners=None,
    mesh_size=None,
    *,
    multiple_of=4,
    centroid_dofs=True,
    dirichlet_walls=True,
    wall_size=None,
    wall_distance=None,
    polygon=False,
    size_view=None,
    processes=1,
    progress=True,
):
    """Mesh every poloidal cross-section independently with gmsh.

    The grid format stores nodes along x, so all planes need the same number
    of nodes and of wall nodes. The wall-node counts are fixed from the
    longest curve of all planes; the planes are meshed, and those with fewer
    nodes than the largest are re-meshed with the missing nodes added in
    their largest triangles, or (with ``size_view``) by scaling the whole
    size field with a per-plane factor solved by bisection and adding the
    last few nodes in the largest triangles.

    Parameters
    ----------
    outers : list of array_like
        ``outers[j]``: the closed outer wall curve of plane ``j``, shape
        ``(n, 2)`` (see :meth:`UnstructuredPoloidalGrid.from_gmsh`)
    inners : list of array_like, optional
        The inner wall curves (``None``: discs), one curve or a list of
        them per plane (multiple holes, see
        :meth:`UnstructuredPoloidalGrid.from_gmsh`)
    mesh_size : float
        Target triangle edge length
    multiple_of : int
        The number of nodes is rounded up to a multiple of this: all nodes,
        wall nodes included, lie in the x range, and ``NXPE`` must divide
        their number
    dirichlet_walls : bool
        Does not change the meshing: it is recorded on the planes, and
        ``UnstructuredGrid`` warns if it is built with another
        ``dirichlet_walls`` (the wall nodes would turn into evolving nodes,
        or the reverse)
    centroid_dofs, wall_size, wall_distance, polygon
        See :meth:`UnstructuredPoloidalGrid.from_gmsh`
    size_view : callable, optional
        ``size_view(j)`` returns the ``(n, 3)`` ``(R, Z, size)`` background
        size field of plane ``j`` (see
        :meth:`UnstructuredPoloidalGrid.from_gmsh`). The grading is kept
        when the node counts are equalised: the planes are re-meshed with
        the same field scaled by a per-plane factor solved by bisection,
        and only the last few nodes are added in their largest triangles.
        The re-meshing of the graded planes runs in the parent process
    processes : int
        Number of worker processes (forked, like those of the field-line
        tracing), one plane per task, in
        the first meshing and in the re-meshing. The planes are identical
        for any number of processes. ``1``: no process is created.
        ``processes > 1``: Linux (fork) only
    progress : bool
        Show progress bars (``tqdm``, if installed) on stderr for the first
        meshing and the re-meshing of the planes (no effect on the result)

    Returns
    -------
    list of UnstructuredPoloidalGrid
        One plane per curve, all with the same number of nodes and of wall
        nodes
    """
    ny = len(outers)
    processes = operator.index(processes)
    if processes < 1:
        raise ValueError(f"processes must be at least 1, not {processes}")
    _common._require_fork(processes=processes)
    if inners is None:
        inners = [None] * ny
    if size_view is not None and not callable(size_view):
        raise TypeError("size_view must be a callable size_view(j)")
    clouds = None
    if size_view is not None:
        clouds = [np.asarray(size_view(j), dtype=float) for j in range(ny)]
    outer_size = mesh_size if wall_size is None else wall_size
    n_outer = _wall_count(outers, outer_size)
    inner_curves = [_loop_curves(i) for i in inners]
    inner_flat = [
        curve for curves in inner_curves if curves is not None for curve in curves
    ]
    n_inner = _wall_count(inner_flat, mesh_size) if inner_flat else None
    if polygon:
        # Every closed polygon needs at least as many wall nodes as vertices
        # (e.g. boundaries sampled as densely as the mesh, or merged
        # vessel/flux-surface contours from a boolean operation)
        n_outer = max(n_outer, max(len(c) for c in outers))
        if n_inner is not None:
            n_inner = max(n_inner, max(len(curve) for curve in inner_flat))
    kw = {"mesh_size": mesh_size, "n_outer": n_outer, "n_inner": n_inner}
    kw.update(wall_size=wall_size, wall_distance=wall_distance, polygon=polygon)
    jobs = {
        j: (o, i, None, None, None if clouds is None else clouds[j])
        for j, (o, i) in enumerate(zip(outers, inners))
    }
    meshed = _mesh_planes(jobs, kw, processes, progress, "meshing planes")
    planes = {j: plane for j, (plane, _) in meshed.items()}
    target = max(p.n_nodes for p in planes.values())
    target += -target % multiple_of
    if clouds is None:
        # The re-meshing starts from the first meshing of the plane
        jobs = {
            j: (outers[j], inners[j], target, meshed[j][1], None)
            for j in jobs
            if planes[j].n_nodes != target
        }
        del meshed
        planes.update(
            {
                j: plane
                for j, (plane, _) in _mesh_planes(
                    jobs, kw, processes, progress, "re-meshing planes"
                ).items()
            }
        )
    else:
        # A re-mesh to a fixed node count must use the same size field, and
        # padding must stay a handful of nodes: otherwise the extra points
        # land in the largest (coarsest) triangles and destroy the grading.
        # Solve a per-plane scale factor alpha for the count first, reusing
        # the first meshing of each plane (the planes are independent, so
        # the solve runs in the parent and is not parallelised).
        for j in range(ny):
            if planes[j].n_nodes >= target:
                continue
            sv = clouds[j]

            def mesh(alpha=1.0, n_nodes=None, first=None):
                scaled = sv if alpha == 1.0 else sv * np.array([1.0, 1.0, alpha])
                return _mesh_plane(
                    outers[j], inners[j], n_nodes, first, scaled, kw
                )

            best, best_alpha, best_raw = planes[j], 1.0, meshed[j][1]
            lo, hi = None, 1.0
            a = 1.0
            while a > 0.35:
                a *= 0.85
                q, raw = mesh(a)
                if q.n_nodes >= target:
                    lo = a
                    if q.n_nodes == target:
                        best, best_alpha, best_raw = q, a, raw
                    break
                hi = a
                if q.n_nodes > best.n_nodes:
                    best, best_alpha, best_raw = q, a, raw
            if lo is not None and best.n_nodes != target:
                for _ in range(9):
                    mid = 0.5 * (lo + hi)
                    q, raw = mesh(mid)
                    if q.n_nodes == target:
                        best, best_alpha, best_raw = q, mid, raw
                        break
                    if q.n_nodes > target:
                        lo = mid
                    else:
                        hi = mid
                        if q.n_nodes > best.n_nodes:
                            best, best_alpha, best_raw = q, mid, raw
            if best.n_nodes < target:
                # Pad the last few nodes with the same size field
                best, _ = mesh(best_alpha, n_nodes=target, first=best_raw)
            planes[j] = best
        del meshed
    planes = [planes[j] for j in range(ny)]
    for p in planes:
        p._planes_dirichlet_walls = bool(dirichlet_walls)
        if centroid_dofs:
            p.use_centroid_dofs()
    return planes


def add_k2_to_file(
    filename,
    grid,
    field,
    rtol=1e-10,
    domain_tol=1e-9,
    near_wall_hits=False,
    field_tracer=None,
    *,
    progress=True,
    **k2_options,
):
    """Add (or overwrite) the ``k2_*`` variables of an existing unstructured
    grid file, without regenerating its other variables.

    The numbering, the leg stencils, ``dy``, ``g_22`` and ``dagp_us_volume``
    are read from the file, so the matrices match its other variables. The
    file gets a new ``grid_id`` (and ``id``); the previous ones are kept as
    ``old_grid_id`` (``old_id``), as when MapWriter updates a file.

    Parameters
    ----------
    filename : str
        The grid file. It must have ``wall_layout = 1`` and
        ``unstructured_version`` = :data:`UNSTRUCTURED_VERSION` (other files
        must be regenerated)
    grid : UnstructuredGrid
        The grid that the file was made with (e.g. from :func:`family_grid`):
        the file stores the triangulation (``triangle_*``) but neither the
        poloidal grid objects nor the field. It is
        rebuilt with the file's ``wall_placement`` (absent: walls at the x
        ends), so the placement of ``grid`` does not matter. It is checked
        against the file: the unknowns' positions, the traced end points
        and the leg classification must agree to 1e-10 (relative to the
        node spacing)
    field : MagneticField
        The field that the file was made with
    rtol, domain_tol, near_wall_hits, field_tracer, progress
        As for :func:`build_grid_data`
    **k2_options
        Further options of :func:`k2_divergence` (pass the same
        ``map_walls`` as for the file)

    Returns
    -------
    dict
        The statistics of :func:`k2_divergence`
    """
    import os
    import shutil
    import tempfile
    import uuid

    import netCDF4

    _common._require_fork(
        processes=k2_options.get("processes"),
        trace_processes=k2_options.get("trace_processes"),
    )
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
        file_layout = None
        if "wall_layout" in f.variables:
            file_layout = int(np.asarray(f["wall_layout"][...]))
        file_placement = 0  # absent: walls at the x ends
        if "wall_placement" in f.variables:
            file_placement = int(np.asarray(f["wall_placement"][...]))
        file_version = 1  # absent: version 1
        if "unstructured_version" in f.variables:
            file_version = int(np.asarray(f["unstructured_version"][...]))
    if file_version != UNSTRUCTURED_VERSION:
        # The K2 matrices use the file's dy and g_22, whose definitions
        # depend on the version: no files of mixed versions
        raise ValueError(
            f"{filename}: unstructured_version = {file_version}, but this zoidberg "
            f"writes version {UNSTRUCTURED_VERSION}; regenerate the grid with this "
            "zoidberg"
        )
    if file_layout != 1:
        found = (
            "wall_layout is missing"
            if file_layout is None
            else f"found wall_layout = {file_layout}"
        )
        raise ValueError(
            f"{filename}: unstructured grid files must have wall_layout = 1 "
            f"({found}); regenerate the file"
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
        progress=progress,
    )
    evolving = grid.evolving
    for d in ("forward", "backward"):
        for c in ("R", "Z"):
            diff = grid.to3d(maps[f"{d}_{c}"]) - data[f"{d}_{c}"]
            if np.max(np.abs(diff[grid.node_x[evolving]])) > 1e-10 * h:
                raise ValueError(f"{d}_{c}: traced end points differ from the file")
        legs = grid.per_plane(data[f"{d}_leg_interior_number"])[:, evolving]
        if not np.array_equal(legs >= 0, maps[f"{d}_hit"][:, evolving] == 0):
            raise ValueError(f"{d}: leg classification differs from the file")
    k2_data, stats = k2_divergence(
        grid,
        field,
        maps,
        data,
        rtol=rtol,
        field_tracer=field_tracer,
        progress=progress,
        **k2_options,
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


# The test-grid families live in their own module; they are imported here
# (after everything they use is defined) so that they stay available as
# zoidberg.unstructured.make_test_grid etc.
from .unstructured_test_grids import (
    BOUT_MMS,
    BOUT_MMS_CYL,
    BOUT_MMS_CYL_SHEARED,
    BOUT_MMS_ISO,
    ShearedCylinderField,
    family_grid,
    family_spec,
    make_test_grid,
)

__all__ = [
    "BOUT_MMS",
    "BOUT_MMS_CYL",
    "BOUT_MMS_CYL_SHEARED",
    "BOUT_MMS_ISO",
    "UNSTRUCTURED_VERSION",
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
