"""Parallel operators of unstructured FCI grids.

:func:`trace_maps` traces the field lines from every node to the next and
the previous plane (the parallel maps), :func:`som_weights` gives the
parallel weights of the support operator method and :func:`k2_divergence`
the flux-reconstructed conservative parallel half-divergences (K2: only a
label, the name of the BOUT++ conduction method ``petscoperatork2`` that
uses these matrices). The public names are also available from
:mod:`zoidberg.unstructured`.

``build_grid_data`` and ``add_k2_to_file`` call these functions through the
names bound in :mod:`zoidberg.unstructured`, so a test that patches one of
them must patch the module that makes the call (for a grid build,
:mod:`zoidberg.unstructured`, not this module).
"""

import copy
import itertools
import time
import warnings
from typing import NamedTuple

import numpy as np
from scipy.spatial import KDTree

from . import fieldtracer
from .unstructured_common import (
    _csr,
    _csr_vars,
    _drop_trees,
    _fork_pool,
    _pinv_from_svd,
    _progress,
    _require_fork,
    is_cylindrical,
    num_coefs,
)

# ----------------------------------------------------------------------
# Field-line maps


_TRACE = None  # (tracer, rtol) inherited by the trace workers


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


def _concatenated_results(futures, axis=0, bar=None):
    """The results of each list of futures of ``futures``, concatenated
    along ``axis``. ``futures`` is emptied on the way, so that the results
    of the tasks do not stay alive beside the concatenated copies.
    ``bar``: a progress bar that counts the finished tasks (in the order of
    the futures)."""
    out = []
    while futures:
        chunks = []
        for f in futures.pop(0):
            chunks.append(f.result())
            if bar is not None:
                bar.update()
        out.append(np.concatenate(chunks, axis=axis))
    return out


def _trace_task(points, ys, trace=None):
    """Positions in the planes at ``ys[1:]`` of the points ``(n, 2)`` of the
    plane at ``ys[0]``, shape ``(len(ys) - 1, n, 2)`` (``trace`` =
    (tracer, rtol), by default the inherited ``_TRACE``)"""
    tracer, rtol = _TRACE if trace is None else trace
    return np.array(
        tracer.follow_field_lines(points[:, 0], points[:, 1], ys, rtol=rtol)
    )[1:]


def _trace_in_pool(tasks, spans, trace, processes, bar=None):
    """:func:`_trace_task` for each ``(points, ys)`` of ``tasks`` in
    ``processes`` worker processes, which inherit ``trace``: one task per
    range of ``spans`` (for each entry of ``tasks`` the ranges of its
    points, see :func:`_trace_spans`). Returns the list of the results.
    ``bar``: a progress bar that counts the finished tasks."""
    global _TRACE
    _TRACE = trace  # (before the first task: the workers are forked then)
    try:
        with _fork_pool(processes) as ex:
            futures = [
                [ex.submit(_trace_task, points[lo:hi], ys) for lo, hi in s]
                for (points, ys), s in zip(tasks, spans)
            ]
            return _concatenated_results(futures, axis=1, bar=bar)
    finally:
        _TRACE = None


def trace_maps(
    grid,
    field,
    rtol=1e-10,
    field_tracer=None,
    domain_tol=1e-9,
    near_wall_hits=False,
    processes=1,
    *,
    progress=True,
):
    """Trace field lines from every node to the neighbouring planes.

    End points outside the target plane's mesh are wall hits. On planes with
    marked ``walls`` the hit is on the wall with the nearest wall node,
    otherwise on the outer wall if R is above the mesh centre (the mean R
    of the nodes), and past the end of a domain that is not periodic in y
    (or with ``walls_y``) always on the outer wall. In the grid file the
    side is the sentinel ``xt_prime`` (-1 inner, ``nx`` outer); BOUT++'s
    ``YBoundary`` has the outer hits by default (``mesh:outer_x``) and the
    inner hits only with ``mesh:inner_x = true``
    (see the module docstring, "Geometry and maps").

    Parameters
    ----------
    grid : UnstructuredGrid
    field : MagneticField
        The magnetic field (traced with ``fieldtracer.FieldTracer`` unless
        ``field_tracer`` is given)
    rtol : float
        Relative tolerance of the field-line integration
    field_tracer : object, optional
        The field-line tracer: any object with the method
        ``follow_field_lines(x, z, ycoords, rtol=rtol)`` (e.g. an exact
        analytic tracer for tests): ``x``, ``z`` are 1D arrays of the start
        points in the plane at ``ycoords[0]``, ``ycoords`` a list of 3
        values of y, and it returns an array-like of shape
        ``(len(ycoords), len(x), 2)`` with the (x, z) positions in the
        planes at ``ycoords`` (the first entry the start points), as
        :meth:`fieldtracer.FieldTracer.follow_field_lines`. With
        ``processes > 1`` the workers are forked and inherit the tracer (it
        is not pickled), so it needs no special support for that
    domain_tol : float
        End points within about ``domain_tol`` node spacings outside the
        mesh count as inside (their stencils extrapolate slightly), so that
        round-off at the mesh edge does not create wall hits
    near_wall_hits : bool
        On planes with marked walls, end points in a triangle with a wall
        node (between the last plasma nodes and the wall) are wall hits
        too, as end points beyond the last cell centre on structured grids,
        so that the sheath at the parallel boundary takes them instead of
        an extrapolation next to the wall
    processes : int
        Worker processes of the tracing: with the default tracer one task
        per chunk of points that the tracer integrates together (see
        :func:`_trace_spans`; the integrator calls are the same as on one
        process), with a ``field_tracer`` one task per plane and direction
        (the same call as on one process). The results are identical to
        those on one process. ``processes > 1``: Linux (fork) only
    progress : bool
        Show a progress bar (``tqdm``, if installed) on stderr; it does not
        change the results

    Returns
    -------
    dict
        Per-plane arrays of shape ``(ny, n_nodes)``: ``forward_R``,
        ``forward_Z`` (end points in the next plane), ``forward_hit`` (0
        inside, -1 inner wall, +1 outer wall),
        ``forward_half_R``/``forward_half_Z`` (positions half way to the
        next plane), and the same for ``backward``
    """
    _require_fork(processes=processes)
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
    with _progress(sum(len(s) for s in spans), "tracing maps", progress) as bar:
        if processes > 1 and sum(len(s) for s in spans) > 1:
            traces = _trace_in_pool(tasks, spans, (tracer, rtol), processes, bar)
        else:
            traces = []
            for task, span in zip(tasks, spans):
                traces.append(_trace_task(*task, trace=(tracer, rtol)))
                bar.update(len(span))

    out = {}
    plasma_meshes = {}  # planes without the triangles that touch a wall
    for name, sign in (("forward", +1), ("backward", -1)):
        Rp = np.zeros((ny, n))
        Zp = np.zeros((ny, n))
        Rh = np.zeros((ny, n))
        Zh = np.zeros((ny, n))
        hit = np.zeros((ny, n), dtype=int)
        for j in range(ny):
            # Positions half way and in the next plane
            half, end = traces[(0 if sign > 0 else ny) + j]
            Rh[j], Zh[j] = half[:, 0], half[:, 1]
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
    evolving cells first (loop order x, y), then the Dirichlet wall cells
    (X-boundary cells; by wall kind and node index, loop order y, wherever
    they are in x),
    then for each evolving cell the backward and forward parallel boundary
    virtual cells. Legs are single-sample.

    Parameters
    ----------
    grid : UnstructuredGrid
    maps : dict
        The result of :func:`trace_maps`
    order : int
        Polynomial order of the interpolation at the end points
    strict : bool
        ``ValueError`` instead of a stencil of lower order
    snap_tol : float
        An end point this close to a node (in node spacings) gets the
        injection from that node
    extra : int
        The fits use ``num_coefs(order) + extra`` nodes
    weight_power : float
        Distance weighting of the fits (see
        :meth:`zoidberg.unstructured.UnstructuredPoloidalGrid.lsq_weights`)
    map_walls : bool
        False: the interpolation stencils use only evolving nodes, so the
        values at Dirichlet wall nodes do not enter the parallel slices

    Returns
    -------
    variables : dict
        ``total_cells``, ``cell_number``, ``forward_cell_number``,
        ``backward_cell_number`` and for each direction the leg numbers
        and the parallel map (CSR, rows = legs, columns = cells)
    stats : dict
        ``n_evolving`` (number of evolving cells), ``fallback`` (stencils of
        lower order) and ``snapped`` (injections)
    """
    nx, ny, _ = grid.shape
    node_x = grid.node_x
    by_x = np.argsort(node_x)
    ev_nodes = by_x[grid.evolving[by_x]]
    # By (wall kind, node index): the same numbers for every wall placement
    wall_nodes = np.flatnonzero(~grid.evolving)
    wall_nodes = wall_nodes[np.argsort(grid.wall_kind[wall_nodes], kind="stable")]
    n_ev, n_w = len(ev_nodes), len(wall_nodes)
    x_ev = node_x[ev_nodes]

    # Interior cells in loop order (evolving nodes by x, then y), then the
    # Dirichlet wall nodes (x boundary cells), inner then outer, each by
    # node index
    cell_number = np.full((nx, ny, 1), -1, dtype=int)
    cell_number[x_ev, :, 0] = np.arange(n_ev * ny).reshape(n_ev, ny)
    n_evolving = n_ev * ny
    cell_number[node_x[wall_nodes], :, 0] = n_evolving + np.arange(n_w * ny).reshape(
        n_w, ny
    )
    next_cell = n_evolving + n_w * ny

    # Parallel-boundary virtual cells: for each evolving node and y the
    # backward one, then the forward one
    fwd_bnd = np.full((nx, ny, 1), -1, dtype=int)
    bwd_bnd = np.full((nx, ny, 1), -1, dtype=int)
    has = np.stack(
        [
            maps["backward_hit"][:, ev_nodes].T != 0,
            maps["forward_hit"][:, ev_nodes].T != 0,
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
        inside = hit[:, ev_nodes].T == 0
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
            src = np.flatnonzero((hit[y] == 0) & grid.evolving)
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
                    nodes=None if map_walls else np.flatnonzero(grid.evolving),
                )
                stats["fallback"] += fit.fallback
                stats["snapped"] += fit.snapped
                keep = np.abs(fit.value) > 1e-14
                leg = interior_leg[node_x[src], y, 0]
                e_leg.append(np.broadcast_to(leg[:, None], keep.shape)[keep])
                e_col.append(cell_number[node_x[fit.inds], yt, 0][keep])
                e_val.append(fit.value[keep])
            bsrc = np.flatnonzero((hit[y] != 0) & grid.evolving)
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


class PairResult(NamedTuple):
    """Local matrices of one plane pair (:func:`_k2_pair_task`), as triplets
    ``(row node, column node, value)``; the columns are source nodes."""

    deposit: tuple  # rows: destination nodes; flux deposited into their cells
    own: tuple  # rows: source nodes; integral of each tube over its own cell
    stats: dict


def _k2_pair_task(task):
    """Pieces, reconstruction and local deposit/own-face matrices of one
    plane pair and direction (run in a worker process or inline).

    Returns a :class:`PairResult`.
    """
    src, dst = task["src"], task["dst"]
    has_leg = task["has_leg"]  # source nodes with an interior leg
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
        nb, P, used = _k2_reconstruction(src, has_leg, order, max_cond=task["max_cond"])
        check = _k2_check_reconstruction(src, nb, P, used, seed=task["seed"])
        if check > 1e-8:
            raise AssertionError(f"K2 reconstruction not exact: error {check:.2e}")
    else:
        nb = np.repeat(np.arange(n_src)[:, None], 1, axis=1)
        P = np.zeros((n_src, 5, 1))
        used = np.where(has_leg, 0, -1)
        check = 0.0
    # --- Pieces of interior-leg tubes; the part of a tube outside the
    # destination mesh (the cell moments minus the pieces) goes to the
    # destination cell that contains the landing point of the field line
    sel = has_leg[o]
    is_wall = task["is_wall"]
    if is_wall is not None:
        # Wall nodes take no part in the parallel coupling: their parts of
        # the tubes go to the landing cell, like the parts outside the mesh
        sel &= ~is_wall[k]
    o, k, mom, contains = o[sel], k[sel], mom[sel], contains[sel]
    res = (
        cellmom
        - np.array(
            [np.bincount(o, weights=mom[:, c], minlength=n_src) for c in range(6)]
        ).T
    )
    land = np.full(n_src, -1)
    if len(o):
        # Among the pieces that do not contain the dof the largest area
        # wins. For the pieces that contain it 1e300 swamps the area, so
        # the sort (stable) keeps the first containing piece in STRtree
        # order, not the largest
        score = mom[:, 0] + np.where(contains, 1e300, 0.0)
        best = np.lexsort((-score, o))
        first = np.ones(len(best), dtype=bool)
        first[1:] = o[best][1:] != o[best][:-1]
        land[o[best][first]] = k[best][first]
    missing = np.flatnonzero(has_leg & (land < 0))
    if len(missing):
        # The tube misses the destination mesh entirely: nearest node to
        # the landing point
        lp = task["landing"][missing]
        cand = np.arange(n_dst) if is_wall is None else np.flatnonzero(~is_wall)
        d = dst.minimum_image(dst.dof[None, cand, :] - lp[:, None, :])
        land[missing] = cand[np.argmin(np.sum(d**2, axis=-1), axis=1)]
    rsrc = np.flatnonzero(has_leg)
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
        "max_deficit_src": float(def_src[has_leg].max()) if has_leg.any() else 0.0,
        "n_deficit_src": int(np.sum(def_src[has_leg] > tol)),
        "max_deficit_dst": float(def_dst.max()) if n_dst else 0.0,
        "n_deficit_dst": int(np.sum(def_dst > tol)),
        "order_counts": {
            int(p): int(np.sum(used == p)) for p in np.unique(used[has_leg])
        },
        "reconstruction_error": check,
        "time": time.time() - t0,
    }
    return PairResult(deposit=T, own=Own, stats=stats)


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
            has_leg = (maps[f"{name}_hit"][j] == 0) & grid.evolving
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


def _k2_pull_back(
    grid, pairs, trace, pullback, refine, refine_tol, processes, progress=True
):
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
    pooled = False
    if processes > 1 and pullback is None:
        spans = [
            _trace_spans(
                trace[0], len(_k2_dest_triangles(grid.plane(p.jd), levels, cache)[2])
            )
            for p in pairs
        ]
    if sum(len(s) for s in spans) > 1:
        pooled = True
        tasks = [
            (
                _k2_dest_triangles(grid.plane(p.jd), levels, cache)[2],
                [grid.ycoords[p.j] + p.sign * dy[p.j], grid.ycoords[p.j]],
            )
            for p in pairs
        ]
        with _progress(sum(len(s) for s in spans), "K2 tracing", progress) as bar:
            traced = [
                end for (end,) in _trace_in_pool(tasks, spans, trace, processes, bar)
            ]
    with _progress(0 if pooled else len(pairs), "K2 tracing", progress) as bar:
        for it, p in enumerate(pairs):
            dst = grid.plane(p.jd)
            td, od, verts, inv = _k2_dest_triangles(dst, levels, cache)
            end = traced[it]
            traced[it] = None  # (not needed again: not kept for the pair stage)
            if end is None and pullback is not None:
                end = np.column_stack(pullback(verts[:, 0], verts[:, 1], p.j, p.sign))
            elif end is None:
                y0 = grid.ycoords[p.j] + p.sign * dy[p.j]
                (end,) = _trace_task(verts, [y0, grid.ycoords[p.j]], trace)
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
            bar.update()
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


def _k2_pair_results(tasks, processes, progress=True):
    """``{key: _k2_pair_task(task)}`` for the dict ``tasks``, in
    ``processes`` worker processes with at most that many tasks submitted
    at a time."""
    results = {}
    with _progress(len(tasks), "K2 pairs", progress) as bar:
        if processes > 1 and len(tasks) > 1:
            with _fork_pool(processes) as ex:
                futures = {}
                queue = list(tasks)
                while queue or futures:
                    while queue and len(futures) < processes:
                        u = queue.pop(0)
                        futures[u] = ex.submit(_k2_pair_task, tasks[u])
                    u0 = next(iter(futures))
                    results[u0] = futures.pop(u0).result()
                    bar.update()
        else:
            for u, task in tasks.items():
                results[u] = _k2_pair_task(task)
                bar.update()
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
    *,
    progress=True,
):
    """Flux-reconstructed conservative parallel half-divergences ("K2").

    "K2" is only a label: the name of the BOUT++ conduction method
    (``petscoperatork2``) that uses these matrices.

    Computes the grid variables ``k2_forward_rows/columns/weights`` and
    ``k2_backward_rows/columns/weights`` (CSR, ``total_cells`` rows in
    stored cell numbers, columns in stored forward/backward **leg**
    numbers) and the scalars ``k2_order`` and ``k2_version``.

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
    in their rows, as with the support operators.

    Always-on self-checks (``AssertionError``): the pieces do not overlap
    (area sums at most the source and destination cell areas, 1e-12
    relative; equal where the tubes stay inside the mesh); every
    reconstruction is exact for a random quadratic (linear) density; every
    interior-leg column of ``dV D`` sums to zero (1e-12 relative); boundary
    columns as above.

    Parameters
    ----------
    grid : UnstructuredGrid
    field : MagneticField
    maps : dict
        The result of :func:`trace_maps`
    data : dict
        The variables of :func:`som_weights` (cell and leg numbering,
        ``forward_rows/columns/weights``), the metric (``dy``, ``g_22``)
        and ``dagp_us_volume``
    order : int
        2 = quadratic flux reconstruction (default), 1 = linear
        reconstruction, 0 = constant
    refine : int or "auto"
        The destination dual triangles are split into ``4**refine``
        triangles before their vertices are traced back (piecewise-linear
        image of the curved cells). ``"auto"`` uses 0 if the maps are
        nearly affine (the traced midpoints of the triangle edges lie
        within ``refine_tol`` node spacings of the midpoints of the traced
        vertices, so that the straight-edged image misplaces at most about
        that fraction of a cell; exactly affine maps give round-off) and 1
        otherwise
    tube_volume : str
        ``"dV"`` (``V_tube = dV`` of the source cell, exact for
        area-preserving maps), ``"B"`` (``A B_n integral(ds/|B|)`` along
        the leg, Simpson rule with the traced half point, for fields whose
        ``B_y`` changes along the field lines) or ``"auto"``: ``"dV"`` if
        ``b = B_y/R`` (cylindrical fields; ``B_y`` in slabs), the quantity
        in ``integral(ds/|B|)``, is constant along every leg to 1e-10, else
        ``"B"``; the legs with a wall hit are tested too. The legs are
        compared in groups (plane, direction, half-step or end point), and
        a group with a NaN of ``b`` shows no change whatever its other legs
        do: if ``b`` is NaN somewhere and no group without NaN shows a
        change, ``ValueError``: choose ``"dV"`` or ``"B"``
    rtol : float
        Relative tolerance of the field-line integration
    max_cond : float
        Largest condition number of a reconstruction stencil (see
        :func:`_k2_reconstruction`)
    refine_tol : float
        Tolerance of ``refine="auto"``, in node spacings
    processes : int
        Worker processes, one plane pair at a time. Identical plane pairs
        (same meshes, legs and pulled-back vertices to 1e-12 node spacings)
        are computed once. ``processes > 1``: Linux (fork) only
    pullback : callable, optional
        ``pullback(R, Z, j, sign)``: exact map of points of plane
        ``j + sign`` to plane ``j`` (tests), instead of tracing with
        ``rtol``
    map_walls : bool
        False (as for :func:`som_weights`): the parts of the tubes over
        wall-node cells go to the landing cell instead, so that the flux
        stays in the evolving cells
    field_tracer : object, optional
        The tracer used without ``pullback`` (``None``:
        ``fieldtracer.FieldTracer(field)``; the interface as for
        :func:`trace_maps`, here with ``ycoords = [y0, y1]``)
    trace_processes : int, optional
        Worker processes of the field-line tracing (``None``, the default:
        ``processes``), which need little memory: with the default tracer
        one task per chunk of points that the tracer integrates together,
        with a ``field_tracer`` one task per plane and direction (as
        :func:`trace_maps`). The result does not depend on ``processes``
        and ``trace_processes``. ``trace_processes > 1``: Linux (fork) only
    progress : bool
        Show progress bars (``tqdm``, if installed) on stderr; they do not
        change the results

    Returns
    -------
    variables : dict
        The ``k2_*`` grid variables
    stats : dict
        Statistics (refinement level, tube-volume mode, number of pieces,
        self-check results, times)
    """
    _require_fork(processes=processes, trace_processes=trace_processes)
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
        grid, pairs, trace, pullback, refine, refine_tol, trace_processes, progress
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
            "has_leg": p.has_leg,
            "order": order,
            "max_cond": max_cond,
            "seed": it,
            "landing": np.column_stack(
                (maps[f"{p.name}_R"][p.j], maps[f"{p.name}_Z"][p.j])
            ),
            "is_wall": None if map_walls else ~grid.evolving,
        }
        for it, p in enumerate(pairs)
        if which[it] == it
    }
    t_pairs = time.time()
    results = _k2_pair_results(tasks, processes, progress)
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
        st = results[u].stats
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
            dep_dst, dep_src, dep_val = results[which[it]].deposit
            own_row, own_src, own_val = results[which[it]].own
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
            rows_all += [cells_j[own_row], cells_d[dep_dst]]
            cols_all += [legs_j[own_src], legs_j[dep_src]]
            vals_all += [
                sign * own_val * scale[own_src] / dV_cell[cells_j[own_row]],
                -sign * dep_val * scale[dep_src] / dV_cell[cells_d[dep_dst]],
            ]
        # Boundary legs: the column of Div_minus / Div_plus
        for j in range(grid.ny):
            sel = grid.evolving & (leg_bnd[j] >= 0)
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
