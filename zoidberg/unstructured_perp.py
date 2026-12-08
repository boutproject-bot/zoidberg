"""Perpendicular diffusion operator of unstructured FCI grids.

:func:`dagp_unstructured` assembles the per-plane matrices of the
perpendicular diffusion operator, with the stability check of each plane
(ARPACK) and its stabilisation. The public names are also available from
:mod:`zoidberg.unstructured`.

``build_grid_data`` calls :func:`dagp_unstructured` through the name bound
in :mod:`zoidberg.unstructured`, so a test that patches it must patch the
module that makes the call (for a grid build, :mod:`zoidberg.unstructured`,
not this module).
"""

import copy
import warnings
from collections import Counter

import numpy as np

from .unstructured_common import (
    StencilFallbackWarning,
    _csr,
    _csr_vars,
    _drop_trees,
    _fork_pool,
    _progress,
    _reduced_extra,
    _require_fork,
    num_coefs,
)

# Two-point Gauss-Legendre rule on [0, 1]: (positions, weights)
_GAUSS2 = (
    np.array([0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0)]),
    np.array([0.5, 0.5]),
)


# ----------------------------------------------------------------------
# Perpendicular diffusion operator (poloidal-plane form)


# Arnoldi restarts per ARPACK run for planes with more than dense_limit rows:
# one per ARPACK_ROWS_PER_RESTART rows, at least KRYLOV_MAXITER. The real
# planes above 4096 rows converge in at most 186 restarts with 6112 rows
# and about 435 with 18708 rows, so the cap leaves a factor of 3.3 or more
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
    return float(np.max(ev.real)) / scale


def _arpack_maxiter(n):
    """Restart cap of an ARPACK run (default 20 Lanczos vectors) for ``n`` rows"""
    return max(KRYLOV_MAXITER, n // ARPACK_ROWS_PER_RESTART)


def _arpack_max_re(L, scale):
    """Largest real part of the 6 rightmost eigenvalues (ARPACK, "LR") of
    ``L`` relative to ``scale``, for planes with more than dense_limit rows
    (dense eigenvalues are too expensive there). One run from a fixed start
    vector, at most :func:`_arpack_maxiter` restarts.
    If it does not converge fully (or gives fewer than 6 finite values) it
    is retried once, from another fixed start vector with
    :data:`ARPACK_RETRY_NCV` Lanczos vectors and about as many
    matrix-vector products. Partly converged values are never used: they
    can miss the rightmost eigenvalue. None unless a run converges
    fully. Not a proof: a converged run can also miss the rightmost
    eigenvalue, when it lies to the right of eigenvalues with large
    imaginary parts close to the imaginary axis."""
    from scipy.sparse.linalg import ArpackError, ArpackNoConvergence, eigs

    n = L.shape[0]
    maxiter = _arpack_maxiter(n)
    retry_ncv = min(ARPACK_RETRY_NCV, n)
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


def _check_two_point(d_dot_s, f, evolving, perp_walls, plane=None):
    """``ValueError`` if ``d . S`` (``d_dot_s``, one value per face of
    ``f``) is not positive on a face that :func:`dagp_unstructured` keeps:
    the two-point coefficient ``c = |S|^2 / (d . S)`` of the stabilisation
    would then be infinite or negative (anti-diffusive). With unknowns at
    the nodes ``d . S > 0`` except on degenerate triangles; with centroid
    unknowns it needs the two unknowns of a face on either side of it.
    ``evolving``: mask of the evolving nodes."""
    bad = np.flatnonzero(
        _kept_face_points(evolving, f["i"], f["j"], perp_walls) & ~(d_dot_s > 0)
    )
    if bad.size:
        k = bad[0]
        where = "" if plane is None else f"plane {plane}, "
        value = "is NaN" if np.isnan(d_dot_s[k]) else f"= {d_dot_s[k]:.3g} <= 0"
        raise ValueError(
            f"Stabilisation: d . S {value} ({where}face {k} "
            f"between nodes {f['i'][k]} and {f['j'][k]}; {bad.size} such "
            f"faces): the unknowns of a face (d: their difference, S: the "
            f"face normal) are not on either side of it. Use a finer or "
            f"less graded mesh, or unknowns at the nodes "
            f"(use_centroid_dofs(False))"
        )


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
    evolving nodes). ``max_re > tol`` (finite) means that the plane still
    has growing modes at ``max_beta``; that is not warned here.
    """
    from scipy.sparse import csr_matrix

    n, nfp = div.shape
    rows = np.repeat(np.arange(nfp), inds.shape[1])
    if block is not None:
        evolving, kept = block
        div = div[evolving][:, kept]
    max_re = None
    if not div.shape[0]:
        warnings.warn("No evolving nodes; stability check skipped")
        return np.vstack([w_gauss, beta * w_stab]), beta, max_re
    while True:
        w_grad = np.vstack([w_gauss, beta * w_stab])
        grad = csr_matrix((w_grad.ravel(), (rows, inds.ravel())), shape=(nfp, n))
        if block is not None:
            grad = grad[kept][:, evolving]
        max_re = _max_real_eigenvalue(div @ grad, plane=plane)
        if (
            not np.isfinite(max_re)  # not verified (warned)
            or max_re <= tol
            or 2 * beta > max_beta
        ):
            break
        beta *= 2
    # A plane that still grows is reported by the caller (the "unstable"
    # flag of _plane_dagp, one warning in dagp_unstructured): a warning
    # here would be lost in worker processes and given twice in serial runs
    return w_grad, beta, max_re


def _upwind_stencils(pol, fi, fj, off_l, off_r, lsq):
    """Upwind reconstruction at the face points from either side: the fit
    of order p around the unknown on that side (``fi`` left, ``fj`` right;
    options ``lsq`` of
    :meth:`zoidberg.unstructured.UnstructuredPoloidalGrid.lsq_weights`),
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
    evolving=None,
    perp_walls=True,
    plane=None,
    upwinding=False,
    flows=False,
):
    """Pieces of the perpendicular operator of one plane, in the plane's
    own node and face-point numbers.

    ``plane`` (index of the plane, for warnings) is only a label.
    ``upwinding`` and ``flows``: also compute the upwind reconstructions
    and the face-point positions of the flows (see
    :func:`dagp_unstructured`); without them these entries are ``None``.

    Face points and stencils. With F dual faces (one per primal edge
    ``i < j``, :meth:`zoidberg.unstructured.UnstructuredPoloidalGrid.faces`)
    the plane has ``n_fp = 3 F`` face points: rows ``2 f`` and ``2 f + 1``
    are the two Gauss points of face ``f``, rows ``2 F + f`` its
    stabilisation point (``n_fp = 2 F`` with ``stabilisation = 0``). The
    flux stencils have one row per face point and ``k = kmax + 2``
    columns: the ``kmax`` nodes of the least-squares fit (see
    :meth:`zoidberg.unstructured.UnstructuredPoloidalGrid.lsq_weights`),
    then the nodes ``i`` and ``j`` of the two-point difference, which only
    the stabilisation rows use. Unused entries have weight 0 (and node 0
    where there is no fit node); :func:`dagp_unstructured` drops them.

    Returns a dict with

    - ``n_fp``; ``fi``, ``fj`` (n_fp,): the nodes ``i < j`` of the face of
      each face point
    - ``inds`` (n_fp, k) int32, ``w_grad`` (n_fp, k): the flux
      ``S . grad f`` through each face point (with beta)
    - ``w_val`` (n_fp, k): the value at each face point from the same fit
      (stencil ``inds``), or ``None`` with ``value_order``; then
      ``v_inds``, ``v_val`` (n_fp, kmax of the value fit) are used
      (``None`` otherwise)
    - ``left_inds``, ``left_w``, ``right_inds``, ``right_w`` (n_fp, kmax):
      upwind reconstruction from the unknown of node ``i`` / ``j`` (only
      with ``upwinding``)
    - ``pos_i`` (n_fp, 2): face point relative to node ``i``; ``edge``
      (n_fp, 2): ``x_j - x_i`` (only with ``flows``)
    - ``vol`` (n_nodes,): dual-cell areas (times R if ``cylindrical``)
    - ``fallback``: number of fits of lower order; ``beta``: final
      stabilisation factor; ``max_re``: largest real part of the
      eigenvalues relative to the norm (``None`` without a check);
      ``not_verified``: True if the final stability check did not
      converge (``max_re`` is then NaN); ``unstable``: True if the
      operator still has growing modes with the final beta (``max_re``
      finite and above ``stability_tol``; not warned here, see
      :func:`dagp_unstructured`).

    Each face contributes two Gauss points, where the flux is
    ``a (S . grad f)`` with least-squares gradients, plus one stabilisation
    point ``m`` on the edge with flux

        beta * c * [(f_j - f_i) - (P(m + d/2) - P(m - d/2))],
        c = |S|^2 / (d . S)

    (S: face normal vector; d: difference of the two unknowns, which are
    the nodes or, with centroid unknowns, the dual-cell centroids; ``m``:
    the midpoint of the two unknowns; ``c`` is multiplied by R if
    ``cylindrical``). P is a separate least-squares fit of order ``order``
    around ``m``, with the same options as the gradient fit, so the
    bracket is the compact two-point difference minus its prediction by
    the fit: it vanishes for polynomials up to ``order`` and is
    O(h^(order + 1)) for smooth f. ``d . S`` must be positive on every
    face that :func:`dagp_unstructured` keeps (``ValueError`` otherwise;
    with centroid unknowns it can fail on strongly distorted cells).
    Accuracy is unchanged, but the compact difference damps grid-scale
    modes. Without it the operator has eigenvalues with positive
    real part on irregular meshes, so explicit or implicit time stepping
    diverges. Starting from ``beta = stabilisation``, beta is doubled (up to
    ``max_stabilisation``) until the operator with a = 1 has no eigenvalue
    with real part above ``stability_tol`` times its norm. That operator is
    the block that BOUT++ evolves: with Dirichlet walls (``evolving``: mask of
    the evolving nodes) only evolving rows and columns, without the face
    points that :func:`dagp_unstructured` drops (``perp_walls``). The
    largest real part comes from the dense eigenvalues (exact) for up to
    4096 evolving rows and from ARPACK above (see
    :func:`_max_real_eigenvalue`). See the Notes of
    :func:`dagp_unstructured` for the limits of this check.

    The fits use ``num_coefs(order) + extra`` nodes (default ``extra = 16``;
    order 4 is the default from :func:`zoidberg.unstructured.build_grid_data`).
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

    extra = _reduced_extra(order, extra, pol.n_nodes, "Perpendicular-operator")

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
        if evolving is None:
            evolving = np.ones(pol.n_nodes, dtype=bool)
        d_dot_s = np.sum(edge_s * normal, axis=1)
        _check_two_point(d_dot_s, f, evolving, perp_walls, plane)
        c = np.sum(normal**2, axis=1) / d_dot_s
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
        kept = _kept_face_points(evolving, fi, fj, perp_walls)
        block = None if evolving.all() and kept.all() else (evolving, kept)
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

    # Upwind reconstruction of a at each face point from either side (only
    # on request). Offsets of the face points from the unknowns (nodes or
    # dual-cell centroids) on the two sides
    left_inds = left_w = right_inds = right_w = None
    if upwinding:
        off_l, off_r = pos_i, pos_i - edge_fp
        if shift is not None:
            off_l, off_r = off_l + shift[fi], off_r + shift[fj]
        left_inds, left_w, right_inds, right_w, r_fallback = _upwind_stencils(
            iso, fi, fj, off_l, off_r, dict(lsq, gradient=False)
        )
        del off_l, off_r
        fallback += r_fallback
    if not flows:
        pos_i = edge_fp = None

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
            extra=min(4, max(pol.n_nodes - num_coefs(value_order), 0)),  # 4 extra
            snap_tol=None,
            strict=strict,
        )
        v_inds, v_val = fit.inds, fit.value
        fallback += fit.fallback
        del fit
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
        "unstable": max_re is not None
        and bool(np.isfinite(max_re))
        and max_re > stability_tol,
    }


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
    *,
    progress=True,
    upwinding=False,
    flows=False,
    **plane_options,
):
    """Global CSR matrices for ``FV::Div_a_Grad_perp_FCI_unstructured``.

    Only evolving nodes get a divergence row. Face points between two
    Dirichlet wall nodes are dropped; faces between a wall node and an
    evolving node use the wall value, which BOUT++ holds at the wall node.

    Planes with exactly the same data (the same object, or bitwise equal
    nodes, triangles, walls etc., see :func:`_same_plane`; e.g. the planes
    that :func:`zoidberg.unstructured.gmsh_planes` makes from equal curves)
    are computed, and their stability checked, once: the operator of a
    plane depends on nothing else. The matrices are the same as without this. The planes
    must be valid (caches dropped after a change in place, see
    :func:`_same_plane`).

    Parameters
    ----------
    grid : UnstructuredGrid
    cell_number : ndarray of int, shape (nx, ny, 1)
        Stored cell number of every node (from
        :func:`zoidberg.unstructured_parallel.som_weights`)
    total_cells : int
        Size of the cell space
    order : int
        Order of the least-squares fits of the face gradients
    strict : bool
        ``ValueError`` instead of a stencil of lower order
    processes : int
        Compute the planes in that many worker processes (at most
        ``processes`` planes ahead of the assembly, so that memory stays
        bounded); the result is the same as with one process.
        ``processes > 1``: Linux (fork) only
    progress : bool
        Show a progress bar (``tqdm``, if installed) on stderr, one step
        per plane; it does not change the results
    perp_walls : bool
        False: the faces between a wall node and an evolving node are
        dropped too, so that no flux crosses them: the fluxes through the
        remaining faces (between two evolving nodes) sum to zero over the
        evolving cells. The walls are **not** fully insulating, however:
        the least-squares stencils of the remaining faces (``gradp``,
        ``value``, and with ``upwinding`` the upwind ``left``/``right``) are
        still fitted over
        all nearby nodes, wall nodes included, so the Dirichlet wall values
        still enter the fluxes between evolving cells next to a wall (e.g.
        a uniform field with another wall value is not a steady state: the
        wall values redistribute the quantity between those cells, without
        changing its total). This is a known limitation; fitting those
        faces over evolving nodes only would remove it
    upwinding : bool
        Also compute the upwind reconstructions ``dagp_us_left`` and
        ``dagp_us_right`` (needed only by BOUT++ calls with upwinding; they
        are about half of the perpendicular-operator data). False (the
        default): they are neither computed nor returned
    flows : bool
        Also compute the flow matrices ``dagp_us_flowR`` and
        ``dagp_us_flowZ`` (cell average of the flux vector, needed only by
        BOUT++ calls that ask for the flows). False (the default): they are
        neither computed nor returned
    **plane_options
        Further options of :func:`_plane_dagp` (``extra``, ``value_order``,
        ``cylindrical``, ``stabilisation``, ...)

    Returns
    -------
    matrices : dict
        The ``dagp_us_*`` grid variables
    stats : dict
        ``max_re`` and ``beta``: the largest final values over the planes
        (``max_re`` over the checked planes only, ``None`` if no plane was
        checked, as for a plane in :func:`_plane_dagp`).
        ``planes_computed``: the number of planes computed; ``fallback``,
        ``checked``, ``not_verified`` and ``unstable`` count those only.
        ``checked`` is the number of planes whose stability was checked:
        none with ``stabilisation=0``, and a plane without evolving nodes
        is not checked; if it is less than ``planes_computed``, the other
        planes are unchecked, not stable. ``not_verified`` is the
        number of planes whose final stability check did not converge (0
        normally); if it is not 0, ``max_re`` is NaN (not "stable") and one
        warning "stability not verified on N planes" is given in the
        calling process (the per-plane warnings of worker processes are
        not seen there). ``unstable`` is the number of planes whose
        operator still has growing modes with the largest allowed beta
        (``max_stabilisation``), ``unstable_planes`` the list of their
        plane indices (the first plane of each set of planes with the same
        data); if it is not 0, one warning "Perpendicular operator still
        has growing modes on N planes" naming them is given in the calling
        process, with one process or several

    Raises
    ------
    ValueError
        If ``d . S <= 0`` on a kept face of a plane with stabilisation
        (``d``: difference of the two unknowns of the face, ``S``: its
        normal; possible with centroid unknowns on strongly distorted
        cells), as the two-point coefficient ``|S|^2 / (d . S)`` would be
        infinite or negative

    Notes
    -----
    The stability check shows the absence of growing modes only for a
    constant coefficient (it is made with a = 1, hence it holds for any
    constant a > 0; above 4096 evolving rows it relies on ARPACK and is not
    a proof). The evolved operator is ``D A G``: ``G`` gives the
    face-point fluxes ``S . grad f`` (``dagp_us_gradp``), ``A`` is the
    diagonal matrix of the face values of a (``dagp_us_value``; the face
    coefficient a multiplies each face-point flux, the stabilisation
    points included) and ``D`` is the divergence (``dagp_us_div``). The
    face values come from least-squares fits of a, so ``A`` is positive
    only where those fits are. ``G`` also comes from least-squares fits and
    is not ``-D^T`` (up to the volumes), so, unlike a two-point
    finite-volume Laplacian, ``D A G`` is not guaranteed to stay free of
    growing modes when a varies strongly between neighbouring faces.
    Smooth coefficient profiles (e.g. anomalous diffusion) are expected to
    be fine; coefficients that change by orders of magnitude over a few
    cells (e.g. neutral diffusion ``D_n N_n`` near walls or in depleted
    regions, or flux-limited transport) are not covered by the check.
    Before using the operator for such terms, compute the largest real
    part of the eigenvalues of ``D A G`` for representative a (as the check
    does for a = 1, see ``_max_real_eigenvalue``). With upwinding, the
    face value of a is taken from the upwind side (``dagp_us_left`` /
    ``dagp_us_right``, chosen by the sign of ``S . grad f``), so ``A``
    then depends on f, and the eigenvalue check for representative a does
    not cover that case either. In the flux-limited
    (free-streaming) regime such transport behaves like advection at the
    thermal speed; the beta stabilisation does not replace an upwind or
    Lax-type penalty there.
    """
    _require_fork(processes=processes)
    evolving = grid.evolving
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
        evolving=evolving,
        perp_walls=perp_walls,
        upwinding=upwinding,
        flows=flows,
        **plane_options,
    )
    # First plane index of each distinct poloidal grid, in order of use
    first_use = sorted(
        {plane_key[id(grid.plane(y))]: y for y in reversed(range(grid.ny))}.values()
    )
    pending = {}
    executor = None
    if processes > 1 and len(first_use) > 1:
        executor = _fork_pool(processes)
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
    stats["checked"] = stats["unstable"] = 0
    stats["unstable_planes"] = []
    unstable_max = []  # (max_re, beta) of the unstable planes, for the warning
    stats["planes_computed"] = len(first_use)
    row_names = ("gradp", "value") + (("left", "right") if upwinding else ())
    row_mats = {name: ([], [], []) for name in row_names}
    dr, dc, dv = [], [], []
    fR, fZ = [], []  # cell-averaged flux vector (rows and columns of div)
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

    bar = _progress(grid.ny, "dagp", progress)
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
                if b["unstable"]:
                    stats["unstable"] += 1
                    stats["unstable_planes"].append(y)
                    unstable_max.append((b["max_re"], b["beta"]))
                if b["max_re"] is not None:  # the stability check ran
                    stats["checked"] += 1
                    stats["max_re"] = max(stats["max_re"], b["max_re"])
            remaining[key] -= 1
            if remaining[key] > 0:
                cache[key] = b
            else:
                cache.pop(key, None)
            bar.update()

            keep = _kept_face_points(evolving, b["fi"], b["fj"], perp_walls)
            cells = cell_number[grid.node_x, y, 0]
            nfp = int(np.sum(keep))
            rows = offset + np.arange(nfp)
            fi, fj = b["fi"][keep], b["fj"][keep]
            add_rows("gradp", b["inds"][keep], b["w_grad"][keep], cells)
            if b["v_inds"] is None:
                add_rows("value", b["inds"][keep], b["w_val"][keep], cells)
            else:
                add_rows("value", b["v_inds"][keep], b["v_val"][keep], cells)
            if upwinding:
                add_rows("left", b["left_inds"][keep], b["left_w"][keep], cells)
                add_rows("right", b["right_inds"][keep], b["right_w"][keep], cells)
            mi, mj = evolving[fi], evolving[fj]
            dr.append(cells[fi][mi])
            dc.append(rows[mi])
            dv.append(1.0 / b["vol"][fi][mi])
            dr.append(cells[fj][mj])
            dc.append(rows[mj])
            dv.append(-1.0 / b["vol"][fj][mj])
            if flows:
                # The physical flux is -a grad f, so the outward flux of node i
                # through this face point is -F (F = a S.grad f) and that of
                # node j is +F. Cell average of the flux vector:
                # sum (x_f - x_node) * outward / V
                pos_i = b["pos_i"][keep]
                pos_j = pos_i - b["edge"][keep]
                vi, vj = b["vol"][fi], b["vol"][fj]
                fR += [-pos_i[mi, 0] / vi[mi], pos_j[mj, 0] / vj[mj]]
                fZ += [-pos_i[mi, 1] / vi[mi], pos_j[mj, 1] / vj[mj]]
            # Owned with an evolving node
            owner_node = np.where(mi & mj, np.minimum(fi, fj), np.where(mi, fi, fj))
            owners.append(cells[owner_node])
            volume[y] = b["vol"]
            offset += nfp
            del b
    finally:
        bar.close()
        if executor is not None:
            executor.shutdown()
    n_fp_total = offset
    if not stats["checked"]:
        stats["max_re"] = None  # no check ran: not "stable"
    if stats["not_verified"]:
        stats["max_re"] = np.nan
        warnings.warn(
            f"stability not verified on {stats['not_verified']} planes", stacklevel=2
        )
    if stats["unstable"]:
        labels = ", ".join(str(y) for y in stats["unstable_planes"])
        max_re, beta = max(unstable_max)
        warnings.warn(
            f"Perpendicular operator still has growing modes on "
            f"{stats['unstable']} planes (planes {labels}; largest max Re = "
            f"{max_re:.2g} * norm, with beta = {beta:g})",
            stacklevel=2,
        )

    def build(r, c, v, n_rows):
        r, c, v = np.concatenate(r), np.concatenate(c), np.concatenate(v)
        keep = np.abs(v) > 1e-300
        return _csr(n_rows, r[keep], c[keep], v[keep])

    out = {
        "dagp_us_n_facepoints": n_fp_total,
        "dagp_us_facepoint_owner": np.concatenate(owners).astype(int),
    }
    for name in row_names:
        ptrs, cols, vals = row_mats.pop(name)
        out[f"dagp_us_{name}_rows"] = np.concatenate([np.zeros(1, dtype=int)] + ptrs)
        del ptrs
        out[f"dagp_us_{name}_columns"] = np.concatenate(cols)
        del cols
        out[f"dagp_us_{name}_weights"] = np.concatenate(vals)
        del vals
        out[f"dagp_us_{name}_ncols"] = total_cells
    cell_mats = {"div": dv}
    if flows:
        cell_mats.update(flowR=fR, flowZ=fZ)
    for name, v in cell_mats.items():
        out.update(
            _csr_vars(
                f"dagp_us_{name}", *build(dr, dc, v, total_cells), ncols=n_fp_total
            )
        )
    out["dagp_us_volume"] = grid.to3d(volume)
    return out, stats
