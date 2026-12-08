"""Helpers shared by the unstructured-grid modules of zoidberg.

The other modules import these names with ``from .unstructured_common
import ...``, so each name is bound in every module that uses it. To patch
one of them (e.g. with ``monkeypatch.setattr``), patch it in every module
that imports it: a patch of one binding reaches only that module's callers.
For example, ``_fork_pool``, ``_csr`` and ``_csr_vars`` are bound in both
:mod:`zoidberg.unstructured_parallel` and :mod:`zoidberg.unstructured_perp`.
"""

import functools
import operator
import warnings

import numpy as np

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


class _NoBar:
    """Stands in for a progress bar that is off or unavailable."""

    def update(self, n=1):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@functools.cache
def _without_monitor(base):
    """``base`` (tqdm) without its monitor thread: a running thread when the
    worker processes are forked gives "multi-threaded fork" warnings (and
    deadlock risk)."""
    return type("_Bar", (base,), {"monitor_interval": 0})


def _progress(total, desc, enabled=True):
    """A progress bar of ``total`` steps with a short description on stderr
    (``tqdm``, if installed, ``enabled`` and ``total > 0``), else an object
    with the same ``update``/``close`` that does nothing. Use as a context
    manager. It never changes results."""
    if enabled and tqdm is not None and total > 0:
        return _without_monitor(tqdm)(total=total, desc=desc, leave=False)
    return _NoBar()


class StencilFallbackWarning(UserWarning):
    """Raised when a least-squares stencil has to drop to a lower order."""


def num_coefs(order):
    """Number of 2D monomials of total degree <= order."""
    return (order + 1) * (order + 2) // 2


def _reduced_extra(order, extra, n_nodes, what):
    """``extra`` reduced so that a fit of ``order`` with
    ``num_coefs(order) + extra`` nodes fits into a mesh of ``n_nodes``
    nodes (small meshes, e.g. the 1D test grids, cannot provide the full
    stencil: as many nodes as there are), with a warning about the
    ``what`` stencils"""
    if num_coefs(order) + extra > n_nodes:
        warnings.warn(
            f"{what} stencils reduced to {n_nodes} nodes "
            f"(mesh too small for num_coefs({order}) + {extra})",
            stacklevel=2,
        )
        extra = max(n_nodes - num_coefs(order), 0)
    return extra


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


def _drop_trees(pol):
    """Drop the search trees of the plane ``pol`` (of its unknowns and of
    its triangle centroids), which depend on the positions of the unknowns,
    the triangles and the scaling ``pol.h``."""
    pol._kdtree = None
    for attr in ("_centroid_tree", "_centroids", "_centroid_buckets"):
        if hasattr(pol, attr):
            delattr(pol, attr)


def _fork_supported():
    """Whether worker pools can be used: the ``fork`` start method exists and
    the platform is Linux (``fork`` is not safe on macOS)."""
    import multiprocessing
    import sys

    return sys.platform.startswith("linux") and (
        "fork" in multiprocessing.get_all_start_methods()
    )


def _require_fork(**counts):
    """Raise ``RuntimeError`` if one of the worker counts ``counts`` (e.g.
    ``processes=2``, ``trace_processes=None``) is above 1 and worker
    processes cannot be forked. The message names that argument; the
    entry points of the public functions call this before any work."""
    for name, count in counts.items():
        try:
            many = count is not None and operator.index(count) > 1
        except TypeError:
            continue  # invalid type: reported by the caller as before
        if many and not _fork_supported():
            raise RuntimeError(
                f"{name} > 1 needs the 'fork' start method (Linux); use {name}=1"
            )


def _fork_pool(processes):
    """A pool of ``processes`` forked worker processes. They inherit the
    data of this process as it is when the first task is submitted, so
    that e.g. a field-line tracer need not be pickled. Raises
    ``RuntimeError`` where ``fork`` cannot be used (not Linux)."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    _require_fork(processes=processes)
    return ProcessPoolExecutor(
        max_workers=processes, mp_context=multiprocessing.get_context("fork")
    )


def _tri_area_signed(t):
    """Signed areas of triangles ``t[..., 3, 2]``."""
    a = t[..., 1, :] - t[..., 0, :]
    b = t[..., 2, :] - t[..., 0, :]
    return 0.5 * (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])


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
        if (int(row_idx.max()) + 1) * n_cols >= 2**63:
            raise ValueError("_csr: too many rows times columns for a 64-bit key")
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


def is_cylindrical(field):
    """True for fields in cylindrical coordinates (y is the toroidal angle)."""
    return field.Rfunc(np.ones(1), np.zeros(1), 0.0) is not None
