"""Equal node counts in ``from_gmsh``: fallback to gmsh's initial mesh.

The re-meshing with embedded points (``n_nodes``) uses gmsh's Delaunay
algorithm, which can insert an extra node in triangles with three wall nodes
(narrow tongues, acute corners). Then the re-meshing is repeated with
``Mesh.Algorithm 3`` (initial mesh only: boundary and embedded nodes). If
that also misses the count, the missing nodes are added at the centroids of
the largest triangles of the first-pass mesh.
"""

import numpy as np
import pytest

from .. import unstructured as us

pytest.importorskip("gmsh")

P = us.UnstructuredPoloidalGrid

H = 0.05
KW = {
    "mesh_size": H,
    "n_outer": 132,
    "n_inner": 51,
    "polygon": True,
    "centroid_dofs": False,
}
ADD = 345


def _circle(radius, n):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return radius * np.c_[np.cos(th), np.sin(th)]


def _tongue_outer(w0=0.0953, length=0.1832, nside=7, n=96):
    """96-gon of radius 1 with a tapered tongue at theta = pi."""
    c = _circle(1.0, n)
    k = n // 2
    x = -1 - np.linspace(0, length, nside)[1:]
    half = w0 / 2 * (1 - np.linspace(0, 1, nside)[1:]) ** 1.5 + 1e-3
    up = np.c_[x, half]
    lo = np.c_[x, -half][::-1]
    return np.vstack([c[:k], [[-1.0, w0 / 2]], up, lo, [[-1.0, -w0 / 2]], c[k + 1 :]])


INNER = _circle(0.4, 48)


@pytest.fixture
def gmsh_calls(monkeypatch):
    """Record the algorithm and embedded-point count of every gmsh meshing."""
    calls = []
    orig = us._gmsh_mesh

    def wrapper(*args, **kwargs):
        calls.append((kwargs.get("algorithm", 5), kwargs.get("embed") is not None))
        return orig(*args, **kwargs)

    monkeypatch.setattr(us, "_gmsh_mesh", wrapper)
    return calls


def test_tongue_extra_node_uses_initial_mesh_fallback(gmsh_calls):
    outer = _tongue_outer()
    base = P.from_gmsh(outer, INNER, **KW)
    n_base = base.n_nodes
    assert gmsh_calls == [(5, False)]
    gmsh_calls.clear()

    grid = P.from_gmsh(outer, INNER, n_nodes=n_base + ADD, **KW)
    assert grid.n_nodes == n_base + ADD
    assert len(grid.walls[0]) == 51 and len(grid.walls[1]) == 132
    # The Delaunay re-meshing gave one node too many, so the initial mesh was
    # used. If gmsh no longer inserts the node this fails: find a new case.
    if gmsh_calls == [(5, False), (5, True)]:
        pytest.skip(
            "gmsh's Delaunay re-meshing no longer inserts the extra node of "
            "this geometry: the fallback is covered by "
            "test_fallback_forced_by_patched_gmsh; find a new reproducer"
        )
    assert gmsh_calls == [(5, False), (5, True), (3, True)]
    # Every first-pass interior node is kept
    interior = base.R[len(base.walls[0]) : base.n_nodes - len(base.walls[1])]
    interior = np.c_[interior, base.Z[len(base.walls[0]) : base.n_nodes - 132]]
    nodes = {tuple(np.round(p, 9)) for p in np.c_[grid.R, grid.Z]}
    assert all(tuple(np.round(p, 9)) in nodes for p in interior)
    # Consistent counter-clockwise orientation
    t = grid.triangles
    x, z = grid.R[t], grid.Z[t]
    area2 = (x[:, 1] - x[:, 0]) * (z[:, 2] - z[:, 0]) - (x[:, 2] - x[:, 0]) * (
        z[:, 1] - z[:, 0]
    )
    assert np.all(area2 > 0) or np.all(area2 < 0)


def test_n_nodes_equal_to_own_count_unchanged(gmsh_calls):
    outer = _tongue_outer()
    n_base = P.from_gmsh(outer, INNER, **KW).n_nodes
    gmsh_calls.clear()
    grid = P.from_gmsh(outer, INNER, n_nodes=n_base, **KW)
    assert grid.n_nodes == n_base
    assert gmsh_calls == [(5, False)]


def test_disc_without_tongue_no_fallback(gmsh_calls):
    outer = _circle(1.0, 96)
    n_base = P.from_gmsh(outer, INNER, **KW).n_nodes
    gmsh_calls.clear()
    grid = P.from_gmsh(outer, INNER, n_nodes=n_base + ADD, **KW)
    assert grid.n_nodes == n_base + ADD
    assert gmsh_calls == [(5, False), (5, True)]


def test_fallback_forced_by_patched_gmsh(monkeypatch):
    # The Delaunay re-meshing returns one node too many (patched, whatever
    # gmsh does): the initial mesh (algorithm 3) is used and gives the count
    outer = _circle(1.0, 96)
    n_base = P.from_gmsh(outer, INNER, **KW).n_nodes
    calls = []
    orig = us._gmsh_mesh

    def wrapper(*args, **kwargs):
        pts, tri, wall_nodes = orig(*args, **kwargs)
        calls.append(kwargs.get("algorithm", 5))
        if kwargs.get("embed") is not None and kwargs.get("algorithm", 5) == 5:
            pts = np.vstack([pts, pts[-1] + 1e-3])  # one node too many
        return pts, tri, wall_nodes

    monkeypatch.setattr(us, "_gmsh_mesh", wrapper)
    grid = P.from_gmsh(outer, INNER, n_nodes=n_base + ADD, **KW)
    assert grid.n_nodes == n_base + ADD
    assert calls == [5, 5, 3]

    # Still wrong after the fallback: split the largest triangles of the
    # first-pass mesh, which is exact and keeps every first-pass node

    def short(*args, **kwargs):
        pts, tri, wall_nodes = orig(*args, **kwargs)
        if kwargs.get("embed") is not None:
            pts = pts[:-1]  # one node too few, also with algorithm 3
        return pts, tri, wall_nodes

    monkeypatch.setattr(us, "_gmsh_mesh", short)
    grid = P.from_gmsh(outer, INNER, n_nodes=n_base + ADD, **KW)
    assert grid.n_nodes == n_base + ADD
    assert len(grid.walls[0]) == 51 and len(grid.walls[1]) == 132
