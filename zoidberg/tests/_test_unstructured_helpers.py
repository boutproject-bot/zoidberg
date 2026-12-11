"""Helpers shared by the tests of the unstructured-grid modules."""

import numpy as np
import pytest

from .. import field as zbfield
from .. import unstructured as us
from .. import unstructured_common as _us_common


def periodic_slab(n=12, jitter=0.2, seed=3, **kwargs):
    return us.UnstructuredPoloidalGrid.slab(
        n,
        n,
        1.0,
        1.0,
        R0=0.0,
        Z0=0.0,
        jitter=jitter,
        jitter_dirs="rz",
        periodic_R=True,
        periodic_Z=True,
        seed=seed,
        **kwargs,
    )


def strip(nR=8, nZ=16, seed=5):
    # Same shape as the BOUT-dev MMS grids: few fixed R layers, periodic Z
    return us.UnstructuredPoloidalGrid.slab(
        nR,
        nZ,
        0.1,
        1.0,
        R0=-0.05,
        Z0=0.0,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=seed,
    )


def wall_slab():
    # 9 x 8 nodes on R in [1.5, 2.5], nodes on both walls (8 each),
    # periodic in Z
    return us.UnstructuredPoloidalGrid.slab(
        9,
        8,
        1.0,
        1.0,
        R0=1.5,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=3,
        r_on_walls=True,
    )


def jittered_planes(n, count):
    # count different n x n planes, jittered in Z
    return [
        us.UnstructuredPoloidalGrid.slab(
            n, n, 1.0, 1.0, jitter=0.2, jitter_dirs="z", seed=20 + j
        )
        for j in range(count)
    ]


def _curved_annulus(shift=0.0, n=200):
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    outer = np.column_stack(
        (2.0 + 0.45 * np.cos(th) + 0.04 * np.cos(3 * th), (0.38 + shift) * np.sin(th))
    )
    inner = np.column_stack(
        (2.05 + shift + 0.15 * np.cos(th), 0.02 + 0.12 * np.sin(th))
    )
    return outer, inner


def euler_characteristic(pol):
    """V - E + F of a plane (1 for a disc, 0 on a torus or an annulus)."""
    edges = set()
    for t in pol.triangles:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edges.add((min(a, b), max(a, b)))
    return pol.n_nodes - len(edges) + len(pol.triangles)


def assert_same_data(a, b, label=None):
    """The dicts of grid data ``a`` and ``b`` have the same keys and bit for
    bit equal values (dtype, shape and bytes)."""
    assert a.keys() == b.keys(), label
    for key in a:
        x, y = np.asarray(a[key]), np.asarray(b[key])
        same = x.dtype == y.dtype and x.shape == y.shape
        assert same and x.tobytes() == y.tobytes(), (label, key)


def _csr_from(data, name, shape):
    from scipy.sparse import csr_matrix

    return csr_matrix(
        (data[f"{name}_weights"], data[f"{name}_columns"], data[f"{name}_rows"]),
        shape=shape,
    )


class _TiltedSlab(zbfield.Slab):
    # Constant B_R: field lines cross the walls, also those of the wall nodes
    def __init__(self):
        super().__init__(By=1.0, Bz=0.05, Bzprime=0.0)

    def Bxfunc(self, x, z, phi):
        return np.full(np.shape(x), 0.4)


def _layout_grid(multiple_of=4, dirichlet_walls=True, **kwargs):
    # 9 x 8 nodes, Dirichlet walls at R = 1.5 (8 nodes) and R = 2.5 (8 nodes)
    pol = wall_slab()
    pol.walls = (
        np.flatnonzero(np.isclose(pol.R, 1.5)),
        np.flatnonzero(np.isclose(pol.R, 2.5)),
    )
    return us.UnstructuredGrid(
        pol,
        np.linspace(0, 2 * np.pi, 4, endpoint=False),
        2 * np.pi,
        dirichlet_walls=dirichlet_walls,
        multiple_of=multiple_of,
        **kwargs,
    )


needs_fork = pytest.mark.skipif(
    not _us_common._fork_supported(),
    reason="processes > 1 needs the 'fork' start method (Linux)",
)
