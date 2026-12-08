"""Field-line tracing gives bitwise identical results (chunking, worker
processes, speed-ups)."""

import numpy as np
import pytest

from ._test_unstructured_helpers import needs_fork


def _bits(a):
    a = np.asarray(a, dtype=float)
    return a.shape, np.ascontiguousarray(a).view(np.int64).tolist()


@pytest.fixture
def geqdsk_field(tmp_path):
    pytest.importorskip("freeqdsk")
    from freeqdsk import geqdsk

    import zoidberg

    nr, nz = 33, 45
    rleft, rdim, zmid, zdim = 0.6, 0.5, 0.0, 1.4
    R, Z = np.meshgrid(
        np.linspace(rleft, rleft + rdim, nr),
        np.linspace(zmid - zdim / 2, zmid + zdim / 2, nz),
        indexing="ij",
    )
    psi = (R - 0.85) ** 2 + 0.7 * Z**2 + 0.05 * np.sin(5 * R) * Z
    theta = np.linspace(0, 2 * np.pi, 40)
    data = {
        "nx": nr,
        "ny": nz,
        "rdim": rdim,
        "zdim": zdim,
        "rcentr": 0.85,
        "rleft": rleft,
        "zmid": zmid,
        "rmagx": 0.85,
        "zmagx": 0.0,
        "simagx": 0.0,
        "sibdry": 0.04,
        "bcentr": 1.4,
        "cpasma": 2e5,
        "fpol": np.linspace(1.2, 1.19, nr),
        "pres": np.linspace(1e4, 0.0, nr),
        "ffprime": np.zeros(nr),
        "pprime": np.zeros(nr),
        "psi": psi,
        "qpsi": np.linspace(1.0, 4.0, nr),
        "rbdry": 0.85 + 0.2 * np.cos(theta),
        "zbdry": 0.24 * np.sin(theta),
        "rlim": 0.85 + 0.24 * np.cos(theta),
        "zlim": 0.65 * np.sin(theta),
    }
    gfile = tmp_path / "test.geqdsk"
    with open(gfile, "w") as f:
        geqdsk.write(data, f)
    return zoidberg.field.GEQDSK(str(gfile))


def test_geqdsk_field_bitwise(geqdsk_field):
    """Bx and Bz from the precomputed derivative splines are bitwise equal
    to psi_func(..., dx/dy=1, grid=False), inside and outside the spline
    domain, for scalar, 1-D and 2-D input"""
    f = geqdsk_field
    rng = np.random.default_rng(1)
    x = rng.uniform(f.rmin - 0.05, f.rmax + 0.05, 3000)
    z = rng.uniform(f.zmin - 0.05, f.zmax + 0.05, 3000)
    tx, ty = f.psi_func.get_knots()
    n = min(len(tx), len(ty))
    x = np.concatenate([x, tx[:n]])
    z = np.concatenate([z, ty[:n]])
    m = (len(x) // 3) * 3
    cases = ((x, z), (x[:m].reshape(3, -1), z[:m].reshape(3, -1)), (x[5], z[5]))
    for X, Z in cases:
        assert _bits(f.Bxfunc(X, Z, 0.0)) == _bits(
            -f.psi_func(X, Z, dy=1, grid=False) / X
        )
        assert _bits(f.Bzfunc(X, Z, 0.0)) == _bits(
            f.psi_func(X, Z, dx=1, grid=False) / X
        )


@needs_fork
def test_trace_maps_processes_bitwise():
    """trace_maps with worker processes gives the same bits as on one
    process (more than 1000 nodes per plane, so that the tracer chunks)"""
    import zoidberg
    from zoidberg import unstructured as us

    class Swirl(zoidberg.field.MagneticField):
        def Bxfunc(self, x, z, phi):
            return 0.3 * np.sin(3 * z + phi)

        def Bzfunc(self, x, z, phi):
            return 0.2 * np.cos(2 * x - phi) + 0.1 * x

    pol = us.UnstructuredPoloidalGrid.slab(
        40,
        30,
        1.0,
        1.0,
        R0=1.5,
        jitter=0.2,
        periodic_R=False,
        periodic_Z=True,
        seed=5,
    )
    grid = us.UnstructuredGrid(pol, np.linspace(0, 1.2, 3, endpoint=False), 1.2)
    field = Swirl()
    one = us.trace_maps(grid, field)
    two = us.trace_maps(grid, field, processes=2)
    assert sorted(one) == sorted(two)
    for key in one:
        assert one[key].dtype == two[key].dtype
        assert _bits(one[key]) == _bits(two[key]), key
