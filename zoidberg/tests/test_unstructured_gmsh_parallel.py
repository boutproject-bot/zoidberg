"""``gmsh_planes(processes=N)``: planes meshed in forked worker processes.

The planes are identical for any number of processes, errors of a worker
name the plane (or, if a worker dies, the unfinished planes), and no worker
is left behind.
"""

import multiprocessing
import os
from concurrent.futures.process import BrokenProcessPool
from typing import ClassVar

import numpy as np
import pytest

from .. import unstructured as us
from .. import unstructured_common as us_common
from ._test_unstructured_helpers import _curved_annulus, needs_fork
from .test_unstructured_gmsh_nodes import INNER, KW, _circle, _tongue_outer

pytest.importorskip("gmsh")

H = 1 / 16


def _annuli(shifts=(0.0, 0.03, 0.06, 0.09, 0.12)):
    pairs = [_curved_annulus(s) for s in shifts]
    return [o for o, _ in pairs], [i for _, i in pairs]


def _assert_identical(a, b):
    assert len(a) == len(b)
    for p, q in zip(a, b):
        assert p.n_nodes == q.n_nodes
        for x, y in zip(
            (p.R, p.Z, p.triangles, *p.walls), (q.R, q.Z, q.triangles, *q.walls)
        ):
            np.testing.assert_array_equal(x, y)


@pytest.fixture
def gmsh_calls(monkeypatch):
    """Record the embedded-point flag and algorithm of every meshing in this
    process"""
    calls = []
    orig = us._gmsh_mesh

    def wrapper(*args, **kwargs):
        calls.append((kwargs.get("algorithm", 5), kwargs.get("embed") is not None))
        return orig(*args, **kwargs)

    monkeypatch.setattr(us, "_gmsh_mesh", wrapper)
    return calls


@needs_fork
def test_processes_identical(gmsh_calls):
    outers, inners = _annuli()
    serial = us.gmsh_planes(outers, inners, mesh_size=H, progress=False)
    # Some planes are re-meshed (embedded nodes), so both passes are tested
    assert any(embed for _, embed in gmsh_calls)
    gmsh_calls.clear()
    two = us.gmsh_planes(outers, inners, mesh_size=H, processes=2, progress=False)
    assert gmsh_calls == []  # the meshing ran in the workers
    _assert_identical(serial, two)
    # More processes than planes, and a single plane
    _assert_identical(
        serial, us.gmsh_planes(outers, inners, mesh_size=H, processes=8, progress=False)
    )
    one = {"mesh_size": H, "progress": False}
    _assert_identical(
        us.gmsh_planes(outers[:1], inners[:1], **one),
        us.gmsh_planes(outers[:1], inners[:1], processes=2, **one),
    )


def test_processes_one_creates_no_process(monkeypatch):
    def no_pool(processes):
        raise AssertionError("a pool was created")

    monkeypatch.setattr(us_common, "_fork_pool", no_pool)
    outers, inners = _annuli((0.0, 0.05))
    us.gmsh_planes(outers, inners, mesh_size=H, processes=1, progress=False)


@needs_fork
def test_tongue_fallback_in_worker(gmsh_calls):
    # The tongue (see test_unstructured_gmsh_nodes) next to a plane that
    # needs more nodes: the re-meshing of the tongue plane uses the
    # initial-mesh fallback, here inside a worker
    outers = [_circle(1.0, 96), _tongue_outer(), _circle(1.02, 96)]
    inners = [INNER] * 3
    kw = {"mesh_size": KW["mesh_size"], "polygon": True, "progress": False}
    serial = us.gmsh_planes(outers, inners, **kw)
    if (3, True) not in gmsh_calls:
        pytest.skip("this geometry no longer triggers the initial-mesh fallback")
    two = us.gmsh_planes(outers, inners, processes=2, **kw)
    _assert_identical(serial, two)
    assert len({p.n_nodes for p in two}) == 1


@needs_fork
def test_forced_fallback_runs_in_worker(monkeypatch, tmp_path):
    # Whatever gmsh does: the Delaunay re-meshing returns one node too many,
    # the fallback (algorithm 3) is called, in a worker process
    marker = tmp_path / "fallback.txt"
    orig = us._gmsh_mesh

    def wrapper(*args, **kwargs):
        pts, tri, wall_nodes = orig(*args, **kwargs)
        if kwargs.get("embed") is not None:
            if kwargs.get("algorithm", 5) == 5:
                pts = np.vstack([pts, pts[-1] + 1e-3])
            else:
                with open(marker, "a") as f:
                    f.write(f"{os.getpid()}\n")
        return pts, tri, wall_nodes

    monkeypatch.setattr(us, "_gmsh_mesh", wrapper)
    outers, inners = _annuli((0.0, 0.05, 0.1))
    kw = {"mesh_size": H, "progress": False}
    serial = us.gmsh_planes(outers, inners, **kw)
    n_serial = len(marker.read_text().split())
    assert n_serial >= 1
    assert set(marker.read_text().split()) == {str(os.getpid())}
    marker.unlink()
    two = us.gmsh_planes(outers, inners, processes=2, **kw)
    pids = set(marker.read_text().split())
    assert len(marker.read_text().split()) == n_serial
    assert pids and str(os.getpid()) not in pids
    _assert_identical(serial, two)


def _raising_mesh(monkeypatch, outers, bad, exc):
    """_gmsh_mesh that raises ``exc`` for the plane ``bad`` (worker
    processes inherit the patch)"""
    orig = us._gmsh_mesh

    def wrapper(loops, *args, **kwargs):
        if np.array_equal(loops[0], outers[bad]):
            raise exc
        return orig(loops, *args, **kwargs)

    monkeypatch.setattr(us, "_gmsh_mesh", wrapper)


@pytest.mark.parametrize("processes", [1, pytest.param(2, marks=needs_fork)])
def test_worker_error_names_plane(monkeypatch, processes):
    outers, inners = _annuli()
    _raising_mesh(monkeypatch, outers, 3, RuntimeError("gmsh broke"))
    with pytest.raises(RuntimeError, match="gmsh broke") as info:
        us.gmsh_planes(outers, inners, mesh_size=H, processes=processes, progress=False)
    assert type(info.value) is RuntimeError
    notes = getattr(info.value, "__notes__", [])
    assert any("plane 3 failed" in n for n in notes), notes
    assert multiprocessing.active_children() == []


@needs_fork
def test_worker_dies_names_unfinished_planes(monkeypatch):
    outers, inners = _annuli()
    parent = os.getpid()
    orig = us._gmsh_mesh

    def wrapper(loops, *args, **kwargs):
        if os.getpid() != parent and np.array_equal(loops[0], outers[4]):
            os._exit(3)
        return orig(loops, *args, **kwargs)

    monkeypatch.setattr(us, "_gmsh_mesh", wrapper)
    with pytest.raises(BrokenProcessPool) as info:
        us.gmsh_planes(outers, inners, mesh_size=H, processes=2, progress=False)
    msg = str(info.value)
    assert "unfinished" in msg and "worker" in msg
    named = eval(msg[msg.index("[") : msg.index("]") + 1])
    # The plane that died is unfinished; no finished plane is named
    assert 4 in named and named == sorted(set(named))
    assert multiprocessing.active_children() == []


class _Bar:
    """tqdm stand-in: records the process of every update"""

    bars: ClassVar[list] = []

    def __init__(self, total=None, desc=None, **kwargs):
        self.total, self.desc, self.n, self.pids = total, desc, 0, []
        _Bar.bars.append(self)

    def update(self, n=1):
        self.n += n
        self.pids.append(os.getpid())

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@needs_fork
def test_progress_counts_planes_in_parent(monkeypatch, capfd):
    outers, inners = _annuli()
    _Bar.bars = []
    monkeypatch.setattr(us_common, "tqdm", _Bar)
    planes = us.gmsh_planes(outers, inners, mesh_size=H, processes=2)
    first, *rest = _Bar.bars
    assert (first.desc, first.total, first.n) == ("meshing planes", 5, 5)
    assert len({p.n_nodes for p in planes}) == 1
    assert len(rest) == 1 and rest[0].desc == "re-meshing planes"
    assert 1 <= rest[0].total < 5  # only the planes below the target
    for b in _Bar.bars:
        assert b.n == b.total
        assert set(b.pids) == {os.getpid()}  # the parent counts, not the workers
    out, err = capfd.readouterr()
    assert (out, err) == ("", "")  # no output from the workers either


@pytest.mark.parametrize("processes", [0, -1, 2.5, "2", None])
def test_processes_validation(processes):
    outers, inners = _annuli((0.0, 0.05))
    error = ValueError if isinstance(processes, int) else TypeError
    with pytest.raises(error, match="at least 1|integer"):
        us.gmsh_planes(outers, inners, mesh_size=H, processes=processes)


@needs_fork
def test_processes_numpy_int_accepted():
    outers, inners = _annuli((0.0, 0.05))
    a = us.gmsh_planes(outers, inners, mesh_size=H, progress=False)
    b = us.gmsh_planes(
        outers, inners, mesh_size=H, processes=np.int64(2), progress=False
    )
    _assert_identical(a, b)


def test_no_fork_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    outers, inners = _annuli((0.0, 0.05))
    with pytest.raises(RuntimeError, match="fork"):
        us.gmsh_planes(outers, inners, mesh_size=H, processes=2)
    # one process never forks
    us.gmsh_planes(outers, inners, mesh_size=H, processes=1, progress=False)


def test_remesh_reuses_first_pass(gmsh_calls):
    # The re-meshing starts from the first meshing of the plane: gmsh meshes
    # every plane once without embedded nodes, and no plane twice
    outers, inners = _annuli()
    planes = us.gmsh_planes(
        outers, inners, mesh_size=H, centroid_dofs=False, progress=False
    )
    assert gmsh_calls.count((5, False)) == len(outers)
    n_remeshed = sum(embed for _, embed in gmsh_calls)
    assert n_remeshed >= 1
    # The same planes as from_gmsh(n_nodes=...), which meshes twice
    target = planes[0].n_nodes
    n_out = int(np.ceil(max(us._curve_length(c) for c in outers) / H))
    n_in = int(np.ceil(max(us._curve_length(c) for c in inners) / H))
    for o, i, plane in zip(outers, inners, planes):
        ref = us.UnstructuredPoloidalGrid.from_gmsh(
            o,
            i,
            mesh_size=H,
            n_outer=n_out,
            n_inner=n_in,
            n_nodes=target,
            centroid_dofs=False,
        )
        _assert_identical([ref], [plane])
