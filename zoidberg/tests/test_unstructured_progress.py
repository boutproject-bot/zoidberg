"""Progress bars (tqdm, optional) of the unstructured grid generation."""

from typing import ClassVar

import numpy as np
import pytest

from .. import unstructured as us
from .. import unstructured_common as us_common
from ._test_unstructured_helpers import _layout_grid, _TiltedSlab, needs_fork


class FakeBar:
    """Stands in for ``tqdm``: records every bar."""

    bars: ClassVar[list] = []

    def __init__(self, total=None, desc=None, **kwargs):
        self.total, self.desc, self.n, self.closed = total, desc, 0, False
        FakeBar.bars.append(self)

    def update(self, n=1):
        self.n += n

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _build(**kwargs):
    grid = _layout_grid()
    data, _ = us.build_grid_data(grid, _TiltedSlab(), k2=True, **kwargs)
    return data


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]), err_msg=k)


def test_progress_does_not_change_results(monkeypatch):
    FakeBar.bars = []
    monkeypatch.setattr(us_common, "tqdm", FakeBar)
    on = _build(progress=True)
    shown = list(FakeBar.bars)
    off = _build(progress=False)
    assert len(FakeBar.bars) == len(shown)  # progress=False: no bar
    _assert_same(on, off)
    # Default: bars on
    _assert_same(on, _build())
    assert len(FakeBar.bars) == 2 * len(shown)


def test_progress_bars_count_their_steps(monkeypatch):
    FakeBar.bars = []
    monkeypatch.setattr(us_common, "tqdm", FakeBar)
    _build(progress=True)
    descs = [b.desc for b in FakeBar.bars]
    for d in ("tracing maps", "dagp", "K2 tracing", "K2 pairs"):
        assert d in descs
    for b in FakeBar.bars:
        assert b.closed or b.n == b.total
        assert b.n == b.total, b.desc


def test_works_without_tqdm(monkeypatch):
    # tqdm not importable: no bar, no error, the same results
    ref = _build(progress=False)
    monkeypatch.setattr(us_common, "tqdm", None)
    _assert_same(_build(progress=True), ref)


@needs_fork
def test_progress_in_worker_processes(monkeypatch):
    # The parent counts the finished tasks
    FakeBar.bars = []
    monkeypatch.setattr(us_common, "tqdm", FakeBar)
    on = _build(progress=True, processes=2)
    for b in FakeBar.bars:
        assert b.n == b.total, b.desc
    _assert_same(on, _build(progress=False))


def test_gmsh_planes_progress(monkeypatch):
    pytest.importorskip("gmsh")
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    outers = [(1.0 + 0.05 * j) * np.c_[np.cos(th), np.sin(th)] for j in range(3)]
    FakeBar.bars = []
    monkeypatch.setattr(us_common, "tqdm", FakeBar)
    on = us.gmsh_planes(outers, mesh_size=0.2, progress=True)
    descs = [b.desc for b in FakeBar.bars]
    assert descs[0] == "meshing planes" and set(descs) <= {
        "meshing planes",
        "re-meshing planes",
    }
    assert all(b.n == b.total for b in FakeBar.bars)
    shown = len(FakeBar.bars)
    off = us.gmsh_planes(outers, mesh_size=0.2, progress=False)
    assert len(FakeBar.bars) == shown
    for p, q in zip(on, off):
        np.testing.assert_array_equal(p.R, q.R)
        np.testing.assert_array_equal(p.triangles, q.triangles)


def test_suite_has_no_bars_by_default():
    # conftest.py: tqdm is replaced by None, also if it is installed
    assert isinstance(us_common._progress(3, "x"), us_common._NoBar)


@needs_fork
def test_real_tqdm_no_monitor_thread_no_fork_warning(monkeypatch):
    import threading
    import warnings

    tqdm = pytest.importorskip("tqdm.auto").tqdm
    monkeypatch.setattr(us_common, "tqdm", tqdm)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)  # multi-threaded fork
        on = _build(progress=True, processes=2)
    assert not any(t.name == "TqdmMonitor" for t in threading.enumerate())
    _assert_same(on, _build(progress=False))
