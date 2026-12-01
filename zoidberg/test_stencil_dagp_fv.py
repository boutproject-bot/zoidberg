import numpy as np
import pytest

from . import poloidal_grid
from .stencil_dagp_fv import doit


@pytest.mark.parametrize("isSlab", [True, False])
def test_dagp_fv_volume_boundary_rows(monkeypatch, isSlab):
    # P-STRUCT-1: the x-boundary rows of dagp_fv_volume must be set, not
    # uninitialised memory. Poison np.empty so that unset values show up.
    empty = np.empty

    def poisoned_empty(*args, **kwargs):
        a = empty(*args, **kwargs)
        a.fill(np.nan)
        return a

    monkeypatch.setattr(np, "empty", poisoned_empty)

    pol = poloidal_grid.RectangularPoloidalGrid(
        nx=8, nz=6, Lx=0.05, Lz=0.05, Rcentre=5.0
    )
    vols = [doit([pol], isSlab=isSlab)["dagp_fv_volume"] for _ in range(2)]
    vol = vols[0]
    assert vol.shape == (8, 1, 6)
    assert vols[0].tobytes() == vols[1].tobytes()
    assert np.all(vol[0] == 0.0)
    assert np.all(vol[-1] == 0.0)
    assert np.all(np.isfinite(vol))
    assert np.all(vol[1:-1] > 0.0)
