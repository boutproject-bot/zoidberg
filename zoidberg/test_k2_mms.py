"""MMS of the K2 parallel divergence with the B-weighted tube volume
(``tube_volume="B"``) in a field whose magnitude varies along the field
lines (T-099 / P-127)."""

import warnings
from typing import ClassVar

import numpy as np
from scipy.sparse import csr_matrix

from . import unstructured as us
from .field import MagneticField

L = 1.0  # periodic in x and z
LY = 2.0  # periodic in y
A_MOD, BZ = 0.3, 0.2
KX, KZ, KY = 2 * np.pi / L, 2 * np.pi / L, 2 * np.pi / LY
AX = A_MOD * KY / KX


class ModulatedField(MagneticField):
    """Cartesian, divergence-free, doubly periodic in (x, z):
    ``B_x = AX cos(kx x) cos(ky y)``, ``B_y = 1 + a sin(kx x) sin(ky y)``,
    ``B_z = c``, so ``|B|`` and ``B_y`` vary along the field lines."""

    attributes: ClassVar[dict] = {}

    def Bxfunc(self, x, z, y):
        return AX * np.cos(KX * x) * np.cos(KY * y) + 0.0 * z

    def Byfunc(self, x, z, y):
        return 1.0 + A_MOD * np.sin(KX * x) * np.sin(KY * y) + 0.0 * z

    def Bzfunc(self, x, z, y):
        return BZ + 0.0 * x + 0.0 * z


def _q(x, z, y):
    """Manufactured parallel flux density"""
    return 1.0 + 0.5 * np.sin(KX * x + 0.3) * np.cos(KZ * z) * np.cos(KY * y)


def _div_q_b(x, z, y):
    """Analytic div(q b) = B.grad(q/|B|) = (B.grad q)/|B| - q B.grad|B|/|B|^2"""
    sx, cx = np.sin(KX * x), np.cos(KX * x)
    sy, cy = np.sin(KY * y), np.cos(KY * y)
    s3, c3 = np.sin(KX * x + 0.3), np.cos(KX * x + 0.3)
    sz, cz = np.sin(KZ * z), np.cos(KZ * z)
    Bx = AX * cx * cy
    By = 1.0 + A_MOD * sx * sy
    Bz = BZ
    B = np.sqrt(Bx**2 + By**2 + Bz**2)
    # d/dx and d/dy of B_x, B_y (B_z constant, nothing depends on z)
    Bx_x, Bx_y = -AX * KX * sx * cy, -AX * KY * cx * sy
    By_x, By_y = A_MOD * KX * cx * sy, A_MOD * KY * sx * cy
    B_x = (Bx * Bx_x + By * By_x) / B
    B_y = (Bx * Bx_y + By * By_y) / B
    q = 1.0 + 0.5 * s3 * cz * cy
    q_x = 0.5 * KX * c3 * cz * cy
    q_z = -0.5 * KZ * s3 * sz * cy
    q_y = -0.5 * KY * s3 * cz * sy
    Bgrad_q = Bx * q_x + By * q_y + Bz * q_z
    Bgrad_B = Bx * B_x + By * B_y
    return Bgrad_q / B - q * Bgrad_B / B**2


def _errors(n, tube_volume):
    field = ModulatedField()
    pol = us.UnstructuredPoloidalGrid.slab(
        n,
        n,
        L,
        L,
        R0=0.0,
        Z0=0.0,
        jitter=0.2,
        jitter_dirs="rz",
        periodic_R=True,
        periodic_Z=True,
        seed=11 + n,
    )
    pol.use_centroid_dofs()
    ny = n
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid, data, stats = us.make_unstructured_grid(
            None,
            pol,
            field,
            ny=ny,
            Ly=LY,
            yperiodic=True,
            dirichlet_walls=False,
            k2=True,
            k2_tube_volume=tube_volume,
        )
    assert stats["k2"]["tube_volume"] == ("B" if tube_volume == "auto" else "dV")
    maps = us.trace_maps(grid, field)
    ys = grid.ycoords
    dy = LY / ny
    nc = int(data["total_cells"])
    cn = data["cell_number"][..., 0]
    dV = np.zeros(nc)
    dV[cn[cn >= 0]] = (data["dy"] * data["dagp_us_volume"])[..., 0][cn >= 0]
    out = {}
    for name, sign in (("forward", 1), ("backward", -1)):
        nl = int(data[f"n_{name}_legs"])
        D = csr_matrix(
            (
                data[f"k2_{name}_weights"],
                data[f"k2_{name}_columns"],
                data[f"k2_{name}_rows"],
            ),
            shape=(nc, nl),
        )
        legs = data[f"{name}_leg_interior_number"][..., 0][grid.node_x]
        # Periodic domain: every leg is interior
        assert np.all(legs >= 0)
        # Leg flux: q at the traced half point of the leg
        ql = np.zeros(nl)
        for j in range(ny):
            hR, hZ = maps[f"{name}_half_R"][j], maps[f"{name}_half_Z"][j]
            ql[legs[:, j]] = _q(hR, hZ, ys[j] + 0.5 * sign * dy)
        Dq = D @ ql
        err = np.concatenate(
            [
                Dq[cn[grid.node_x, j]] - _div_q_b(pol.dof[:, 0], pol.dof[:, 1], ys[j])
                for j in range(ny)
            ]
        )
        # Conservation: every column sums to zero with weights dV, so the
        # volume integral of D q vanishes (periodic domain)
        col = np.max(np.abs(D.T @ dV)) / (np.max(np.abs(D)) * np.max(dV))
        total = abs(dV @ Dq) / (np.abs(dV) @ np.abs(Dq))
        out[name] = (np.sqrt(np.mean(err**2)), col, total)
    return out


def _check(tube_volume):
    ns = (8, 12, 16)
    res = [_errors(n, tube_volume) for n in ns]
    for name in ("forward", "backward"):
        rms = np.array([r[name][0] for r in res])
        order = -np.polyfit(np.log(ns), np.log(rms), 1)[0]
        assert order >= 1.8, (name, rms, order)
        for r in res:
            assert r[name][1] < 1e-13, (name, r[name])
            assert r[name][2] < 1e-13, (name, r[name])


def test_k2_mms_B_tube_volume_varying_B():
    # Second-order convergence of div(q b) and exact conservation with the
    # B-weighted tube volume ("auto" chooses "B" here: B_y varies along the
    # field lines)
    _check("auto")

