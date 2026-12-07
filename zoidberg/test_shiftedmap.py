import numpy as np
import pytest
from netCDF4 import Dataset

from . import shiftedmap

# A small single-null grid with 2 x guard cells on each side: interior
# x = 2..5, of which x = 2, 3 are inside the separatrix; inner leg
# y = 0..3, core y = 4..7, outer leg y = 8..11
NX, NY, MXG = 8, 12, 2
IXSEPS1, JYSEPS1_1, JYSEPS2_2 = 4, 3, 7


def shift_angle(x):
    return 2 * np.pi * (0.3 + 0.1 * x)


def write_single_null(path, jyseps2_1=6, jyseps1_2=6):
    x, y = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    variables = {
        "zShift": 0.4 * (x + 1) * y + 0.7 * np.sin(y * 2 * np.pi / NY + x),
        "dx": np.ones(x.shape),
        "dy": 0.5 + 0.02 * y,
        "g_22": 1 + 0.1 * x + 0.01 * y,
        "g22": 1 / (1 + 0.1 * x + 0.01 * y),
        "J": 1 + 0.05 * x + 0.02 * y**2,
        "Bxy": 2 + 0.1 * x - 0.05 * y,
        "Ni0": 1 + x + 0.1 * y,
    }
    with Dataset(path, "w") as d:
        d.createDimension("x", NX)
        d.createDimension("y", NY)
        d.setncattr("parallel_transform", "shiftedmetric")
        integers = {"nx": NX, "ny": NY, "ixseps1": IXSEPS1, "ixseps2": NX}
        integers |= {"jyseps1_1": JYSEPS1_1, "jyseps2_1": jyseps2_1}
        integers |= {"jyseps1_2": jyseps1_2, "jyseps2_2": JYSEPS2_2, "ny_inner": 6}
        for name, value in integers.items():
            d.createVariable(name, "i4")[...] = value
        d.createVariable("Bnorm", "f8")[...] = 2.5
        d.createVariable("ShiftAngle", "f8", ("x",))[...] = shift_angle(np.arange(NX))
        for name, value in variables.items():
            d.createVariable(name, "f8", ("x", "y"))[...] = value
    return variables


@pytest.fixture
def recast(tmp_path):
    """The recast grid (shuffled) as a dictionary, the structured
    variables, and the structured indices of the stored cells"""
    variables = write_single_null(tmp_path / "structured.nc")
    xs, ys = shiftedmap.recast(
        tmp_path / "structured.nc", tmp_path / "recast.nc", mxg=MXG, seed=4
    )
    with Dataset(tmp_path / "recast.nc") as d:
        grid = {name: var[...] for name, var in d.variables.items()}
        grid["parallel_transform"] = d.getncattr("parallel_transform")
        # BOUT++ reads grid fields as doubles
        for name, var in d.variables.items():
            if var.dimensions[:1] == ("x",):
                assert var.dtype == np.float64, name
    return grid, variables, xs, ys


def walk(grid, start, name, nsteps):
    """The cells reached from cell number ``start`` along ``name``
    (forward or backward), and the angles of the steps; stops at a target"""
    cells, angles = [start], []
    for _ in range(nsteps):
        nxt = int(grid[f"pmap_{name}_x"][cells[-1], 0])
        if nxt == grid["nx"]:
            break
        angles.append(grid[f"pmap_{name}_dzeta"][cells[-1], 0])
        cells.append(nxt)
    return cells, angles


def test_field_lines(recast):
    grid, variables, xs, ys = recast
    zshift = variables["zShift"]
    ncells = (NX - 2 * MXG) * NY
    assert grid["nx"] == ncells and grid["ny"] == 1
    cell = {(x, y): u for u, (x, y) in enumerate(zip(xs, ys))}
    for x in range(MXG, NX - MXG):
        if x >= IXSEPS1:
            # Scrape-off layer: from the inner to the outer target
            lines = {0: list(range(NY))}
        else:
            # Private flux region below the X-point, and the closed core
            legs = list(range(JYSEPS1_1 + 1)) + list(range(JYSEPS2_2 + 1, NY))
            lines = {0: legs, JYSEPS1_1 + 1: list(range(JYSEPS1_1 + 1, JYSEPS2_2 + 1))}
        for start, line in lines.items():
            closed = start == JYSEPS1_1 + 1 and x < IXSEPS1
            cells, angles = walk(grid, cell[x, start], "forward", len(line))
            reached = [int(ys[u]) for u in cells]
            assert reached == (line + [line[0]] if closed else line), (x, reached)
            # The angles add up along the line; once round the core they
            # give the twist
            expected = shift_angle(x) if closed else zshift[x, line[-1]] - zshift[x, 0]
            assert np.isclose(sum(angles), expected, rtol=0, atol=1e-12), x
            # Backward retraces the line
            back, _ = walk(grid, cells[-1], "backward", len(line))
            assert back == cells[::-1], x
    # Targets are outer boundaries, after the last y and before the first
    for name, end in (("forward", NY - 1), ("backward", 0)):
        target = grid[f"pmap_{name}_x"][:, 0] == ncells
        assert np.array_equal(target, ys == end)


def test_values(recast):
    grid, variables, xs, ys = recast
    assert grid["parallel_transform"] == "shiftedmap"
    assert grid["Bnorm"] == 2.5
    assert np.array_equal(grid["ShiftAngle"], np.zeros(len(xs)))
    assert np.array_equal(grid["d2x"][:, 0], np.zeros(len(xs)))
    assert np.array_equal(grid["Ni0"][:, 0], variables["Ni0"][xs, ys])
    g_22 = variables["g_22"]
    jxz = variables["J"] / np.sqrt(g_22)
    for name, face in (("forward", "yhigh"), ("backward", "ylow")):
        nxt = grid[f"pmap_{name}_x"][:, 0].astype(int)
        at_target = nxt == len(xs)
        nxt = np.where(at_target, np.arange(len(xs)), nxt)
        for component in ("dy", "g_22", "g22", "Bxy"):
            # The metric at the neighbour, the cell's own at a target
            there = variables[component][xs[nxt], ys[nxt]]
            assert np.array_equal(grid[f"{name}_{component}"][:, 0], there), component
        # The y faces of the field-aligned mesh: the area (here per dx dz)
        # that BOUT++ takes from By on FCI-like meshes equal to the mean of
        # J / sqrt(g_22)
        area = grid["By"][:, 0] / grid[f"By_cell_{face}"][:, 0] * jxz[xs, ys]
        mean = 0.5 * (jxz[xs, ys] + jxz[xs[nxt], ys[nxt]])
        assert np.allclose(area, mean, rtol=1e-14, atol=0), face
        # and g_22 there such that the heat flux of the FCI-like operator,
        # K area (difference) / (dy sqrt(g_22_face)), is the field-aligned
        # K J / g_22 (difference) / dy with the means of J, g_22 and dy
        J, dy = variables["J"], variables["dy"]
        fci = area / (dy[xs, ys] * np.sqrt(grid[f"g_22_cell_{face}"][:, 0]))
        aligned = (
            0.5
            * (J[xs, ys] + J[xs[nxt], ys[nxt]])
            / (0.5 * (g_22[xs, ys] + g_22[xs[nxt], ys[nxt]]))
            / (0.5 * (dy[xs, ys] + dy[xs[nxt], ys[nxt]]))
        )
        assert np.allclose(fci, aligned, rtol=1e-13, atol=0), face


def test_order_does_not_matter(tmp_path):
    write_single_null(tmp_path / "structured.nc")
    results = []
    for seed in (None, 11):
        xs, ys = shiftedmap.recast(
            tmp_path / "structured.nc", tmp_path / f"recast_{seed}.nc", seed=seed
        )
        with Dataset(tmp_path / f"recast_{seed}.nc") as d:
            nxt = d["pmap_forward_x"][:, 0].astype(int)
            dzeta = d["pmap_forward_dzeta"][:, 0]
        # The structured cell that each structured cell maps to, and the angle
        found = {}
        for u, (x, y) in enumerate(zip(xs, ys)):
            there = None if nxt[u] == len(xs) else (xs[nxt[u]], ys[nxt[u]])
            found[x, y] = (there, dzeta[u])
        results.append(found)
    assert results[0] == results[1]


def test_double_null_refused(tmp_path):
    write_single_null(tmp_path / "structured.nc", jyseps2_1=5, jyseps1_2=6)
    with pytest.raises(NotImplementedError, match="single null"):
        shiftedmap.recast(tmp_path / "structured.nc", tmp_path / "recast.nc")


def test_two_guard_cells(tmp_path):
    """myg = 2: the same cells in two rows, with the metric two steps along"""
    variables = write_single_null(tmp_path / "structured.nc")
    grids = {}
    for myg in (1, 2):
        xs, ys = shiftedmap.recast(
            tmp_path / "structured.nc",
            tmp_path / f"rows{myg}.nc",
            mxg=MXG,
            seed=4,
            myg=myg,
        )
        with Dataset(tmp_path / f"rows{myg}.nc") as d:
            grids[myg] = {
                name: np.asarray(var[...]) for name, var in d.variables.items()
            }
    one, two = grids[1], grids[2]
    ncells = len(xs)
    assert two["nx"] == ncells // 2 and two["ny"] == 2
    flat = {
        name: v.reshape((ncells, 1) + v.shape[2:])
        for name, v in two.items()
        if v.ndim >= 2
    }
    for name in ("forward", "backward"):
        # The neighbour's number in the list, from its place in the two rows
        target = flat[f"pmap_{name}_x"][:, 0] == ncells // 2
        number = 2 * flat[f"pmap_{name}_x"][:, 0] + flat[f"pmap_{name}_y"][:, 0]
        assert np.array_equal(target, one[f"pmap_{name}_x"][:, 0] == ncells)
        assert np.array_equal(number[~target], one[f"pmap_{name}_x"][:, 0][~target])
        # The metric two steps along: at the neighbour's neighbour, or at the
        # last cell before a target
        nxt = np.where(target, np.arange(ncells), number).astype(int)
        ends = target[nxt]
        second = np.where(ends, nxt, number[nxt]).astype(int)
        for component in ("dy", "g_22", "g22", "Bxy"):
            there = variables[component][xs[second], ys[second]]
            assert np.array_equal(flat[f"{name}_{component}_2"][:, 0], there), component
            assert f"{name}_{component}_2" not in one
    # Everything else is the same list
    for name, value in one.items():
        if np.ndim(value) >= 2 and not name.startswith("pmap_"):
            assert np.array_equal(flat[name], value), name

    with pytest.raises(ValueError, match="myg must be 1 or 2"):
        shiftedmap.recast(
            tmp_path / "structured.nc", tmp_path / "bad.nc", mxg=MXG, myg=3
        )


def test_radial_neighbours(tmp_path):
    """radial=True: neighbours in x, and the guard cells as boundary cells
    stored above the cell they bound"""
    variables = write_single_null(tmp_path / "structured.nc")
    xs, ys = shiftedmap.recast(
        tmp_path / "structured.nc", tmp_path / "radial.nc", mxg=MXG, seed=4, radial=True
    )
    with Dataset(tmp_path / "radial.nc") as d:
        grid = {name: np.asarray(var[...]) for name, var in d.variables.items()}
    ninterior = (NX - 2 * MXG) * NY
    ncells = ninterior + 2 * NY
    assert len(xs) == ncells and grid["nx"] == ncells // 2 and grid["ny"] == 2
    flat = {
        name: v.reshape((ncells,) + v.shape[2:])
        for name, v in grid.items()
        if v.ndim >= 2
    }
    cell = {(x, y): u for u, (x, y) in enumerate(zip(xs, ys))}
    # Every cell of the domain and one layer of guard cells on each side, once
    expected = {(x, y) for x in range(MXG - 1, NX - MXG + 1) for y in range(NY)}
    assert set(cell) == expected

    boundary = flat["xmap_boundary"].astype(int)
    for u, (x, y) in enumerate(zip(xs, ys)):
        guard = x < MXG or x >= NX - MXG
        if not guard:
            assert boundary[u] == 0
        elif x >= NX - MXG:
            assert boundary[u] == 3
        else:
            closed = JYSEPS1_1 < y <= JYSEPS2_2
            assert boundary[u] == (1 if closed else 2)
        for name, step in (("inner", -1), ("outer", 1)):
            there = (x + step, y)
            number = 2 * int(flat[f"xmap_{name}_x"][u]) + int(flat[f"xmap_{name}_y"][u])
            if there in cell:
                assert number == cell[there], (x, y, name)
            else:
                assert flat[f"xmap_{name}_x"][u] == -1, (x, y, name)
        if guard:
            # Stored above the cell it bounds, with its own values, and no
            # neighbour along the field
            bounded = (MXG, y) if x < MXG else (NX - MXG - 1, y)
            assert u % 2 == 1 and cell[bounded] == u - 1
            for name in ("forward", "backward"):
                assert flat[f"pmap_{name}_x"][u] == ncells // 2
                assert flat[f"{name}_g_22"][u] == variables["g_22"][x, y]
        assert flat["J"][u] == variables["J"][x, y]
    # The cells of the domain keep their neighbours along the field
    for name, end in (("forward", NY - 1), ("backward", 0)):
        target = flat[f"pmap_{name}_x"] == ncells // 2
        assert np.array_equal(target, (ys == end) | (boundary > 0))

    with pytest.raises(ValueError, match="radial=True needs x guard cells"):
        shiftedmap.recast(
            tmp_path / "structured.nc", tmp_path / "bad.nc", mxg=0, radial=True
        )
