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


# A mesh given by faces: NR flux tubes of NP cells each between two targets.
# The field runs along p. Tube 0 is at the core boundary. Stored as a
# flat-cell grid file: the cells, then one ghost cell per boundary face.
NR, NP = 3, 4


def write_faces(
    path,
    shuffle=None,
    extra_wall=0.0,
    branch=False,
    no_conduction=None,
    outer_wall=False,
    crossing=0.0,
    polygons=False,
):
    """Returns the variables written, and the cell numbers [r, p]. With
    ``polygons`` the cells are quadrilaterals that share their vertices
    (skewed, of different sizes), with the vertices of each cell; the
    geometry of the faces and the cell centres follow from them"""
    rng = np.random.default_rng(7)
    ncells = NR * NP
    order = np.arange(ncells) if shuffle is None else shuffle
    cells = order.reshape(NR, NP)
    faces = []  # L, R, kind, flux, kpar, tperp, tiso
    ends = []  # the two vertices of each face, (r, p) on the grid of vertices
    ghosts = []

    def ghost(kind):
        ghosts.append(kind)
        return ncells + len(ghosts) - 1

    for r in range(NR):
        for p in range(NP):
            c = cells[r, p]
            flux = 0.3 + 0.1 * r  # the same along a tube
            if p + 1 < NP:
                # Along the field; the faces are not normal to the flux
                # surfaces, so they also carry flow across the field
                faces.append(
                    (
                        c,
                        cells[r, p + 1],
                        0,
                        flux,
                        0.0 if (r, p) == no_conduction else 2.0 + r + p,
                        0.15 + 0.05 * p,
                        0.4 + 0.1 * p,
                    )
                )
            else:
                faces.append((c, ghost(2), 2, flux, 0.0, 0.0, 0.0))
            ends.append(((r, p + 1), (r + 1, p + 1)))
            if p == 0:
                # The field enters through this wall face: negative flux from L to R
                faces.append((c, ghost(2), 2, -flux, 0.0, 0.0, 0.0))
                ends.append(((r, 0), (r + 1, 0)))
            if r + 1 < NR:
                t = 1.0 + 0.2 * r + 0.3 * p
                faces.append((cells[r + 1, p], c, 0, 0.0, 0.0, t, 1.5 * t))
                ends.append(((r + 1, p), (r + 1, p + 1)))
            if r == 0:
                faces.append((c, ghost(1), 1, 0.0, 0.0, 0.7 + 0.1 * p, 0.9 + 0.1 * p))
                ends.append(((0, p), (0, p + 1)))
    assert not polygons or len(ends) == len(faces), "polygons: the plain layout only"
    if outer_wall:
        # A wall along the outermost flux surface: the field does not cross it
        for p in range(NP):
            faces.append((cells[NR - 1, p], ghost(2), 2, 0.0, 0.0, 0.0, 0.0))
    if extra_wall > 0.0:
        # Cell [1, 1] also touches the wall on the side the field leaves through
        faces.append((cells[1, 1], ghost(2), 2, extra_wall, 0.0, 0.0, 0.0))
    if branch:
        # A second cell on the outer side of cell [0, 2]
        faces.append((cells[0, 2], cells[2, 2], 0, 0.0, 0.0, 1.0, 1.0))
    if crossing > 0.0:
        # The field also leaves cell [0, 1] into cell [1, 2]: two cells on
        # one side along the field
        faces.append((cells[0, 1], cells[1, 2], 0, crossing, 1.0, 0.1, 0.2))
    nall = ncells + len(ghosts)
    r_of = np.zeros(nall, int)
    r_of[cells.ravel()] = np.repeat(np.arange(NR), NP)
    v = {
        "us_kind": np.concatenate([np.zeros(ncells, int), ghosts]),
        "us_vol": np.concatenate([0.5 + rng.random(ncells), np.zeros(len(ghosts))]),
        "us_B": 1.5 + rng.random(nall),
        "us_Bt": 1.2 + 0.2 * rng.random(nall),
        "us_R": 0.8 + 0.3 * rng.random(nall),
        "us_Z": rng.random(nall),
        "us_psi": 0.1 * r_of + 0.01 * rng.random(nall),
    }
    names = ("L", "R", "kind", "flux", "kpar", "tperp", "tiso")
    for k, name in enumerate(names):
        v[f"us_face_{name}"] = np.array([f[k] for f in faces])
    v["us_face_B"] = 1.5 + rng.random(len(faces))
    # Surface area of each face: larger than the flux-tube area, flux / B
    tube = np.abs(v["us_face_flux"]) / v["us_face_B"]
    v["us_face_area"] = np.where(tube > 0, tube * (1 + 9 * rng.random(len(faces))), 0.1)
    # Geometry of the faces and the direction of the poloidal field
    angle = 2 * np.pi * rng.random(len(faces))
    v["us_face_nR"], v["us_face_nZ"] = np.cos(angle), np.sin(angle)
    v["us_face_length"] = 0.1 + 0.2 * rng.random(len(faces))
    v["us_face_Bp"] = 0.2 + 0.3 * rng.random(len(faces))
    angle = 2 * np.pi * rng.random(nall)
    v["us_bR"], v["us_bZ"] = 0.1 * np.cos(angle), 0.1 * np.sin(angle)
    dims = {}
    if polygons:
        # Vertices on a skewed grid, moved at random; the field runs along p
        def vertex(r, p):
            return r * (NP + 1) + p

        grid_r, grid_p = np.meshgrid(
            np.arange(NR + 1), np.arange(NP + 1), indexing="ij"
        )
        corner_r = 1.0 + 0.1 * grid_r + 0.02 * grid_p + 0.02 * rng.random(grid_r.shape)
        corner_z = 0.15 * grid_p + 0.04 * grid_r + 0.01 * grid_r**2
        corner_z = corner_z + 0.02 * rng.random(grid_r.shape)
        v["us_vertex_R"], v["us_vertex_Z"] = corner_r.ravel(), corner_z.ravel()
        rows = np.array(
            [
                [vertex(r, p), vertex(r + 1, p), vertex(r + 1, p + 1), vertex(r, p + 1)]
                for r in range(NR)
                for p in range(NP)
            ]
        )
        v["us_cell_vertices"] = rows
        v["us_logical"] = np.concatenate([cells.ravel(), np.arange(ncells, nall)])
        v["us_face_v1"] = np.array([vertex(*a) for a, _ in ends])
        v["us_face_v2"] = np.array([vertex(*b) for _, b in ends])
        # Cell centres: the mean of the vertices; a ghost cell on its face
        boundary_face = v["us_face_kind"] != 0
        for axis in "RZ":
            corner = v[f"us_vertex_{axis}"]
            mid = 0.5 * (corner[v["us_face_v1"]] + corner[v["us_face_v2"]])
            v[f"us_{axis}"][cells.ravel()] = corner[rows].mean(axis=1)
            v[f"us_{axis}"][v["us_face_R"][boundary_face]] = mid[boundary_face]
        # Length and normal (from L to R) of each face
        along_r = v["us_vertex_R"][v["us_face_v2"]] - v["us_vertex_R"][v["us_face_v1"]]
        along_z = v["us_vertex_Z"][v["us_face_v2"]] - v["us_vertex_Z"][v["us_face_v1"]]
        v["us_face_length"] = np.hypot(along_r, along_z)
        normal_r = along_z / v["us_face_length"]
        normal_z = -along_r / v["us_face_length"]
        left, right = v["us_face_L"], v["us_face_R"]
        towards = (v["us_R"][right] - v["us_R"][left]) * normal_r
        towards += (v["us_Z"][right] - v["us_Z"][left]) * normal_z
        v["us_face_nR"] = np.sign(towards) * normal_r
        v["us_face_nZ"] = np.sign(towards) * normal_z
        dims = {
            "us_vertex_R": ("us_vertex",),
            "us_vertex_Z": ("us_vertex",),
            "us_cell_vertices": ("us_real", "us_nv"),
            "us_logical": ("us_logical",),
        }
    with Dataset(path, "w") as d:
        d.createDimension("us_cell", nall)
        d.createDimension("us_face", len(faces))
        if polygons:
            d.createDimension("us_vertex", len(v["us_vertex_R"]))
            d.createDimension("us_real", ncells)
            d.createDimension("us_nv", 4)
            d.createDimension("us_logical", nall)
        for name, value in v.items():
            dim = ("us_face",) if name.startswith("us_face") else ("us_cell",)
            kind = "i4" if value.dtype.kind == "i" else "f8"
            d.createVariable(name, kind, dims.get(name, dim))[...] = value
    return v, cells


def read_faces_grid(path):
    with Dataset(path) as d:
        assert d.getncattr("parallel_transform") == "shiftedmap"
        grid = {name: np.asarray(var[...]) for name, var in d.variables.items()}
    ncolumns = int(grid["nx"])
    assert grid["ny"] == 2
    flat = {n: g.reshape(2 * ncolumns) for n, g in grid.items() if g.ndim == 2}
    return flat, ncolumns


def number(flat, name, kind="pmap"):
    """Stored cell number of the neighbour ``name`` of each stored cell"""
    return (2 * flat[f"{kind}_{name}_x"] + flat[f"{kind}_{name}_y"]).astype(int)


@pytest.mark.parametrize("shuffled", [False, True])
def test_faces_neighbours(tmp_path, shuffled):
    """Cells, boundary cells and padding; neighbours along and across the field"""
    shuffle = np.random.default_rng(3).permutation(NR * NP) if shuffled else None
    v, cells = write_faces(tmp_path / "flat.nc", shuffle)
    out = shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")
    flat, ncolumns = read_faces_grid(tmp_path / "list.nc")
    source, boundary = out["cells"], out["boundary"]
    # 12 cells and 4 boundary cells at the core: 8 columns, no padding
    assert len(source) == NR * NP + NP == 2 * ncolumns
    assert np.array_equal(boundary, flat["xmap_boundary"].astype(int))
    assert out["wall_flux_left_out"] == 0.0
    where = {int(s): u for u, s in enumerate(source) if boundary[u] == 0}
    assert sorted(where) == list(range(NR * NP))
    forward, backward = number(flat, "forward"), number(flat, "backward")
    inner, outer = number(flat, "inner", "xmap"), number(flat, "outer", "xmap")
    for r in range(NR):
        for p in range(NP):
            u = where[cells[r, p]]
            for nb, there in ((forward, p + 1), (backward, p - 1)):
                if 0 <= there < NP:
                    assert nb[u] == where[cells[r, there]], (r, p)
                else:  # a target
                    assert nb[u] // 2 == ncolumns, (r, p)
            if r + 1 < NR:
                assert outer[u] == where[cells[r + 1, p]]
            else:
                assert flat["xmap_outer_x"][u] == -1
            if r > 0:
                assert inner[u] == where[cells[r - 1, p]]
            else:
                # The boundary cell is stored above the cell, and sees only it
                assert u % 2 == 0 and inner[u] == u + 1 and boundary[u + 1] == 1
                assert source[u + 1] == cells[r, p] and outer[u + 1] == u
                assert flat["xmap_inner_x"][u + 1] == -1
                assert forward[u + 1] // 2 == ncolumns == backward[u + 1] // 2
            c = cells[r, p]
            assert flat["J"][u] == v["us_vol"][c]
            assert flat["core_layer"][u] == (r == 0)
            # The binormal direction through the toroidal angle
            bp2 = v["us_B"][c] ** 2 - v["us_Bt"][c] ** 2
            g33 = v["us_B"][c] ** 2 / (bp2 * v["us_R"][c] ** 2)
            assert np.isclose(flat["g33"][u], g33, rtol=1e-13)
            assert np.isclose(flat["g_33"][u], v["us_R"][c] ** 2, rtol=1e-13)
            if p + 1 == NP:  # at a target the slice has the cell's own metric
                assert np.isclose(flat["forward_g33"][u], g33, rtol=1e-13)
                assert np.isclose(flat["forward_g33_2"][u], g33, rtol=1e-13)


def test_faces_geometry(tmp_path):
    """Both cells at a face along the field give it the same area and the
    same distance, which are those of the source"""
    v, _ = write_faces(tmp_path / "flat.nc")
    out = shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")
    flat, _ = read_faces_grid(tmp_path / "list.nc")
    where = {int(s): u for u, s in enumerate(out["cells"]) if out["boundary"][u] == 0}
    area = np.abs(v["us_face_flux"]) / v["us_face_B"]
    checked = 0
    for f in np.where(np.abs(v["us_face_flux"]) > 0)[0]:
        left, right = v["us_face_L"][f], v["us_face_R"][f]
        # The field goes from L to R if the flux is positive
        sides = [(left, "yhigh"), (right, "ylow")]
        if v["us_face_flux"][f] < 0:
            sides = [(left, "ylow"), (right, "yhigh")]
        for c, side in sides:
            if c not in where:
                continue
            u = where[c]
            # BOUT++: area of a face = J * By_cell / sqrt(g_22) / By, with By = 1
            got = flat["J"][u] / np.sqrt(flat["g_22"][u]) / flat[f"By_cell_{side}"][u]
            assert np.isclose(got, area[f], rtol=1e-13)
            step = np.sqrt(flat[f"g_22_cell_{side}"][u])
            if v["us_face_kind"][f] == 0:
                assert np.isclose(step, area[f] / v["us_face_kpar"][f], rtol=1e-13)
            checked += 1
    assert checked == 2 * NR * (NP - 1) + 2 * NR


def along_the_field(v, cells):
    """Faces the field leaves and enters each cell through, by cell number"""
    forward, backward = {}, {}
    for f in np.where(np.abs(v["us_face_flux"]) > 0)[0]:
        left, right = v["us_face_L"][f], v["us_face_R"][f]
        out, into = (left, right) if v["us_face_flux"][f] > 0 else (right, left)
        forward.setdefault(int(out), f)
        backward.setdefault(int(into), f)
    return forward, backward


def test_faces_cell_length(tmp_path):
    """The length of a cell along the field is its volume over the area of
    its flux tube (mean of the two faces), whatever the distances to its
    neighbours: the parallel gradient (f_forward - f_backward) / (2 length)
    is then the sum of the face values times the areas over the volume. A
    target for which the source has no distance is one cell length away."""
    v, cells = write_faces(tmp_path / "flat.nc")
    out = shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")
    flat, _ = read_faces_grid(tmp_path / "list.nc")
    where = {int(s): u for u, s in enumerate(out["cells"]) if out["boundary"][u] == 0}
    area = np.abs(v["us_face_flux"]) / v["us_face_B"]
    forward, backward = along_the_field(v, cells)
    targets = 0
    for c in cells.ravel():
        u = where[int(c)]
        length = v["us_vol"][c] / (0.5 * (area[forward[c]] + area[backward[c]]))
        assert np.isclose(np.sqrt(flat["g_22"][u]), length, rtol=1e-13)
        for face, side in ((forward[c], "yhigh"), (backward[c], "ylow")):
            factor = flat[f"target_area_factor_{side}"][u]
            if v["us_face_kind"][face] == 2:
                assert np.isclose(
                    np.sqrt(flat[f"g_22_cell_{side}"][u]), length, rtol=1e-13
                )
                # The wall's surface area over the area of the flux tube
                assert np.isclose(
                    factor, v["us_face_area"][face] / area[face], rtol=1e-13
                )
                assert factor > 1.0
                targets += 1
            else:
                assert factor == 1.0
    assert targets == 2 * NR


def test_faces_no_conduction(tmp_path):
    """A face the field crosses for which the source has no conduction
    (kpar = 0, as next to an X-point): the flow through it is kept, the
    conduction is removed, and the toroidal angle to the neighbour stays
    that of the two half cells"""
    v, cells = write_faces(tmp_path / "flat.nc", no_conduction=(1, 1))
    out = shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")
    flat, _ = read_faces_grid(tmp_path / "list.nc")
    where = {int(s): u for u, s in enumerate(out["cells"]) if out["boundary"][u] == 0}
    area = np.abs(v["us_face_flux"]) / v["us_face_B"]
    forward, backward = along_the_field(v, cells)
    c, d = int(cells[1, 1]), int(cells[1, 2])
    f = forward[c]
    assert backward[d] == f and v["us_face_kpar"][f] == 0.0
    length = {
        k: v["us_vol"][k] / (0.5 * (area[forward[k]] + area[backward[k]]))
        for k in (c, d)
    }
    pitch = 0.5 * sum(v["us_Bt"][k] / (v["us_B"][k] * v["us_R"][k]) for k in (c, d))
    for cell, side, name, sign in (
        (c, "yhigh", "forward", 1.0),
        (d, "ylow", "backward", -1.0),
    ):
        u = where[cell]
        got = flat["J"][u] / np.sqrt(flat["g_22"][u]) / flat[f"By_cell_{side}"][u]
        assert np.isclose(got, area[f], rtol=1e-13)
        assert np.sqrt(flat[f"g_22_cell_{side}"][u]) == shiftedmap.NO_CONDUCTION
        expected = sign * 0.5 * (length[c] + length[d]) * pitch
        assert np.isclose(flat[f"pmap_{name}_dzeta"][u], expected, rtol=1e-13)
    # Every other face keeps the distance of the source
    for cell in cells.ravel():
        for face, side in ((forward[cell], "yhigh"), (backward[cell], "ylow")):
            if face != f and v["us_face_kind"][face] == 0:
                step = np.sqrt(flat[f"g_22_cell_{side}"][where[int(cell)]])
                assert np.isclose(
                    step, area[face] / v["us_face_kpar"][face], rtol=1e-13
                )


def diffusion_from_faces(v, f, coefficient):
    """Sum over the faces of the source of coefficient * (f_R - f_L), per volume"""
    result = np.zeros(len(v["us_kind"]))
    for k, (left, right) in enumerate(zip(v["us_face_L"], v["us_face_R"])):
        flow = v[coefficient][k] * (f[right] - f[left])
        result[left] += flow
        result[right] -= flow
    real = v["us_kind"] == 0
    return np.where(real, result / np.where(real, v["us_vol"], 1.0), 0.0)


@pytest.mark.parametrize("radial_only", [False, True])
def test_faces_diffusion(tmp_path, radial_only):
    """The coefficients of the list give the diffusion of the source's faces,
    with the value of a boundary cell taken on the core face"""
    v, _ = write_faces(tmp_path / "flat.nc")
    out = shiftedmap.recast_faces(
        tmp_path / "flat.nc", tmp_path / "list.nc", radial_only=radial_only
    )
    flat, ncolumns = read_faces_grid(tmp_path / "list.nc")
    source, boundary = out["cells"], out["boundary"]
    rng = np.random.default_rng(11)
    f = rng.random(len(v["us_kind"]))  # ghost cells hold the value on their face
    expected = diffusion_from_faces(
        v, f, "us_face_tperp" if radial_only else "us_face_tiso"
    )

    stored = f[source]
    for u in np.where(boundary == 1)[0]:
        # Dirichlet as BOUT++ sets it on a guard cell: the mean of the cell
        # and its boundary cell is the value on the face
        face = [
            k
            for k in range(len(v["us_face_L"]))
            if v["us_face_kind"][k] == 1 and v["us_face_L"][k] == source[u]
        ]
        assert len(face) == 1
        stored[u] = 2 * f[v["us_face_R"][face[0]]] - f[source[u]]
    result = np.zeros(len(source))
    for kind, name in (
        ("xmap", "inner"),
        ("xmap", "outer"),
        ("pmap", "forward"),
        ("pmap", "backward"),
    ):
        nb = number(flat, name, kind)
        has = (flat[f"{kind}_{name}_x"] >= 0) & (flat[f"{kind}_{name}_x"] < ncolumns)
        coefficient = flat[f"xmap_{name}_coef"]
        assert np.all(coefficient[~has] == 0.0)
        result[has] += coefficient[has] * (stored[nb[has]] - stored[has])
    result /= flat["J"]
    domain = boundary == 0
    assert np.allclose(result[domain], expected[source[domain]], rtol=1e-13, atol=1e-14)
    # Along the field, the part across the flux surfaces is kept separately
    for name in ("forward", "backward"):
        nb = number(flat, name)
        has = (flat[f"pmap_{name}_x"] < ncolumns) & domain
        radial_part = np.zeros(len(source))
        for u in np.where(has)[0]:
            pair = {int(source[u]), int(source[nb[u]])}
            face = [
                k
                for k in range(len(v["us_face_L"]))
                if {int(v["us_face_L"][k]), int(v["us_face_R"][k])} == pair
            ]
            assert len(face) == 1
            radial_part[u] = v["us_face_tperp"][face[0]]
        assert np.array_equal(flat[f"xmap_{name}_radial_coef"], radial_part)
    # The two coefficients differ in this mesh, so the choice matters
    other = diffusion_from_faces(
        v, f, "us_face_tiso" if radial_only else "us_face_tperp"
    )
    assert not np.allclose(result[domain], other[source[domain]], rtol=1e-3)


def test_faces_padding_and_grazing(tmp_path):
    """An odd number of stored cells gets a padding cell. A cell with a wall
    face beside a cell face keeps the cell; the wall flux left out is reported"""
    _, cells = write_faces(tmp_path / "flat.nc", extra_wall=0.05)
    out = shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")
    flat, ncolumns = read_faces_grid(tmp_path / "list.nc")
    total = 2 * sum(0.3 + 0.1 * r for r in range(NR)) + 0.05
    assert np.isclose(out["wall_flux_left_out"], 0.05 / total, rtol=1e-13)
    where = {int(s): u for u, s in enumerate(out["cells"]) if out["boundary"][u] == 0}
    assert number(flat, "forward")[where[cells[1, 1]]] == where[cells[1, 2]]

    # Without the core boundary: 12 cells -> 6 columns; with 3 of the 4 core
    # faces: 15 stored cells and one padding cell
    with Dataset(tmp_path / "flat.nc", "a") as d:
        kind = d["us_face_kind"][...]
        core = np.where(kind == 1)[0]
        tiso = d["us_face_tiso"][...]
        # Turn one core face into a face with no flow (a closed boundary)
        kind[core[0]] = 2
        tiso[core[0]] = 0.0
        d["us_face_kind"][...] = kind
        d["us_face_tiso"][...] = tiso
    out = shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list2.nc")
    flat, ncolumns = read_faces_grid(tmp_path / "list2.nc")
    assert ncolumns == 8 and list(out["boundary"]).count(1) == 3
    assert out["boundary"][-1] == 4 and out["cells"][-1] == -1
    padding = len(out["cells"]) - 1
    for kind, name in (("xmap", "inner"), ("xmap", "outer")):
        assert flat[f"{kind}_{name}_x"][padding] == -1
        assert not np.any(number(flat, name, kind)[:padding] == padding)
    assert np.isfinite(flat["J"][padding]) and flat["J"][padding] > 0


def test_faces_refusals(tmp_path):
    write_faces(tmp_path / "flat.nc", branch=True)
    with pytest.raises(ValueError, match="two cells on one side across"):
        shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")
    write_faces(tmp_path / "flat.nc")
    with pytest.raises(ValueError, match="myg must be 1 or 2"):
        shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc", myg=3)
    # Two faces to cells on one side along the field: with the smaller flux
    # the second face is used by neither cell, with the larger one it would
    # connect cells one way
    for crossing, message in ((0.05, "is not used"), (0.6, "does not have it")):
        write_faces(tmp_path / "flat.nc", crossing=crossing)
        with pytest.raises(ValueError, match=message):
            shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")


def test_faces_exb(tmp_path):
    """The E x B coefficient of each face: opposite in its two cells, the
    length along the flux surface over Bp; none through a wall"""
    v, _ = write_faces(tmp_path / "flat.nc")
    out = shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")
    flat, ncolumns = read_faces_grid(tmp_path / "list.nc")
    source, boundary = out["cells"], out["boundary"]
    checked = 0
    for name, kind in (
        ("inner", "xmap"),
        ("outer", "xmap"),
        ("forward", "pmap"),
        ("backward", "pmap"),
    ):
        nb = number(flat, name, kind)
        x = flat[f"{kind}_{name}_x"]
        coefficient = flat[f"xmap_{name}_exb"]
        for u in range(len(source)):
            has = 0 <= x[u] < ncolumns and boundary[u] == 0
            if not has:
                assert coefficient[u] == 0.0
                continue
            c = int(source[u])
            to_boundary = boundary[nb[u]] == 1
            if to_boundary:
                face = [
                    k
                    for k in range(len(v["us_face_L"]))
                    if v["us_face_kind"][k] == 1 and v["us_face_L"][k] == c
                ]
                partner = c
            else:
                partner = int(source[nb[u]])
                face = [
                    k
                    for k in range(len(v["us_face_L"]))
                    if {int(v["us_face_L"][k]), int(v["us_face_R"][k])} == {c, partner}
                ]
            assert len(face) == 1
            k = face[0]
            t = np.array(
                [
                    v["us_bR"][c] + v["us_bR"][partner],
                    v["us_bZ"][c] + v["us_bZ"][partner],
                ]
            )
            t /= np.hypot(*t)
            outward = 1.0 if v["us_face_L"][k] == c else -1.0
            cross = v["us_face_nZ"][k] * t[0] - v["us_face_nR"][k] * t[1]
            expected = outward * v["us_face_length"][k] * cross / v["us_face_Bp"][k]
            assert np.isclose(coefficient[u], expected, rtol=1e-13)
            if not to_boundary:
                # The same face seen from the other cell
                back = {"inner": "outer", "outer": "inner"}.get(name)
                back = back or {"forward": "backward", "backward": "forward"}[name]
                assert np.isclose(
                    flat[f"xmap_{back}_exb"][nb[u]], -expected, rtol=1e-13
                )
            checked += 1
    # Every face between cells from both sides, and the core faces
    assert checked == 2 * (NR * (NP - 1) + (NR - 1) * NP) + NP

    # Without the geometry of the faces the coefficients are not written
    with Dataset(tmp_path / "flat.nc", "a") as d:
        d.renameVariable("us_face_Bp", "unused")
    shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list2.nc")
    flat, _ = read_faces_grid(tmp_path / "list2.nc")
    assert "xmap_inner_exb" not in flat and "xmap_inner_coef" in flat


def test_faces_exb_ends(tmp_path):
    """The poloidal E x B flow out of a cell through a face from the values
    at its ends (_exb): K times the value at the end ahead going
    anticlockwise round the cell, less K times the value at the other end,
    with K = R Bt / B^2 and the vertex values of the flat-cell code; at the
    core a ghost cell is the mean of the boundary cell and the cell it
    bounds. Written for the faces between cells and the core faces. Summed
    over the faces of a cell that has them on all its faces, the values at
    the ends cancel, and so do the sums of the weights"""
    v, cells = write_faces(tmp_path / "flat.nc", polygons=True)
    out = shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")
    flat, ncolumns = read_faces_grid(tmp_path / "list.nc")
    source, boundary = out["cells"], out["boundary"]
    left, right, fkind = v["us_face_L"], v["us_face_R"], v["us_face_kind"]
    v1, v2 = v["us_face_v1"], v["us_face_v2"]

    # The vertex weights sum to one and, away from the core boundary (inverse
    # distance between the ghost cells there), give linear functions exactly
    weights = shiftedmap.vertex_weights(v)
    on_core = set(v1[fkind == 1]) | set(v2[fkind == 1])
    for vertex, (ids, w) in enumerate(weights):
        assert w.sum() == pytest.approx(1.0, abs=1e-13)
        if vertex not in on_core:
            for axis in "RZ":
                at = np.dot(w, v[f"us_{axis}"][ids])
                assert at == pytest.approx(v[f"us_vertex_{axis}"][vertex], abs=1e-12)

    rng = np.random.default_rng(3)
    u = rng.random(len(v["us_kind"]))
    toroidal = v["us_R"] * v["us_Bt"] / v["us_B"] ** 2
    # The list's values: at the core the boundary cell such that its mean
    # with the cell it bounds is the ghost cell's value
    core_ghost = {int(left[f]): int(right[f]) for f in np.where(fkind == 1)[0]}
    stored = u[source]
    for p in np.where(boundary == 1)[0]:
        stored[p] = 2 * u[core_ghost[source[p]]] - u[source[p]]

    def at_vertex(vertex, f):
        ids, w = weights[vertex]
        return np.dot(w, f[ids])

    face_of = {tuple(sorted(pair)): f for f, pair in enumerate(zip(left, right))}
    total, weight_sums = np.zeros(len(source)), np.zeros(len(source))
    sides_with = np.zeros(len(source), int)
    checked = 0
    for name, kind in (
        ("inner", "xmap"),
        ("outer", "xmap"),
        ("forward", "pmap"),
        ("backward", "pmap"),
    ):
        nb = number(flat, name, kind)
        x = flat[f"{kind}_{name}_x"]
        got, sums = np.zeros(len(source)), np.zeros(len(source))
        k = 0
        while f"xmap_{name}_skew_{k}_exb" in flat:
            at = number(flat, f"{name}_skew_{k}", "xmap")
            exb = flat[f"xmap_{name}_skew_{k}_exb"]
            got += np.where(at >= 0, exb * stored[np.maximum(at, 0)], 0.0)
            sums += np.where(at >= 0, exb, 0.0)
            k += 1
        assert k > 0
        for p in range(len(source)):
            if boundary[p] != 0 or not 0 <= x[p] < ncolumns:
                assert got[p] == 0.0 and sums[p] == 0.0
                continue
            c = int(source[p])
            if boundary[nb[p]] == 1:
                f = [g for g in np.where(fkind == 1)[0] if left[g] == c][0]
            else:
                f = face_of[tuple(sorted((c, int(source[nb[p]]))))]
            # Which end is ahead going anticlockwise round the cell
            centre = np.array([v["us_R"][c], v["us_Z"][c]])
            a, b = (
                np.array([v["us_vertex_R"][e], v["us_vertex_Z"][e]]) - centre
                for e in (v1[f], v2[f])
            )
            behind, ahead = (
                (v1[f], v2[f]) if a[0] * b[1] - a[1] * b[0] > 0 else (v2[f], v1[f])
            )
            k_ahead, k_behind = at_vertex(ahead, toroidal), at_vertex(behind, toroidal)
            expected = k_ahead * at_vertex(ahead, u) - k_behind * at_vertex(behind, u)
            assert got[p] == pytest.approx(expected, abs=1e-13)
            assert sums[p] == pytest.approx(k_ahead - k_behind, abs=1e-13)
            assert abs(sums[p]) > 1e-3
            checked += 1
        total += got
        weight_sums += sums
        sides_with += sums != 0
    # Every face between cells from both sides, and the core faces
    assert checked == 2 * (NR * (NP - 1) + (NR - 1) * NP) + NP
    # Cells with a face on each side that has them (no wall face)
    closed = (boundary == 0) & (sides_with == 4)
    assert closed.sum() == (NR - 1) * (NP - 2)
    assert np.abs(total[closed]).max() < 1e-13
    assert np.abs(weight_sums[closed]).max() < 1e-13
    assert np.abs(total[(boundary == 0) & ~closed]).max() > 1e-3

    # Without the vertices of the cells there are none
    with Dataset(tmp_path / "flat.nc", "a") as d:
        d.renameVariable("us_cell_vertices", "unused")
    shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list2.nc")
    flat, _ = read_faces_grid(tmp_path / "list2.nc")
    assert "xmap_inner_skew_0_exb" not in flat and "xmap_inner_exb" in flat


def test_faces_exb_poloidal(tmp_path):
    """The coefficient of the E x B flow from the potential at one z is
    R Bt / B^2 on the face, opposite in the two cells at a face, with signs
    that go around each cell; and where each face is between the two cell
    centres"""
    v, _ = write_faces(tmp_path / "flat.nc")
    rng = np.random.default_rng(5)
    t = 0.3 + 0.4 * rng.random(len(v["us_face_L"]))
    with Dataset(tmp_path / "flat.nc", "a") as d:
        for axis in "RZ":
            here = v[f"us_{axis}"][v["us_face_L"]]
            there = v[f"us_{axis}"][v["us_face_R"]]
            d.createVariable(f"us_face_{axis}mid", "f8", ("us_face",))[...] = (
                here + t * (there - here)
            )
    out = shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")
    flat, ncolumns = read_faces_grid(tmp_path / "list.nc")
    source, boundary = out["cells"], out["boundary"]
    toroidal = v["us_R"] * v["us_Bt"] / v["us_B"] ** 2
    opposite = {"inner": "outer", "forward": "backward"}
    opposite |= {b: a for a, b in opposite.items()}
    checked = 0
    signs = {}
    for name, kind in (
        ("inner", "xmap"),
        ("outer", "xmap"),
        ("forward", "pmap"),
        ("backward", "pmap"),
    ):
        nb = number(flat, name, kind)
        x = flat[f"{kind}_{name}_x"]
        coefficient = flat[f"xmap_{name}_exb_poloidal"]
        where = flat[f"xmap_{name}_face"]
        for u in range(len(source)):
            if not (0 <= x[u] < ncolumns and boundary[u] == 0):
                assert coefficient[u] == 0.0 and where[u] == 0.5
                continue
            c = int(source[u])
            signs.setdefault(u, {})[name] = np.sign(coefficient[u])
            if boundary[nb[u]] == 1:
                assert np.isclose(abs(coefficient[u]), toroidal[c], rtol=1e-13)
                assert where[u] == 0.5
                continue
            partner = int(source[nb[u]])
            mean = 0.5 * (toroidal[c] + toroidal[partner])
            assert np.isclose(abs(coefficient[u]), mean, rtol=1e-13)
            back = opposite[name]
            assert flat[f"xmap_{back}_exb_poloidal"][nb[u]] == -coefficient[u]
            face = [
                k
                for k in range(len(v["us_face_L"]))
                if {int(v["us_face_L"][k]), int(v["us_face_R"][k])} == {c, partner}
            ]
            expected = t[face[0]] if v["us_face_L"][face[0]] == c else 1 - t[face[0]]
            assert np.isclose(where[u], expected, rtol=1e-12)
            assert np.isclose(
                where[u] + flat[f"xmap_{back}_face"][nb[u]], 1.0, rtol=1e-12
            )
            checked += 1
    assert checked == 2 * (NR * (NP - 1) + (NR - 1) * NP)
    # Around each cell: inner and forward one way, outer and backward the other
    for found in signs.values():
        first = found.get("inner", found.get("forward"))
        for name, sign in found.items():
            assert sign == (first if name in ("inner", "forward") else -first)


def test_faces_skew(tmp_path):
    """The correction for skewed faces: for each stored cell and side, the
    entries give the flat-cell difference between the two ends of the face
    times us_face_viso, with the sign for the flow into the cell, on the
    faces between cells and on the core faces. A ghost cell holds the value
    on its face: at the core the list has it as the mean of the boundary
    cell and the cell it bounds, at a wall along a flux surface as the
    cell's own value. A face whose stencil reaches a target gets none.
    Without the vertices of the cells no E x B flows (_exb)"""
    v, _ = write_faces(tmp_path / "flat.nc", outer_wall=True)
    rng = np.random.default_rng(11)
    fkind, flux = v["us_face_kind"], v["us_face_flux"]
    real = np.where(v["us_kind"] == 0)[0]
    ghost_face = {int(v["us_face_R"][f]): f for f in np.where(fkind != 0)[0]}
    target = [g for g, f in ghost_face.items() if fkind[f] == 2 and flux[f] != 0]
    core = [g for g, f in ghost_face.items() if fkind[f] == 1]
    wall = [g for g, f in ghost_face.items() if fkind[f] == 2 and flux[f] == 0]
    start, stencil, weight = [0], [], []
    interior = np.where(fkind == 0)[0]
    for f, kind in enumerate(fkind):
        if kind == 0:
            around = rng.choice(real, 3, replace=False)
            if f == interior[0]:
                around[0] = target[0]
            elif f in interior[1::2]:
                around[:2] = core[f % len(core)], wall[f % len(wall)]
        elif kind == 1:
            # The ends of a core face are on the core boundary
            around = [v["us_face_R"][f], *rng.choice(real, 2, replace=False)]
        if kind != 2:
            stencil.extend(around)
            weight.extend(rng.random(3) - 0.5)
        start.append(len(stencil))
    viso = 0.5 + rng.random(len(v["us_face_L"]))
    vperp = 0.2 + 0.3 * rng.random(len(v["us_face_L"]))
    # The corrected parallel conduction beside skewed cells
    kparn = v["us_face_kpar"] * (0.8 + 0.4 * rng.random(len(v["us_face_L"])))
    vpar = (rng.random(len(v["us_face_L"])) - 0.5) * v["us_face_kpar"]
    ncell = len(v["us_kind"])
    b_r, b_z = 0.1 + 0.2 * rng.random(ncell), 0.2 * rng.random(ncell) - 0.1
    # The ends of the faces, in either order
    nface, nvertex = len(v["us_face_L"]), 2 * len(v["us_face_L"])
    corner_r, corner_z = rng.random(nvertex), rng.random(nvertex)
    v1, v2 = rng.permutation(nvertex).reshape(2, nface)
    with Dataset(tmp_path / "flat.nc", "a") as d:
        d.createDimension("us_vertex", nvertex)
        for var, value in (("us_vertex_R", corner_r), ("us_vertex_Z", corner_z)):
            d.createVariable(var, "f8", ("us_vertex",))[...] = value
        for var, value in (("us_face_v1", v1), ("us_face_v2", v2)):
            d.createVariable(var, "i4", ("us_face",))[...] = value
        d.createVariable("us_face_vperp", "f8", ("us_face",))[...] = vperp
        d.createVariable("us_face_kparn", "f8", ("us_face",))[...] = kparn
        d.createVariable("us_face_vpar", "f8", ("us_face",))[...] = vpar
        for var, value in (("us_bR", b_r), ("us_bZ", b_z)):
            if var in d.variables:
                d[var][...] = value
            else:
                d.createVariable(var, "f8", d["us_R"].dimensions)[...] = value
        d.createDimension("us_faceptr", len(start))
        d.createDimension("us_stencil", len(stencil))
        d.createVariable("us_face_sptr", "i4", ("us_faceptr",))[...] = start
        d.createVariable("us_face_scell", "i4", ("us_stencil",))[...] = stencil
        d.createVariable("us_face_sw", "f8", ("us_stencil",))[...] = weight
        d.createVariable("us_face_viso", "f8", ("us_face",))[...] = viso
    out = shiftedmap.recast_faces(tmp_path / "flat.nc", tmp_path / "list.nc")
    flat, _ = read_faces_grid(tmp_path / "list.nc")
    source, boundary = out["cells"], out["boundary"]
    # The distance along the field to the neighbour comes from kparn
    area = np.abs(v["us_face_flux"]) / v["us_face_B"]
    where = {int(c): p for p, c in enumerate(source) if boundary[p] == 0}
    for f in np.where((np.abs(v["us_face_flux"]) > 0) & (v["us_face_kind"] == 0))[0]:
        side = "yhigh" if v["us_face_flux"][f] > 0 else "ylow"
        step = np.sqrt(flat[f"g_22_cell_{side}"][where[v["us_face_L"][f]]])
        assert np.isclose(step, area[f] / kparn[f], rtol=1e-13)
    face_of = {
        tuple(sorted(pair)): f
        for f, pair in enumerate(zip(v["us_face_L"], v["us_face_R"]))
    }
    u = rng.random(len(v["us_kind"]))
    for g in wall:
        u[g] = u[v["us_face_L"][ghost_face[g]]]
    # A boundary cell as BOUT++'s Dirichlet condition sets it: its mean with
    # the cell it bounds is the value on the face
    core_ghost = {int(v["us_face_L"][ghost_face[g]]): g for g in core}
    stored = u[source]
    for p in np.where(boundary == 1)[0]:
        stored[p] = 2 * u[core_ghost[source[p]]] - u[source[p]]
    checked = with_ghosts = 0
    for name, kind in (
        ("inner", "xmap"),
        ("outer", "xmap"),
        ("forward", "pmap"),
        ("backward", "pmap"),
    ):
        nb = number(flat, name, kind)
        got = np.zeros(len(source))
        got_radial = np.zeros(len(source))
        got_par = np.zeros(len(source))
        k = 0
        while f"xmap_{name}_skew_{k}_w" in flat:
            at = number(flat, f"{name}_skew_{k}", "xmap")
            w = flat[f"xmap_{name}_skew_{k}_w"]
            value = stored[np.maximum(at, 0)]
            got += np.where(w != 0, w * value, 0.0)
            assert f"xmap_{name}_skew_{k}_exb" not in flat
            if kind == "pmap":
                par = flat[f"xmap_{name}_skew_{k}_par"]
                got_par += np.where(at >= 0, par * value, 0.0)
                wr = flat[f"xmap_{name}_skew_{k}_wr"]
                got_radial += np.where(wr != 0, wr * value, 0.0)
            # The toroidal angle along the field line to the cell of the entry
            for p in np.where((at >= 0) & (boundary == 0))[0]:
                c, e = source[p], source[at[p]]
                along = (
                    (v["us_R"][e] - v["us_R"][c]) * b_r[c]
                    + (v["us_Z"][e] - v["us_Z"][c]) * b_z[c]
                ) / (b_r[c] ** 2 + b_z[c] ** 2)
                angle = along * v["us_Bt"][c] / (v["us_B"][c] * v["us_R"][c])
                assert flat[f"xmap_{name}_skew_{k}_dzeta"][p] == pytest.approx(angle)
            k += 1
        for p in np.where((boundary == 0) & (flat[f"xmap_{name}_coef"] != 0))[0]:
            if boundary[nb[p]] != 0:
                # The boundary cell at the core: the core face
                f = ghost_face[core_ghost[source[p]]]
            else:
                f = face_of[tuple(sorted((source[p], source[nb[p]])))]
            around = np.array(stencil[start[f] : start[f + 1]])
            expected = 0.0
            if not set(around) & set(target):
                sign = 1.0 if v["us_face_L"][f] == source[p] else -1.0
                difference = np.dot(weight[start[f] : start[f + 1]], u[around])
                expected = sign * viso[f] * difference
                with_ghosts += v["us_kind"][around].any()
                if kind == "pmap":
                    assert got_radial[p] == pytest.approx(
                        sign * vperp[f] * difference, abs=1e-14
                    )
                    # Relative to the two-point coefficient, which is kparn
                    assert got_par[p] == pytest.approx(
                        sign * vpar[f] / kparn[f] * difference, abs=1e-14
                    )
                checked += 1
            assert got[p] == pytest.approx(expected, abs=1e-14)
    assert checked > 10 and with_ghosts > 5
