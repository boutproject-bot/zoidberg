"""Recast a structured BOUT++ tokamak grid for the shiftedmap parallel transform

A structured grid (for example from hypnotoad) stores its cells (x, y) in
field-line order along y, and BOUT++ connects its regions (core, private
flux region, scrape-off layer) by the topology indices ``ixseps1``,
``jyseps1_1``, ``jyseps2_1``, ``jyseps1_2``, ``jyseps2_2``. :func:`recast`
writes the same cells as a list along x (y of size 1), each with its
neighbours along the magnetic field and the toroidal angle the field line
advances to them, for ``[mesh:paralleltransform] type = shiftedmap`` (see
the BOUT++ manual, "Shifted metric with a map"). Fields keep their
structured z, so nothing in the file grows with nz.

Grid variables written, for ``<dir>`` in ``forward`` and ``backward``:

``pmap_<dir>_x``, ``pmap_<dir>_y``
    Global x index of the neighbour in the new grid (which has no x guard
    cells: run with ``MXG = 0``) and its y index. At a target
    ``pmap_<dir>_x = nx`` (an outer boundary, which the default y boundary
    iterator visits).
``pmap_<dir>_dzeta``
    Toroidal angle by which the field line advances to the neighbour:
    ``zShift(neighbour) - zShift(cell)``, plus ``ShiftAngle`` where the
    field line crosses the core's branch cut.
``<dir>_<component>``
    The metric at the neighbour (the cell's own at a target), for the
    components BOUT++ reads in the parallel slices with 3D metrics. With
    ``myg = 2`` also ``<dir>_<component>_2``, the metric two steps along
    the field (at the last cell before a target).
``g_22_cell_ylow``, ``g_22_cell_yhigh``, ``By``, ``By_cell_ylow``, ``By_cell_yhigh``
    The y faces, which BOUT++ reads from the grid on FCI-like meshes: By at
    the cell (``By``, or ``Bxy``) and at the faces, chosen so that the face
    areas are those of the field-aligned mesh (the mean of J / sqrt(g_22)
    dx dz of the two cells), and g_22 at the faces, chosen so that the
    parallel conduction of FCI-like meshes equals the field-aligned one
    (``Div_par_K_Grad_par_mod``, method ``original``). Written if the grid
    has ``J``, ``g_22`` and ``dy``.

Every other 2D (x, y) variable is written for each cell; ``d2x`` is zero
(index x has no meaning in the new grid) and so is ``d2y`` unless the
grid has it; ``ShiftAngle`` is zero (the twist is part of the angles).
The x guard cells of the structured grid are left out. Only single null
(and limiter or closed) grids without y boundary cells are supported.

BOUT++ needs at least as many cells in y as y guard cells. For runs with
two y guard cells (``MYG = 2``, two parallel slices in each direction)
``recast(..., myg=2)`` stores the cells in two rows: cell number ``u`` of the
list is at ``(x, y) = (u // 2, u % 2)``.

Radial neighbours (``recast(..., radial=True)``)
    For transport across the flux surfaces each cell also gets its
    neighbours in x of the structured grid:

    ``xmap_inner_x``, ``xmap_inner_y``, ``xmap_outer_x``, ``xmap_outer_y``
        Global x index and y index of the neighbour at x - 1 and at x + 1
        (same y, as BOUT++ connects the regions in x); -1 if there is none.
    ``xmap_boundary``
        0 for the cells of the domain. The innermost layer of x guard cells
        on each side of the structured grid is stored too, as boundary
        cells: 1 beside closed field lines (``core``), 2 at the inner edge
        elsewhere (``pf``), 3 at the outer edge (``sol``). BOUT++ makes them
        boundary regions of these names, so the boundary conditions of the
        structured grid (``bndry_core = dirichlet(...)`` etc.) apply to
        them, and does not evolve them. They have no neighbours along the
        field and are not targets.

    The cells are then stored in two rows, and each boundary cell is stored
    above the cell it bounds (same x, y = 1 and y = 0), which is how
    BOUT++'s boundary conditions find that cell. This needs at least two
    cells across the flux surfaces.
"""

import numpy as np

#: Metric components that BOUT++ reads in the parallel slices
SLICED = ("g_11", "g_22", "g_33", "g_13", "g11", "g22", "g33", "g13", "dy", "Bxy")

#: Integers that describe the structured topology (not written)
TOPOLOGY = ("ixseps1", "ixseps2", "jyseps1_1", "jyseps2_1", "jyseps1_2", "jyseps2_2")
TOPOLOGY += ("ny_inner", "y_boundary_guards")


def single_null_neighbours(topology, zshift, shift_angle, step):
    """For each cell (x, y) of a single-null grid: the y index of its
    neighbour along y + step in BOUT++'s topology (-1 at a target), and the
    toroidal angle the field line advances to it.

    Inside the separatrix (x < ixseps1) the inner leg (y <= jyseps1_1) and
    the outer leg (y > jyseps2_2) join below the X-point, and the core in
    between is closed, crossing the branch cut between its last and first
    cell; outside, the field lines run from y = 0 to the last y.
    """
    nx, ny = zshift.shape
    x, y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    inside = x < topology["ixseps1"]
    first, last = topology["jyseps1_1"] + 1, topology["jyseps2_2"]
    core = inside & (y >= first) & (y <= last)
    neighbour = y + step
    if step == 1:
        cut = core & (y == last)
        neighbour[cut] = first
        neighbour[inside & (y == first - 1)] = last + 1
    else:
        cut = core & (y == first)
        neighbour[cut] = last
        neighbour[inside & (y == last + 1)] = first - 1
    target = (neighbour < 0) | (neighbour >= ny)
    neighbour = np.where(target, -1, neighbour)
    twist = np.where(cut, step * shift_angle[x], 0.0)
    dzeta = zshift[x, np.maximum(neighbour, 0)] - zshift + twist
    return neighbour, np.where(target, 0.0, dzeta)


def recast(source, target, mxg=2, seed=None, myg=1, radial=False):
    """Write the grid ``source`` as cells along x for shiftedmap to ``target``.

    Parameters
    ----------
    source, target : str or Path
        Structured BOUT++ grid file, and the file to write
    mxg : int
        Number of x guard cells in ``source`` (left out)
    seed : int, optional
        If given, store the cells in a random order from this seed (the
        result must not depend on the order)
    myg : int
        Number of y guard cells the grid will be run with (1 or 2): the
        number of rows the cells are stored in, and of steps along the field
        for which the metric is written
    radial : bool
        Also write the neighbours in x and the boundary cells (see the
        module docstring); the cells are then stored in two rows

    Returns
    -------
    xs, ys : numpy arrays
        Structured (x, y) indices of the cells in the order stored (with
        ``radial`` including the boundary cells, whose x is a guard index)
    """
    from netCDF4 import Dataset

    with Dataset(source) as d:
        v = d.variables
        nx, ny = int(v["nx"][...]), int(v["ny"][...])
        topology = {
            k: int(v[k][...]) if k in v else default
            for k, default in (
                ("ixseps1", nx),
                ("jyseps1_1", -1),
                ("jyseps2_1", ny // 2),
                ("jyseps1_2", ny // 2),
                ("jyseps2_2", ny - 1),
                ("y_boundary_guards", 0),
            )
        }
        if topology["jyseps2_1"] != topology["jyseps1_2"]:
            raise NotImplementedError("shiftedmap.recast supports single null only")
        if topology["y_boundary_guards"] != 0:
            raise NotImplementedError(
                "shiftedmap.recast needs a grid without y boundary cells"
            )
        zshift = np.asarray(v["zShift"][...], dtype=float)
        shift_angle = (
            np.asarray(v["ShiftAngle"][...], dtype=float)
            if "ShiftAngle" in v
            else np.zeros(nx)
        )
        cell_values = {
            name: np.asarray(var[...])
            for name, var in v.items()
            if var.dimensions[:2] == ("x", "y") and name not in TOPOLOGY
        }
        scalars = {
            name: var[...]
            for name, var in v.items()
            if var.ndim == 0 and name not in TOPOLOGY + ("nx", "ny")
        }
        attributes = {name: d.getncattr(name) for name in d.ncattrs()}
        extra_dims = {name: len(dim) for name, dim in d.dimensions.items()}

    # The interior cells, in structured order or shuffled
    xs, ys = np.meshgrid(np.arange(mxg, nx - mxg), np.arange(ny), indexing="ij")
    xs, ys = xs.ravel(), ys.ravel()
    if seed is not None:
        order = np.random.default_rng(seed).permutation(len(xs))
        xs, ys = xs[order], ys[order]
    if myg not in (1, 2):
        raise ValueError(f"myg must be 1 or 2, not {myg}")
    rows = myg
    if radial:
        if mxg < 1 or nx - 2 * mxg < 2:
            raise ValueError(
                "radial=True needs x guard cells in the grid and at least two "
                "cells across the flux surfaces"
            )
        # Each cell at the inner or outer edge, followed by its boundary cell
        # (the guard cell beyond it): stored in two rows, these share a
        # column. Then the other cells
        rows = 2
        edge = (xs == mxg) | (xs == nx - mxg - 1)
        beyond = np.where(xs[edge] == mxg, mxg - 1, nx - mxg)
        xs = np.concatenate([np.stack([xs[edge], beyond], 1).ravel(), xs[~edge]])
        ys = np.concatenate([np.stack([ys[edge], ys[edge]], 1).ravel(), ys[~edge]])
    ncells = len(xs)
    if ncells % rows != 0:
        raise ValueError(f"{ncells} cells cannot be stored in {rows} rows")
    position = np.full((nx, ny), -1)
    position[xs, ys] = np.arange(ncells)
    # Boundary cells (x guard cells of the structured grid)
    boundary = (xs < mxg) | (xs >= nx - mxg)

    values = {name: value[xs, ys][:, None] for name, value in cell_values.items()}
    # Without x guard cells BOUT++ cannot difference dx or dy itself
    values["d2x"] = np.zeros((ncells, 1))
    values.setdefault("d2y", np.zeros((ncells, 1)))
    faces = all(name in cell_values for name in ("J", "g_22", "dy"))
    if faces:
        g_22 = cell_values["g_22"]
        jxz = cell_values["J"] / np.sqrt(g_22)
        by = cell_values.get("By", cell_values.get("Bxy", np.ones(g_22.shape)))
        values["By"] = by[xs, ys][:, None]
    for name, step, face in (("forward", 1, "yhigh"), ("backward", -1, "ylow")):
        along, dzeta = single_null_neighbours(topology, zshift, shift_angle, step)
        # Boundary cells have no neighbour along the field
        neighbour = np.where(boundary, -1, along[xs, ys])
        dzeta = np.where(boundary, 0.0, dzeta[xs, ys])
        at_target = neighbour < 0
        other = position[xs, np.maximum(neighbour, 0)]
        # Cell number u of the list is stored at (u // rows, u % rows)
        values[f"pmap_{name}_x"] = np.where(at_target, ncells // rows, other // rows)[
            :, None
        ]
        values[f"pmap_{name}_y"] = np.where(at_target, 0, other % rows)[:, None]
        values[f"pmap_{name}_dzeta"] = dzeta[:, None]
        # y of the neighbour, the cell's own at a target
        there = np.where(at_target, ys, neighbour)
        # y two steps along the field, the last cell reached before a target
        second = along[xs, there]
        second = np.where(at_target | (second < 0), there, second)
        for component in SLICED:
            if component in cell_values:
                values[f"{name}_{component}"] = cell_values[component][xs, there][
                    :, None
                ]
                if myg == 2:
                    values[f"{name}_{component}_2"] = cell_values[component][
                        xs, second
                    ][:, None]
        if faces:
            # The y faces, such that BOUT++'s operators for FCI-like meshes
            # give what its field-aligned operators give. The area of a face
            # is the mean of J / sqrt(g_22) dx dz of the two cells; BOUT++
            # takes it from By at the cell and at the face. The gradient
            # across a face is the difference of the two cells divided by
            # dy sqrt(g_22_face) of the cell, and the field-aligned heat flux
            # is K J / g_22 times the difference over dy, with the means of
            # J, g_22 and dy of the two cells: g_22 at the face is chosen so
            # that the two agree (each cell has its own value for a face)
            mean = 0.5 * (jxz[xs, ys] + jxz[xs, there])
            values[f"By_cell_{face}"] = (by[xs, ys] * jxz[xs, ys] / mean)[:, None]
            jacobian = 0.5 * (cell_values["J"][xs, ys] + cell_values["J"][xs, there])
            g_22_mean = 0.5 * (g_22[xs, ys] + g_22[xs, there])
            dy = cell_values["dy"]
            dy_ratio = 0.5 * (dy[xs, ys] + dy[xs, there]) / dy[xs, ys]
            root = mean * dy_ratio * g_22_mean / jacobian
            values[f"g_22_cell_{face}"] = (root**2)[:, None]

    if radial:
        for name, step in (("inner", -1), ("outer", 1)):
            there = xs + step
            stored = (there >= 0) & (there < nx)
            other = np.where(stored, position[np.clip(there, 0, nx - 1), ys], -1)
            values[f"xmap_{name}_x"] = np.where(other < 0, -1, other // rows)[:, None]
            values[f"xmap_{name}_y"] = np.where(other < 0, 0, other % rows)[:, None]
        closed = (ys > topology["jyseps1_1"]) & (ys <= topology["jyseps2_2"])
        core = (xs < topology["ixseps1"]) & closed
        inner = np.where(core, 1, 2)
        kind = np.where(xs < mxg, inner, 3)
        values["xmap_boundary"] = np.where(boundary, kind, 0)[:, None]

    columns = ncells // rows
    values = {
        name: np.reshape(value, (columns, rows) + np.shape(value)[2:])
        for name, value in values.items()
    }
    with Dataset(target, "w") as d:
        d.createDimension("x", columns)
        d.createDimension("y", rows)
        for name, size in extra_dims.items():
            if name not in ("x", "y"):
                d.createDimension(name, size)
        attributes["parallel_transform"] = "shiftedmap"
        for name, value in attributes.items():
            d.setncattr(name, value)
        for name, value in (("nx", columns), ("ny", rows)):
            d.createVariable(name, "i4")[...] = value
        for name, value in scalars.items():
            d.createVariable(name, np.asarray(value).dtype)[...] = value
        d.createVariable("ShiftAngle", "f8", ("x",))[...] = np.zeros(columns)
        for name, value in values.items():
            dims = ("x", "y") + tuple(
                dim for dim in extra_dims if dim not in ("x", "y")
            )[: np.ndim(value) - 2]
            # BOUT++ reads grid fields as doubles (also the neighbour indices)
            d.createVariable(name, "f8", dims)[...] = value
    return xs, ys
