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
#: Distance along the field [m] that stands for "no conduction through this face"
NO_CONDUCTION = 1e8

SLICED = ("g_11", "g_22", "g_33", "g_13", "g11", "g22", "g33", "g13", "dy", "Bxy")

#: Integers that describe the structured topology (not written)
TOPOLOGY = ("ixseps1", "ixseps2", "jyseps1_1", "jyseps2_1", "jyseps1_2", "jyseps2_2")
TOPOLOGY += ("ny_inner", "y_boundary_guards")


def vertex_weights(v):
    """Weights of the cells for the value at each vertex of a flat-cell grid,
    as the flat-cell operators take them: a weighted least-squares linear fit
    through the centres of the cells that share the vertex (weight 1 / r^2),
    refused with fewer than three cells, a condition number above 1e6 or a
    weight larger than 3; then the fit through those cells and their
    neighbours across faces; then inverse distance. A vertex of the core
    boundary takes the ghost cells of its core faces by inverse distance.

    ``v`` holds the ``us_*`` variables, with ``us_cell_vertices`` (the
    vertices of the cells of the domain, -1 where a cell has fewer) and
    ``us_logical`` (the cell of each of its rows). Returns, for each vertex,
    the cells (numbers in the file) and their weights, which sum to one.
    """
    real = v["us_kind"] == 0
    rows = v["us_cell_vertices"]
    of_row = v["us_logical"][: len(rows)]
    centre = np.column_stack([v["us_R"], v["us_Z"]])
    corner = np.column_stack([v["us_vertex_R"], v["us_vertex_Z"]])
    left, right = v["us_face_L"], v["us_face_R"]
    fkind, v1, v2 = v["us_face_kind"], v["us_face_v1"], v["us_face_v2"]
    nvertex = len(corner)
    around = [[] for _ in range(nvertex)]
    for c, row in zip(of_row, rows):
        for vertex in row[row >= 0]:
            around[vertex].append(int(c))
    neighbours = {}
    for a, b in zip(left, right):
        if real[a] and real[b]:
            neighbours.setdefault(int(a), set()).add(int(b))
            neighbours.setdefault(int(b), set()).add(int(a))
    core_ghosts = [[] for _ in range(nvertex)]
    on_core = np.zeros(nvertex, bool)
    for f in np.where(fkind == 1)[0]:
        for vertex in (v1[f], v2[f]):
            core_ghosts[vertex].append(int(right[f]))
            on_core[vertex] = True

    def fit(ids, at):
        offset = centre[ids] - at
        scale = np.hypot(*offset.T).max()
        basis = np.column_stack([np.ones(len(ids)), offset / scale])
        w = 1.0 / np.maximum((offset**2).sum(1) / scale**2, 1e-12)
        normal = basis.T @ (w[:, None] * basis)
        if len(ids) < 3 or np.linalg.cond(normal) > 1e6:
            return None
        weights = np.linalg.solve(normal, basis.T * w)[0]
        return weights if np.abs(weights).max() < 3.0 else None

    def inverse_distance(ids, at):
        distance = np.maximum(np.hypot(*(centre[ids] - at).T), 1e-300)
        return (1 / distance) / (1 / distance).sum()

    result = []
    for vertex in range(nvertex):
        if on_core[vertex]:
            ids = np.array(core_ghosts[vertex])
            result.append((ids, inverse_distance(ids, corner[vertex])))
            continue
        ids = np.array(sorted(around[vertex]), int)
        if len(ids) == 0:
            result.append((ids, np.zeros(0)))
            continue
        weights = fit(ids, corner[vertex])
        if weights is None:
            wider = set(ids.tolist())
            for c in ids:
                wider |= neighbours.get(int(c), set())
            wide = np.array(sorted(wider), int)
            weights = fit(wide, corner[vertex])
            if weights is not None:
                ids = wide
        if weights is None:
            weights = inverse_distance(ids, corner[vertex])
        result.append((ids, np.asarray(weights, float)))
    return result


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


def recast_faces(source, target, myg=2, radial_only=False):
    """Write a mesh of flux-tube cells given by a list of faces as cells for
    BOUT++'s shiftedmap transform.

    ``source`` is a flat-cell grid file as written for Hermes-3's flat-cell
    operators (variables ``us_*``): cells of any shape in the poloidal plane
    whose faces either lie on a flux surface or are crossed by the magnetic
    field, for example the wall-conforming meshes of GOAT. Read from it:

    - per cell: ``us_kind`` (0 for the cells of the domain), ``us_vol``
      (volume per radian), ``us_B``, ``us_Bt``, ``us_R``, ``us_Z``, ``us_psi``;
    - per face: the two cells ``us_face_L``, ``us_face_R``, ``us_face_kind``
      (0 between cells, 1 core boundary, 2 wall), ``us_face_flux`` (poloidal
      flux from L to R per radian, zero on a flux surface), ``us_face_B``,
      ``us_face_kpar`` (flux-tube area over parallel distance, per radian) and
      the transmissibility across the field, per radian: ``us_face_tiso``
      (whole gradient perpendicular to the field, as the structured
      operators have it) or, with ``radial_only``, ``us_face_tperp`` (only
      the part across the flux surfaces).

    Cells do not have a metric tensor, so the grid gives BOUT++ what its
    operators take from one: with ``dx = dy = 1`` the Jacobian is the volume
    per radian, ``g_22`` is the square of the length of the cell along the
    field (its volume over the area of its flux tube, so that the gradient
    along the field from the two neighbours is the Green-Gauss gradient; in a
    triangle this is about half the distance between the neighbours),
    ``g33 = (B / (Bp R))^2`` as on a field-aligned
    tokamak grid (a step in toroidal angle at a fixed place on the field line
    is a step across the field within the flux surface), and ``By_cell_ylow/yhigh`` and
    ``g_22_cell_ylow/yhigh`` give each face along the field its flux-tube
    area (flux / B), ``target_area_factor_ylow/yhigh`` the surface area of a
    wall face over that area (if the source has ``us_face_area``), and the
    distance to the neighbour (area / kpar; where the
    source has kpar = 0 on a face the field crosses, as it can next to an
    X-point, the distance is ``NO_CONDUCTION``: flow through the face, no
    conduction). Across
    the field every face has its own coefficient:

    ``xmap_inner_coef``, ``xmap_outer_coef``, ``xmap_forward_coef``, ``xmap_backward_coef``
        Transmissibility [m, per radian] of the face towards the inner
        and outer radial neighbour and towards the neighbours along the
        field (whose faces are in general not normal to the flux surfaces):
        the diffusive flow into the cell is ``D * coef * (f_neighbour - f)``.

    ``xmap_inner_exb``, ``xmap_outer_exb``, ``xmap_forward_exb``, ``xmap_backward_exb``
        For the E x B flow of a potential that varies in z [m / T]: the
        flow out of the cell through the face, per unit of density, is this
        times the difference in z of the potential on the face. It is the
        length of the face along the flux surface over the poloidal field,
        with the sign of the face's normal, and opposite in the two cells
        at a face. Written if the source has the geometry of the faces
        (``us_face_length``, ``us_face_Bp``, ``us_face_nR``, ``us_face_nZ``,
        with the normal from L to R) and the poloidal part of the unit
        vector along the field in each cell (``us_bR``, ``us_bZ``).

    ``xmap_inner_exb_poloidal``, ``xmap_outer_exb_poloidal``, ``xmap_forward_exb_poloidal``, ``xmap_backward_exb_poloidal``
        For the E x B flow from the potential at one z [m / T], which is
        all of it for a potential that does not vary in z: the flow out of
        the cell through the face, per unit of density and of toroidal
        angle, is this times a difference of the potential between the two
        ends of the face. For the faces towards the inner and outer
        neighbour that is the difference along the field, (potential on the
        forward face - potential on the backward face), averaged over the
        two cells at the face; for the faces towards the forward and
        backward neighbour it is the difference across the flux surfaces,
        (potential on the outer face - potential on the inner face),
        averaged likewise. The coefficient is R Bt / B^2 on the face with a
        sign, opposite in the two cells at a face. Written with the
        coefficients above.

    ``xmap_inner_face``, ``xmap_outer_face``, ``xmap_forward_face``, ``xmap_backward_face``
        Where each face is between the centre of the cell (0) and that of
        the neighbour (1), for values on the face: cell + this *
        (neighbour - cell). BOUT++ takes the potential on the faces from it
        and, with a slope limiter, the advected field. One half without ``us_face_Rmid`` and
        ``us_face_Zmid`` in the source, and at the core boundary.

    ``xmap_forward_radial_coef``, ``xmap_backward_radial_coef``
        The part of the two coefficients along the field that belongs to the
        gradient across the flux surfaces (``us_face_tperp``), for fields
        that vary in z: there the direction within the flux surface is the z
        direction (see ``g33``).

    ``xmap_{side}_skew_{k}_x``, ``_y``, ``_w``, for k = 0, 1, ...
        With ``us_face_sptr``, ``us_face_scell`` and ``us_face_sw`` in the
        source: the correction for skewed faces of the flat-cell form,
        ``us_face_viso`` (``us_face_vperp`` with ``radial_only``) times the
        difference of the field between the two ends of the face, each end
        a weighted sum over the cells around it. Entry k is a cell (stored
        position as in ``xmap_inner_x``, ``_y``; -1 where a cell has fewer
        entries) and its weight, with the sign for the flow into the cell.
        BOUT++ bounds the correction as the flat-cell form does. Faces
        between two cells, and the core face on the inner side of a cell at
        the core. A ghost cell of the source holds the value on its face; an
        entry that reaches one takes that value from the list: at the core
        the mean of the boundary cell and the cell it bounds, at a wall
        along a flux surface (no flow on the list) the cell's own value. A
        face whose stencil reaches a target keeps the two-point flow. On the
        faces along the field ``_wr`` is the same
        with ``us_face_vperp``, the partner of the radial coefficients, for
        the parts of a field that vary in z in the potential solve; with
        ``us_bR`` and ``us_bZ`` in the source, ``_dzeta`` is the toroidal
        angle along the field line from the stored cell to the entry's cell.
        With the vertices of the faces and of the cells (``us_face_v1``,
        ``us_face_v2``, ``us_vertex_R``, ``us_vertex_Z``,
        ``us_cell_vertices``, ``us_logical``), ``_exb`` gives the poloidal
        E x B flow out of the cell through the face per unit of toroidal
        angle (see ``xmap_{side}_exb_poloidal``), on the same faces and with
        the entries of all the weights merged: ``K2 * (potential at end 2 -
        potential on the face) - K1 * (potential at end 1 - potential on the
        face)``, with ``K = R Bt / B^2`` and end 2 ahead going anticlockwise
        round the cell in (R, Z). The weights give the first two terms;
        BOUT++ subtracts their sum times the potential on the face. The
        values at the ends are those of the flat-cell code (see
        ``vertex_weights``), K by the same weights. Summed over the faces of
        a cell the values at the ends cancel: the divergence of the flows is
        then the flux of curl(b / B) through each face (the difference of K
        between its ends) times the potential on it, the compression of the
        E x B flow, on any cell shape. With ``us_face_vpar`` (and ``us_face_kparn``, the
        coefficient of the two-point term then used for the distance along
        the field), ``_par`` on the faces along the field is the correction
        of the parallel gradient beside triangles and skewed cells:
        ``us_face_vpar`` / ``us_face_kparn`` times the difference between the
        ends of the face, which BOUT++ adds to the neighbour's value.

    The cells at the core boundary get a boundary cell each (``xmap_boundary``
    = 1), stored above them, with half the coefficient of the boundary face,
    so that a Dirichlet condition on the boundary cell puts its value on the
    face. The cells are stored in two rows; with an odd number of cells a
    padding cell (``xmap_boundary`` = 4) completes the last column. Wall
    faces crossed by the field are targets.

    Each face between two cells must be the same face seen from both (the
    forward face of one is the backward face of the other, the outer face of
    one the inner face of the other): a cell with two faces to cells on one
    side along the field is refused. Not yet handled: a cell with a wall face
    and a cell on the same side along the field keeps the cell as its
    neighbour, and the flow through that part of the wall is left out; the
    fraction of the wall flux this leaves out is returned. Without the stencils in the source, faces across
    the field are treated with two points (no correction for skewed faces).

    Returns
    -------
    dict with ``cells`` (the source cell number of each stored cell, -1 for
    padding, and for a boundary cell the number of the cell it bounds),
    ``boundary`` (xmap_boundary of each stored cell) and
    ``wall_flux_left_out`` (fraction).
    """
    from netCDF4 import Dataset

    if myg not in (1, 2):
        raise ValueError(f"myg must be 1 or 2, not {myg}")
    with Dataset(source) as d:
        v = {
            name: np.asarray(d[name][...])
            for name in d.variables
            if name.startswith("us_")
        }
    kind = v["us_kind"]
    left, right = v["us_face_L"], v["us_face_R"]
    fkind, flux = v["us_face_kind"], v["us_face_flux"]
    area = np.abs(flux) / v["us_face_B"]  # of the flux tube, per radian
    crossed = np.abs(flux) > 1e-9 * np.abs(flux).max()
    psi, vol = v["us_psi"], v["us_vol"]
    across = v["us_face_tperp" if radial_only else "us_face_tiso"]
    ncell = len(kind)
    real = kind == 0

    # Neighbours of each cell: along the field (the face the field leaves
    # through, and the one it enters through) and on the flux surfaces
    forward = np.full(ncell, -1)  # face
    backward = np.full(ncell, -1)
    inner = np.full(ncell, -1)
    outer = np.full(ncell, -1)
    core_face = np.full(ncell, -1)
    wall_total = wall_left_out = 0.0

    def other(f, c):
        return right[f] if left[f] == c else left[f]

    def better(f, old):
        """Between two faces on one side: a cell rather than the wall, then the larger flux"""
        if old < 0:
            return True
        if (fkind[f] == 0) != (fkind[old] == 0):
            return fkind[f] == 0
        return abs(flux[f]) > abs(flux[old])

    faces_of = [[] for _ in range(ncell)]
    for f in range(len(left)):
        for c in (left[f], right[f]):
            if real[c]:
                faces_of[c].append(f)
    for c in np.where(real)[0]:
        for f in faces_of[c]:
            if crossed[f]:
                out = (flux[f] > 0) == (left[f] == c)
                side = forward if out else backward
                if better(f, side[c]):
                    side[c] = f
            elif fkind[f] == 1:
                core_face[c] = f
            elif fkind[f] == 0:
                side = inner if psi[other(f, c)] < psi[c] else outer
                if side[c] >= 0:
                    raise ValueError(
                        f"cell {c}: two cells on one side across the flux surfaces"
                    )
                side[c] = f
        for f in faces_of[c]:
            if crossed[f] and fkind[f] == 2:
                wall_total += abs(flux[f])
                if f not in (forward[c], backward[c]):
                    wall_left_out += abs(flux[f])
        if forward[c] < 0 or backward[c] < 0:
            raise ValueError(f"cell {c}: the field does not pass through it")

    # Each face between two cells must be the same face seen from both: the
    # forward face of one cell the backward face of the other, the outer face
    # of one the inner face of the other. BOUT++ pairs the flows through a
    # face from the two cells, and the angles along the field line to the
    # neighbours are then opposite. A cell with two faces to cells on one
    # side along the field keeps only one of them: refuse such meshes rather
    # than lose the flow through the other face or connect the cells one way
    cells = np.arange(ncell)
    problems = []
    for name, face, partner in (
        ("forward", forward, backward),
        ("backward", backward, forward),
        ("inner", inner, outer),
        ("outer", outer, inner),
    ):
        f = np.maximum(face, 0)
        beyond = np.where(left[f] == cells, right[f], left[f])
        one_way = real & (face >= 0) & (fkind[f] == 0) & (partner[beyond] != face)
        problems += [
            f"cell {c}: its {name} neighbour {beyond[c]} does not have it as its "
            "neighbour on the other side"
            for c in np.where(one_way)[0]
        ]
    kept = np.zeros(len(left), bool)
    for face in (forward, backward, inner, outer):
        kept[face[face >= 0]] = True
    between = (fkind == 0) & real[left] & real[right]
    problems += [
        f"face {f} between cells {left[f]} and {right[f]} is not used"
        for f in np.where(between & ~kept)[0]
    ]
    if problems:
        raise ValueError(
            f"{len(problems)} face(s) are not shared by the two cells at them "
            "(only one face to a cell on each side is supported): "
            + "; ".join(problems[:5])
        )

    # Stored order: each cell at the core boundary followed by its boundary
    # cell (they share a column of the two rows), then the other cells
    at_core = np.where(real & (core_face >= 0))[0]
    others = np.where(real & (core_face < 0))[0]
    source_cell = np.concatenate([np.repeat(at_core, 2), others])
    boundary = np.concatenate(
        [np.tile([0, 1], len(at_core)), np.zeros(len(others), int)]
    )
    if len(source_cell) % 2:
        source_cell = np.append(source_cell, -1)
        boundary = np.append(boundary, 4)
    n = len(source_cell)
    columns = n // 2
    domain = boundary == 0
    position = np.full(ncell, -1)
    position[source_cell[domain]] = np.where(domain)[0]
    guard = np.full(ncell, -1)  # the boundary cell of each cell at the core
    guard[source_cell[boundary == 1]] = np.where(boundary == 1)[0]
    cell = np.where(
        source_cell < 0, source_cell[0], source_cell
    )  # geometry of padding: any cell

    def of_face(face, quantity, default):
        return np.where(face >= 0, quantity[np.maximum(face, 0)], default)

    # Distance along the field to the neighbour through each face: to a cell
    # area / kpar, to a target twice the distance to the wall face. Where the
    # source has no conduction through a face the field crosses (kpar = 0:
    # next to an X-point the line between two cell centres can point against
    # the field), the distance is NO_CONDUCTION, which leaves the flow of
    # particles through the face and removes the conduction.
    # Beside triangles and skewed cells the source may give the coefficient
    # of the corrected form (us_face_kparn, with us_face_vpar; see _par)
    kpar = v.get("us_face_kparn", v["us_face_kpar"])
    step = {}
    for name, face in (("forward", forward), ("backward", backward)):
        with np.errstate(divide="ignore", invalid="ignore"):
            step[name] = np.where(
                kpar[face] > 0, area[face] / kpar[face], NO_CONDUCTION
            )
    # Length of the cell along the field: its volume over the area of its flux
    # tube. This is the length in the parallel gradient of a cell-centred
    # field, (f_forward - f_backward) / (2 length), which then equals the
    # Green-Gauss gradient (sum of face values times flux-tube areas over the
    # volume) of the flat-cell form. The mean of the two steps is not that
    # length in a triangle, which has half the volume of the four-sided cell
    # with the same steps.
    tube = 0.5 * (area[forward] + area[backward])
    length = np.where(real, vol / np.where(tube > 0, tube, 1.0), 1.0)
    for name, face in (("forward", forward), ("backward", backward)):
        # A target: twice the distance to the wall face, or the length of the
        # cell where the source gives no distance
        to_wall = np.where(kpar[face] > 0, 2 * step[name], length)
        step[name] = np.where(fkind[face] == 2, to_wall, step[name])
        step[name] = np.where(real, step[name], 1.0)
    # Distance for the toroidal angle along the field line to the neighbour:
    # the step, or the two half lengths where the step is NO_CONDUCTION
    advance = {}
    for name, face in (("forward", forward), ("backward", backward)):
        beyond = np.where(left[face] == np.arange(ncell), right[face], left[face])
        halves = 0.5 * (length + np.where(real[beyond], length[beyond], length))
        advance[name] = np.where(step[name] < NO_CONDUCTION, step[name], halves)

    ones, zeros = np.ones((n, 1)), np.zeros((n, 1))
    values = {"dx": ones, "dy": ones, "d2x": zeros, "d2y": zeros, "By": ones}
    values |= {"J": vol[cell][:, None], "Bxy": v["us_B"][cell][:, None]}
    g_22 = (length**2)[cell][:, None]
    radius = v["us_R"][cell][:, None]
    values |= {"g_11": ones, "g11": ones, "g_22": g_22, "g22": 1 / g_22}
    # Across the field within a flux surface, a step in toroidal angle at a
    # fixed place on the field line: g33 = (B / (Bp R))^2, as on a
    # field-aligned tokamak grid
    with np.errstate(divide="ignore", invalid="ignore"):  # ghost cells: no geometry
        binormal = v["us_B"] ** 2 / (
            (v["us_B"] ** 2 - v["us_Bt"] ** 2) * v["us_R"] ** 2
        )
        own_metric = {
            "J": vol,
            "Bxy": v["us_B"],
            "g_22": length**2,
            "g22": 1 / length**2,
            "g_33": v["us_R"] ** 2,
            "g33": binormal,
        }
    values |= {"g_33": radius**2, "g33": binormal[cell][:, None]}
    for name in ("g_12", "g_13", "g_23", "g12", "g13", "g23", "zShift"):
        values[name] = zeros
    values |= {
        "Rxy": radius,
        "Zxy": v["us_Z"][cell][:, None],
        "psi": psi[cell][:, None],
    }
    values["core_layer"] = ((core_face[cell] >= 0) & domain)[:, None].astype(float)
    values["xmap_boundary"] = boundary[:, None].astype(float)
    jxz = (vol / length)[cell]

    def stored(neighbour):
        """(x, y) in the two rows of the stored position of each source cell, -1 if none"""
        return np.where(neighbour < 0, -1, neighbour // 2), np.where(
            neighbour < 0, 0, neighbour % 2
        )

    for name, face, low in (
        ("forward", forward, "yhigh"),
        ("backward", backward, "ylow"),
    ):
        f = face[cell]
        neighbour = np.where(
            fkind[f] == 0, position[np.where(left[f] == cell, right[f], left[f])], -1
        )
        neighbour = np.where(domain, neighbour, -1)
        # Targets are marked as the outer boundary, which BOUT++'s default y
        # boundary iterator visits
        x, y = stored(neighbour)
        values[f"pmap_{name}_x"] = np.where(neighbour < 0, columns, x)[:, None]
        values[f"pmap_{name}_y"] = y[:, None]
        # Toroidal angle along the field line to the neighbour
        there = np.where(neighbour >= 0, source_cell[np.maximum(neighbour, 0)], cell)
        pitch = 0.5 * (
            v["us_Bt"][cell] / (v["us_B"][cell] * v["us_R"][cell])
            + v["us_Bt"][there] / (v["us_B"][there] * v["us_R"][there])
        )
        sign = 1.0 if name == "forward" else -1.0
        values[f"pmap_{name}_dzeta"] = np.where(
            neighbour >= 0, sign * advance[name][cell] * pitch, 0.0
        )[:, None]
        values[f"By_cell_{low}"] = (jxz / area[f])[:, None]
        values[f"g_22_cell_{low}"] = (step[name][cell] ** 2)[:, None]
        if "us_face_area" in v:
            # At a target: surface area of the wall face over the area of the
            # flux tube (1 / sine of the angle between the field and the wall)
            at_wall = (fkind[f] == 2) & domain & (area[f] > 0)
            values[f"target_area_factor_{low}"] = np.where(
                at_wall, v["us_face_area"][f] / np.where(area[f] > 0, area[f], 1.0), 1.0
            )[:, None]
        # The metric in the parallel slices: the neighbour's, the cell's own at a target
        second_face = face[there]
        second = np.where(
            fkind[second_face] == 0,
            np.where(left[second_face] == there, right[second_face], left[second_face]),
            there,
        )
        second = np.where(neighbour >= 0, second, there)
        for component in SLICED:
            if component in values:
                # The cell's own value where it varies, else the stored field
                for suffix, at in (("", there), ("_2", second)):
                    if suffix and myg != 2:
                        continue
                    values[f"{name}_{component}{suffix}"] = (
                        own_metric[component][at][:, None]
                        if component in own_metric
                        else values[component]
                    )
        values[f"xmap_{name}_coef"] = np.where(neighbour >= 0, across[f], 0.0)[:, None]
        # Its part across the flux surfaces: what remains for a field that
        # varies in z, where the direction within the flux surface is z
        values[f"xmap_{name}_radial_coef"] = np.where(
            (neighbour >= 0) & domain, v["us_face_tperp"][f], 0.0
        )[:, None]

    for name, face in (("inner", inner), ("outer", outer)):
        f = face[cell]
        neighbour = np.where(
            f >= 0,
            position[
                np.where(
                    left[np.maximum(f, 0)] == cell,
                    right[np.maximum(f, 0)],
                    left[np.maximum(f, 0)],
                )
            ],
            -1,
        )
        coefficient = of_face(f, across, 0.0)
        if name == "inner":
            # The boundary cell beyond the core face: a guard cell, so half
            # the coefficient of the face puts a Dirichlet value on the face
            at_boundary = (core_face[cell] >= 0) & domain
            neighbour = np.where(at_boundary, guard[cell], neighbour)
            coefficient = np.where(
                at_boundary, 0.5 * of_face(core_face[cell], across, 0.0), coefficient
            )
        else:
            # A boundary cell sees the cell it bounds
            is_guard = boundary == 1
            neighbour = np.where(is_guard, position[cell], neighbour)
            coefficient = np.where(
                is_guard, 0.5 * of_face(core_face[cell], across, 0.0), coefficient
            )
        neighbour = np.where(
            domain | ((boundary == 1) & (name == "outer")), neighbour, -1
        )
        x, y = stored(neighbour)
        values[f"xmap_{name}_x"], values[f"xmap_{name}_y"] = x[:, None], y[:, None]
        values[f"xmap_{name}_coef"] = np.where(neighbour >= 0, coefficient, 0.0)[
            :, None
        ]
    for name in ("forward", "backward"):
        values[f"xmap_{name}_coef"] = np.where(
            domain[:, None], values[f"xmap_{name}_coef"], 0.0
        )

    # Stencils over the cells around the ends of the faces, for the faces
    # between cells and the core faces (on the inner side of a cell at the
    # core). _dzeta: the toroidal angle along the field line from the stored
    # cell to each cell of the stencil, for fields that vary in z:
    # (offset . b_pol) / |b_pol|^2 Bt / (B R), the step of the neighbours
    # along the field (pmap_*_dzeta) to first order
    with_skew = all(f"us_face_{name}" in v for name in ("sptr", "scell", "sw"))
    with_angle = "us_bR" in v and "us_bZ" in v
    with_exb = all(
        f"us_{name}" in v
        for name in (
            "face_v1",
            "face_v2",
            "vertex_R",
            "vertex_Z",
            "face_nR",
            "face_nZ",
            "cell_vertices",
            "logical",
        )
    )
    # A ghost cell of the source holds the value on its face. On the list
    # that is, at the core, the mean of the boundary cell and the cell it
    # bounds (as BOUT++'s boundary conditions set the boundary cell) and, at
    # a wall along a flux surface, where the list has no flow, the cell's own
    # value (zero gradient, the flat-cell code's ghost value unless a
    # component sets another). At a target the value is in the parallel
    # slices, which the sums do not reach: a face whose stencil needs one
    # keeps the two-point flow
    ghost_face = np.full(ncell, -1)
    on_boundary = np.where(fkind != 0)[0]
    ghost_face[right[on_boundary]] = on_boundary

    def on_list(s, w):
        """The stored cells and their weights for weight w on source cell s; None at a target"""
        g = ghost_face[s]
        if real[s]:
            terms = ((position[s], w),)
        elif g < 0 or crossed[g]:
            return None
        elif fkind[g] == 1:
            terms = ((guard[left[g]], 0.5 * w), (position[left[g]], 0.5 * w))
        else:
            terms = ((position[left[g]], w),)
        return None if any(at < 0 for at, _ in terms) else terms

    sides = (
        ("inner", inner),
        ("outer", outer),
        ("forward", forward),
        ("backward", backward),
    )

    def faces_of_side(face, name):
        """The face of each stored cell on a side (-1 if none): between cells,
        or the core face on the inner side of a cell at the core"""
        c = source_cell[domain]
        f = face[c]
        if name == "inner":
            f = np.where(core_face[c] >= 0, core_face[c], f)
        f = np.where((f >= 0) & (fkind[np.maximum(f, 0)] != 2), f, -1)
        out = np.full(n, -1)
        out[domain] = f
        return out

    skew_entries, exb_entries, coefficients = {}, {}, {}
    if with_skew:
        # Correction for skewed faces: the flat-cell form's difference
        # between the two ends of a face, with the sign for the flow into
        # the stored cell, times the face's coefficient for the whole
        # gradient across the field (_w) and, on the faces along the field,
        # for its part across the flux surfaces (_wr, as the radial
        # coefficients). _par, on the faces along the field: the correction
        # of the parallel gradient beside triangles and skewed cells,
        # us_face_vpar times the difference between the ends of the face,
        # over the coefficient of the two-point term (us_face_kparn): added
        # to the neighbour's value
        skewed = v["us_face_vperp" if radial_only else "us_face_viso"]
        radial_part = v.get("us_face_vperp", skewed)
        start, stencil, weight = v["us_face_sptr"], v["us_face_scell"], v["us_face_sw"]
        with_par = "us_face_vpar" in v

        def ends_of(f):
            """Weight of each stored cell in the difference between the ends of face f"""
            out = {}
            for s, w in zip(
                stencil[start[f] : start[f + 1]], weight[start[f] : start[f + 1]]
            ):
                terms = on_list(s, w)
                if terms is None:
                    return None
                for at, part in terms:
                    out[at] = out.get(at, 0.0) + part
            return out

        for name, face in sides:
            entries = [{} for _ in range(n)]
            whole_of, radial_of, par_of = np.zeros(n), np.zeros(n), np.zeros(n)
            for p, f in enumerate(faces_of_side(face, name)):
                if f < 0:
                    continue
                around = ends_of(f)
                if around is None:
                    continue
                sign = 1.0 if left[f] == source_cell[p] else -1.0
                if values[f"xmap_{name}_coef"][p, 0] != 0:
                    whole_of[p], radial_of[p] = skewed[f], radial_part[f]
                if with_par and name in ("forward", "backward") and kpar[f] > 0:
                    par_of[p] = v["us_face_vpar"][f] / kpar[f]
                for at, w in around.items():
                    entries[p][at] = entries[p].get(at, 0.0) + sign * w
            skew_entries[name] = entries
            coefficients[name] = {"w": whole_of}
            if name in ("forward", "backward"):
                coefficients[name]["wr"] = radial_of
                if with_par:
                    coefficients[name]["par"] = par_of

    if with_exb:
        # _exb: the poloidal E x B flow out of the cell through the face, per
        # unit of toroidal angle: the circulation of potential * b / B along
        # the two toroidal edges of the face, with the potential on the face
        # taken out (BOUT++ subtracts the sum of the weights times it):
        #   K2 (potential2 - face) - K1 (potential1 - face), K = R Bt / B^2,
        # with end 2 ahead going anticlockwise round the cell in (R, Z) (turn
        # orders the ends). The potential and K at each end are the vertex
        # values of the flat-cell code. Summed over the faces of a cell the
        # ends cancel, so that the divergence of these flows is the flux of
        # curl(b / B) through the faces (sum of K differences) times the
        # potential on each face: n times it is the compression, and the
        # flows are consistent with it on any cell shape
        ahead_r = v["us_vertex_R"][v["us_face_v2"]] - v["us_vertex_R"][v["us_face_v1"]]
        ahead_z = v["us_vertex_Z"][v["us_face_v2"]] - v["us_vertex_Z"][v["us_face_v1"]]
        turn = -np.sign(ahead_r * v["us_face_nZ"] - ahead_z * v["us_face_nR"])
        with np.errstate(divide="ignore", invalid="ignore"):  # unused ghost cells
            toroidal = v["us_R"] * v["us_Bt"] / v["us_B"] ** 2
        at_vertex, k_vertex = [], []
        for ids, weights in vertex_weights(v):
            k_vertex.append(float(np.dot(weights, toroidal[ids])) if len(ids) else 0.0)
            terms = [on_list(s, w) for s, w in zip(ids, weights)]
            at_vertex.append(
                None if any(t is None for t in terms) else [x for t in terms for x in t]
            )
        for name, face in sides:
            entries = [{} for _ in range(n)]
            for p, f in enumerate(faces_of_side(face, name)):
                if f < 0:
                    continue
                ends = (v["us_face_v2"][f], 1.0), (v["us_face_v1"][f], -1.0)
                if any(at_vertex[vertex] is None for vertex, _ in ends):
                    continue
                sign = 1.0 if left[f] == source_cell[p] else -1.0
                for vertex, end in ends:
                    factor = sign * turn[f] * end * k_vertex[vertex]
                    for at, w in at_vertex[vertex]:
                        entries[p][at] = entries[p].get(at, 0.0) + factor * w
            exb_entries[name] = entries

    for name, _ in sides:
        skew = skew_entries.get(name, [{}] * n)
        exb = exb_entries.get(name, [{}] * n)
        keys = [sorted(set(a) | set(b)) for a, b in zip(skew, exb)]
        for k in range(max(len(e) for e in keys)):
            at = np.array([e[k] if k < len(e) else -1 for e in keys])
            x, y = stored(at)
            values[f"xmap_{name}_skew_{k}_x"] = x[:, None]
            values[f"xmap_{name}_skew_{k}_y"] = y[:, None]
            if name in skew_entries:
                difference = np.array([e.get(c, 0.0) for e, c in zip(skew, at)])
                for tag, coefficient in coefficients[name].items():
                    values[f"xmap_{name}_skew_{k}_{tag}"] = (coefficient * difference)[
                        :, None
                    ]
            if name in exb_entries:
                values[f"xmap_{name}_skew_{k}_exb"] = np.array(
                    [e.get(c, 0.0) for e, c in zip(exb, at)]
                )[:, None]
            if with_angle:
                there = source_cell[np.maximum(at, 0)]
                b_r, b_z = v["us_bR"][cell], v["us_bZ"][cell]
                along = (
                    (v["us_R"][there] - v["us_R"][cell]) * b_r
                    + (v["us_Z"][there] - v["us_Z"][cell]) * b_z
                ) / np.maximum(b_r**2 + b_z**2, 1e-300)
                pitch = v["us_Bt"][cell] / (v["us_B"][cell] * v["us_R"][cell])
                values[f"xmap_{name}_skew_{k}_dzeta"] = np.where(
                    at >= 0, along * pitch, 0.0
                )[:, None]

    geometry = ("us_face_length", "us_face_Bp", "us_face_nR", "us_face_nZ")
    inner_or_core = np.where(core_face >= 0, core_face, inner)
    if all(name in v for name in (*geometry, "us_bR", "us_bZ")):
        # E x B flow out of the cell through each face, for a potential that
        # varies in z: (length of the face along the flux surface) / Bp, with
        # the sign of (normal x poloidal field direction) . e_zeta in
        # right-handed (R, zeta, Z). Opposite in the two cells at a face.
        for name, face in (
            ("inner", inner_or_core),
            ("outer", outer),
            ("forward", forward),
            ("backward", backward),
        ):
            f = np.maximum(face[cell], 0)
            outward = np.where(left[f] == cell, 1.0, -1.0)  # the normal is from L to R
            partner = np.where(
                fkind[f] == 0, np.where(left[f] == cell, right[f], left[f]), cell
            )
            t_r = v["us_bR"][cell] + v["us_bR"][partner]
            t_z = v["us_bZ"][cell] + v["us_bZ"][partner]
            with np.errstate(divide="ignore", invalid="ignore"):
                cross = (
                    v["us_face_nZ"][f] * t_r - v["us_face_nR"][f] * t_z
                ) / np.hypot(t_r, t_z)
                flow = outward * v["us_face_length"][f] * cross / v["us_face_Bp"][f]
            crossed = (fkind[f] == 0) | ((fkind[f] == 1) & (name == "inner"))
            has = (face[cell] >= 0) & domain & crossed
            values[f"xmap_{name}_exb"] = np.where(has, flow, 0.0)[:, None]
        # The rest of the E x B flow, from the potential at one z: through a
        # face on a flux surface from its difference along the field between
        # the two ends of the face, through a face the field crosses from its
        # difference across the flux surfaces. Both are R Bt / B^2 times the
        # difference between the ends of the face (the circulation of
        # potential * b / B along the two toroidal edges of the face), with
        # signs that go around the cell. Which way round follows from the
        # faces on flux surfaces: outer faces have xmap_outer_exb of one sign.
        sense = np.sum(values["xmap_outer_exb"]) - np.sum(values["xmap_inner_exb"])
        sense = 1.0 if sense >= 0 else -1.0
        with np.errstate(divide="ignore", invalid="ignore"):  # ghost cells
            toroidal = v["us_R"] * v["us_Bt"] / v["us_B"] ** 2
        for name, face, sign in (
            ("inner", inner_or_core, 1.0),
            ("outer", outer, -1.0),
            ("forward", forward, 1.0),
            ("backward", backward, -1.0),
        ):
            f = np.maximum(face[cell], 0)
            partner = np.where(
                fkind[f] == 0, np.where(left[f] == cell, right[f], left[f]), cell
            )
            crossed = (fkind[f] == 0) | ((fkind[f] == 1) & (name == "inner"))
            has = (face[cell] >= 0) & domain & crossed
            values[f"xmap_{name}_exb_poloidal"] = np.where(
                has, sense * sign * 0.5 * (toroidal[cell] + toroidal[partner]), 0.0
            )[:, None]
            # Where the face is between the two cell centres, along its normal
            between = np.full(len(cell), 0.5)
            if "us_face_Rmid" in v and "us_face_Zmid" in v:
                normal = v["us_face_nR"][f], v["us_face_nZ"][f]
                to_face = (v["us_face_Rmid"][f] - v["us_R"][cell]) * normal[0] + (
                    v["us_face_Zmid"][f] - v["us_Z"][cell]
                ) * normal[1]
                to_cell = (v["us_R"][partner] - v["us_R"][cell]) * normal[0] + (
                    v["us_Z"][partner] - v["us_Z"][cell]
                ) * normal[1]
                with np.errstate(divide="ignore", invalid="ignore"):
                    fraction = np.clip(to_face / to_cell, 0.0, 1.0)
                between = np.where((partner != cell) & (to_cell != 0), fraction, 0.5)
            values[f"xmap_{name}_face"] = np.where(has, between, 0.5)[:, None]

    with Dataset(target, "w") as d:
        d.createDimension("x", columns)
        d.createDimension("y", 2)
        d.setncattr("parallel_transform", "shiftedmap")
        for name, value in (("nx", columns), ("ny", 2)):
            d.createVariable(name, "i4")[...] = value
        d.createVariable("ShiftAngle", "f8", ("x",))[...] = np.zeros(columns)
        for name, value in values.items():
            # BOUT++ reads grid fields as doubles (also the neighbour indices)
            d.createVariable(name, "f8", ("x", "y"))[...] = np.asarray(
                value, float
            ).reshape(columns, 2)
    return {
        "cells": np.where(source_cell < 0, -1, source_cell),
        "boundary": boundary,
        "wall_flux_left_out": wall_left_out / wall_total if wall_total > 0 else 0.0,
    }
