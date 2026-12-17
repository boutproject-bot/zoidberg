#!/usr/bin/env python3
"""Unstructured FCI grid for the HaGrids island-divertor example.

Same field and domain as the structured example ``HaGrids.py`` (zoidberg
PR #100): the analytic island-divertor field ``Islanddivertor`` and the
region between an inner flux surface and an outer line made of a flux
surface and the divertor target (``Alpha17TOP3``/``Alpha17DOWN3``), traced
with the ``Markarov_grid`` methods of ``HaGrids.py``; 1/``symmetry`` of the
torus with ``ny`` poloidal planes. With ``--style closed`` (the default of
``HaGrids.py``) the island behind the target is cut out of the domain as
well, which the structured grid cannot do. The lines are those of
``HaGrids.py`` unchanged (same calls and settings; its Poincaré plot is
only drawn there and does not change them). Every poloidal plane is meshed
independently with gmsh, each line as the polygon through its nz // 4
points (corners kept, every point a wall node). The structured grid follows
the periodic cubic spline (``RZline``) through the same points instead; at
nz = 1024 the two differ by at most 0.15 mm on the flux surfaces and about
2.2 mm at the target corners of the closed style, where the spline
overshoots.

There are no Dirichlet nodes: all nodes evolve, and the lines are only
marked as walls for the classification of the field lines. A field line is
a wall hit only where it leaves the mesh (``near_wall_hits=False``), so the
field lines crossing the divertor target are hits, while the flux-surface
parts of the lines (core and outer flux surface) get no artificial hits
from the first layer of cells. They are not free of hits: boundary nodes
whose start point lies on a line can still hit that line (a few % of the
boundary nodes; their share of the volume falls with the mesh size). Hits on the inner line (``xt_prime = -1``,
core side) are in Hermes-3's ``YBoundary`` only with ``mesh:inner_x =
true``, hits on the outer line (``xt_prime = nx``) with ``mesh:outer_x =
true`` (the default).

    python HaGrids_unstructured.py                      # nz = 1024, 1 cm
    python HaGrids_unstructured.py --nz 256 --mesh-size 0.03 -o cheap.fci.nc
    python HaGrids_unstructured.py --style open --plot planes.png

The physical parameters default to those of ``HaGrids.py`` and can be
changed with the options below. ``HaGrids.py`` is loaded from ``--hagrids``
(default: next to this file); it must have its script part under
``if __name__ == "__main__":``: everything from the ``# %% Poincare plot``
parameter block on, indented under that line (PR #100 will contain this
guard). ``flag_type_A_fun = 1`` in the script
part of ``HaGrids.py`` is not passed to ``Markarov_grid`` there, so the
field uses 0; this example does the same and has no option for it.
Requires zoidberg with
``zoidberg.unstructured``, gmsh and shapely. Existing files are kept unless
``-f`` is given.
"""

import argparse
import ast
import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# Parameters of HaGrids.py: option name, default, help
PARAMETERS = [
    ("Rmaj", 5.5, "major radius [m]"),
    ("B0", 2.5, "toroidal field [T]"),
    ("m", 5, "poloidal mode number"),
    ("n", 5, "toroidal mode number"),
    ("iota_res", 1.0, "iota of the resonance"),
    ("r0", 0.54, "radius of the resonance [m]"),
    ("iota_b_input", 0.8, "iota on the axis"),
    ("A", -8e-3, "amplitude of the perturbation"),
    ("flag_form", 0, "perturbation set"),
    ("A1", 0.0, "amplitude of the second perturbation"),
    ("iota_res1", 0.9, "iota of the second resonance"),
    ("symmetry", 5, "toroidal symmetry: the grid covers 1/symmetry of the torus"),
    ("ny", 2, "number of poloidal planes"),
    ("nz", 1024, "points of the boundary lines: nz // 4"),
    ("inner_radius", 0.4, "inner line through R = Rmaj + inner_radius [m]"),
    ("outer_radius", 0.62, "outer line through R = Rmaj + outer_radius [m]"),
    ("closed_radius", 0.48, "closed style: island through Rmaj + closed_radius [m]"),
    ("n_trace_inner", 1500, "field-line turns traced for the inner line"),
    ("n_trace_outer", 500, "field-line turns traced for the outer line"),
]


def has_main_guard(source):
    """True if the module has a top-level ``if __name__ == "__main__":``"""
    for node in ast.parse(source).body:
        test = getattr(node, "test", None)
        if (
            isinstance(node, ast.If)
            and isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
        ):
            return True
    return False


def load_hagrids(path):
    """The HaGrids.py module of zoidberg PR #100"""
    path = Path(path)
    if path.is_dir():
        path = path / "examples" / "HaGrids" / "HaGrids.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found: give --hagrids the HaGrids.py of zoidberg PR #100 "
            "or a checkout of that branch"
        )
    if not has_main_guard(path.read_text()):
        raise RuntimeError(
            f"{path} has no 'if __name__ == \"__main__\":' guard, so loading it "
            "would run its whole script. Put its script part (everything from "
            "the '# %% Poincare plot' parameter block on) inside "
            "'if __name__ == \"__main__\":', as PR #100 will"
        )
    spec = importlib.util.spec_from_file_location("HaGrids", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def boundary_lines(hagrids, p):
    """Field and closed (R, Z) inner and outer lines of every plane"""
    grid = hagrids.Markarov_grid(
        Rmaj=p.Rmaj,
        B0=p.B0,
        m=p.m,
        n=p.n,
        iota_res=p.iota_res,
        r0=p.r0,
        iota_b_input=p.iota_b_input,
        A=p.A,
        nx=132,  # only used by the structured grid
        ny=p.ny,
        nz=p.nz,
        flag_toroidal=True,
        flag_form=p.flag_form,
        A1=p.A1,
        iota_res1=p.iota_res1,
        symmetry=p.symmetry,
    )
    grid.calc_magnetic_field()
    grid.create_inner_line(p.Rmaj + p.inner_radius, n_trace=p.n_trace_inner)
    grid.create_outer_line(
        p.Rmaj + p.outer_radius,
        p.n_trace_outer,
        style=p.style,
        cutoff=0.99 if p.style == "open" else 0.0,
        bounds=p.nz // 256,
        bounds_find=1,
        closed_radius=p.Rmaj + p.closed_radius,
    )
    inners = [np.column_stack((c.R, c.Z)) for c in grid.inner_lines]
    outers = [np.column_stack((c.R, c.Z)) for c in grid.outer_lines]
    check_lines(inners, outers)
    return grid.magnetic_field, inners, outers


def check_lines(inners, outers):
    """The lines must be simple closed curves, the inner one inside the outer"""
    from shapely.geometry import Polygon

    for k, (inner, outer) in enumerate(zip(inners, outers)):
        polygons = []
        for name, line in (("inner", inner), ("outer", outer)):
            polygon = Polygon(line)
            if len(line) < 3 or not polygon.is_valid:
                raise ValueError(
                    f"plane {k}: the {name} line is not a simple closed curve"
                )
            polygons.append(polygon)
        if not polygons[1].contains(polygons[0]):
            raise ValueError(
                f"plane {k}: the inner line is not inside the outer line "
                "(check inner_radius, outer_radius and closed_radius)"
            )


def plot(filename, planes, inners, outers):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(planes), figsize=(5 * len(planes), 5))
    for k, (ax, pol) in enumerate(zip(np.atleast_1d(axes), planes)):
        ax.triplot(pol.R, pol.Z, pol.triangles, lw=0.2, color="0.4")
        for curve, colour in ((outers[k], "b"), (inners[k], "r")):
            ax.plot(*np.vstack([curve, curve[:1]]).T, colour, lw=1.0)
        ax.set_title(f"plane {k}: {pol.n_nodes} nodes")
        ax.set_aspect("equal")
    fig.savefig(filename, dpi=110, bbox_inches="tight")
    print("Saved", filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--hagrids",
        default=HERE / "HaGrids.py",
        help="HaGrids.py of zoidberg PR #100, or a checkout of that branch "
        "(default: next to this file)",
    )
    for name, default, text in PARAMETERS:
        parser.add_argument(
            f"--{name}",
            type=type(default),
            default=default,
            help=f"{text} (%(default)s)",
        )
    parser.add_argument(
        "--style",
        choices=("closed", "open"),
        default="closed",
        help="divertor style of the outer line (%(default)s)",
    )
    parser.add_argument("--mesh-size", type=float, default=0.01, help="[m]")
    parser.add_argument(
        "--processes", type=int, default=1, help="worker processes (identical result)"
    )
    parser.add_argument("--plot", help="save a plot of the meshes to this file")
    parser.add_argument("-o", "--output", help="grid file (default: in this directory)")
    parser.add_argument("-f", "--force", action="store_true", help="overwrite")
    args = parser.parse_args()

    filename = Path(
        args.output
        or HERE
        / f"hagrids_unstructured_{args.style}_{args.ny}_{args.mesh_size:g}.fci.nc"
    )
    if filename.exists() and not args.force:
        print(filename, "exists. Use -f to recreate it.")
        return

    from zoidberg.unstructured import gmsh_planes, make_unstructured_grid

    print("Tracing the boundary lines")
    field, inners, outers = boundary_lines(load_hagrids(args.hagrids), args)

    print("Meshing the poloidal planes with gmsh")
    planes = gmsh_planes(
        outers,
        inners,
        mesh_size=args.mesh_size,
        polygon=True,
        dirichlet_walls=False,
        processes=args.processes,
    )
    print(f"  {planes[0].n_nodes} nodes per plane")
    if args.plot:
        plot(args.plot, planes, inners, outers)

    print("Computing maps, operators and metric")
    # No Dirichlet nodes, and wall hits only where field lines leave the
    # mesh (see the module docstring)
    _, _, stats = make_unstructured_grid(
        str(filename),
        planes,
        field,
        ny=args.ny,
        Ly=2 * np.pi / args.symmetry,
        dirichlet_walls=False,
        processes=args.processes,
    )
    print(f"  forward hits {stats['forward_hits']}, backward {stats['backward_hits']}")
    print("Created", filename)


if __name__ == "__main__":
    main()
