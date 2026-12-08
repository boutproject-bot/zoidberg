# Zoidberg: Flux-Coordinate Independent Grid Generator for BOUT++

Zoidberg is a tool for generating grids for BOUT++ when using the
Flux-Coordinate Independent (FCI) method of evaluating derivative
parallel to a magnetic field.

## Unstructured grids

`zoidberg.unstructured` generates FCI grids in which every poloidal plane
is an unstructured triangle mesh. It writes the parallel maps, the
perpendicular diffusion operator and, by default for meshes whose unknowns
are the dual-cell centroids (as from gmsh), the flux-reconstructed
conservative parallel divergence (K2) for BOUT++'s unstructured FCI
support. Meshing with gmsh needs the optional dependencies:

    pip install zoidberg[unstructured]  # gmsh, meshio

The K2 matrices use shapely (>= 2.0, a core dependency). A minimal
example, an annulus meshed independently in each of 8 planes with gmsh,
with Dirichlet walls:

```python
import numpy as np
from zoidberg import unstructured as us

th = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
outer = np.column_stack((2.0 + 0.5 * np.cos(th), 0.5 * np.sin(th)))
inner = np.column_stack((2.0 + 0.2 * np.cos(th), 0.2 * np.sin(th)))
ny = 8
planes = us.gmsh_planes([outer] * ny, [inner] * ny, mesh_size=0.05)
field = us.ShearedCylinderField(Bz0=0.1, Bzprime=0.1, Rc=2.0)
us.make_unstructured_grid(
    "annulus.fci.nc", planes, field, ny=ny, Ly=2.0 * np.pi, dirichlet_walls=True
)
```

Wall options of `build_grid_data`: for walls that field lines cross between
planes (divertor plates, limiters) use `map_walls=False, near_wall_hits=True`;
for walls that are flux surfaces keep the defaults (`near_wall_hits` would
create artificial wall hits and costs about 3x). With `map_walls=True`, K2
deposits only about half of the side-wall parallel flux into the wall nodes.

`processes > 1` (worker processes for meshing, field-line tracing and the
operators; the arguments `processes` and `trace_processes`): Linux (fork)
only. Elsewhere use `processes=1`; a `RuntimeError` is raised otherwise.

For a jittered slab use `us.UnstructuredPoloidalGrid.slab(nR, nZ, Lx, Lz)`
as `poloidal` instead. The grid-file contract (variables and numbering) is
documented in the docstring of `zoidberg/unstructured.py`.

All nodes, Dirichlet wall nodes included, lie inside the x range
(`wall_layout = 1`, `MXG = 1`, `nx = n_nodes + 2`), so `NXPE` must divide
`n_nodes`. By default the wall nodes are spread evenly between the evolving
nodes along x (`wall_placement="spread"`, `wall_placement = 1` in the
file), so every x-processor gets the same number of evolving and of wall
nodes. With `wall_placement="ends"` they are at the two x ends
(`wall_placement = 0` in the file). Restart files of one placement do not
fit a grid of the other.
