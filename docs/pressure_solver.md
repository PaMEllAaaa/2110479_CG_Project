# Pressure solver compute passes

These shaders implement a 3D pressure projection on a cell-centered pressure
grid with staggered MAC velocity faces. Each `grid_velocities` vector is stored
at a grid index; its X, Y, and Z components represent the positive faces of that
cell. Dispatch each pass with
`ceil(grid_size_x * grid_size_y * grid_size_z / 256)` workgroups.

## Buffers

| Binding | Buffer | Contents |
| --- | --- | --- |
| 1 | `GridBuffer` | Positive-face velocity components (`vec3[]`) |
| 2 | `SimParams` | Positive `dt`, positive `grid_spacing`, and positive grid dimensions |
| 3 | Pressure | `pressure_clear.comp`: pressure A; Jacobi: read pressure; projection: final pressure |
| 4 | Pressure | `pressure_clear.comp`: pressure B; Jacobi: write pressure |
| 5 | Divergence | Cell-centered velocity divergence |
| 6 | Cell type | `0` = air, `1` = fluid, `2` = solid |

Bindings 0–2 retain the layouts from `common.glsl`; a pass only accesses the
buffers it needs.

## Pass order and operators

1. Clear both pressure buffers with `pressure_clear.comp` when starting a solve
   (or whenever pressure is not intentionally warm-started).
2. Run `divergence.comp` after P2G has produced averaged positive-face
   velocities. It computes the high-face minus low-face velocity for each fluid
   cell, ignoring faces that touch solids or separate two air cells.
3. Run `pressure_jacobi.comp` once per iteration. Bind pressure A as binding 3
   and B as binding 4, then swap those descriptors after every dispatch. Insert
   a compute-write to compute-read/write memory dependency between dispatches.
4. Bind the buffer containing the last Jacobi result at binding 3 and run
   `velocity_projection.comp`. It applies pressure gradients to faces between
   fluid cells and fluid/air cells, treats air pressure as zero, and zeros faces
   that touch solids or lie between two air cells.
5. Insert a compute-write to compute-read/write dependency before the next
   consumer of the projected grid.

The Jacobi diagonal includes fluid and air neighbors in all six directions.
Air neighbors contribute zero-pressure Dirichlet terms; solid and out-of-grid
neighbors contribute no diagonal term (zero-normal-gradient boundaries).
This symmetric stencil matches the face-based divergence and projection
operators. Cell types are regenerated each step from particle occupancy and
the obstacle/container masks; empty cells must not retain old velocity data.

The solver remains an experimental coarse-grid FLIP/PIC implementation. Its
CPU reference tests check the discrete operators and symmetry under vertical
forcing, but do not validate Vulkan dispatch, synchronization, GPU performance,
volume conservation, or physical accuracy.

## CPU reference tests

Run `python -m unittest discover -s tests -v` to check the discrete solver
operators, including air versus solid pressure boundaries, masked-domain
divergence reduction, pressure residual reduction as Jacobi iterations
increase, and absence of significant lateral drift in a symmetric vertical
flow case. The `dt` scaling test checks the algebraic scaling of this
discretization at fixed iterations; it does not demonstrate stability at a
particular CFL number.
