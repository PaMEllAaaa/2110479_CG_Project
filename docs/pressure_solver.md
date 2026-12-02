# Pressure solver compute passes

These shaders implement a 3D, cell-centered pressure-projection baseline for the
flattened velocity grid in `shaders/common.glsl`. Dispatch each pass with
`ceil(grid_size_x * grid_size_y * grid_size_z / 256)` workgroups.

## Buffers

| Binding | Buffer | Contents |
| --- | --- | --- |
| 1 | `GridBuffer` | Cell-centered velocity (`vec3[]`, matching `common.glsl`) |
| 2 | `SimParams` | Positive `dt`, positive `grid_spacing`, and positive grid dimensions |
| 3 | Pressure | `pressure_clear.comp`: pressure A; Jacobi: read pressure; projection: final pressure |
| 4 | Pressure | `pressure_clear.comp`: pressure B; Jacobi: write pressure |
| 5 | Divergence | Cell-centered velocity divergence |
| 6 | Cell type | `0` = air, `1` = fluid, `2` = solid |

Bindings 0–2 retain the layouts from `common.glsl`; a pass only accesses the
buffers it needs.

## Pass order

1. Clear both pressure buffers with `pressure_clear.comp` when starting a solve
   (or whenever pressure is not intentionally warm-started).
2. Run `divergence.comp` after P2G has produced the **averaged** velocity in
   each fluid cell.
3. Run `pressure_jacobi.comp` once per iteration. Bind pressure A as binding 3
   and B as binding 4, then swap those descriptors after every dispatch. Insert
   a compute-write to compute-read/write memory dependency between dispatches.
4. Bind the buffer containing the last Jacobi result at binding 3 and run
   `velocity_projection.comp`.
5. Insert a compute-write to compute-read/write dependency before the next
   consumer of the projected grid.

Solid/out-of-grid pressure neighbors use a zero-normal-gradient boundary.
Because divergence uses backward differences and projection uses forward
pressure gradients, only air neighbors in the forward directions contribute a
zero-pressure diagonal term; an air cell in a backward direction contributes
no term because its velocity is excluded from divergence.
Cell types must be regenerated/cleared each step, populated as fluid by
particle-to-grid transfer, and mark container walls
and obstacles as solid. Empty cells must not retain old velocity data.

This is the project's initial collocated-grid baseline. It uses backward
differences for divergence and forward differences for pressure gradients, so
their composition matches the nearest-neighbor Jacobi stencil in fluid
interiors. It has no particle count or grid-cell mask generation pass yet;
those must be provided by the simulation integration. Measure post-projection
divergence and volume loss with the integrated boundary masks before using it
for results.

## CPU reference tests

Run `python -m unittest discover -s tests -v` to check the discrete solver
operators, including air versus solid pressure boundaries, masked-domain
divergence reduction, and pressure residual reduction as Jacobi iterations
increase. The `dt` scaling test checks the algebraic scaling of this
discretization at fixed iterations; it does not demonstrate stability at a
particular CFL number. These CPU tests do not validate Vulkan dispatch,
synchronization, GPU performance, volume conservation, or the integrated
particle-generated cell mask.
