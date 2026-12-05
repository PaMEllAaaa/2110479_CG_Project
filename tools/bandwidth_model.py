"""Memory-traffic model of one simulation step, for effective bandwidth.

The GPU has no portable hardware memory counters in Vulkan, so the app and
the analysis scripts estimate bandwidth as

    effective bandwidth = modelled bytes of a pass / GPU time of the pass

The model counts the *footprint* of every dispatch: each buffer element a
shader reads counts once, each element it writes counts once, and a
read-modify-write counts twice. Particle reads and writes count the whole
32-byte struct (one 32-byte memory sector). Repeated reads of the same data
inside a dispatch (for example the 26-27 neighbouring bins every P2G gather
cell walks, or the RK3 sub-steps of advection) are not counted, because the
caches serve them. The result is therefore a lower bound on the bytes the
kernels move, and the effective bandwidth is a lower bound on the rate at
which they move data. It is not DRAM traffic: on the RTX 4060 the 40^3 grid
buffers (about 1-4 MB each) fit in the 32 MB L2 cache.

The model also splits the bytes by heap. The mapped buffers (particles, grid
velocities, weights, counts, cell types, pressure, divergence) are
HOST_VISIBLE | HOST_COHERENT and live in system RAM on this GPU, so their
cache misses cross PCIe. The P2G bin buffers (cell heads, particle links,
weight sums) are device-local VRAM.

``src/particle_preview.cpp`` (stepTrafficModel) implements the same model and
writes it into the benchmark CSVs; keep the two in sync.

MODEL_VERSION names the model in CSV headers and derived files.
"""

MODEL_VERSION = "footprint-v2"

PARTICLE_BYTES = 32      # vec3 position, vec3 velocity, float time (std430)
GRID_VEC_BYTES = 16      # vec3 in std430 = 16 bytes per cell
SCALAR_BYTES = 4
DENSITY_ITERATIONS = 20  # kDensityCorrectionIterations
EXTRAPOLATION_LAYERS = 2

GROUPS = ("p2g", "grid_operations", "pressure_solve", "projection", "g2p",
          "advection", "density_correction")


def pass_bytes(particles, cells, jacobi, density_correction=True):
    """Bytes per pass as {pass: (host_visible_bytes, device_local_bytes)}."""
    n, c = float(particles), float(cells)
    p = PARTICLE_BYTES * n           # whole particle buffer
    vec = GRID_VEC_BYTES * c         # one vec3/vec4 grid buffer
    sc = SCALAR_BYTES * c            # one scalar grid buffer
    out = {
        # writes cell_type, grid_counts, grid_weights, grid_velocities;
        # cell_heads (device)
        "grid_clear": (2 * sc + 2 * vec, sc),
        # reads particles, cell_type; atomics on grid_counts (host) and
        # cell_heads (device); writes particle_next (4 B) and weight sums
        # (16 B) per particle (device)
        "p2g_bin": (p + sc + 2 * sc, 2 * sc + 20 * n),
        # reads particles, cell_type; writes grid_velocities, grid_weights;
        # reads cell_heads, particle_next, weight sums (device)
        "p2g_gather": (p + sc + 2 * vec, sc + 20 * n),
        # cell_type w, grid_counts r, grid_weights rw (.w phase written),
        # grid_velocities rw, pre_force_grid_velocities w
        "grid_normalize": (sc + sc + 2 * vec + 2 * vec + vec, 0.0),
        # divergence: grid_velocities r, cell_type r, divergence w
        "divergence": (vec + 2 * sc, 0.0),
        # pressure_clear writes both pressure buffers
        "pressure_clear": (2 * sc, 0.0),
        # per iteration: pressure in r, out w, divergence r, cell_type r,
        # grid_weights r (phase coefficients)
        "jacobi": (jacobi * (4 * sc + vec), 0.0),
        # projection: pressure r, cell_type r, grid_weights r,
        # grid_velocities rw; each extrapolation layer: cell_type r,
        # grid and pre-force velocities rw
        "projection": ((2 * sc + vec + 2 * vec)
                       + EXTRAPOLATION_LAYERS * (sc + 4 * vec), 0.0),
        # grid and pre-force velocities r, cell_type r, particles rw
        "g2p": (2 * vec + sc + 2 * p, 0.0),
        # grid_velocities r, cell_type r, particles rw
        "advection": (vec + sc + 2 * p, 0.0),
    }
    if density_correction:
        # rhs: cell_type r, grid_counts r, rhs w; clear: 2 q buffers w;
        # Jacobi: q in r, q out w, rhs r, cell_type r; apply: q r,
        # cell_type r, particles rw
        out["density_correction"] = (
            3 * sc + 2 * sc + DENSITY_ITERATIONS * 4 * sc
            + 2 * sc + 2 * p, 0.0)
    else:
        out["density_correction"] = (0.0, 0.0)
    return out


def group_bytes(particles, cells, jacobi, density_correction=True):
    """Total bytes per pass group (the app's *_gpu_ms group columns)."""
    b = {k: h + d for k, (h, d) in
         pass_bytes(particles, cells, jacobi, density_correction).items()}
    return {
        "p2g": b["p2g_bin"] + b["p2g_gather"],
        "grid_operations": (b["grid_clear"] + b["grid_normalize"]
                            + b["divergence"]),
        "pressure_solve": b["pressure_clear"] + b["jacobi"],
        "projection": b["projection"],
        "g2p": b["g2p"],
        "advection": b["advection"],
        "density_correction": b["density_correction"],
    }


def step_bytes(particles, cells, jacobi, density_correction=True):
    """(total, host_visible, device_local) bytes of one simulation step."""
    passes = pass_bytes(particles, cells, jacobi, density_correction)
    host = sum(h for h, _ in passes.values())
    device = sum(d for _, d in passes.values())
    return host + device, host, device


def gbps(nbytes, ms):
    """Bytes over milliseconds in GB/s (10^9 bytes per second)."""
    return nbytes / (ms * 1.0e6) if ms and ms > 0 else None


if __name__ == "__main__":
    for count in (50_000, 100_000, 250_000, 500_000):
        total, host, device = step_bytes(count, 40 ** 3, 40)
        print(f"{count:>7} particles: {total / 1e6:7.1f} MB/step "
              f"({host / 1e6:.1f} host-visible, {device / 1e6:.1f} device)")
