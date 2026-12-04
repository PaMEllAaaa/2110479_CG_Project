struct Particle {
    vec3 position;       
    vec3 velocity;       
    float time_coord;    // time coordinate for ST-FLIP
};

// SSBO for all particles
layout(std430, binding = 0) buffer ParticleBuffer {
    Particle particles[];
};

// SSBO for grid_velocities in 3D Grid (in form of Flattened 1D Array)
layout(std430, binding = 1) buffer GridBuffer {
    vec3 grid_velocities[]; // liquid velocity in each grid
};

layout(std430, binding = 12) buffer PreForceGridBuffer {
    vec3 pre_force_grid_velocities[];
};

// UBO Uniform Buffer for simulation control (shared variable in Shader)
layout(std140, binding = 2) uniform SimParams {
    float dt;             // Time step size (Δt)
    float gravity;        // gravity
    float grid_spacing;   // grid space in 1 grid
    int grid_size_x;      // grid size in x-axis
    int grid_size_y;      // grid size in y-axis
    int grid_size_z;      // grid size in z-axis
    uint frame_count;     // frame counter for hashing
    uint particle_count;  // Active particle count for bounds-safe dispatches
    float previous_dt;    // previous simulation step size
    uint method;          // bit 0: temporal, bit 1: poly6, bit 2: phase pressure
    float phase_reference_mass;
    uint flags;           // bit 0: density correction
} params;

float spatial_transfer_weight(vec3 fraction, ivec3 corner) {
    if ((params.method & 2u) == 0u) {
        return (corner.x == 0 ? 1.0 - fraction.x : fraction.x) *
               (corner.y == 0 ? 1.0 - fraction.y : fraction.y) *
               (corner.z == 0 ? 1.0 - fraction.z : fraction.z);
    }

    vec3 distance = fraction - vec3(corner);
    vec3 base = max(vec3(0.0), vec3(1.0) - distance * distance);
    vec3 weight = base * base * base;
    const float normalization = 1.308441162109375;
    return normalization * weight.x * weight.y * weight.z;
}

float spatial_transfer_weight_sum(vec3 fraction) {
    if ((params.method & 2u) == 0u) return 1.0;

    vec3 other_fraction = vec3(1.0) - fraction;
    vec3 near_base = max(vec3(0.0), vec3(1.0) - fraction * fraction);
    vec3 far_base = max(vec3(0.0), vec3(1.0) -
                                      other_fraction * other_fraction);
    vec3 axis_sums = near_base * near_base * near_base +
                     far_base * far_base * far_base;
    const float normalization = 1.308441162109375;
    return normalization * axis_sums.x * axis_sums.y * axis_sums.z;
}

float temporal_transfer_weight(float residual) {
    if ((params.method & 1u) == 0u || params.previous_dt <= 0.0) return 1.0;
    float tau = -residual / params.previous_dt;
    if (tau < -0.5 || tau > 0.5) return 0.0;
    float distance = tau - 0.5;
    float base = max(0.0, 1.0 - distance * distance);
    return (35.0 / 16.0) * base * base * base;
}

float pressure_face_coefficient(float first_phase, float second_phase) {
    if ((params.method & 4u) == 0u) return 1.0;
    float face_phase = 0.5 * (first_phase + second_phase);
    return 1.0 / max(face_phase, 0.5);
}
