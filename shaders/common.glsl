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
    uint method;          // 0: standard FLIP, 1: ST-FLIP prototype
    uint padding0;
    uint padding1;
} params;
