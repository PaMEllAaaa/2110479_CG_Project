#version 450
struct Particle {
    vec4 position;
    vec4 velocity;
};

layout(std430, set = 0, binding = 0) readonly buffer ParticleBuffer {
    Particle particles[];
};

// Reads the shared GPU particle buffer and transforms each point for display.
void main() {
    vec3 position = particles[gl_VertexIndex].position.xyz;
    // Simulation Y points upward, while the Vulkan window's Y axis points downward.
    vec2 screenPosition = vec2(position.x * 2.0 - 1.0, 1.0 - position.y * 2.0);
    gl_Position = vec4(screenPosition, 0.0, 1.0);
    gl_PointSize = 2.0;
}
