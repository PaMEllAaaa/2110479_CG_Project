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
    gl_Position = vec4(position.xy * 2.0 - 1.0, 0.0, 1.0);
    gl_PointSize = 2.0;
}
