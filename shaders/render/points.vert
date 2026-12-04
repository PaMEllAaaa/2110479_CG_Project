#version 450
struct Particle {
    vec4 position;
    vec4 velocity;
};

layout(std430, set = 0, binding = 0) readonly buffer ParticleBuffer {
    Particle particles[];
};

layout(push_constant) uniform Camera {
    float yaw;
    float pitch;
    float aspect;
    float padding;
} camera;

layout(location = 0) out vec3 point_color;

void main() {
    // velocity.w holds the ST-FLIP time residual: re-sync the particle to the
    // shared frame time so all rendered particles share one time instant.
    Particle particle = particles[gl_VertexIndex];
    vec3 position = clamp(particle.position.xyz +
                              particle.velocity.w * particle.velocity.xyz,
                          vec3(0.0), vec3(1.0));
    point_color = vec3(0.30, 0.75, 1.0);

    vec3 centered = position - vec3(0.5);
    float cos_yaw = cos(camera.yaw);
    float sin_yaw = sin(camera.yaw);
    float rotated_x = cos_yaw * centered.x - sin_yaw * centered.z;
    float rotated_z = sin_yaw * centered.x + cos_yaw * centered.z;
    float cos_pitch = cos(camera.pitch);
    float sin_pitch = sin(camera.pitch);
    float view_y = cos_pitch * centered.y - sin_pitch * rotated_z;
    float depth = 2.4 - (sin_pitch * centered.y + cos_pitch * rotated_z);
    float focal_length = 2.41421356;
    gl_Position = vec4(
        focal_length * rotated_x / (depth * camera.aspect),
        -focal_length * view_y / depth,
        depth / 5.0,
        1.0);
    gl_PointSize = camera.padding > 1.0
                       ? min(max(1.0, 4.0 / depth), camera.padding)
                       : 1.0;
}
