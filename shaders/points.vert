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
    vec3 position;
    if (gl_VertexIndex < particles.length()) {
        position = particles[gl_VertexIndex].position.xyz;
        point_color = vec3(0.30, 0.75, 1.0);
    } else {
        uint index = uint(gl_VertexIndex) - uint(particles.length());
        const uint face_resolution = 13u;
        const uint points_per_face = face_resolution * face_resolution;
        uint face = index / points_per_face;
        uint point = index % points_per_face;
        float u = float(point % face_resolution) / float(face_resolution - 1u);
        float v = float(point / face_resolution) / float(face_resolution - 1u);
        vec3 obstacle_min = vec3(0.54, 0.0, 0.34);
        vec3 obstacle_max = vec3(0.68, 0.32, 0.66);
        if (face == 0u) {
            position = vec3(mix(obstacle_min.x, obstacle_max.x, u),
                            mix(obstacle_min.y, obstacle_max.y, v),
                            obstacle_min.z);
        } else if (face == 1u) {
            position = vec3(mix(obstacle_min.x, obstacle_max.x, u),
                            mix(obstacle_min.y, obstacle_max.y, v),
                            obstacle_max.z);
        } else if (face == 2u) {
            position = vec3(obstacle_min.x,
                            mix(obstacle_min.y, obstacle_max.y, u),
                            mix(obstacle_min.z, obstacle_max.z, v));
        } else if (face == 3u) {
            position = vec3(obstacle_max.x,
                            mix(obstacle_min.y, obstacle_max.y, u),
                            mix(obstacle_min.z, obstacle_max.z, v));
        } else if (face == 4u) {
            position = vec3(mix(obstacle_min.x, obstacle_max.x, u),
                            obstacle_min.y,
                            mix(obstacle_min.z, obstacle_max.z, v));
        } else {
            position = vec3(mix(obstacle_min.x, obstacle_max.x, u),
                            obstacle_max.y,
                            mix(obstacle_min.z, obstacle_max.z, v));
        }
        point_color = vec3(1.0, 0.52, 0.18);
    }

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
    gl_PointSize = point_color.r > 0.9 ? 3.0 : max(1.0, 4.0 / depth);
}
