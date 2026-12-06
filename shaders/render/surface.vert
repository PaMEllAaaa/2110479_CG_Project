#version 450

struct SurfaceVertex {
    vec4 position;
    vec4 normal;
};

layout(std430, set = 0, binding = 10) readonly buffer SurfaceVertexBuffer {
    SurfaceVertex surface_vertices[];
};

layout(push_constant) uniform Camera {
    float yaw;
    float pitch;
    float aspect;
    float padding;
} camera;

layout(location = 0) out vec3 view_normal;
layout(location = 1) out vec3 view_position;

void main() {
    SurfaceVertex vertex = surface_vertices[gl_VertexIndex];
    vec3 centered = vertex.position.xyz - vec3(0.5);
    vec3 normal = normalize(vertex.normal.xyz);
    float cos_yaw = cos(camera.yaw);
    float sin_yaw = sin(camera.yaw);
    float rotated_x = cos_yaw * centered.x - sin_yaw * centered.z;
    float rotated_z = sin_yaw * centered.x + cos_yaw * centered.z;
    float normal_x = cos_yaw * normal.x - sin_yaw * normal.z;
    float normal_z = sin_yaw * normal.x + cos_yaw * normal.z;
    float cos_pitch = cos(camera.pitch);
    float sin_pitch = sin(camera.pitch);
    float view_y = cos_pitch * centered.y - sin_pitch * rotated_z;
    float depth = 2.4 - (sin_pitch * centered.y + cos_pitch * rotated_z);
    view_normal = normalize(vec3(
        normal_x,
        cos_pitch * normal.y - sin_pitch * normal_z,
        sin_pitch * normal.y + cos_pitch * normal_z));
    view_position = vec3(rotated_x, view_y, depth);
    const float focal_length = 2.41421356;
    gl_Position = vec4(
        focal_length * rotated_x / (depth * camera.aspect),
        -focal_length * view_y / depth,
        depth / 5.0,
        1.0);
}
