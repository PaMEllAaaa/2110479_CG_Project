#version 450

layout(location = 0) in vec3 view_normal;
layout(location = 1) in vec3 view_position;
layout(location = 0) out vec4 out_color;

void main() {
    vec3 normal = normalize(view_normal);
    vec3 view_direction = normalize(-view_position);
    vec3 light_direction = normalize(vec3(-0.45, 0.8, -0.55));
    float diffuse = max(dot(normal, light_direction), 0.0);
    float fresnel = pow(1.0 - max(dot(normal, view_direction), 0.0), 3.0);
    vec3 half_vector = normalize(light_direction + view_direction);
    float specular = pow(max(dot(normal, half_vector), 0.0), 48.0);
    vec3 deep_water = vec3(0.025, 0.20, 0.30);
    vec3 shallow_water = vec3(0.08, 0.58, 0.68);
    vec3 color = mix(deep_water, shallow_water,
                     clamp(0.22 + 0.58 * diffuse + 0.35 * fresnel,
                           0.0, 1.0));
    color += vec3(0.72, 0.88, 0.96) * specular * 0.8;
    out_color = vec4(color, 1.0);
}
