#version 450

layout(location = 0) in vec3 view_normal;
layout(location = 1) in vec3 view_position;
layout(location = 2) in vec4 material_color;
layout(location = 0) out vec4 out_color;

void main() {
    vec3 normal = normalize(view_normal);
    vec3 view_direction = normalize(-view_position);
    vec3 light_direction = normalize(vec3(-0.45, 0.8, -0.55));
    float diffuse = 0.28 + 0.72 * abs(dot(normal, light_direction));
    vec3 half_vector = normalize(light_direction + view_direction);
    float specular = pow(max(abs(dot(normal, half_vector)), 0.0), 40.0);
    vec3 color = material_color.rgb * diffuse +
                 vec3(0.55, 0.68, 0.78) * specular * 0.25;
    out_color = vec4(color, material_color.a);
}
