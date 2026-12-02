#version 450
layout(location = 0) out vec4 out_color;
layout(location = 0) in vec3 point_color;

void main() {
    out_color = vec4(point_color, 1.0);
}
