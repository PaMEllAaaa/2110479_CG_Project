#version 450
layout(location = 0) out vec4 out_color;

// Colors each Vulkan point as a cyan particle.
void main() {
    out_color = vec4(0.30, 0.75, 1.0, 1.0);
}
