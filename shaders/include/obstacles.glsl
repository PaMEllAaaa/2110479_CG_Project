const vec3 cube_min = vec3(0.72, 0.0, 0.12);
const vec3 cube_max = vec3(0.88, 0.16, 0.28);
const vec2 cone_center = vec2(0.20, 0.80);
const float cone_base_y = 0.0;
const float cone_radius = 0.12;
const float cone_height = 0.32;

bool insideCube(vec3 position) {
    return all(greaterThanEqual(position, cube_min)) &&
           all(lessThan(position, cube_max));
}

bool insideCone(vec3 position) {
    float height = position.y - cone_base_y;
    if (height < 0.0 || height > cone_height) return false;
    float radius_at_height = cone_radius * (1.0 - height / cone_height);
    vec2 radial = position.xz - cone_center;
    return dot(radial, radial) < radius_at_height * radius_at_height;
}

bool insideObstacle(vec3 position) {
    return insideCube(position) || insideCone(position);
}
