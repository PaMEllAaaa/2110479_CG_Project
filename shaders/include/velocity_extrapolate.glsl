// Extrapolates face velocities from the fluid into the surrounding air, one
// layer per dispatch, so G2P and RK advection near the free surface read
// meaningful velocities instead of zeros. A face (cell, axis) lies between
// `cell` and `cell + e_axis` and stores grid_velocities[cell][axis].
//
// Layer 1: open faces that are not fluid faces but touch a fluid face.
// Layer 2: open faces outside layers 0 and 1 that touch a layer-1 face.
// Each pass only reads faces of the previous layer and only writes faces of
// its own layer, so a single dispatch per layer is race free.
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 6) readonly buffer CellTypeBuffer {
    uint cell_type[];
};

bool inBounds(ivec3 cell) {
    return all(greaterThanEqual(cell, ivec3(0))) &&
           all(lessThan(cell, ivec3(params.grid_size_x,
                                    params.grid_size_y,
                                    params.grid_size_z)));
}

int flatten(ivec3 cell) {
    return cell.x +
           cell.y * params.grid_size_x +
           cell.z * params.grid_size_x * params.grid_size_y;
}

ivec3 axisOffset(int axis) {
    if (axis == 0) return ivec3(1, 0, 0);
    if (axis == 1) return ivec3(0, 1, 0);
    return ivec3(0, 0, 1);
}

// A face between two in-bounds, non-solid cells.
bool isOpenFace(ivec3 cell, int axis) {
    ivec3 neighbor = cell + axisOffset(axis);
    if (!inBounds(cell) || !inBounds(neighbor)) return false;
    return cell_type[flatten(cell)] != 2u &&
           cell_type[flatten(neighbor)] != 2u;
}

bool isFluidFace(ivec3 cell, int axis) {
    if (!isOpenFace(cell, axis)) return false;
    return cell_type[flatten(cell)] == 1u ||
           cell_type[flatten(cell + axisOffset(axis))] == 1u;
}

bool touchesFluidFace(ivec3 cell, int axis) {
    for (int direction = 0; direction < 3; ++direction) {
        ivec3 step = axisOffset(direction);
        if (isFluidFace(cell + step, axis) || isFluidFace(cell - step, axis)) {
            return true;
        }
    }
    return false;
}

bool isLayerOneFace(ivec3 cell, int axis) {
    return isOpenFace(cell, axis) && !isFluidFace(cell, axis) &&
           touchesFluidFace(cell, axis);
}

bool isSourceFace(ivec3 cell, int axis) {
#if EXTRAPOLATION_LAYER == 1
    return isFluidFace(cell, axis);
#else
    return isLayerOneFace(cell, axis);
#endif
}

void main() {
    uint count = uint(params.grid_size_x) * uint(params.grid_size_y) *
                 uint(params.grid_size_z);
    uint index = gl_GlobalInvocationID.x;
    if (index >= count) return;

    uint plane = uint(params.grid_size_x) * uint(params.grid_size_y);
    ivec3 cell = ivec3(int(index % uint(params.grid_size_x)),
                       int((index / uint(params.grid_size_x)) %
                           uint(params.grid_size_y)),
                       int(index / plane));

    for (int axis = 0; axis < 3; ++axis) {
        if (!isOpenFace(cell, axis) || isFluidFace(cell, axis)) continue;
#if EXTRAPOLATION_LAYER == 2
        if (touchesFluidFace(cell, axis)) continue;  // already layer 1
#endif
        float velocity_sum = 0.0;
        float pre_force_sum = 0.0;
        float sources = 0.0;
        for (int direction = 0; direction < 3; ++direction) {
            ivec3 step = axisOffset(direction);
            for (int sign_index = 0; sign_index < 2; ++sign_index) {
                ivec3 source = sign_index == 0 ? cell + step : cell - step;
                if (!isSourceFace(source, axis)) continue;
                int source_index = flatten(source);
                velocity_sum += grid_velocities[source_index][axis];
                pre_force_sum += pre_force_grid_velocities[source_index][axis];
                sources += 1.0;
            }
        }
        if (sources > 0.0) {
            grid_velocities[index][axis] = velocity_sum / sources;
            pre_force_grid_velocities[index][axis] = pre_force_sum / sources;
        }
    }
}
