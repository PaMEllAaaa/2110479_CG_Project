#pragma once

// Dam-break scene geometry shared by the GPU preview and the volume test.

#include <array>

using Position3 = std::array<float, 3>;

// Dam block 0.30 x 0.56 x 0.76 minus the part of the cone inside it.
constexpr double kAnalyticInitialFluidVolume =
    0.30 * 0.56 * 0.76 -
    3.14159265358979323846 * 0.075 * 0.075 * 0.20 / 3.0;

constexpr Position3 kCubeMin{0.72F, 0.0F, 0.12F};
constexpr Position3 kCubeMax{0.88F, 0.16F, 0.28F};
constexpr float kConeCenterX = 0.20F;
constexpr float kConeCenterZ = 0.80F;
constexpr float kConeBaseY = 0.0F;
constexpr float kConeRadius = 0.12F;
constexpr float kConeHeight = 0.32F;

inline bool insideSceneObstacle(float x, float y, float z) {
  const bool insideCube =
      x >= kCubeMin[0] && x < kCubeMax[0] &&
      y >= kCubeMin[1] && y < kCubeMax[1] &&
      z >= kCubeMin[2] && z < kCubeMax[2];
  const float coneHeight = y - kConeBaseY;
  if (coneHeight < 0.0F || coneHeight > kConeHeight) return insideCube;
  const float coneRadius =
      kConeRadius * (1.0F - coneHeight / kConeHeight);
  const float offsetX = x - kConeCenterX;
  const float offsetZ = z - kConeCenterZ;
  const bool insideCone =
      offsetX * offsetX + offsetZ * offsetZ < coneRadius * coneRadius;
  return insideCube || insideCone;
}
