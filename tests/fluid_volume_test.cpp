// Checks the particle-density fluid volume metric on particle sets whose true
// volume is known: the initial dam block, a resting floor layer that touches
// every wall and both obstacles, and the same layer squeezed to half height
// (a known 50% volume loss). Also prints how the result depends on the
// kernel radius and sample resolution. Returns nonzero on failure.

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "../src/dam_break_scene.h"
#include "../src/fluid_volume.h"

namespace {

constexpr size_t kParticles = 50000;
constexpr uint32_t kResolution = 80;
constexpr double kRadius = 0.04;
constexpr double kLayerHeight = 0.14;

using Cloud = std::vector<Position3>;

double restNumberDensity() {
  return static_cast<double>(kParticles) / kAnalyticInitialFluidVolume;
}

// Uniform particles in a box, rejecting points inside the obstacles.
Cloud uniformBox(size_t count, Position3 lo, Position3 hi, uint32_t seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<float> x(lo[0], hi[0]);
  std::uniform_real_distribution<float> y(lo[1], hi[1]);
  std::uniform_real_distribution<float> z(lo[2], hi[2]);
  Cloud cloud(count);
  for (Position3 &p : cloud) {
    do {
      p = {x(random), y(random), z(random)};
    } while (insideSceneObstacle(p[0], p[1], p[2]));
  }
  return cloud;
}

// Free volume of the floor layer [0,1] x [0,h] x [0,1], by midpoint sampling.
double layerFreeVolume(double h) {
  constexpr int n = 400;
  const int ny = 200;
  size_t freeCount = 0;
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < n; ++i) {
        const float x = (static_cast<float>(i) + 0.5F) / n;
        const float y = static_cast<float>((j + 0.5) / ny * h);
        const float z = (static_cast<float>(k) + 0.5F) / n;
        if (!insideSceneObstacle(x, y, z)) ++freeCount;
      }
  return static_cast<double>(freeCount) / (static_cast<double>(n) * n * ny) *
         h;
}

double measure(FluidVolumeEstimator &estimator, const Cloud &cloud) {
  return estimator
      .measure(cloud.size(), [&](size_t i) { return cloud[i]; })
      .volume;
}

FluidVolumeEstimator makeEstimator(uint32_t resolution, double radius) {
  return FluidVolumeEstimator(resolution, radius, restNumberDensity(),
                              insideSceneObstacle);
}

bool check(const char *name, double measured, double expected,
           double tolerancePercent) {
  const double errorPercent = 100.0 * (measured - expected) / expected;
  const bool ok = std::abs(errorPercent) <= tolerancePercent;
  std::printf("%-34s measured %.6f expected %.6f error %+6.2f%% %s\n", name,
              measured, expected, errorPercent, ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace

int main() {
  const Cloud block = uniformBox(kParticles, {0.12F, 0.12F, 0.12F},
                                 {0.42F, 0.68F, 0.88F}, 2110479U);
  const double layerVolume = layerFreeVolume(kLayerHeight);
  const size_t layerCount = static_cast<size_t>(
      std::llround(restNumberDensity() * layerVolume));
  const Cloud layer = uniformBox(layerCount, {0.0F, 0.0F, 0.0F},
                                 {1.0F, static_cast<float>(kLayerHeight), 1.0F},
                                 7U);
  bool ok = true;
  FluidVolumeEstimator estimator = makeEstimator(kResolution, kRadius);
  std::printf("Default: %u^3 samples, kernel radius %.3f, iso 0.5\n",
              kResolution, kRadius);
  ok &= check("initial dam block", measure(estimator, block),
              kAnalyticInitialFluidVolume, 3.0);
  ok &= check("resting floor layer h=0.14", measure(estimator, layer),
              layerVolume, 3.0);

  // The same particles squeezed into a thinner layer: a known volume loss.
  // Losses up to 20% must read within 2 percentage points; larger ones may
  // be under-reported (see fluid_volume.h), but by no more than 6 points.
  std::printf("\nSqueezed layer, same particles: true loss / measured loss\n");
  for (const double fraction : {0.95, 0.9, 0.8, 0.65, 0.5}) {
    const double h = kLayerHeight * fraction;
    const Cloud cloud = uniformBox(layerCount, {0.0F, 0.0F, 0.0F},
                                   {1.0F, static_cast<float>(h), 1.0F}, 13U);
    const auto result = estimator.measure(
        cloud.size(), [&](size_t i) { return cloud[i]; });
    const double trueLoss =
        100.0 * (layerVolume - layerFreeVolume(h)) / layerVolume;
    const double measuredLoss =
        100.0 * (layerVolume - result.volume) / layerVolume;
    const double gap = measuredLoss - trueLoss;
    const bool pass = trueLoss <= 20.0 ? std::abs(gap) <= 2.0
                                       : gap <= 1.0 && gap >= -6.0;
    ok &= pass;
    std::printf("  h=%.3f: %6.2f%% / %6.2f%%  mean phi in fluid %.3f  %s\n",
                h, trueLoss, measuredLoss, result.meanFluidDensityRatio,
                pass ? "ok" : "FAIL");
  }

  std::printf("\nSensitivity, error %% vs true volume: block / layer\n");
  for (const uint32_t resolution : {64U, 80U, 96U}) {
    for (const double radius : {0.03, 0.04, 0.05}) {
      FluidVolumeEstimator e = makeEstimator(resolution, radius);
      const auto err = [](double m, double t) { return 100.0 * (m - t) / t; };
      std::printf("  res %3u R %.2f: %+6.2f / %+6.2f\n", resolution, radius,
                  err(measure(e, block), kAnalyticInitialFluidVolume),
                  err(measure(e, layer), layerVolume));
    }
  }
  std::printf("\n%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
