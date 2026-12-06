// Checks the particle-density fluid volume metric on particle sets whose true
// volume is known: the initial dam block, a resting floor layer that touches
// every wall and both obstacles, and the same layer squeezed into a thinner
// one (a known volume loss). Also prints how the result depends on the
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
// The 40^3 simulation keeps particles out of its outermost cells.
constexpr float kWall = 1.0F / 40.0F;
constexpr double kLayerHeight = 0.15;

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

// A floor layer of thickness h inside the walls.
Cloud layerCloud(size_t count, double h, uint32_t seed) {
  return uniformBox(count, {kWall, kWall, kWall},
                    {1.0F - kWall, kWall + static_cast<float>(h), 1.0F - kWall},
                    seed);
}

// Free volume of that layer, by midpoint sampling.
double layerFreeVolume(double h) {
  constexpr int n = 400;
  constexpr int ny = 200;
  const double width = 1.0 - 2.0 * kWall;
  size_t freeCount = 0;
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < n; ++i) {
        const float x = static_cast<float>(kWall + (i + 0.5) / n * width);
        const float y = static_cast<float>(kWall + (j + 0.5) / ny * h);
        const float z = static_cast<float>(kWall + (k + 0.5) / n * width);
        if (!insideSceneObstacle(x, y, z)) ++freeCount;
      }
  return static_cast<double>(freeCount) / (static_cast<double>(n) * n * ny) *
         width * width * h;
}

FluidVolumeEstimator::Result measure(FluidVolumeEstimator &estimator,
                                     const Cloud &cloud) {
  return estimator.measure(cloud.size(), [&](size_t i) { return cloud[i]; });
}

FluidVolumeEstimator makeEstimator(uint32_t resolution, double radius) {
  return FluidVolumeEstimator(resolution, radius, restNumberDensity(),
                              insideSceneObstacle, kWall);
}

bool check(const char *name, double measured, double expected,
           double tolerancePercent) {
  const double errorPercent = 100.0 * (measured - expected) / expected;
  const bool ok = std::abs(errorPercent) <= tolerancePercent;
  std::printf("%-30s measured %.6f expected %.6f error %+6.2f%% %s\n", name,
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
  const Cloud layer = layerCloud(layerCount, kLayerHeight, 7U);

  bool ok = true;
  FluidVolumeEstimator estimator = makeEstimator(kResolution, kRadius);
  std::printf("Default: %u^3 samples, kernel radius %.3f, iso 0.5, "
              "walls at %.3f\n", kResolution, kRadius, kWall);
  ok &= check("initial dam block", measure(estimator, block).volume,
              kAnalyticInitialFluidVolume, 3.0);
  const auto rest = measure(estimator, layer);
  ok &= check("resting layer h=0.15", rest.volume, layerVolume, 3.0);
  // The column bound must never fall below the true volume.
  std::printf("  column upper bound: %.6f (%+.2f%%)\n", rest.columnVolume,
              100.0 * (rest.columnVolume - layerVolume) / layerVolume);
  ok &= rest.columnVolume >= layerVolume;

  // The same particles squeezed into a thinner layer: a known volume loss.
  // Losses up to 20% must read within 3 percentage points. Larger losses
  // are under-reported (see fluid_volume.h) and only printed; the column
  // bound must still over-estimate the volume, i.e. under-report the loss.
  std::printf("\nSqueezed layer, same particles: true loss / iso loss / "
              "column-bound loss\n");
  for (const double fraction : {0.95, 0.9, 0.8, 0.65, 0.5, 0.35, 0.2}) {
    const double h = kLayerHeight * fraction;
    const auto result = measure(estimator, layerCloud(layerCount, h, 13U));
    const double truth = layerFreeVolume(h);
    const auto loss = [&](double v) {
      return 100.0 * (layerVolume - v) / layerVolume;
    };
    const double gap = loss(result.volume) - loss(truth);
    const bool pass = (loss(truth) > 20.0 || std::abs(gap) <= 3.0) &&
                      result.columnVolume >= truth;
    ok &= pass;
    std::printf("  h=%.4f: %6.2f%% / %6.2f%% / %6.2f%%  phi %.2f  %s\n", h,
                loss(truth), loss(result.volume), loss(result.columnVolume),
                result.meanFluidDensityRatio, pass ? "ok" : "FAIL");
  }

  // Sample counts are multiples of 40 so the walls fall on sample faces.
  std::printf("\nSensitivity, error %% vs true volume: block / layer\n");
  for (const uint32_t resolution : {80U, 120U}) {
    for (const double radius : {0.03, 0.04, 0.05}) {
      FluidVolumeEstimator e = makeEstimator(resolution, radius);
      const auto err = [](double m, double t) { return 100.0 * (m - t) / t; };
      std::printf("  res %3u R %.2f: %+6.2f / %+6.2f\n", resolution, radius,
                  err(measure(e, block).volume, kAnalyticInitialFluidVolume),
                  err(measure(e, layer).volume, layerVolume));
    }
  }
  std::printf("\n%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
